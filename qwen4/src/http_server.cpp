#include "../../common/completion.hpp"
#include "../../common/utf8.hpp"
#include "../../common/http_clients.hpp"
#include "../../common/stream_writer.hpp"
#include "http_server.hpp"
#include "json.hpp"
#include "generation.hpp"
#include "response.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <new>
#include <condition_variable>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <unordered_map>
#include <vector>

namespace qwen4 {

namespace {

bool send_all(int fd, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return false;
        }
        sent += static_cast<size_t>(n);
    }
    return true;
}

bool send_str(int fd, const std::string& s) {
    return send_all(fd, s.data(), s.size());
}

void send_json_response(int fd, int status, const char* status_text, const std::string& body) {
    std::string hdr =
        "HTTP/1.1 " + std::to_string(status) + " " + status_text + "\r\n"
        "Content-Type: application/json\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        "Content-Length: " + std::to_string(body.size()) + "\r\n"
        "Connection: close\r\n\r\n";
    send_str(fd, hdr);
    send_str(fd, body);
}

bool read_http_request(int fd, std::string& method, std::string& path, std::string& body) {
    std::string raw;
    raw.reserve(4096);
    char buf[4096];
    size_t header_end = std::string::npos;
    while (header_end == std::string::npos) {
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) return false;
        raw.append(buf, static_cast<size_t>(n));
        header_end = raw.find("\r\n\r\n");
        if (raw.size() > 64 * 1024 * 1024) return false;
    }

    size_t line_end = raw.find("\r\n");
    if (line_end == std::string::npos) return false;
    std::string req_line = raw.substr(0, line_end);
    size_t sp1 = req_line.find(' ');
    size_t sp2 = (sp1 != std::string::npos) ? req_line.find(' ', sp1 + 1) : std::string::npos;
    if (sp1 == std::string::npos || sp2 == std::string::npos) return false;
    method = req_line.substr(0, sp1);
    path = req_line.substr(sp1 + 1, sp2 - sp1 - 1);
    size_t qpos = path.find('?');
    if (qpos != std::string::npos) path.resize(qpos);

    size_t content_len = 0;
    {
        std::string hdrs = raw.substr(0, header_end);
        for (char& c : hdrs) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        size_t cl_pos = hdrs.find("content-length:");
        if (cl_pos != std::string::npos) {
            content_len = static_cast<size_t>(std::strtoull(hdrs.c_str() + cl_pos + 15, nullptr, 10));
        }
    }

    body = raw.substr(header_end + 4);
    while (body.size() < content_len) {
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) return false;
        body.append(buf, static_cast<size_t>(n));
    }
    if (body.size() > content_len && content_len > 0) body.resize(content_len);
    return true;
}

std::string json_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 8);
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) {
                    char tmp[8];
                    snprintf(tmp, sizeof(tmp), "\\u%04x", c);
                    out += tmp;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    out.push_back('"');
    return out;
}

std::string make_sse_chunk(const std::string& id, int64_t created, const std::string& model,
                           const std::string& delta_json, const char* finish_reason = nullptr) {
    std::string s = "data: {\"id\":" + json_escape(id) +
                    ",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created) +
                    ",\"model\":" + json_escape(model) +
                    ",\"choices\":[{\"index\":0,\"delta\":" + delta_json +
                    ",\"finish_reason\":" + (finish_reason ? json_escape(finish_reason) : "null") + "}]}\n\n";
    return s;
}

struct PrefixCacheSlot {
    std::vector<int32_t> tokens;
    Qwen4StateSnapshot snap;
    uint64_t lru_tick = 0;
};

struct ServerState {
    Qwen4Model& model;
    const Tokenizer& tokenizer;
    const VisionEncoder* vision;
    ServerConfig cfg;
    std::atomic<uint64_t> req_counter{1};
    int32_t im_end_id = -1;
    int32_t think_close_id = -1;
};

struct BatchSlot {
    Qwen4Model* model = nullptr;
    int32_t token = 0;
    const SamplingParams* sp = nullptr;
    const std::vector<int32_t>* gen_history = nullptr;
    uint64_t* rng = nullptr;
    int32_t result = -1;
    bool done = false;
};

struct Workers {
    explicit Workers(ServerState& first, std::vector<ServerState*> others = {}, bool shared = false)
        : primary(first), extra(std::move(others)), shared_pages(shared) {}

    ServerState& primary;
    const std::vector<ServerState*> extra;
    const bool shared_pages;
    std::mutex vision_mu;
    std::mutex mutex;
    std::condition_variable available;
    bool busy[Qwen4Model::MAX_BATCH_DECODE] = {};
    int last_used = 1;

    // Lockstep decode batching across concurrent workers
    std::mutex batch_mu;
    std::condition_variable batch_cv;
    int active_decoders = 0;
    std::vector<BatchSlot*> pending;

    int waiting = 0;  // protected by mutex

    // Shared host-RAM LRU prefix pool accessible by all workers 0..N-1.
    std::mutex prefix_mu;
    std::vector<std::shared_ptr<PrefixCacheSlot>> prefix_pool;
    size_t prefix_pool_bytes = 0;
    uint64_t prefix_lru_clock = 0;

    std::shared_ptr<const PrefixCacheSlot> find_host_prefix(const std::vector<int32_t>& ids, size_t min_len,
                                                            bool touch = true) {
        std::lock_guard<std::mutex> lk(prefix_mu);
        std::shared_ptr<PrefixCacheSlot> best;
        size_t best_len = min_len;
        for (auto& slot : prefix_pool) {
            if (slot->tokens.size() > best_len && slot->tokens.size() < ids.size() &&
                std::equal(slot->tokens.begin(), slot->tokens.end(), ids.begin())) {
                best = slot;
                best_len = slot->tokens.size();
            }
        }
        if (best && touch) best->lru_tick = ++prefix_lru_clock;
        return best;
    }

    bool touch_host_prefix(const std::vector<int32_t>& ids, size_t end) {
        std::lock_guard<std::mutex> lk(prefix_mu);
        for (auto& slot : prefix_pool) {
            if (slot->tokens.size() == end &&
                std::equal(slot->tokens.begin(), slot->tokens.end(), ids.begin())) {
                slot->lru_tick = ++prefix_lru_clock;
                return true;
            }
        }
        return false;
    }

    void insert_host_prefix(std::shared_ptr<PrefixCacheSlot> next, int max_slots, size_t max_pool_bytes) {
        if (!next || max_slots <= 0) return;
        const size_t bytes = next->snap.total_bytes();
        if (bytes > max_pool_bytes) return;
        std::lock_guard<std::mutex> lk(prefix_mu);
        for (auto& slot : prefix_pool) {
            if (slot->tokens == next->tokens) {
                slot->lru_tick = ++prefix_lru_clock;
                return;
            }
        }
        next->lru_tick = ++prefix_lru_clock;
        try {
            prefix_pool.push_back(std::move(next));
        } catch (const std::bad_alloc&) {
            return;
        }
        while (static_cast<int>(prefix_pool.size()) > max_slots ||
               prefix_pool_bytes > max_pool_bytes - bytes) {
            auto victim = std::min_element(
                prefix_pool.begin(), prefix_pool.end() - 1,
                [](const std::shared_ptr<PrefixCacheSlot>& a, const std::shared_ptr<PrefixCacheSlot>& b) {
                    return a->lru_tick < b->lru_tick;
                });
            prefix_pool_bytes -= (*victim)->snap.total_bytes();
            prefix_pool.erase(victim);
        }
        prefix_pool_bytes += bytes;
    }

    int num_workers() const {
        return 1 + static_cast<int>(extra.size());
    }
    ServerState& worker_at(int idx) {
        return idx == 0 ? primary : *extra[idx - 1];
    }

    // An idle worker must never strand the pages another request needs.
    // The server creates one common pool. Read only immutable capacities,
    // since another worker may be advancing its cursor at the same time.
    bool can_keep_pages(const Qwen4Model& model) {
        if (shared_pages && model.uses_paged_kv()) return false;
        if (!model.uses_paged_kv() || num_workers() == 1) return true;
        constexpr size_t page = ModelConfig::KV_BLOCK_SIZE;
        size_t total = 0;
        for (int i = 0; i < num_workers(); ++i) {
            const auto& worker = worker_at(i).model;
            if (worker.uses_paged_kv()) total += (worker.state().max_seq + page - 1) / page;
        }
        return total <= model.state().kv_capacity / page;
    }

    int32_t decode_step(Qwen4Model& model, int32_t cur_tok,
                        const SamplingParams* sp,
                        const std::vector<int32_t>* gen_history,
                        uint64_t* rng) {
        if (num_workers() <= 1) {
            return (sp && gen_history && rng)
                ? model.forward_token_and_sample(cur_tok, *sp, *gen_history, *rng)
                : model.forward_tokens(&cur_tok, 1);
        }
        BatchSlot my_slot{&model, cur_tok, sp, gen_history, rng, -1, false};
        std::unique_lock<std::mutex> lk(batch_mu);
        if (active_decoders <= 1 && pending.empty()) {
            lk.unlock();
            return (sp && gen_history && rng)
                ? model.forward_token_and_sample(cur_tok, *sp, *gen_history, *rng)
                : model.forward_tokens(&cur_tok, 1);
        }
        bool is_leader = pending.empty();
        pending.push_back(&my_slot);
        if (is_leader) {
            int target = std::min(active_decoders, Qwen4Model::MAX_BATCH_DECODE);
            if (static_cast<int>(pending.size()) < target) {
                batch_cv.wait_for(lk, std::chrono::microseconds(250), [&] {
                    return static_cast<int>(pending.size()) >= std::min(active_decoders, Qwen4Model::MAX_BATCH_DECODE);
                });
            }
            std::vector<BatchSlot*> batch;
            batch.swap(pending);
            lk.unlock();

            // Canonicalize worker order so the same set of workers hits the same captured CUDA Graph.
            std::sort(batch.begin(), batch.end(),
                      [](const BatchSlot* a, const BatchSlot* b) { return a->model < b->model; });

            int B = static_cast<int>(batch.size());
            Qwen4Model* models[Qwen4Model::MAX_BATCH_DECODE];
            int32_t toks[Qwen4Model::MAX_BATCH_DECODE];
            int32_t out_toks[Qwen4Model::MAX_BATCH_DECODE];
            const SamplingParams* sps[Qwen4Model::MAX_BATCH_DECODE];
            const std::vector<int32_t>* hists[Qwen4Model::MAX_BATCH_DECODE];
            uint64_t* rngs[Qwen4Model::MAX_BATCH_DECODE];
            for (int i = 0; i < B; ++i) {
                models[i] = batch[i]->model;
                toks[i] = batch[i]->token;
                sps[i] = batch[i]->sp;
                hists[i] = batch[i]->gen_history;
                rngs[i] = batch[i]->rng;
            }
            const bool ok = Qwen4Model::forward_batch_decode(models, toks, B, out_toks, sps, hists, rngs);

            lk.lock();
            for (int i = 0; i < B; ++i) {
                // A failed batch may have produced no outputs. Wake every
                // participant so each request can discard its own state.
                batch[i]->result = ok ? out_toks[i] : -1;
                batch[i]->done = true;
            }
            lk.unlock();
            batch_cv.notify_all();
            return my_slot.result;
        } else {
            batch_cv.notify_all();
            batch_cv.wait(lk, [&] { return my_slot.done; });
            return my_slot.result;
        }
    }
    // Lockstep DFlash-2 batched verification across concurrent workers.
    struct VerifySlot {
        Qwen4Model::BatchVerifyRequest req;
        bool done = false;
    };
    struct VerifyBatcher {
        std::mutex mu;
        std::condition_variable cv;
        int active = 0;
        bool in_flight = false;
        std::vector<VerifySlot*> pending;
    } verify;

    std::vector<int32_t> dflash_verify_step(
        Qwen4Model& model, int32_t cur_tok, int num_draft,
        const SamplingParams* sp, const std::vector<int32_t>* gen_history,
        uint64_t* rng, DraftSchedule* schedule) {
        // Exact verification uses the worker's own graph and stream. Sending
        // three or more through the packed verifier changes reduction order.
        if (num_workers() <= 1 || !model.fast_verify()) {
            return (sp && gen_history && rng)
                ? model.decode_step_dflash2_sampled(cur_tok, num_draft, *sp, *gen_history, *rng, schedule)
                : model.decode_step_dflash2_greedy(cur_tok, num_draft, schedule);
        }
        VerifySlot my_slot{{&model, cur_tok, num_draft, sp, gen_history, rng, schedule, {}, false}, false};
        std::unique_lock<std::mutex> lk(verify.mu);
        // For one or two active workers the individual graphs are faster.
        if (verify.active <= 2 && !verify.in_flight && verify.pending.empty()) {
            lk.unlock();
            return (sp && gen_history && rng)
                ? model.decode_step_dflash2_sampled(cur_tok, num_draft, *sp, *gen_history, *rng, schedule)
                : model.decode_step_dflash2_greedy(cur_tok, num_draft, schedule);
        }
        verify.pending.push_back(&my_slot);
        verify.cv.notify_all();
        // Serialize batches via in_flight so out-of-phase workers coalesce on the very next step
        // instead of launching overlapping B=1 verification steps concurrently.
        verify.cv.wait(lk, [&] { return my_slot.done || !verify.in_flight; });
        if (my_slot.done) {
            return std::move(my_slot.req.emitted);
        }
        verify.in_flight = true;
        int target = std::min(verify.active, Qwen4Model::MAX_BATCH_DECODE);
        if (static_cast<int>(verify.pending.size()) < target) {
            verify.cv.wait_for(lk, std::chrono::microseconds(400), [&] {
                return static_cast<int>(verify.pending.size()) >=
                       std::min(verify.active, Qwen4Model::MAX_BATCH_DECODE);
            });
        }
        std::vector<VerifySlot*> batch;
        batch.swap(verify.pending);
        lk.unlock();

        std::sort(batch.begin(), batch.end(),
                  [](const VerifySlot* a, const VerifySlot* b) { return a->req.model < b->req.model; });
        int B = static_cast<int>(batch.size());
        Qwen4Model::BatchVerifyRequest reqs[Qwen4Model::MAX_BATCH_DECODE];
        for (int i = 0; i < B; ++i) reqs[i] = batch[i]->req;
        const bool ok = Qwen4Model::forward_batch_verify(reqs, B);

        lk.lock();
        verify.in_flight = false;
        for (int i = 0; i < B; ++i) {
            batch[i]->req.emitted = ok ? std::move(reqs[i].emitted) : std::vector<int32_t>{};
            batch[i]->req.ok = ok && reqs[i].ok;
            batch[i]->done = true;
        }
        lk.unlock();
        verify.cv.notify_all();
        return std::move(my_slot.req.emitted);
    }
};

struct VerifyParticipant {
    Workers& pool;
    bool active;
    VerifyParticipant(Workers& p, bool enable) : pool(p), active(enable) {
        if (active) {
            std::lock_guard<std::mutex> lk(pool.verify.mu);
            ++pool.verify.active;
        }
    }
    ~VerifyParticipant() {
        if (active) {
            std::lock_guard<std::mutex> lk(pool.verify.mu);
            --pool.verify.active;
            pool.verify.cv.notify_all();
        }
    }
};

struct DecodeParticipant {
    Workers& pool;
    bool active;
    DecodeParticipant(Workers& p, bool enable) : pool(p), active(enable) {
        if (active) {
            std::lock_guard<std::mutex> lk(pool.batch_mu);
            ++pool.active_decoders;
        }
    }
    ~DecodeParticipant() {
        if (active) {
            std::lock_guard<std::mutex> lk(pool.batch_mu);
            --pool.active_decoders;
            pool.batch_cv.notify_all();
        }
    }
};

// Inspect the shared host prefix pool without mutating LRU state.
std::shared_ptr<const PrefixCacheSlot> best_host_prefix(Workers& pool, const std::vector<int32_t>& ids, size_t length) {
    return pool.find_host_prefix(ids, length, /*touch=*/false);
}

struct RequestMetrics {
    using Clock = std::chrono::steady_clock;
    using Millis = std::chrono::duration<double, std::milli>;
    Clock::time_point start = Clock::now();
    double queue_ms = 0;
    int waiting = 0;
    std::optional<double> ttft_ms;
    std::string id;

    void first_token(Clock::time_point now) {
        if (!ttft_ms) ttft_ms = Millis(now - start).count();
    }

    void log() const {
        fprintf(stderr, R"({"event":"chat_complete","id":"%s","queue_ms":%.3f,"waiting":%d,"ttft_ms":%s})" "\n",
                id.c_str(), queue_ms, waiting, ttft_ms ? std::to_string(*ttft_ms).c_str() : "null");
    }
};

class WorkerLease {
public:
    WorkerLease(Workers& pool, RequestMetrics& metrics, bool primary_only, const std::vector<int32_t>* ids = nullptr) : pool_(pool) {
        std::unique_lock lock(pool_.mutex);
        const int nw = pool_.num_workers();
        auto find_free = [&]() -> int {
            if (primary_only) return pool_.busy[0] ? -1 : 0;
            for (int i = 0; i < nw; ++i) {
                if (!pool_.busy[i]) return i;
            }
            return -1;
        };
        metrics.waiting = pool_.waiting;
        if (find_free() < 0) {
            const auto queued = RequestMetrics::Clock::now();
            metrics.waiting = ++pool_.waiting;
            pool_.available.wait(lock, [&] { return find_free() >= 0; });
            --pool_.waiting;
            metrics.queue_ms = RequestMetrics::Millis(RequestMetrics::Clock::now() - queued).count();
        }
        index_ = find_free();
        // Never inspect a busy worker. Prefer exact retries, then the longest
        // usable checkpoint across all currently idle workers.
        const auto& cfg = pool_.primary.cfg;
        if (ids && !primary_only && nw > 1 &&
            cfg.reuse_prefix && cfg.prefix_cache_slots > 0 && cfg.prefix_cache_max_mb &&
            cfg.default_mtp_steps == 0) {
            int exact = -1;
            for (int i = 0; i < nw; ++i) {
                if (!pool_.busy[i] && pool_.worker_at(i).model.has_prompt(*ids)) {
                    exact = i;
                    break;
                }
            }
            if (exact >= 0) {
                index_ = exact;
            } else if (ids->size() < size_t(pool_.primary.model.prefill_chunk_size())) {
                // Round-robin across idle workers for short prompts.
                for (int step = 1; step <= nw; ++step) {
                    int cand = (pool_.last_used + step) % nw;
                    if (!pool_.busy[cand]) { index_ = cand; break; }
                }
            } else {
                size_t best_match = 0;
                int best_idx = index_;
                for (int i = 0; i < nw; ++i) {
                    if (pool_.busy[i]) continue;
                    size_t m = pool_.worker_at(i).model.matching_chunk(*ids);
                    if (m > best_match) { best_match = m; best_idx = i; }
                }
                if (best_match > 0) {
                    index_ = best_idx;
                } else if (!pool_.busy[0] && pool_.primary.model.has_chunk() &&
                           !best_host_prefix(pool_, *ids, 0)) {
                    for (int i = 1; i < nw; ++i) {
                        if (!pool_.busy[i] && !pool_.worker_at(i).model.has_chunk()) {
                            index_ = i;
                            break;
                        }
                    }
                }
            }
        }
        pool_.busy[index_] = true;
    }
    WorkerLease(const WorkerLease&) = delete;
    WorkerLease& operator=(const WorkerLease&) = delete;
    ~WorkerLease() {
        // The worker remains busy while its stream drains and pages return.
        if (discard_) state().model.reset_state();
        std::lock_guard lock(pool_.mutex);
        pool_.last_used = index_;
        pool_.busy[index_] = false;
        pool_.available.notify_all();
    }
    ServerState& state() { return pool_.worker_at(index_); }
    void discard_on_release() { discard_ = true; }
private:
    Workers& pool_;
    int index_;
    bool discard_ = false;
};

struct ConversationTail {
    bool last_assistant_empty_think = false;
    int repeat_streak = 0;
    const ChatMessage* repeated_assistant = nullptr;
};

std::string_view trim_ascii_ws(std::string_view s) {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.remove_prefix(1);
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.remove_suffix(1);
    return s;
}

bool same_assistant_action(const ChatMessage& a, const ChatMessage& b) {
    if (trim_ascii_ws(a.content) != trim_ascii_ws(b.content)) return false;
    if (a.tool_calls.size() != b.tool_calls.size()) return false;
    for (size_t i = 0; i < a.tool_calls.size(); ++i) {
        if (a.tool_calls[i].name != b.tool_calls[i].name ||
            a.tool_calls[i].arguments_json != b.tool_calls[i].arguments_json) {
            return false;
        }
    }
    return true;
}

// Inspect the conversation tail for two loop triggers:
// 1. Empty <think></think> history on the latest assistant turn (which drags
//    adaptive-thinking checkpoints into emitting </think> at token 0).
// 2. Consecutive identical assistant turns separated only by tool results
//    (cross-turn tool-call loops that per-turn penalties cannot see).
ConversationTail analyze_conversation_tail(const std::vector<ChatMessage>& messages) {
    ConversationTail out;
    for (size_t i = messages.size(); i-- > 0;) {
        if (messages[i].role == "assistant") {
            out.last_assistant_empty_think = trim_ascii_ws(messages[i].reasoning_content).empty();
            break;
        }
    }
    const ChatMessage* latest = nullptr;
    for (size_t i = messages.size(); i-- > 0;) {
        const auto& m = messages[i];
        if (m.role == "tool") continue;
        if (m.role != "assistant") break;
        if (trim_ascii_ws(m.content).empty() && m.tool_calls.empty()) continue;
        if (!latest) {
            latest = &m;
            out.repeat_streak = 1;
        } else if (same_assistant_action(*latest, m)) {
            ++out.repeat_streak;
        } else {
            break;
        }
    }
    if (out.repeat_streak >= 2) out.repeated_assistant = latest;
    return out;
}

// Encode the visible body (content + tool_calls) of a repeated assistant turn
// and return a safe token index inside the body/argument where banning the
// exact repeated token breaks verbatim copying without corrupting XML tags.
std::vector<int32_t> encode_repeated_body(const Tokenizer& tok, const ChatMessage& m, size_t& ban_pos) {
    ban_pos = std::string::npos;
    std::vector<int32_t> out;
    auto append = [&](const std::string& text, bool allow_special) {
        if (text.empty()) return;
        auto ids = tok.encode(text, allow_special);
        out.insert(out.end(), ids.begin(), ids.end());
    };
    const std::string trimmed = std::string(trim_ascii_ws(m.content));
    append(trimmed, false);
    if (!trimmed.empty() && m.tool_calls.empty() && out.size() >= 8) {
        ban_pos = std::min<size_t>(out.size() / 2, 12);
    }
    for (const auto& tc : m.tool_calls) {
        append("<tool_call>\n", true);
        std::string body = "<function=" + tc.name + ">\n";
        size_t first_val_byte = std::string::npos;
        size_t first_val_end = std::string::npos;
        if (!tc.arguments_json.empty()) {
            try {
                JsonValue args = parse_json(tc.arguments_json);
                if (args.is_object()) {
                    for (const auto& kv : args.obj_val) {
                        body += "<parameter=" + kv.first + ">\n";
                        size_t vs = body.size();
                        if (kv.second.is_string()) body += kv.second.str_val;
                        else body += json_serialize(kv.second);
                        size_t ve = body.size();
                        if (first_val_byte == std::string::npos && ve > vs) {
                            first_val_byte = vs;
                            first_val_end = ve;
                        }
                        body += "\n</parameter>\n";
                    }
                } else {
                    body += "<parameter=>\n" + tc.arguments_json + "\n</parameter>\n";
                }
            } catch (...) {
                body += "<parameter=>\n" + tc.arguments_json + "\n</parameter>\n";
            }
        }
        body += "</function>\n";
        const size_t body_start_tok = out.size();
        append(body, false);
        if (ban_pos == std::string::npos && first_val_byte != std::string::npos) {
            const size_t hdr_toks = tok.encode(body.substr(0, first_val_byte), false).size();
            const size_t val_end_toks = tok.encode(body.substr(0, first_val_end), false).size();
            if (val_end_toks > hdr_toks + 4) {
                const size_t candidate = body_start_tok + hdr_toks + std::min<size_t>(4, (val_end_toks - hdr_toks) / 2);
                if (candidate < out.size() && out[candidate] < ModelConfig::EOS_TOKEN_ID) {
                    ban_pos = candidate;
                }
            }
        }
        append("</tool_call>", true);
    }
    return out;
}

void handle_chat_completions(int fd, Workers& base, const std::string& body, Workers* peer = nullptr) {
    struct LoggedRequest : RequestMetrics { ~LoggedRequest() { log(); } } metrics;
    JsonValue req;
    try {
        req = parse_json(body);
    } catch (const std::exception& e) {
        send_json_response(fd, 400, "Bad Request",
                           std::string("{\"error\":{\"message\":") + json_escape(e.what()) + "}}");
        return;
    }
    if (!req.is_object()) {
        send_json_response(fd, 400, "Bad Request", "{\"error\":{\"message\":\"request must be JSON object\"}}");
        return;
    }

    // Select the immutable worker, batch and prefix-cache domain before
    // acquiring a worker or processing any content (including images).
    const auto* id = req.get("model");
    if (peer && (!id || !id->is_string() ||
                 (id->str_val != base.primary.cfg.model_name && id->str_val != peer->primary.cfg.model_name))) {
        send_json_response(fd, 400, "Bad Request", R"({"error":{"message":"missing or unknown model"}})");
        return;
    }
    Workers& pool = peer && id->str_val == peer->primary.cfg.model_name ? *peer : base;

    const JsonValue* msgs_v = req.get("messages");
    if (!msgs_v || !msgs_v->is_array() || msgs_v->arr_val.empty()) {
        send_json_response(fd, 400, "Bad Request", "{\"error\":{\"message\":\"missing messages array\"}}");
        return;
    }

    std::vector<ChatMessage> messages;
    std::optional<WorkerLease> lease;
    std::vector<PreprocessedImage> images;
    for (const auto& mv : msgs_v->arr_val) {
        if (!mv.is_object()) continue;
        ChatMessage cm;
        if (const auto* r = mv.get("role"); r && r->is_string()) cm.role = r->str_val;
        if (const auto* rc = mv.get("reasoning_content"); rc && rc->is_string()) {
            cm.reasoning_content = rc->str_val;
        } else if (const auto* r2 = mv.get("reasoning"); r2 && r2->is_string()) {
            // Matches encoding_qwen4.py alias for reasoning_content
            cm.reasoning_content = r2->str_val;
        }
        if (const auto* tcid = mv.get("tool_call_id"); tcid && tcid->is_string()) cm.tool_call_id = tcid->str_val;

        if (const auto* cv = mv.get("content")) {
            if (cv->is_string()) {
                cm.content = cv->str_val;
            } else if (cv->is_array()) {
                for (const auto& part : cv->arr_val) {
                    if (!part.is_object()) continue;
                    const auto* pt = part.get("type");
                    std::string ptype = (pt && pt->is_string()) ? pt->str_val : "";
                    if (ptype == "text") {
                        if (const auto* tx = part.get("text"); tx && tx->is_string()) cm.content += tx->str_val;
                    } else if (ptype == "image_url" || ptype == "image") {
                        std::string url;
                        if (const auto* iu = part.get("image_url")) {
                            if (iu->is_string()) url = iu->str_val;
                            else if (iu->is_object()) {
                                if (const auto* u = iu->get("url"); u && u->is_string()) url = u->str_val;
                            }
                        } else if (const auto* u = part.get("url"); u && u->is_string()) {
                            url = u->str_val;
                        }
                        if (url.empty()) {
                            send_json_response(fd, 400, "Bad Request",
                                               R"({"error":{"message":"Missing image URL"}})");
                            return;
                        } else {
                            if (!pool.primary.vision || !pool.primary.vision->loaded()) {
                                send_json_response(fd, 400, "Bad Request",
                                                   "{\"error\":{\"message\":\"Vision is disabled\"}}");
                                return;
                            }
                            // Bound image decoding and its temporary memory to the vision worker.
                            if (!lease) lease.emplace(pool, metrics, true);
                            PreprocessedImage img;
                            std::string err;
                            if (!decode_and_preprocess_image_url(url, img, err)) {
                                lease.reset();
                                send_json_response(fd, 400, "Bad Request",
                                                   "{\"error\":{\"message\":" + json_escape("image decode failed: " + err) + "}}");
                                return;
                            }
                            cm.content += "<|vision_start|>";
                            for (int p = 0; p < img.num_tokens(); ++p) cm.content += "<|image_pad|>";
                            cm.content += "<|vision_end|>";
                            images.push_back(std::move(img));
                        }
                    }
                }
            }
        }
        if (const auto* tcs = mv.get("tool_calls"); tcs && tcs->is_array()) {
            for (const auto& tcv : tcs->arr_val) {
                if (!tcv.is_object()) continue;
                ToolCall tc;
                if (const auto* idv = tcv.get("id"); idv && idv->is_string()) tc.id = idv->str_val;
                const JsonValue* fn = tcv.get("function");
                if (fn && fn->is_object()) {
                    if (const auto* nv = fn->get("name"); nv && nv->is_string()) tc.name = nv->str_val;
                    if (const auto* av = fn->get("arguments")) {
                        tc.arguments_json = av->is_string() ? av->str_val : json_serialize(*av);
                    }
                }
                cm.tool_calls.push_back(std::move(tc));
            }
        }
        messages.push_back(std::move(cm));
    }

    ChatFormatOptions fmt;
    fmt.add_generation_prompt = true;
    fmt.reasoning_effort = pool.primary.cfg.default_effort;
    if (const auto* re = req.get("reasoning_effort"); re && re->is_string()) fmt.reasoning_effort = re->str_val;
    if (const auto* et = req.get("enable_thinking"); et && et->is_bool()) {
        fmt.has_enable_thinking = true;
        fmt.enable_thinking = et->bool_val;
    }
    if (const auto* pt = req.get("preserve_thinking"); pt && pt->is_bool()) fmt.preserve_thinking = pt->bool_val;

    ToolSchemaMap tool_schemas;
    const auto tool_mode = engines::configure_tools(req, fmt.tools_json, tool_schemas);

    bool stream = false;
    if (const auto* sv = req.get("stream"); sv && sv->is_bool()) stream = sv->bool_val;
    bool include_usage = false;
    if (const auto* so = req.get("stream_options"); so && so->is_object()) {
        if (const auto* iu = so->get("include_usage"); iu && iu->is_bool()) include_usage = iu->bool_val;
    }

    int max_tokens = engines::requested_tokens(req, 32768);

    // Encode prompt with Qwen4 anti-injection segment encoder (allow_special=true for vision placeholders if images present)
    std::vector<int32_t> prompt_ids;
    if (images.empty()) {
        prompt_ids = pool.primary.tokenizer.encode_chat_tokens(messages, fmt);
    } else {
        // Vision tags were inserted inside user content; encode with special tokens enabled on vision tags
        std::string flat = pool.primary.tokenizer.format_chat_ex(messages, fmt);
        prompt_ids = pool.primary.tokenizer.encode(flat, /*parse_special=*/true);
    }

    if (!lease) lease.emplace(pool, metrics, false, &prompt_ids);
    auto& st = lease->state();
    int reasoning_budget = st.cfg.default_reasoning_budget;
    if (const auto* rb = req.get("reasoning_budget"); rb && rb->is_number()) {
        reasoning_budget = static_cast<int>(rb->as_int(reasoning_budget));
    }

    const std::string eff = Tokenizer::normalize_reasoning_effort(fmt);
    const bool start_in_thinking = (eff != "off");

    SamplingParams sp = chat_sampling_defaults(start_in_thinking);
    bool has_seed = false;
    if (const auto* t = req.get("temperature"); t && t->is_number()) sp.temperature = static_cast<float>(t->as_double(sp.temperature));
    if (const auto* tp = req.get("top_p"); tp && tp->is_number()) sp.top_p = static_cast<float>(tp->as_double(sp.top_p));
    if (const auto* tk = req.get("top_k"); tk && tk->is_number()) sp.top_k = static_cast<int>(tk->as_int(sp.top_k));
    if (const auto* mp = req.get("min_p"); mp && mp->is_number()) sp.min_p = static_cast<float>(mp->as_double(sp.min_p));
    if (const auto* pp = req.get("presence_penalty"); pp && pp->is_number()) sp.presence_penalty = static_cast<float>(pp->as_double(sp.presence_penalty));
    if (const auto* rp = req.get("repetition_penalty"); rp && rp->is_number()) sp.repetition_penalty = static_cast<float>(rp->as_double(1.0));
    if (const auto* sd = req.get("seed"); sd && sd->is_number()) {
        sp.seed = static_cast<uint64_t>(sd->as_int(42));
        has_seed = true;
    }

    std::vector<std::string> stops;
    if (const auto* stv = req.get("stop")) {
        if (stv->is_string() && !stv->str_val.empty()) stops.push_back(stv->str_val);
        else if (stv->is_array()) {
            for (const auto& s : stv->arr_val) {
                if (s.is_string() && !s.str_val.empty()) stops.push_back(s.str_val);
            }
        }
    }

    max_tokens = completion_limit(st.model.state().max_seq, prompt_ids.size(), max_tokens);
    if (!max_tokens) {
        lease.reset();
        send_json_response(fd, 400, "Bad Request",
                           R"({"error":{"message":"prompt must leave room for generation in context"}})");
        return;
    }

    const uint64_t req_id_num = base.primary.req_counter.fetch_add(1);
    auto& req_id = metrics.id;
    req_id = "chatcmpl-qwen4-" + std::to_string(req_id_num);
    const int64_t created = std::chrono::duration_cast<std::chrono::seconds>(
                                std::chrono::system_clock::now().time_since_epoch())
                                .count();

    cuda_engines::StreamWriter writer(fd);
    bool stream_started = false;
    auto start_stream = [&]() {
        std::string hdr =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream\r\n"
            "Cache-Control: no-cache\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Connection: close\r\n\r\n";
        if (!writer.push(hdr)) return false;
        stream_started = true;
        return writer.push(make_sse_chunk(req_id, created, st.cfg.model_name, "{\"role\":\"assistant\"}"));
    };
    const bool paged = st.model.uses_paged_kv();
    // Defer the 200 on paged requests until prefill has secured its pages.
    if (stream && !paged && images.empty() && !start_stream()) return;
    std::optional<DecodeParticipant> decode_guard;
    std::optional<VerifyParticipant> verify_guard;
    auto model_failed = [&](const char* reason = nullptr) {
        // A failed append can invalidate both resident checkpoints.
        lease->discard_on_release();
        verify_guard.reset();
        decode_guard.reset();
        lease.reset();
        if (!reason) reason = paged ? "Inference failed. The shared KV cache may be full." : "Inference failed.";
        const std::string error = "{\"error\":{\"message\":" + json_escape(reason) + "}}";
        if (stream_started) {
            writer.begin_finish();
            if (writer.push("data: " + error + "\n\n")) writer.finish();
        } else {
            send_json_response(fd, 503, "Service Unavailable", error);
        }
    };

    const bool cacheable = pool.primary.cfg.reuse_prefix && images.empty();
    const int max_pool_slots = pool.primary.cfg.prefix_cache_slots;
    const size_t max_pool_bytes = pool.primary.cfg.prefix_cache_max_mb * 1024ULL * 1024ULL;

    auto save_current_to_pool = [&](size_t end) {
        if (end < 64 || st.model.state().cur_pos != static_cast<int>(end)) return;
        if (pool.touch_host_prefix(prompt_ids, end)) return;
        std::shared_ptr<PrefixCacheSlot> next;
        try {
            next = std::make_shared<PrefixCacheSlot>();
            next->tokens.assign(prompt_ids.begin(), prompt_ids.begin() + end);
        } catch (const std::bad_alloc&) {
            return;
        }
        if (!st.model.capture_state_snapshot(next->snap)) return;
        pool.insert_host_prefix(std::move(next), max_pool_slots, max_pool_bytes);
    };

    // An oversubscribed pool still reuses aligned host snapshots.
    const bool resident = cacheable && max_pool_slots > 0 && max_pool_bytes &&
                          st.cfg.default_mtp_steps == 0 && pool.can_keep_pages(st.model);
    if (paged && !resident) lease->discard_on_release();
    int32_t cur_tok = 0;
    const bool replay = resident && st.model.replay_prompt(prompt_ids, cur_tok);
    size_t cached = 0;
    bool restored_chunk = false;
    const size_t local = resident && !replay ? st.model.matching_chunk(prompt_ids) : 0;
    auto best_slot = cacheable && !replay ? pool.find_host_prefix(prompt_ids, local, /*touch=*/true) : nullptr;
    if (replay) {
        if (cur_tok < 0) return model_failed();
        cached = prompt_ids.size();
    } else if (best_slot && st.model.restore_state_snapshot(best_slot->snap)) {
        cached = best_slot->tokens.size();
    } else if (local && st.model.replay_chunk(prompt_ids)) {
        cached = local;
        restored_chunk = true;
    } else {
        st.model.reset_state();
    }

    const bool needs_sampling = (sp.temperature > 1e-5f || sp.repetition_penalty != 1.0f || sp.presence_penalty != 0.0f);
    if (needs_sampling) {
        st.model.reset_sampling_seen();
    }

    if (!images.empty()) {
        ImageTokenLayout layout;
        std::unordered_map<uint64_t, int32_t> img_ids;
        layout.layout(prompt_ids.data(), static_cast<int>(prompt_ids.size()), 0, 0, &images, img_ids);
        int decode_delta = layout.next_position - static_cast<int>(prompt_ids.size());
        // Bound temporary encoder memory to one image prefill across profiles.
        {
            std::lock_guard lock(base.vision_mu);
            cur_tok = st.model.forward_multimodal(
                prompt_ids.data(), static_cast<int>(prompt_ids.size()),
                layout.positions.data(), &images, &layout.starts, st.vision, decode_delta, nullptr);
        }
        if (cur_tok < 0) return model_failed(paged ? nullptr : "Image encoding failed");
    } else if (!replay) {
        // Only checkpoint whole prefill chunks. Reusing a partial chunk or
        // decode state changes GDN rounding relative to cold prefill and can
        // flip greedy tokens. Keep at least one prompt token for the logits.
        const size_t chunk = st.model.prefill_chunk_size();
        const size_t aligned = (prompt_ids.size() - 1) / chunk * chunk;
        size_t boundary = aligned;
        size_t offset = cached;
        const bool save_prefix = cacheable && max_pool_slots > 0 && max_pool_bytes;
        // A long prompt can exceed the entire host pool. Save the largest
        // aligned prefix that fits instead of copying gigabytes and dropping it.
        while (save_prefix && boundary > cached && st.model.snapshot_bytes(boundary) > max_pool_bytes)
            boundary -= chunk;
        if (save_prefix && boundary > cached) {
            auto checkpoint = [&](size_t end, bool save = true) {
                if (!st.model.prefill_prefix(prompt_ids.data() + offset, static_cast<int>(end - offset)))
                    return false;
                offset = end;
                if (save) save_current_to_pool(end);
                return true;
            };
            // Also retain the shared system prefix, rounded down to the
            // same grid so cache hits never change subsequent chunk shapes.
            size_t turns = 1;
            for (const auto& msg : messages) {
                if (msg.role != "system" && msg.role != "developer") break;
                ++turns;
            }
            for (size_t i = 0; i < boundary; ++i) {
                if (prompt_ids[i] == st.im_end_id && --turns == 0) {
                    size_t system = (i + 1) / chunk * chunk;
                    if (system > offset && system < boundary) {
                        // Keep the DFlash tap boundaries even when a system
                        // snapshot would be evicted by the next checkpoint.
                        const bool keep = max_pool_slots > 1 &&
                            st.model.snapshot_bytes(system) <= max_pool_bytes - st.model.snapshot_bytes(boundary);
                        if (!checkpoint(system, keep)) return model_failed();
                    }
                    break;
                }
            }
            if (!checkpoint(boundary)) return model_failed();
        }
        // KV and completed index blocks are append-only until a different
        // prompt replaces them. Keep just the mutable chunk state on each GPU
        // worker, including the one without a host pool.
        if (resident && aligned && (aligned > cached || !restored_chunk)) {
            if (offset < aligned) {
                if (!st.model.prefill_prefix(prompt_ids.data() + offset, static_cast<int>(aligned - offset)))
                    return model_failed();
                offset = aligned;
            }
            st.model.remember_chunk(prompt_ids);
        }
        cur_tok = st.model.forward_tokens(prompt_ids.data() + offset,
                                          static_cast<int>(prompt_ids.size() - offset));
        if (cur_tok < 0) return model_failed();
        if (resident) st.model.remember_prompt(prompt_ids, cur_tok);
    }

    const uint64_t seed_base = has_seed
        ? sp.seed
        : static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
    uint64_t rng = has_seed ? seed_base : (seed_base ^ (req_id_num * 0x9E3779B97F4A7C15ULL));
    std::vector<int32_t> gen_history;
    const ConversationTail tail = analyze_conversation_tail(messages);
    int min_think_tokens = 0;
    if (needs_sampling && start_in_thinking && st.think_close_id >= 0) {
        if (tail.repeat_streak >= 2) {
            min_think_tokens = 16;
        } else if ((eff == "high" || eff == "xhigh") && tail.last_assistant_empty_think) {
            min_think_tokens = 1;
        }
    }
    size_t body_ban_pos = std::string::npos;
    std::vector<int32_t> repeated_body;
    bool body_ban_active = false;
    if (needs_sampling && tail.repeat_streak >= 2 && tail.repeated_assistant) {
        repeated_body = encode_repeated_body(st.tokenizer, *tail.repeated_assistant, body_ban_pos);
        body_ban_active = (body_ban_pos != std::string::npos && body_ban_pos < repeated_body.size());
    }
    if (min_think_tokens > 0) sp.ban_token = st.think_close_id;
    if (needs_sampling) {
        cur_tok = st.model.sample_last_logits_gpu(sp, gen_history, rng);
        if (cur_tok < 0) return model_failed();
    }
    if (stream && !stream_started && !start_stream()) return;

    engines::Utf8Stream utf8;
    ChatResponse response(std::move(stops), start_in_thinking, std::move(tool_schemas),
                          "call_" + std::to_string(req_id_num), tool_mode);

    std::string full_reasoning, full_content;
    int completion_tokens = 0;
    int think_tokens = 0;
    bool budget_closed_think = false;
    const char* finish_reason = "length";
    bool stopped = false;
    bool client_disconnected = false;

    auto send_sse = [&](const std::string& payload) -> bool {
        if (!stream || client_disconnected) return !client_disconnected;
        if (!writer.push(payload)) {
            client_disconnected = true;
            stopped = true;
            return false;
        }
        return true;
    };

    auto deliver = [&](const std::string& reasoning, const ToolStreamDelta& td) {
        if (!stream) {
            full_reasoning += reasoning;
            full_content += td.content_delta;
            return;
        }
        if (!reasoning.empty() && !send_sse(make_sse_chunk(req_id, created, st.cfg.model_name,
                "{\"reasoning_content\":" + json_escape(reasoning) + "}"))) return;
        if (!td.content_delta.empty() && !send_sse(make_sse_chunk(req_id, created, st.cfg.model_name,
                "{\"content\":" + json_escape(td.content_delta) + "}"))) return;
        for (const auto& oc : td.opened_calls) {
            std::string dj = "{\"tool_calls\":[{\"index\":" + std::to_string(oc.index) +
                             ",\"id\":" + json_escape(oc.id) +
                             ",\"type\":\"function\",\"function\":{\"name\":" + json_escape(oc.name) +
                             ",\"arguments\":\"\"}}]}";
            if (!send_sse(make_sse_chunk(req_id, created, st.cfg.model_name, dj))) return;
        }
        for (const auto& ad : td.arg_deltas) {
            std::string dj = "{\"tool_calls\":[{\"index\":" + std::to_string(ad.first) +
                             ",\"function\":{\"arguments\":" + json_escape(ad.second) + "}}]}";
            if (!send_sse(make_sse_chunk(req_id, created, st.cfg.model_name, dj))) return;
        }
    };

    auto emit_text_piece = [&](const std::string& raw_piece) {
        if (response.push(raw_piece, deliver)) {
            finish_reason = "stop";
            stopped = true;
        }
    };

    const bool use_dflash2 = (st.cfg.dflash2_drafts > 0 && (st.model.dflash2() != nullptr && st.model.dflash2()->loaded()));
    const bool use_suffix = st.cfg.spec_suffix;
    const bool use_mtp = (!use_dflash2 && !needs_sampling &&
                          st.cfg.default_mtp_steps > 0 && st.model.state().has_mtp);
    DraftSchedule schedule(use_dflash2 ? st.cfg.dflash2_drafts : 0);
    Qwen4Model::SuffixMatcher suffix_matcher;
    std::vector<int32_t> suffix_drafts;
    int suffix_cooldown = 0;
    static const int suffix_min = getenv("Q4_SUFFIX_MIN") ? atoi(getenv("Q4_SUFFIX_MIN")) : 4;
    if (use_suffix) suffix_matcher.reset(prompt_ids);

    std::vector<int32_t> post_think_tokens;
    auto emit_token = [&](int32_t token) {
        if (st.tokenizer.is_eos(token)) {
            finish_reason = "stop";
            stopped = true;
            return;
        }
        if (!completion_tokens) metrics.first_token(RequestMetrics::Clock::now());
        gen_history.push_back(token);
        if (use_suffix) suffix_matcher.push(token);
        if (needs_sampling) st.model.mark_sampling_seen(token);
        ++completion_tokens;
        // Draft acceptance can skip every multiple of 16 in the outer loop.
        // Poll here even if the parser is buffering a tool call.
        if ((completion_tokens & 15) == 0 && cuda_engines::socket_client_closed(fd)) {
            client_disconnected = true;
            stopped = true;
            return;
        }
        bool was_thinking = response.in_thinking();
        const std::string piece = utf8.push(st.tokenizer.decode_token_bytes(token, /*skip_special=*/false));
        emit_text_piece(piece);
        if (was_thinking && response.in_thinking()) {
            if (think_tokens > 0 || !trim_ascii_ws(piece).empty()) ++think_tokens;
        } else if (!was_thinking && !response.in_thinking() && body_ban_active) {
            if (!post_think_tokens.empty() || !trim_ascii_ws(piece).empty()) {
                const size_t pos = post_think_tokens.size();
                post_think_tokens.push_back(token);
                if (pos >= repeated_body.size() || token != repeated_body[pos]) {
                    body_ban_active = false;
                }
            }
        }
    };

    decode_guard.emplace(pool, !use_dflash2 && !use_mtp);
    verify_guard.emplace(pool, use_dflash2 && st.model.fast_verify());
    while (completion_tokens < max_tokens && !stopped) {
        emit_token(cur_tok);
        if (stopped || completion_tokens >= max_tokens) break;

        const bool rep_loop = needs_sampling && detect_repetition_loop(gen_history);
        if (rep_loop && !response.in_thinking()) {
            fprintf(stderr, "[qwen4] broke output repetition loop at %d tokens (%s)\n",
                    completion_tokens, req_id.c_str());
            finish_reason = "stop";
            stopped = true;
            break;
        }

        // Optional explicit reasoning_budget (0 = unlimited) or within-turn thinking loop.
        const bool budget_hit = (reasoning_budget > 0 && think_tokens >= reasoning_budget);
        if ((budget_hit || rep_loop) && !budget_closed_think &&
            response.in_thinking() && st.think_close_id >= 0) {
            if (rep_loop) {
                fprintf(stderr, "[qwen4] broke thinking repetition loop at %d tokens (%s)\n",
                        completion_tokens, req_id.c_str());
            }
            budget_closed_think = true;
            sp.ban_token = -1;
            int32_t close_seq[2] = {cur_tok, st.think_close_id};
            emit_token(st.think_close_id);
            if (stopped || completion_tokens >= max_tokens) break;
            cur_tok = st.model.forward_tokens(close_seq, 2, nullptr);
            if (cur_tok < 0) return model_failed();
            if (needs_sampling) {
                cur_tok = st.model.sample_last_logits_gpu(sp, gen_history, rng);
                if (cur_tok < 0) return model_failed();
            }
            continue;
        }

        sp.ban_token = -1;
        int depth = draft_limit(max_tokens - completion_tokens,
            response.in_thinking() && !budget_closed_think && st.think_close_id >= 0,
            reasoning_budget, think_tokens);
        if (response.in_thinking() && think_tokens < min_think_tokens) {
            sp.ban_token = st.think_close_id;
            depth = std::min(depth, std::max(0, min_think_tokens - think_tokens - 1));
        } else if (!response.in_thinking() && body_ban_active) {
            if (post_think_tokens.size() == body_ban_pos) {
                sp.ban_token = repeated_body[body_ban_pos];
                depth = 0;
                fprintf(stderr, "[qwen4] broke cross-turn repeat at pos %zu (%s, streak=%d)\n",
                        body_ban_pos, req_id.c_str(), tail.repeat_streak);
            } else if (post_think_tokens.size() < body_ban_pos) {
                depth = std::min(depth, static_cast<int>(body_ban_pos - post_think_tokens.size() - 1));
            }
        }
        std::vector<int32_t> emitted;
        if (use_suffix && suffix_cooldown == 0 &&
            suffix_matcher.propose(cur_tok, depth, depth, suffix_drafts, suffix_min)) {
            emitted = needs_sampling
                ? st.model.verify_draft_tokens_sampled(cur_tok, suffix_drafts, sp, gen_history, rng)
                : st.model.verify_draft_tokens_greedy(cur_tok, suffix_drafts);
            if (emitted.size() < 3) suffix_cooldown = 8;
        } else {
            if (suffix_cooldown > 0) --suffix_cooldown;
            if (int drafts = schedule.next(depth)) {
                emitted = pool.dflash_verify_step(
                    st.model, cur_tok, drafts,
                    needs_sampling ? &sp : nullptr,
                    needs_sampling ? &gen_history : nullptr,
                    needs_sampling ? &rng : nullptr,
                    &schedule);
                schedule.observe(static_cast<int>(emitted.size()));
            } else if (depth && use_mtp) {
                emitted = st.model.decode_step_mtp_greedy(cur_tok, std::min(depth, st.cfg.default_mtp_steps));
            } else {
                cur_tok = pool.decode_step(
                    st.model, cur_tok,
                    needs_sampling ? &sp : nullptr,
                    needs_sampling ? &gen_history : nullptr,
                    needs_sampling ? &rng : nullptr);
                if (cur_tok < 0) return model_failed();
                continue;
            }
        }
        if (emitted.empty() || std::any_of(emitted.begin(), emitted.end(), [](int32_t id) { return id < 0; }))
            return model_failed();
        for (size_t i = 0; i + 1 < emitted.size() && !stopped; ++i) emit_token(emitted[i]);
        cur_tok = emitted.back();
    }

    // No generated state is published. Only immutable config is used below.
    verify_guard.reset();
    decode_guard.reset();
    lease.reset();
    if (client_disconnected) {
        fprintf(stderr, "[qwen4] stream cancelled or disconnected at %d tokens (%s)\n", completion_tokens, req_id.c_str());
        return;
    }

    // A trailing parser event can exceed the live backlog bound. Only wait
    // for the reader after giving the decode slot back to the worker pool.
    if (stream) writer.begin_finish();
    std::string rem = utf8.flush();
    if (!stopped && !rem.empty()) emit_text_piece(rem);
    response.finish(deliver);
    if (client_disconnected) return;

    if (!response.calls().empty()) finish_reason = "tool_calls";

    if (stream) {
        if (send_sse(make_sse_chunk(req_id, created, st.cfg.model_name, "{}", finish_reason))) {
            if (include_usage) {
                std::string u = "data: {\"id\":" + json_escape(req_id) +
                                ",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created) +
                                ",\"model\":" + json_escape(st.cfg.model_name) +
                                ",\"choices\":[],\"usage\":{\"prompt_tokens\":" + std::to_string(prompt_ids.size()) +
                                ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(cached) + "}" +
                                ",\"completion_tokens\":" + std::to_string(completion_tokens) +
                                ",\"total_tokens\":" + std::to_string(prompt_ids.size() + completion_tokens) + "}}\n\n";
                if (!send_sse(u)) return;
            }
            if (!send_sse("data: [DONE]\n\n") || !writer.finish()) {
                fprintf(stderr, "[qwen4] stream delivery failed (%s)\n", req_id.c_str());
            }
        }
        return;
    }

    std::string msg = "{\"role\":\"assistant\",\"content\":" +
                      (full_content.empty() && !response.calls().empty() ? std::string("null") : json_escape(full_content));
    if (!full_reasoning.empty()) {
        msg += ",\"reasoning_content\":" + json_escape(full_reasoning);
    }
    if (!response.calls().empty()) {
        msg += ",\"tool_calls\":[";
        const auto& calls = response.calls();
        for (size_t i = 0; i < calls.size(); ++i) {
            if (i > 0) msg += ",";
            msg += "{\"id\":" + json_escape(calls[i].id) +
                   ",\"type\":\"function\",\"function\":{\"name\":" + json_escape(calls[i].name) +
                   ",\"arguments\":" + json_escape(calls[i].arguments_json) + "}}";
        }
        msg += "]";
    }
    msg += "}";

    std::string resp =
        "{\"id\":" + json_escape(req_id) +
        ",\"object\":\"chat.completion\",\"created\":" + std::to_string(created) +
        ",\"model\":" + json_escape(st.cfg.model_name) +
        ",\"choices\":[{\"index\":0,\"message\":" + msg +
        ",\"finish_reason\":" + json_escape(finish_reason) + "}]"
        ",\"usage\":{\"prompt_tokens\":" + std::to_string(prompt_ids.size()) +
        ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(cached) + "}" +
        ",\"completion_tokens\":" + std::to_string(completion_tokens) +
        ",\"total_tokens\":" + std::to_string(prompt_ids.size() + completion_tokens) + "}}";
    send_json_response(fd, 200, "OK", resp);
}

class AdmissionGate {
    std::mutex mutex_;
    int remaining_;
public:
    explicit AdmissionGate(int limit) : remaining_(limit) {}

    class Permit {
        friend class AdmissionGate;
        AdmissionGate* gate_;
        explicit Permit(AdmissionGate* gate) : gate_(gate) {}
    public:
        Permit(Permit&& other) noexcept : gate_(std::exchange(other.gate_, nullptr)) {}
        ~Permit() {
            if (gate_) {
                std::lock_guard lock(gate_->mutex_);
                ++gate_->remaining_;
            }
        }
    };

    std::optional<Permit> try_acquire() {
        std::lock_guard lock(mutex_);
        if (remaining_ <= 0) return std::nullopt;
        --remaining_;
        return Permit(this);
    }
};

std::optional<AdmissionGate::Permit> admit_client(int fd, AdmissionGate& gate) {
    auto permit = gate.try_acquire();
    if (!permit) {
        send_json_response(fd, 429, "Too Many Requests", R"({"error":{"message":"server at capacity"}})");
        ::shutdown(fd, SHUT_WR);
        ::close(fd);
    }
    return permit;
}

void handle_client(int fd, Workers* pool, Workers* peer, AdmissionGate::Permit) {
    const timeval timeout{30, 0};
    if (::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout)) != 0) {
        ::close(fd);
        return;
    }
    auto* st = &pool->primary;
    std::string method, path, body;
    if (read_http_request(fd, method, path, body)) {
        if (method == "OPTIONS") {
            send_json_response(fd, 204, "No Content", "");
        } else if (method == "GET" && (path == "/" || path == "/health" || path == "/v1/health")) {
            send_json_response(fd, 200, "OK", "{\"status\":\"ok\"}");
        } else if (method == "GET" && path == "/v1/models") {
            auto entry = [](const ServerState& state) {
                return "{\"id\":" + json_escape(state.cfg.model_name) + ",\"object\":\"model\"}";
            };
            std::string resp = "{\"object\":\"list\",\"data\":[" + entry(*st);
            if (peer) resp += "," + entry(peer->primary);
            send_json_response(fd, 200, "OK", resp + "]}");
        } else if (method == "POST" && path == "/v1/chat/completions") {
            handle_chat_completions(fd, *pool, body, peer);
        } else {
            send_json_response(fd, 404, "Not Found", "{\"error\":{\"message\":\"not found\"}}");
        }
    }
    ::close(fd);
}

}  // namespace

bool run_http_server(const Tokenizer& tokenizer, const VisionEncoder* vision, const ServerConfig& cfg,
                     const std::vector<Qwen4Model*>& workers, const std::string& peer_name,
                     const std::vector<Qwen4Model*>& peer_workers) {
    const bool dual = !peer_workers.empty();
    if (workers.empty() || workers.size() > Qwen4Model::MAX_BATCH_DECODE ||
        (dual && (peer_name.empty() || peer_name == cfg.model_name || peer_workers.size() != workers.size())))
        return false;
    int srv = ::socket(AF_INET, SOCK_STREAM, 0);
    if (srv < 0) {
        perror("socket");
        return false;
    }
    int opt = 1;
    ::setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(cfg.port));
    if (::inet_pton(AF_INET, cfg.host.c_str(), &addr.sin_addr) <= 0) {
        addr.sin_addr.s_addr = INADDR_ANY;
    }

    if (::bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        perror("bind");
        ::close(srv);
        return false;
    }
    if (::listen(srv, 32) < 0) {
        perror("listen");
        ::close(srv);
        return false;
    }

    int32_t im_end_id = -1;
    int32_t think_close_id = -1;
    {
        auto ids = tokenizer.encode("<|im_end|>", /*parse_special=*/true);
        if (ids.size() == 1) im_end_id = ids[0];
        auto tids = tokenizer.encode("</think>", /*parse_special=*/true);
        if (tids.size() == 1) think_close_id = tids[0];
    }
    std::vector<std::unique_ptr<ServerState>> states;
    auto make_pool = [&](const std::vector<Qwen4Model*>& models, const std::string& name) {
        ServerConfig local = cfg;
        local.model_name = name;
        if (dual) {
            local.prefix_cache_max_mb /= 2;
            local.prefix_cache_slots /= 2;
        }
        printf("Qwen4 OpenAI server listening on http://%s:%d (model=%s, workers=%zu, mtp=%d, vision=%s, "
               "prefix_cache=%d slots/%zu MiB, reasoning_budget=%d)\n",
               local.host.c_str(), local.port, name.c_str(), models.size(), local.default_mtp_steps,
               (vision && vision->loaded()) ? "enabled" : "off",
               local.reuse_prefix ? local.prefix_cache_slots : 0,
               local.reuse_prefix ? local.prefix_cache_max_mb : 0, local.default_reasoning_budget);
        auto add = [&](Qwen4Model* m, const VisionEncoder* encoder) {
            states.emplace_back(new ServerState{*m, tokenizer, encoder, local, {1}, im_end_id, think_close_id});
            return states.back().get();
        };
        auto* first = add(models.front(), vision);
        std::vector<ServerState*> others;
        for (size_t i = 1; i < models.size(); ++i) others.push_back(add(models[i], nullptr));
        return std::make_unique<Workers>(*first, std::move(others), dual);
    };
    auto pool = make_pool(workers, cfg.model_name);
    auto peer = dual ? make_pool(peer_workers, peer_name) : nullptr;
    fflush(stdout);
    AdmissionGate gate(cfg.max_inflight);
    while (true) {
        int cli = ::accept(srv, nullptr, nullptr);
        if (cli < 0) continue;
        auto permit = admit_client(cli, gate);
        if (!permit) continue;
        try {
            std::thread(handle_client, cli, pool.get(), peer.get(), std::move(*permit)).detach();
        } catch (const std::system_error&) {
            ::close(cli);
        }
    }
    ::close(srv);
    return true;
}

}  // namespace qwen4
