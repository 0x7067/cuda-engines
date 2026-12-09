#include "http_server.hpp"
#include "json.hpp"
#include "parsers.hpp"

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
#include <string>
#include <thread>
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

bool socket_client_closed(int fd) {
    char tmp;
    ssize_t n = ::recv(fd, &tmp, 1, MSG_PEEK | MSG_DONTWAIT);
    if (n == 0) return true;
    if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return true;
    return false;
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
    std::mutex gpu_mu;
    std::atomic<uint64_t> req_counter{1};
    std::vector<int32_t> live_prefix;  // under gpu_mu; IDs already consumed by the model
    std::vector<PrefixCacheSlot> prefix_pool;  // under gpu_mu; LRU host-RAM snapshots
    size_t prefix_pool_bytes = 0;
    uint64_t prefix_lru_clock = 0;
    int32_t im_end_id = -1;
    int32_t think_close_id = -1;
};

void handle_chat_completions(int fd, ServerState& st, const std::string& body) {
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

    const JsonValue* msgs_v = req.get("messages");
    if (!msgs_v || !msgs_v->is_array()) {
        send_json_response(fd, 400, "Bad Request", "{\"error\":{\"message\":\"missing messages array\"}}");
        return;
    }

    std::vector<ChatMessage> messages;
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
                        if (!url.empty()) {
                            PreprocessedImage img;
                            std::string err;
                            if (!decode_and_preprocess_image_url(url, img, err)) {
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
    if (const auto* re = req.get("reasoning_effort"); re && re->is_string()) fmt.reasoning_effort = re->str_val;
    if (const auto* et = req.get("enable_thinking"); et && et->is_bool()) {
        fmt.has_enable_thinking = true;
        fmt.enable_thinking = et->bool_val;
    }
    if (const auto* pt = req.get("preserve_thinking"); pt && pt->is_bool()) fmt.preserve_thinking = pt->bool_val;

    ToolSchemaMap tool_schemas;
    if (const auto* tv = req.get("tools"); tv && tv->is_array()) {
        for (const auto& item : tv->arr_val) {
            fmt.tools_json.push_back(json_serialize(item));
        }
        tool_schemas = extract_tool_schemas(tv);
    }

    bool stream = false;
    if (const auto* sv = req.get("stream"); sv && sv->is_bool()) stream = sv->bool_val;
    bool include_usage = false;
    if (const auto* so = req.get("stream_options"); so && so->is_object()) {
        if (const auto* iu = so->get("include_usage"); iu && iu->is_bool()) include_usage = iu->bool_val;
    }

    int max_tokens = 32768;
    if (const auto* mt = req.get("max_tokens"); mt && mt->is_number()) max_tokens = static_cast<int>(mt->as_int(32768));
    if (const auto* mct = req.get("max_completion_tokens"); mct && mct->is_number()) max_tokens = static_cast<int>(mct->as_int(32768));
    if (max_tokens < 1) max_tokens = 1;

    int reasoning_budget = st.cfg.default_reasoning_budget;
    if (const auto* rb = req.get("reasoning_budget"); rb && rb->is_number()) {
        reasoning_budget = static_cast<int>(rb->as_int(reasoning_budget));
    }

    const std::string eff = Tokenizer::normalize_reasoning_effort(fmt);
    const bool start_in_thinking = (eff != "off");

    // Official Qwen4 / Unsloth recommended sampling defaults:
    //   Thinking (effort != off): temp=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0
    //   Non-thinking (effort=off): temp=0.7, top_p=0.80, top_k=20, min_p=0.0, presence_penalty=1.5
    SamplingParams sp;
    if (start_in_thinking) {
        sp.temperature = 1.0f;
        sp.top_p = 0.95f;
        sp.top_k = 20;
        sp.min_p = 0.0f;
        sp.presence_penalty = 0.0f;
    } else {
        sp.temperature = 0.7f;
        sp.top_p = 0.80f;
        sp.top_k = 20;
        sp.min_p = 0.0f;
        sp.presence_penalty = 1.5f;
    }
    sp.repetition_penalty = 1.0f;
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

    // Encode prompt with Qwen4 anti-injection segment encoder (allow_special=true for vision placeholders if images present)
    std::vector<int32_t> prompt_ids;
    if (images.empty()) {
        prompt_ids = st.tokenizer.encode_chat_tokens(messages, fmt);
    } else {
        // Vision tags were inserted inside user content; encode with special tokens enabled on vision tags
        std::string flat = st.tokenizer.format_chat_ex(messages, fmt);
        prompt_ids = st.tokenizer.encode(flat, /*parse_special=*/true);
    }

    const uint64_t req_id_num = st.req_counter.fetch_add(1);
    const std::string req_id = "chatcmpl-qwen4-" + std::to_string(req_id_num);
    const int64_t created = std::chrono::duration_cast<std::chrono::seconds>(
                                std::chrono::system_clock::now().time_since_epoch())
                                .count();

    if (stream) {
        std::string hdr =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream\r\n"
            "Cache-Control: no-cache\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Connection: close\r\n\r\n";
        if (!send_str(fd, hdr)) return;
        send_str(fd, make_sse_chunk(req_id, created, st.cfg.model_name, "{\"role\":\"assistant\"}"));
    }

    std::lock_guard<std::mutex> lk(st.gpu_mu);
    const bool cacheable = st.cfg.reuse_prefix && images.empty() &&
                           !(st.model.dflash2() && st.model.dflash2()->loaded());
    const size_t max_pool_bytes = st.cfg.prefix_cache_max_mb * 1024ULL * 1024ULL;

    auto save_current_to_pool = [&](const std::vector<int32_t>& toks) {
        if (!cacheable || st.cfg.prefix_cache_slots <= 0 || max_pool_bytes == 0) return;
        if (toks.size() < 64 || st.model.state().cur_pos != static_cast<int>(toks.size())) return;
        for (auto& slot : st.prefix_pool) {
            if (slot.tokens == toks) {
                slot.lru_tick = ++st.prefix_lru_clock;
                return;
            }
        }
        Qwen4StateSnapshot snap;
        if (!st.model.capture_state_snapshot(snap)) return;
        const size_t bytes = snap.total_bytes();
        if (bytes > max_pool_bytes) return;
        while (!st.prefix_pool.empty() &&
               (static_cast<int>(st.prefix_pool.size()) >= st.cfg.prefix_cache_slots ||
                st.prefix_pool_bytes + bytes > max_pool_bytes)) {
            auto victim = std::min_element(
                st.prefix_pool.begin(), st.prefix_pool.end(),
                [](const PrefixCacheSlot& a, const PrefixCacheSlot& b) {
                    return a.lru_tick < b.lru_tick;
                });
            st.prefix_pool_bytes -= victim->snap.total_bytes();
            st.prefix_pool.erase(victim);
        }
        st.prefix_pool_bytes += bytes;
        st.prefix_pool.push_back(PrefixCacheSlot{toks, std::move(snap), ++st.prefix_lru_clock});
    };

    size_t cached = 0;
    if (cacheable && !st.live_prefix.empty() && st.live_prefix.size() < prompt_ids.size() &&
        st.model.state().cur_pos == static_cast<int>(st.live_prefix.size()) &&
        std::equal(st.live_prefix.begin(), st.live_prefix.end(), prompt_ids.begin())) {
        cached = st.live_prefix.size();
    } else {
        if (cacheable && !st.live_prefix.empty()) {
            save_current_to_pool(st.live_prefix);
        }
        PrefixCacheSlot* best_slot = nullptr;
        if (cacheable && !st.prefix_pool.empty()) {
            for (auto& slot : st.prefix_pool) {
                if (slot.tokens.size() < prompt_ids.size() &&
                    (!best_slot || slot.tokens.size() > best_slot->tokens.size()) &&
                    std::equal(slot.tokens.begin(), slot.tokens.end(), prompt_ids.begin())) {
                    best_slot = &slot;
                }
            }
        }
        if (best_slot && st.model.restore_state_snapshot(best_slot->snap)) {
            best_slot->lru_tick = ++st.prefix_lru_clock;
            cached = best_slot->tokens.size();
        } else {
            st.model.reset_state();
        }
    }
    st.live_prefix.clear();

    const bool needs_sampling = (sp.temperature > 1e-5f || sp.repetition_penalty != 1.0f || sp.presence_penalty != 0.0f);
    if (needs_sampling) {
        st.model.reset_sampling_seen();
    }

    int32_t cur_tok = 0;
    if (!images.empty() && st.vision && st.vision->loaded()) {
        ImageTokenLayout layout;
        std::unordered_map<uint64_t, int32_t> img_ids;
        layout.layout(prompt_ids.data(), static_cast<int>(prompt_ids.size()), 0, 0, &images, img_ids);
        int decode_delta = layout.next_position - static_cast<int>(prompt_ids.size());
        cur_tok = st.model.forward_multimodal(
            prompt_ids.data(), static_cast<int>(prompt_ids.size()),
            layout.positions.data(), &images, &layout.starts, st.vision, decode_delta, nullptr);
    } else {
        // If there is a substantial system prompt that isn't already checkpointed,
        // split prefill at the end of the system turn and snapshot it into the LRU pool
        // so parallel tabs/sessions sharing the same system prompt hit instantly.
        size_t sys_split = 0;
        if (cacheable && st.cfg.prefix_cache_slots > 0 && st.im_end_id >= 0 && !messages.empty()) {
            // encode_chat_segments always prepends 1 system turn (reasoning effort + optional tools),
            // followed by any leading system/developer messages from the caller.
            size_t n_leading_sys = 0;
            while (n_leading_sys < messages.size() &&
                   (messages[n_leading_sys].role == "system" || messages[n_leading_sys].role == "developer")) {
                ++n_leading_sys;
            }
            size_t target_im_ends = 1 + n_leading_sys;
            size_t seen_im_ends = 0;
            for (size_t i = 0; i + 1 < prompt_ids.size(); ++i) {
                if (prompt_ids[i] == st.im_end_id) {
                    ++seen_im_ends;
                    if (seen_im_ends == target_im_ends) {
                        size_t cand = i + 1;
                        if (cand >= 128 && cand > cached && cand < prompt_ids.size()) {
                            sys_split = cand;
                        }
                        break;
                    }
                }
            }
        }
        if (sys_split > 0) {
            st.model.forward_tokens(
                prompt_ids.data() + cached, static_cast<int>(sys_split - cached), nullptr);
            std::vector<int32_t> sys_toks(prompt_ids.begin(), prompt_ids.begin() + sys_split);
            save_current_to_pool(sys_toks);
            cur_tok = st.model.forward_tokens(
                prompt_ids.data() + sys_split, static_cast<int>(prompt_ids.size() - sys_split), nullptr);
        } else {
        cur_tok = st.model.forward_tokens(
            prompt_ids.data() + cached, static_cast<int>(prompt_ids.size() - cached), nullptr);
        }
    }

    const uint64_t seed_base = has_seed
        ? sp.seed
        : static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
    uint64_t rng = has_seed ? seed_base : (seed_base ^ (req_id_num * 0x9E3779B97F4A7C15ULL));
    std::vector<int32_t> gen_history;
    if (needs_sampling) {
        cur_tok = st.model.sample_last_logits_gpu(sp, gen_history, rng);
    }

    StreamUtf8Decoder utf8;
    StopSequenceFilter stop_filter(stops);
    ReasoningStreamParser think_parser(start_in_thinking);
    QwenXmlToolParser tool_parser(tool_schemas, "call_" + std::to_string(req_id_num));

    std::string full_reasoning, full_content;
    int completion_tokens = 0;
    int think_tokens = 0;
    bool budget_closed_think = false;
    const char* finish_reason = "length";
    bool stopped = false;
    bool client_disconnected = false;

    auto send_sse = [&](const std::string& payload) -> bool {
        if (!stream || client_disconnected) return !client_disconnected;
        if (!send_str(fd, payload)) {
            client_disconnected = true;
            stopped = true;
            return false;
        }
        return true;
    };

    auto emit_text_piece = [&](const std::string& raw_piece) {
        if (client_disconnected) return;
        std::string safe;
        bool hit_stop = stop_filter.push(raw_piece, safe);
        if (!safe.empty()) {
            std::string r_delta, c_delta;
            think_parser.push(safe, r_delta, c_delta);
            if (!r_delta.empty()) {
                full_reasoning += r_delta;
                if (!send_sse(make_sse_chunk(req_id, created, st.cfg.model_name,
                                             "{\"reasoning_content\":" + json_escape(r_delta) + "}"))) {
                    return;
                }
            }
            if (!c_delta.empty()) {
                auto td = tool_parser.push(c_delta);
                if (!td.content_delta.empty()) {
                    full_content += td.content_delta;
                    if (!send_sse(make_sse_chunk(req_id, created, st.cfg.model_name,
                                                 "{\"content\":" + json_escape(td.content_delta) + "}"))) {
                        return;
                    }
                }
                if (stream) {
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
                }
            }
        }
        if (hit_stop) {
            finish_reason = "stop";
            stopped = true;
        }
    };

    const bool use_dflash2 = (st.cfg.dflash2_drafts > 0 && (st.model.dflash2() != nullptr && st.model.dflash2()->loaded()));
    const bool use_suffix = st.cfg.spec_suffix;
    const bool use_mtp = (!use_dflash2 && !needs_sampling &&
                          st.cfg.default_mtp_steps > 0 && st.model.state().has_mtp);
    // Adaptive DFlash 2 gate: stay on DFlash 2 when acceptance >= 3.0 tok/step (code/math/structured),
    // bypass to single-token CUDA-graphed decode for 16 tokens on high-entropy prose, then re-probe.
    float df2_ema = 4.0f;
    int df2_cooldown = 0;
    Qwen4Model::SuffixMatcher suffix_matcher;
    std::vector<int32_t> suffix_drafts;
    int suffix_cooldown = 0;
    if (use_suffix) suffix_matcher.reset(prompt_ids);

    while (completion_tokens < max_tokens && !stopped) {
        if (st.tokenizer.is_eos(cur_tok)) {
            finish_reason = "stop";
            break;
        }
        gen_history.push_back(cur_tok);
        if (use_suffix) suffix_matcher.push(cur_tok);
        if (needs_sampling) st.model.mark_sampling_seen(cur_tok);
        ++completion_tokens;
        bool was_thinking = think_parser.in_thinking();
        emit_text_piece(utf8.push_token(st.tokenizer, cur_tok, /*skip_special=*/false));
        if (was_thinking && think_parser.in_thinking()) {
            ++think_tokens;
        }
        if (stopped || completion_tokens >= max_tokens) break;
        if (!stream && (completion_tokens & 15) == 0 && socket_client_closed(fd)) {
            client_disconnected = true;
            stopped = true;
            break;
        }

        // Optional explicit reasoning_budget (0 = unlimited).
        if (reasoning_budget > 0 && !budget_closed_think &&
            think_parser.in_thinking() && think_tokens >= reasoning_budget && st.think_close_id >= 0) {
            budget_closed_think = true;
            int32_t close_seq[2] = {cur_tok, st.think_close_id};
            gen_history.push_back(st.think_close_id);
            if (use_suffix) suffix_matcher.push(st.think_close_id);
            if (needs_sampling) st.model.mark_sampling_seen(st.think_close_id);
            ++completion_tokens;
            emit_text_piece(utf8.push_token(st.tokenizer, st.think_close_id, /*skip_special=*/false));
            if (stopped || completion_tokens >= max_tokens) break;
            cur_tok = st.model.forward_tokens(close_seq, 2, nullptr);
            if (needs_sampling) {
                cur_tok = st.model.sample_last_logits_gpu(sp, gen_history, rng);
            }
            continue;
        }

        int ctx_rem = st.model.state().max_seq - st.model.state().cur_pos - 2;
        if (use_suffix && suffix_cooldown == 0 && ctx_rem >= 4 &&
            suffix_matcher.propose(cur_tok, std::min(7, max_tokens - completion_tokens), ctx_rem, suffix_drafts)) {
            auto emitted = needs_sampling
                ? st.model.verify_draft_tokens_sampled(cur_tok, suffix_drafts, sp, gen_history, rng)
                : st.model.verify_draft_tokens_greedy(cur_tok, suffix_drafts);
            if (emitted.size() < 3) suffix_cooldown = 8;
            for (size_t i = 0; i + 1 < emitted.size() && completion_tokens < max_tokens && !stopped; ++i) {
                if (st.tokenizer.is_eos(emitted[i])) {
                    finish_reason = "stop";
                    stopped = true;
                    break;
                }
                gen_history.push_back(emitted[i]);
                suffix_matcher.push(emitted[i]);
                if (needs_sampling) st.model.mark_sampling_seen(emitted[i]);
                ++completion_tokens;
                bool wt = think_parser.in_thinking();
                emit_text_piece(utf8.push_token(st.tokenizer, emitted[i], /*skip_special=*/false));
                if (wt && think_parser.in_thinking()) ++think_tokens;
            }
            cur_tok = emitted.back();
        } else if (use_dflash2 && df2_cooldown == 0) {
            if (suffix_cooldown > 0) --suffix_cooldown;
            auto emitted = needs_sampling
                ? st.model.decode_step_dflash2_sampled(cur_tok, st.cfg.dflash2_drafts, sp, gen_history, rng)
                : st.model.decode_step_dflash2_greedy(cur_tok, st.cfg.dflash2_drafts);
            df2_ema = 0.6f * df2_ema + 0.4f * static_cast<float>(emitted.size());
            if (df2_ema < 3.0f && emitted.size() < 3) {
                df2_cooldown = 16;
            }
            for (size_t i = 0; i + 1 < emitted.size() && completion_tokens < max_tokens && !stopped; ++i) {
                if (st.tokenizer.is_eos(emitted[i])) {
                    finish_reason = "stop";
                    stopped = true;
                    break;
                }
                gen_history.push_back(emitted[i]);
                if (use_suffix) suffix_matcher.push(emitted[i]);
                if (needs_sampling) st.model.mark_sampling_seen(emitted[i]);
                ++completion_tokens;
                bool wt = think_parser.in_thinking();
                emit_text_piece(utf8.push_token(st.tokenizer, emitted[i], /*skip_special=*/false));
                if (wt && think_parser.in_thinking()) ++think_tokens;
            }
            cur_tok = emitted.back();
        } else if (use_mtp) {
            if (suffix_cooldown > 0) --suffix_cooldown;
            auto emitted = st.model.decode_step_mtp_greedy(cur_tok, st.cfg.default_mtp_steps);
            for (size_t i = 0; i + 1 < emitted.size() && completion_tokens < max_tokens && !stopped; ++i) {
                if (st.tokenizer.is_eos(emitted[i])) {
                    finish_reason = "stop";
                    stopped = true;
                    break;
                }
                gen_history.push_back(emitted[i]);
                if (use_suffix) suffix_matcher.push(emitted[i]);
                ++completion_tokens;
                bool wt = think_parser.in_thinking();
                emit_text_piece(utf8.push_token(st.tokenizer, emitted[i], /*skip_special=*/false));
                if (wt && think_parser.in_thinking()) ++think_tokens;
            }
            cur_tok = emitted.back();
        } else if (needs_sampling) {
            if (df2_cooldown > 0) --df2_cooldown;
            if (suffix_cooldown > 0) --suffix_cooldown;
            cur_tok = st.model.forward_token_and_sample(cur_tok, sp, gen_history, rng);
        } else {
            if (df2_cooldown > 0) --df2_cooldown;
            if (suffix_cooldown > 0) --suffix_cooldown;
            cur_tok = st.model.forward_tokens(&cur_tok, 1);
        }
    }

    // EOS and length stops can leave the final sampled token unconsumed. Only
    // publish the sequence actually present in KV, GDN, PLE and indexer state.
    if (cacheable) {
        size_t pos = static_cast<size_t>(st.model.state().cur_pos);
        if (pos >= prompt_ids.size() && pos - prompt_ids.size() <= gen_history.size()) {
            st.live_prefix = prompt_ids;
            st.live_prefix.insert(st.live_prefix.end(), gen_history.begin(),
                                  gen_history.begin() + (pos - prompt_ids.size()));
        }
    }

    if (client_disconnected) {
        fprintf(stderr, "[qwen4] client disconnected at %d tokens (%s)\n", completion_tokens, req_id.c_str());
        return;
    }

    // Flush trailing buffers
    std::string rem = utf8.flush();
    if (!stopped && !rem.empty()) emit_text_piece(rem);
    std::string sf_rem = stop_filter.flush();
    if (!sf_rem.empty()) {
        std::string r_delta, c_delta;
        think_parser.push(sf_rem, r_delta, c_delta);
        if (!r_delta.empty()) full_reasoning += r_delta;
        if (!c_delta.empty()) {
            auto td = tool_parser.push(c_delta);
            full_content += td.content_delta;
        }
    }
    {
        std::string r_delta, c_delta;
        think_parser.flush(r_delta, c_delta);
        if (!r_delta.empty()) {
            full_reasoning += r_delta;
            if (stream) send_str(fd, make_sse_chunk(req_id, created, st.cfg.model_name, "{\"reasoning_content\":" + json_escape(r_delta) + "}"));
        }
        if (!c_delta.empty()) {
            auto td = tool_parser.push(c_delta);
            if (!td.content_delta.empty()) {
                full_content += td.content_delta;
                if (stream) send_str(fd, make_sse_chunk(req_id, created, st.cfg.model_name, "{\"content\":" + json_escape(td.content_delta) + "}"));
            }
        }
        auto td_end = tool_parser.finish();
        if (!td_end.content_delta.empty()) {
            full_content += td_end.content_delta;
            if (stream) send_str(fd, make_sse_chunk(req_id, created, st.cfg.model_name, "{\"content\":" + json_escape(td_end.content_delta) + "}"));
        }
    }

    if (tool_parser.has_tool_calls()) finish_reason = "tool_calls";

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
                send_sse(u);
            }
            send_sse("data: [DONE]\n\n");
        }
        return;
    }

    std::string msg = "{\"role\":\"assistant\",\"content\":" +
                      (full_content.empty() && tool_parser.has_tool_calls() ? std::string("null") : json_escape(full_content));
    if (!full_reasoning.empty()) {
        msg += ",\"reasoning_content\":" + json_escape(full_reasoning);
    }
    if (tool_parser.has_tool_calls()) {
        msg += ",\"tool_calls\":[";
        const auto& calls = tool_parser.completed_calls();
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

void handle_client(int fd, ServerState* st) {
    std::string method, path, body;
    if (read_http_request(fd, method, path, body)) {
        if (method == "OPTIONS") {
            send_json_response(fd, 204, "No Content", "");
        } else if (method == "GET" && (path == "/health" || path == "/v1/health")) {
            send_json_response(fd, 200, "OK", "{\"status\":\"ok\"}");
        } else if (method == "GET" && path == "/v1/models") {
            std::string resp = "{\"object\":\"list\",\"data\":[{\"id\":" +
                               json_escape(st->cfg.model_name) + ",\"object\":\"model\"}]}";
            send_json_response(fd, 200, "OK", resp);
        } else if (method == "POST" && path == "/v1/chat/completions") {
            handle_chat_completions(fd, *st, body);
        } else {
            send_json_response(fd, 404, "Not Found", "{\"error\":{\"message\":\"not found\"}}");
        }
    }
    ::close(fd);
}

}  // namespace

bool run_http_server(Qwen4Model& model, const Tokenizer& tokenizer,
                     const VisionEncoder* vision, const ServerConfig& cfg) {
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

    printf("Qwen4 OpenAI server listening on http://%s:%d (model=%s, mtp=%d, vision=%s, prefix_cache=%s[%d slots/%zu MiB], reasoning_budget=%d)\n",
           cfg.host.c_str(), cfg.port, cfg.model_name.c_str(), cfg.default_mtp_steps,
           (vision && vision->loaded()) ? "enabled" : "off",
           cfg.reuse_prefix ? "on" : "off",
           cfg.reuse_prefix ? cfg.prefix_cache_slots : 0,
           cfg.reuse_prefix ? cfg.prefix_cache_max_mb : 0,
           cfg.default_reasoning_budget);
    fflush(stdout);

    int32_t im_end_id = -1;
    int32_t think_close_id = -1;
    {
        auto ids = tokenizer.encode("<|im_end|>", /*parse_special=*/true);
        if (ids.size() == 1) im_end_id = ids[0];
        auto tids = tokenizer.encode("</think>", /*parse_special=*/true);
        if (tids.size() == 1) think_close_id = tids[0];
    }
    ServerState st{model, tokenizer, vision, cfg, {}, {1}, {}, {}, 0, 0, im_end_id, think_close_id};
    while (true) {
        int cli = ::accept(srv, nullptr, nullptr);
        if (cli < 0) continue;
        std::thread(handle_client, cli, &st).detach();
    }
    ::close(srv);
    return true;
}

}  // namespace qwen4
