#include "http_server.hpp"
#include "json.hpp"
#include "parsers.hpp"
#include "../../common/http_clients.hpp"
#include "../../common/stream_writer.hpp"

#include <algorithm>
#include <arpa/inet.h>
#include <atomic>
#include <cctype>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <list>
#include <memory>
#include <mutex>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <optional>
#include <sstream>
#include <string>
#include <sys/socket.h>
#include <unistd.h>
#include <vector>

namespace qwen {

namespace {

static_assert(std::atomic<bool>::is_always_lock_free);
std::atomic<bool> g_stop_server{false};

void handle_sig(int) {
    g_stop_server.store(true);
}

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

bool send_str(int fd, std::string_view sv) {
    return send_all(fd, sv.data(), sv.size());
}

struct HttpRequest {
    std::string method;
    std::string path;
    std::string auth_header;
    std::string body;
};

bool decode_chunked_body(int fd, std::string& rem, std::string& out_body, size_t max_bytes) {
    auto ensure_line = [&](std::string& line) -> bool {
        while (true) {
            if (g_stop_server.load()) return false;
            size_t crlf = rem.find("\r\n");
            if (crlf != std::string::npos) {
                line = rem.substr(0, crlf);
                rem.erase(0, crlf + 2);
                return true;
            }
            char tmp[4096];
            ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
            if (n <= 0) {
                if (n < 0 && errno == EINTR) continue;
                return false;
            }
            rem.append(tmp, static_cast<size_t>(n));
            if (rem.size() > 65536 && rem.find("\r\n") == std::string::npos) return false;
        }
    };

    while (true) {
        std::string size_line;
        if (!ensure_line(size_line)) return false;
        size_t semi = size_line.find(';');
        if (semi != std::string::npos) size_line.resize(semi);
        size_t chunk_len = std::strtoull(size_line.c_str(), nullptr, 16);
        if (chunk_len == 0) {
            std::string tr;
            while (ensure_line(tr)) {
                if (tr.empty()) return true;
            }
            return false;
        }
        if (chunk_len > max_bytes - out_body.size()) return false;
        while (rem.size() < chunk_len + 2) {
            if (g_stop_server.load()) return false;
            char tmp[8192];
            ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
            if (n <= 0) {
                if (n < 0 && errno == EINTR) continue;
                return false;
            }
            rem.append(tmp, static_cast<size_t>(n));
        }
        if (rem.compare(chunk_len, 2, "\r\n") != 0) return false;
        out_body.append(rem, 0, chunk_len);
        rem.erase(0, chunk_len + 2);  // skip trailing \r\n
    }
}

bool read_http_request(int fd, HttpRequest& req) {
    constexpr size_t MAX_BODY = 64ULL * 1024 * 1024;
    std::string buf;
    buf.reserve(4096);
    char tmp[8192];
    size_t header_end = std::string::npos;

    while ((header_end = buf.find("\r\n\r\n")) == std::string::npos) {
        if (g_stop_server.load()) return false;
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return false;
        }
        buf.append(tmp, static_cast<size_t>(n));
        if (buf.size() > 1024 * 1024) return false;
    }

    std::string headers = buf.substr(0, header_end);
    size_t line_end = headers.find("\r\n");
    std::string req_line = (line_end == std::string::npos) ? headers : headers.substr(0, line_end);
    size_t sp1 = req_line.find(' ');
    size_t sp2 = (sp1 == std::string::npos) ? std::string::npos : req_line.find(' ', sp1 + 1);
    if (sp1 == std::string::npos || sp2 == std::string::npos) return false;
    req.method = req_line.substr(0, sp1);
    req.path = req_line.substr(sp1 + 1, sp2 - sp1 - 1);
    if (auto q = req.path.find('?'); q != std::string::npos) {
        req.path.resize(q);
    }

    size_t content_length = 0;
    bool chunked = false;
    bool expect_100 = false;
    size_t pos = (line_end == std::string::npos) ? headers.size() : line_end + 2;
    while (pos < headers.size()) {
        size_t nxt = headers.find("\r\n", pos);
        std::string hline = (nxt == std::string::npos)
            ? headers.substr(pos)
            : headers.substr(pos, nxt - pos);
        size_t colon = hline.find(':');
        if (colon != std::string::npos) {
            std::string key = hline.substr(0, colon);
            std::string val = hline.substr(colon + 1);
            size_t vb = 0;
            while (vb < val.size() && (val[vb] == ' ' || val[vb] == '\t')) ++vb;
            val.erase(0, vb);
            for (char& c : key) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (key == "content-length") {
                content_length = std::strtoull(val.c_str(), nullptr, 10);
            } else if (key == "transfer-encoding") {
                std::string lv = val;
                for (char& c : lv) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
                if (lv.find("chunked") != std::string::npos) chunked = true;
            } else if (key == "expect") {
                std::string lv = val;
                for (char& c : lv) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
                if (lv.find("100-continue") != std::string::npos) expect_100 = true;
            } else if (key == "authorization") {
                req.auth_header = val;
            }
        }
        if (nxt == std::string::npos) break;
        pos = nxt + 2;
    }

    if (expect_100) {
        send_str(fd, "HTTP/1.1 100 Continue\r\n\r\n");
    }

    std::string rem = buf.substr(header_end + 4);
    if (chunked) {
        if (!decode_chunked_body(fd, rem, req.body, MAX_BODY)) return false;
    } else {
        if (content_length > MAX_BODY) return false;
        req.body = std::move(rem);
        while (req.body.size() < content_length) {
            if (g_stop_server.load()) return false;
            ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
            if (n <= 0) {
                if (n < 0 && errno == EINTR) continue;
                return false;
            }
            req.body.append(tmp, static_cast<size_t>(n));
        }
        if (req.body.size() > content_length) req.body.resize(content_length);
    }
    return !g_stop_server.load();
}

void send_response(int fd, int status, const char* content_type, std::string_view body) {
    const char* reason = "OK";
    if (status == 204) reason = "No Content";
    else if (status == 400) reason = "Bad Request";
    else if (status == 401) reason = "Unauthorized";
    else if (status == 404) reason = "Not Found";
    char hdr[512];
    int n = std::snprintf(
        hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: %s\r\n"
        "Content-Length: %zu\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        "Connection: close\r\n\r\n",
        status, reason, content_type, body.size());
    send_all(fd, hdr, static_cast<size_t>(n));
    if (!body.empty()) send_str(fd, body);
}

void send_json_response(int fd, int status, const std::string& json_body) {
    send_response(fd, status, "application/json", json_body);
}

class ImagePreprocessCache {
public:
    std::shared_ptr<const PreprocessedImage> get(const std::string& url, int max_pixels) {
        const size_t hash = std::hash<std::string>{}(url);
        auto lookup = [&]() -> std::shared_ptr<const PreprocessedImage> {
            auto it = std::find_if(entries_.begin(), entries_.end(), [&](const Entry& entry) {
                return entry.hash == hash && entry.max_pixels == max_pixels && entry.url == url;
            });
            if (it == entries_.end()) return {};
            entries_.splice(entries_.begin(), entries_, it);
            return it->image;
        };
        {
            std::lock_guard lock(mutex_);
            if (auto hit = lookup()) return hit;
        }

        auto image = std::make_shared<PreprocessedImage>();
        std::string err;
        if (!decode_and_preprocess_image_url(url, *image, err, max_pixels))
            throw std::runtime_error(err);
        std::lock_guard lock(mutex_);
        if (auto hit = lookup()) return hit; // Another request may have filled the cache.
        entries_.push_front({hash, max_pixels, url, image});
        if (entries_.size() > 16) entries_.pop_back();
        return image;
    }

private:
    struct Entry {
        size_t hash;
        int max_pixels;
        std::string url;
        std::shared_ptr<const PreprocessedImage> image;
    };
    std::mutex mutex_;
    std::list<Entry> entries_;
};

std::string extract_content_string(const JsonValue* cv, std::vector<PreprocessedImage>& images,
                                   bool has_vision, int max_pixels, int& remaining_tokens) {
    if (!cv || cv->is_null()) return {};
    if (cv->is_string()) return cv->str_val;
    if (cv->is_array()) {
        std::string out;
        for (const auto& part : cv->arr_val) {
            if (part.is_object()) {
                const auto* type = part.get("type");
                if (type && type->as_string() == "image_url") {
                    if (!has_vision) throw std::runtime_error("Image input requires a vision encoder loaded with --vision");
                    const auto* image_url = part.get("image_url");
                    const auto* url = image_url ? image_url->get("url") : nullptr;
                    if (!url || !url->is_string()) throw std::runtime_error("image_url.url must be a data URL");
                    static ImagePreprocessCache cache;
                    auto img = cache.get(url->str_val, max_pixels);
                    remaining_tokens -= img->num_tokens()+2;
                    if (remaining_tokens <= 0) throw std::runtime_error("Image tokens exceed context length");
                    out += "<|vision_start|>";
                    for (int i = 0; i < img->num_tokens(); ++i) out += "<|image_pad|>";
                    out += "<|vision_end|>";
                    images.push_back(*img);
                    continue;
                }
                if (const auto* t = part.get("text")) out += t->as_string();
            } else if (part.is_string()) {
                out += part.str_val;
            }
        }
        return out;
    }
    return {};
}

struct ServerMetrics {
    std::atomic<uint64_t> requests_total{0};
    std::atomic<uint64_t> errors_total{0};
    std::atomic<uint64_t> prompt_tokens_total{0};
    std::atomic<uint64_t> cached_tokens_total{0};
    std::atomic<uint64_t> generated_tokens_total{0};
    std::atomic<uint64_t> prefill_us_total{0};
    std::atomic<uint64_t> decode_us_total{0};
    std::atomic<int> active_requests{0};
    std::atomic<int> requests_running{0};
    std::atomic<int> requests_waiting{0};
};

std::string to_lower_ascii(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::string serialize_token_logprob_item(const Tokenizer& tok, const TokenLogprob& tl) {
    std::string tok_str = tok.decode_token_bytes(tl.token, false);
    std::ostringstream oss;
    oss << "{\"token\":" << json_escape(tok_str)
        << ",\"logprob\":" << tl.logprob
        << ",\"bytes\":[";
    for (size_t i = 0; i < tok_str.size(); ++i) {
        if (i > 0) oss << ",";
        oss << static_cast<int>(static_cast<unsigned char>(tok_str[i]));
    }
    oss << "],\"top_logprobs\":[";
    for (size_t i = 0; i < tl.top.size(); ++i) {
        if (i > 0) oss << ",";
        std::string ts = tok.decode_token_bytes(tl.top[i].first, false);
        oss << "{\"token\":" << json_escape(ts)
            << ",\"logprob\":" << tl.top[i].second
            << ",\"bytes\":[";
        for (size_t b = 0; b < ts.size(); ++b) {
            if (b > 0) oss << ",";
            oss << static_cast<int>(static_cast<unsigned char>(ts[b]));
        }
        oss << "]}";
    }
    oss << "]}";
    return oss.str();
}

}  // namespace

int run_http_server(QwenEngine& engine, const ServerConfig& cfg) {
    std::signal(SIGINT, handle_sig);
    std::signal(SIGTERM, handle_sig);
    std::signal(SIGPIPE, SIG_IGN);

    int srv = ::socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK, 0);
    if (srv < 0) {
        std::perror("socket");
        return 1;
    }
    int yes = 1;
    ::setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(cfg.port));
    if (::inet_pton(AF_INET, cfg.host.c_str(), &addr.sin_addr) != 1) {
        addr.sin_addr.s_addr = INADDR_ANY;
    }
    if (::bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        std::perror("bind");
        ::close(srv);
        return 1;
    }
    if (::listen(srv, 64) != 0) {
        std::perror("listen");
        ::close(srv);
        return 1;
    }

    std::fprintf(stderr, "HTTP server listening on http://%s:%d (model=%s, ctx=%d, kv=%s, mtp=%d, batch_slots=%d, temp=%.2f)\n",
                 cfg.host.c_str(), cfg.port, cfg.served_model_name.c_str(), engine.max_ctx(),
                 kv_cache_type_name(engine.kv_type()),
                 cfg.default_mtp_steps, engine.max_batch_slots(), cfg.default_temp);
    if (engine.has_dflash2())
        std::fprintf(stderr, "HTTP speculation: DFlash 2 W4A16, block=8, serialized request state\n");

    std::atomic<uint64_t> req_counter{0};
    ServerMetrics metrics;

    auto handle_connection = [&](int cfd) {
        timeval rcv_tv{300, 0};
        ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &rcv_tv, sizeof(rcv_tv));

        HttpRequest req;
        if (!read_http_request(cfd, req)) return;

        if (req.method == "OPTIONS") {
            send_response(cfd, 204, "text/plain", "");
            return;
        }

        if (req.method == "GET" && (req.path == "/" || req.path == "/health" || req.path == "/healthz")) {
            send_json_response(cfd, 200, "{\"status\":\"ok\"}");
            return;
        }

        if (req.method == "GET" && req.path == "/metrics") {
            auto snap = engine.metrics_snapshot();
            double kv_perc = (snap.kv_blocks_total > 0)
                ? static_cast<double>(snap.kv_blocks_used) / static_cast<double>(snap.kv_blocks_total)
                : 0.0;
            std::string lbl = "engine=\"0\",model_name=" + json_escape(cfg.served_model_name);
            uint64_t gen_live = std::max(metrics.generated_tokens_total.load(), snap.gen_tokens_live);
            std::ostringstream oss;
            oss << "# TYPE qwen_cuda_requests_total counter\n"
                << "qwen_cuda_requests_total " << metrics.requests_total.load() << "\n"
                << "# TYPE qwen_cuda_errors_total counter\n"
                << "qwen_cuda_errors_total " << metrics.errors_total.load() << "\n"
                << "# TYPE qwen_cuda_prompt_tokens_total counter\n"
                << "qwen_cuda_prompt_tokens_total " << metrics.prompt_tokens_total.load() << "\n"
                << "# TYPE qwen_cuda_cached_tokens_total counter\n"
                << "qwen_cuda_cached_tokens_total " << metrics.cached_tokens_total.load() << "\n"
                << "# TYPE qwen_cuda_generated_tokens_total counter\n"
                << "qwen_cuda_generated_tokens_total " << gen_live << "\n"
                << "# TYPE qwen_cuda_prefill_seconds_total counter\n"
                << "qwen_cuda_prefill_seconds_total " << (metrics.prefill_us_total.load() / 1e6) << "\n"
                << "# TYPE qwen_cuda_decode_seconds_total counter\n"
                << "qwen_cuda_decode_seconds_total " << (metrics.decode_us_total.load() / 1e6) << "\n"
                << "# TYPE qwen_cuda_active_requests gauge\n"
                << "qwen_cuda_active_requests " << metrics.active_requests.load() << "\n"
                << "# TYPE qwen_cuda_prefix_cache_checkpoints gauge\n"
                << "qwen_cuda_prefix_cache_checkpoints " << engine.prefix_cache_count() << "\n"
                << "# TYPE qwen_cuda_kv_blocks_used gauge\n"
                << "qwen_cuda_kv_blocks_used " << snap.kv_blocks_used << "\n"
                << "# TYPE qwen_cuda_kv_blocks_total gauge\n"
                << "qwen_cuda_kv_blocks_total " << snap.kv_blocks_total << "\n"
                << "# TYPE qwen_cuda_host_kv_blocks_used gauge\n"
                << "qwen_cuda_host_kv_blocks_used " << snap.host_kv_blocks_used << "\n"
                << "# TYPE qwen_cuda_host_kv_blocks_total gauge\n"
                << "qwen_cuda_host_kv_blocks_total " << snap.host_kv_blocks_total << "\n"
                << "# TYPE qwen_cuda_host_kv_spills_total counter\n"
                << "qwen_cuda_host_kv_spills_total " << snap.host_kv_spills_total << "\n"
                << "# TYPE qwen_cuda_host_kv_restores_total counter\n"
                << "qwen_cuda_host_kv_restores_total " << snap.host_kv_restores_total << "\n"
                << "# TYPE qwen_cuda_reasoning_budget_hits_total counter\n"
                << "qwen_cuda_reasoning_budget_hits_total " << snap.reasoning_budget_hits_total << "\n"
                << "# TYPE qwen_cuda_spec_suffix_steps_total counter\n"
                << "qwen_cuda_spec_suffix_steps_total " << snap.spec_suffix_steps_total << "\n"
                << "# TYPE qwen_cuda_spec_suffix_accepted_total counter\n"
                << "qwen_cuda_spec_suffix_accepted_total " << snap.spec_suffix_accepted_total << "\n"
                // Compatible vLLM Prometheus series for vllm-metrics-proxy.py + llm-health.yaml
                << "# TYPE vllm:num_requests_running gauge\n"
                << "vllm:num_requests_running{" << lbl << "} " << metrics.requests_running.load() << "\n"
                << "# TYPE vllm:num_requests_waiting gauge\n"
                << "vllm:num_requests_waiting{" << lbl << "} " << metrics.requests_waiting.load() << "\n"
                << "# TYPE vllm:num_preemptions_total counter\n"
                << "vllm:num_preemptions_total{" << lbl << "} 0\n"
                << "# TYPE vllm:generation_tokens_total counter\n"
                << "vllm:generation_tokens_total{" << lbl << "} " << gen_live << "\n"
                << "# TYPE vllm:prompt_tokens_total counter\n"
                << "vllm:prompt_tokens_total{" << lbl << "} " << metrics.prompt_tokens_total.load() << "\n"
                << "# TYPE vllm:prefix_cache_queries_total counter\n"
                << "vllm:prefix_cache_queries_total{" << lbl << "} " << metrics.prompt_tokens_total.load() << "\n"
                << "# TYPE vllm:prefix_cache_hits_total counter\n"
                << "vllm:prefix_cache_hits_total{" << lbl << "} " << metrics.cached_tokens_total.load() << "\n"
                << "# TYPE vllm:kv_cache_usage_perc gauge\n"
                << "vllm:kv_cache_usage_perc{" << lbl << "} " << kv_perc << "\n"
                << "# TYPE vllm:spec_decode_num_draft_tokens_total counter\n"
                << "vllm:spec_decode_num_draft_tokens_total{" << lbl << "} " << snap.draft_proposed_total << "\n"
                << "# TYPE vllm:spec_decode_num_accepted_tokens_total counter\n"
                << "vllm:spec_decode_num_accepted_tokens_total{" << lbl << "} " << snap.draft_accepted_total << "\n"
                << "# TYPE vllm:spec_decode_num_accepted_tokens_per_pos counter\n";
            for (int p = 0; p < 7; ++p) {
                oss << "vllm:spec_decode_num_accepted_tokens_per_pos{" << lbl << ",position=\"" << p << "\"} "
                    << snap.draft_accepted_pos[p] << "\n";
            }
            send_response(cfd, 200, "text/plain; version=0.0.4", oss.str());
            return;
        }

        if (!cfg.api_key.empty()) {
            std::string expected = "Bearer " + cfg.api_key;
            if (req.auth_header != expected) {
                send_json_response(cfd, 401, "{\"error\":{\"message\":\"Unauthorized\"}}");
                return;
            }
        }

        if (req.method == "GET" && req.path == "/v1/models") {
            std::ostringstream oss;
            oss << "{\"object\":\"list\",\"data\":[{\"id\":" << json_escape(cfg.served_model_name)
                << ",\"object\":\"model\",\"owned_by\":\"local\","
                << "\"max_model_len\":" << engine.max_ctx() << "}]}";
            send_json_response(cfd, 200, oss.str());
            return;
        }

        bool is_chat = (req.method == "POST" && req.path == "/v1/chat/completions");
        bool is_comp = (req.method == "POST" && req.path == "/v1/completions");
        if (!is_chat && !is_comp) {
            send_json_response(cfd, 404, "{\"error\":{\"message\":\"Not found\"}}");
            return;
        }

        metrics.requests_total.fetch_add(1);
        metrics.active_requests.fetch_add(1);
        struct ActiveRequest {
            ServerMetrics& metrics;
            ~ActiveRequest() { metrics.active_requests.fetch_sub(1); }
        } active{metrics};
        auto cancelled = [cfd] {
            return g_stop_server.load() || cuda_engines::socket_client_closed(cfd);
        };

        std::optional<cuda_engines::StreamWriter> sse;
        bool client_ok = true;
        try {
            JsonValue body = parse_json(req.body);
            std::string resp_model = cfg.served_model_name;
            if (const auto* mv = body.get("model"); mv && mv->is_string() && !mv->str_val.empty()) {
                resp_model = mv->str_val;
            }

            bool stream = body.get("stream") ? body.get("stream")->as_bool(false) : false;
            bool include_usage = false;
            if (const auto* so = body.get("stream_options"); so && so->is_object()) {
                if (const auto* iu = so->get("include_usage")) include_usage = iu->as_bool(false);
            }

            ChatFormatOptions cf_opts;
            cf_opts.enable_thinking = cfg.default_think;
            cf_opts.add_generation_prompt = true;
            cf_opts.preserve_thinking = true;
            bool explicit_enable_thinking = false;
            if (const auto* et = body.get("enable_thinking")) {
                cf_opts.enable_thinking = et->as_bool(cf_opts.enable_thinking);
                explicit_enable_thinking = true;
            }
            if (const auto* re = body.get("reasoning_effort"); re && re->is_string()) {
                cf_opts.reasoning_effort = re->str_val;
            }
            int req_reasoning_budget = cfg.default_reasoning_budget;
            if (const auto* rb = body.get("reasoning_budget")) {
                req_reasoning_budget = static_cast<int>(rb->as_int(req_reasoning_budget));
            }
            if (const auto* ctk = body.get("chat_template_kwargs"); ctk && ctk->is_object()) {
                if (const auto* et = ctk->get("enable_thinking")) {
                    cf_opts.enable_thinking = et->as_bool(cf_opts.enable_thinking);
                    explicit_enable_thinking = true;
                }
                if (const auto* pt = ctk->get("preserve_thinking")) cf_opts.preserve_thinking = pt->as_bool(true);
                if (const auto* re = ctk->get("reasoning_effort"); re && re->is_string()) {
                    cf_opts.reasoning_effort = re->str_val;
                }
                if (const auto* rb = ctk->get("reasoning_budget")) {
                    req_reasoning_budget = static_cast<int>(rb->as_int(req_reasoning_budget));
                }
            }
            std::string re_low = to_lower_ascii(cf_opts.reasoning_effort);
            if (re_low == "none" || re_low == "off" || re_low == "disabled") {
                if (!explicit_enable_thinking) cf_opts.enable_thinking = false;
                cf_opts.reasoning_effort.clear();
            }

            // Official Qwen3.8-27B sampling defaults (mode-aware when CLI defaults aren't set
            // or when a request toggles thinking away from cfg.default_think).
            const bool eff_think = is_chat && cf_opts.enable_thinking;
            const bool use_cli_defaults = (!is_chat || cf_opts.enable_thinking == cfg.default_think);
            const float def_temp = (use_cli_defaults && cfg.default_temp >= 0.0f)
                ? cfg.default_temp : (eff_think ? 1.0f : 0.7f);
            const float def_top_p = (use_cli_defaults && cfg.default_top_p >= 0.0f)
                ? cfg.default_top_p : (eff_think ? 0.95f : 0.80f);
            const int def_top_k = (use_cli_defaults && cfg.default_top_k >= 0)
                ? cfg.default_top_k : 20;
            const float def_min_p = (use_cli_defaults && cfg.default_min_p >= 0.0f)
                ? cfg.default_min_p : 0.0f;
            const float def_pres = (use_cli_defaults && cfg.default_presence_penalty >= 0.0f)
                ? cfg.default_presence_penalty : (eff_think ? 0.0f : 1.5f);

            GenParams gp;
            gp.start_in_thinking = eff_think;
            gp.temperature = body.get("temperature")
                ? static_cast<float>(body.get("temperature")->as_double(def_temp))
                : def_temp;
            gp.top_p = body.get("top_p")
                ? static_cast<float>(body.get("top_p")->as_double(def_top_p))
                : def_top_p;
            gp.top_k = body.get("top_k")
                ? static_cast<int>(body.get("top_k")->as_int(def_top_k))
                : def_top_k;
            gp.min_p = body.get("min_p")
                ? static_cast<float>(body.get("min_p")->as_double(0.0))
                : def_min_p;
            gp.repetition_penalty = body.get("repetition_penalty")
                ? static_cast<float>(body.get("repetition_penalty")->as_double(1.0)) : 1.0f;
            gp.presence_penalty = body.get("presence_penalty")
                ? static_cast<float>(body.get("presence_penalty")->as_double(def_pres))
                : def_pres;
            gp.validate_sampling();  // Reject invalid input before sending the SSE header.
            gp.seed = body.get("seed")
                ? static_cast<uint64_t>(body.get("seed")->as_int(42))
                : static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
            gp.mtp_steps = cfg.default_mtp_steps;
            gp.spec_suffix = cfg.default_spec_suffix;
            if (const auto* ss = body.get("spec_suffix")) gp.spec_suffix = ss->as_bool(cfg.default_spec_suffix);
            gp.reasoning_budget = req_reasoning_budget;
            if (const auto* lp = body.get("logprobs")) {
                if (lp->is_bool()) gp.return_logprobs = lp->as_bool(false);
                else if (lp->is_number()) {
                    gp.return_logprobs = true;
                    gp.top_logprobs = static_cast<int>(lp->as_int(0));
                }
            }
            if (const auto* tlp = body.get("top_logprobs")) {
                gp.top_logprobs = static_cast<int>(tlp->as_int(gp.top_logprobs));
                if (gp.top_logprobs > 0) gp.return_logprobs = true;
            }

            if (const auto* stv = body.get("stop")) {
                if (stv->is_string() && !stv->str_val.empty()) {
                    gp.stop_sequences.push_back(stv->str_val);
                } else if (stv->is_array()) {
                    for (const auto& s : stv->arr_val) {
                        if (s.is_string() && !s.str_val.empty()) gp.stop_sequences.push_back(s.str_val);
                    }
                }
            }

            std::string response_format_instr;
            if (const auto* rf = body.get("response_format"); rf && rf->is_object()) {
                if (const auto* rft = rf->get("type"); rft && rft->is_string()) {
                    if (rft->str_val == "json_object") {
                        response_format_instr = "Respond ONLY with a valid JSON object (no markdown fences or extra prose).";
                    } else if (rft->str_val == "json_schema") {
                        response_format_instr = "Respond ONLY with valid JSON conforming strictly to this JSON Schema:\n";
                        if (const auto* js = rf->get("json_schema"); js && js->is_object()) {
                            if (const auto* sch = js->get("schema")) {
                                response_format_instr += json_serialize(*sch);
                            } else {
                                response_format_instr += json_serialize(*js);
                            }
                        }
                    }
                }
            }

            std::string tool_choice_mode = "auto";
            if (const auto* tc_v = body.get("tool_choice")) {
                if (tc_v->is_string()) tool_choice_mode = tc_v->str_val;
            }
            ToolSchemaMap tool_schemas;
            if (tool_choice_mode != "none") {
                if (const auto* tools_v = body.get("tools"); tools_v && tools_v->is_array() && !tools_v->arr_val.empty()) {
                    tool_schemas = extract_tool_schemas(tools_v);
                    for (const auto& tj : tools_v->arr_val) {
                        cf_opts.tools_json.push_back(json_serialize(tj));
                    }
                }
            }
            bool parse_tools = is_chat && !cf_opts.tools_json.empty();

            int remaining_image_tokens = engine.max_ctx();
            std::vector<PreprocessedImage> images;
            std::string prompt_str;
            if (is_chat) {
                std::vector<ChatMessage> msgs;
                const JsonValue& jmsgs = body.at("messages");
                if (!jmsgs.is_array()) {
                    throw std::runtime_error("Expected 'messages' to be an array");
                }
                for (const auto& jm : jmsgs.arr_val) {
                    if (!jm.is_object()) {
                        throw std::runtime_error("Expected each entry in 'messages' to be an object");
                    }
                    ChatMessage m;
                    m.role = jm.at("role").as_string();
                    m.content = extract_content_string(jm.get("content"),images,engine.has_vision(),
                                                       cfg.vision_max_pixels,remaining_image_tokens);
                    if (const auto* rc = jm.get("reasoning_content"); rc && rc->is_string()) {
                        m.reasoning_content = rc->str_val;
                    } else if (const auto* r2 = jm.get("reasoning"); r2 && r2->is_string()) {
                        m.reasoning_content = r2->str_val;
                    }
                    if (const auto* tcid = jm.get("tool_call_id"); tcid && tcid->is_string()) {
                        m.tool_call_id = tcid->str_val;
                    }
                    if (const auto* tcs = jm.get("tool_calls"); tcs && tcs->is_array()) {
                        for (const auto& jtc : tcs->arr_val) {
                            const JsonValue* fn = jtc.get("function");
                            if (!fn) continue;
                            ToolCall tc;
                            if (const auto* idv = jtc.get("id"); idv && idv->is_string()) tc.id = idv->str_val;
                            if (const auto* nv = fn->get("name"); nv && nv->is_string()) tc.name = nv->str_val;
                            if (const auto* av = fn->get("arguments")) {
                                tc.arguments_json = av->is_string() ? av->str_val : json_serialize(*av);
                            }
                            m.tool_calls.push_back(std::move(tc));
                        }
                    }
                    msgs.push_back(std::move(m));
                }
                if (!response_format_instr.empty()) {
                    if (!msgs.empty() && (msgs[0].role == "system" || msgs[0].role == "developer")) {
                        if (!msgs[0].content.empty()) msgs[0].content += "\n\n";
                        msgs[0].content += response_format_instr;
                    } else {
                        msgs.insert(msgs.begin(), ChatMessage{"system", response_format_instr});
                    }
                }
                prompt_str = engine.tokenizer().format_chat_ex(msgs, cf_opts);
            } else {
                prompt_str = body.at("prompt").as_string();
            }

            if (!images.empty()) gp.images = &images;
            int req_max_tok = cfg.default_max_tokens;
            if (const auto* mt = body.get("max_tokens")) req_max_tok = static_cast<int>(mt->as_int(cfg.default_max_tokens));
            else if (const auto* mct = body.get("max_completion_tokens")) req_max_tok = static_cast<int>(mct->as_int(cfg.default_max_tokens));

            std::vector<int32_t> prompt_toks = engine.tokenizer().encode(prompt_str, true);
            if (static_cast<int>(prompt_toks.size()) >= engine.max_ctx()) {
                throw std::runtime_error("Prompt length exceeds max_model_len");
            }
            gp.max_tokens = std::max(1, std::min(req_max_tok, engine.max_ctx() - static_cast<int>(prompt_toks.size()) - 1));

            uint64_t rid = ++req_counter;
            long created = static_cast<long>(std::time(nullptr));

            StopSequenceFilter stop_filter(gp.stop_sequences);
            ReasoningStreamParser reason_parser(is_chat && cf_opts.enable_thinking);
            QwenXmlToolParser tool_parser(std::move(tool_schemas), "call_" + std::to_string(rid));

            if (cancelled()) return;
            metrics.requests_waiting.fetch_add(1);
            struct WaitGuard {
                std::atomic<int>& w;
                std::atomic<int>& r;
                bool acquired = false;
                ~WaitGuard() {
                    if (acquired) r.fetch_sub(1);
                    else w.fetch_sub(1);
                }
            } wr_guard{metrics.requests_waiting, metrics.requests_running, false};
            auto on_admit = [&]() {
                if (cancelled()) {
                    client_ok = false;
                    return false;
                }
                if (!wr_guard.acquired) {
                    metrics.requests_waiting.fetch_sub(1);
                    metrics.requests_running.fetch_add(1);
                    wr_guard.acquired = true;
                }
                return true;
            };

            if (stream) {
                auto& writer = sse.emplace(cfd);
                const char* sse_hdr =
                    "HTTP/1.1 200 OK\r\n"
                    "Content-Type: text/event-stream\r\n"
                    "Cache-Control: no-cache\r\n"
                    "Access-Control-Allow-Origin: *\r\n"
                    "Connection: close\r\n\r\n";
                client_ok = writer.push(sse_hdr);

                auto send_sse_delta = [&](const std::string& delta_json, const char* finish_reason) {
                    if (!client_ok) return;
                    std::ostringstream oss;
                    oss << "data: {\"id\":\"cmpl-" << rid << "\",\"object\":\""
                        << (is_chat ? "chat.completion.chunk" : "text_completion")
                        << "\",\"created\":" << created << ",\"model\":" << json_escape(resp_model)
                        << ",\"choices\":[{\"index\":0,";
                    if (is_chat) {
                        oss << "\"delta\":" << delta_json;
                    } else {
                        oss << "\"text\":" << delta_json;
                    }
                    oss << ",\"finish_reason\":"
                        << (finish_reason ? json_escape(finish_reason) : "null")
                        << "}]}\n\n";
                    client_ok = writer.push(oss.view());
                };

                bool sent_role = false;
                auto ensure_role = [&]() {
                    if (is_chat && !sent_role && client_ok) {
                        sent_role = true;
                        send_sse_delta("{\"role\":\"assistant\"}", nullptr);
                    }
                };

                auto emit_tool_delta = [&](const ToolStreamDelta& td) {
                    if (!td.content_delta.empty()) {
                        ensure_role();
                        send_sse_delta("{\"content\":" + json_escape(td.content_delta) + "}", nullptr);
                    }
                    for (const auto& oc : td.opened_calls) {
                        ensure_role();
                        std::ostringstream d;
                        d << "{\"tool_calls\":[{\"index\":" << oc.index
                          << ",\"id\":" << json_escape(oc.id)
                          << ",\"type\":\"function\",\"function\":{\"name\":" << json_escape(oc.name)
                          << ",\"arguments\":\"\"}}]}";
                        send_sse_delta(d.str(), nullptr);
                    }
                    for (const auto& ad : td.arg_deltas) {
                        ensure_role();
                        std::ostringstream d;
                        d << "{\"tool_calls\":[{\"index\":" << ad.first
                          << ",\"function\":{\"arguments\":" << json_escape(ad.second) << "}}]}";
                        send_sse_delta(d.str(), nullptr);
                    }
                };

                bool saw_content_out = false;
                std::string streamed_reasoning;

                auto process_safe_text = [&](std::string_view safe_piece) {
                    if (safe_piece.empty() || !client_ok) return;
                    if (!is_chat) {
                        send_sse_delta(json_escape(safe_piece), nullptr);
                        return;
                    }
                    std::string rdelta, cdelta;
                    reason_parser.push(safe_piece, rdelta, cdelta);
                    if (!rdelta.empty()) {
                        if (!saw_content_out) streamed_reasoning.append(rdelta);
                        ensure_role();
                        send_sse_delta("{\"reasoning_content\":" + json_escape(rdelta) + "}", nullptr);
                    }
                    if (!cdelta.empty()) {
                        saw_content_out = true;
                        streamed_reasoning.clear();
                        if (parse_tools) {
                            emit_tool_delta(tool_parser.push(cdelta));
                        } else {
                            ensure_role();
                            send_sse_delta("{\"content\":" + json_escape(cdelta) + "}", nullptr);
                        }
                    }
                };

                auto on_admit_stream = [&]() {
                    if (!on_admit()) return false;
                    // Probe peer liveness during chunked prefill with a valid SSE comment
                    // so graceful TCP FIN disconnects (e.g. reverse-proxy abort) cancel within 1 chunk.
                    if (!writer.push(":\n\n")) {
                        client_ok = false;
                        return false;
                    }
                    return true;
                };

                std::vector<int32_t> out_toks;
                // The scheduler owns the writer during generate_concurrent.
                // The HTTP thread resumes after the final callback returns.
                GenStats st;
                if (client_ok) st = engine.generate_concurrent(prompt_toks, gp, out_toks,
                    [&](int32_t, const std::string& piece) -> bool {
                        if (!client_ok || cancelled()) {
                            client_ok = false;
                            return false;
                        }
                        if (!piece.empty()) {
                            std::string safe;
                            stop_filter.push(piece, safe);
                            process_safe_text(safe);
                        }
                        return client_ok;
                    },
                    on_admit_stream);

                if (client_ok && !g_stop_server.load()) {
                    writer.begin_finish();
                    process_safe_text(stop_filter.flush());
                    const bool stopped_eos =
                        st.stopped_by_stop_seq || stop_filter.matched() ||
                        (!out_toks.empty() && engine.tokenizer().is_eos(out_toks.back()));
                    if (is_chat) {
                        std::string rtail, ctail;
                        reason_parser.flush(rtail, ctail);
                        if (!rtail.empty()) {
                            if (!saw_content_out) streamed_reasoning.append(rtail);
                            ensure_role();
                            send_sse_delta("{\"reasoning_content\":" + json_escape(rtail) + "}", nullptr);
                        }
                        if (!ctail.empty()) {
                            saw_content_out = true;
                            streamed_reasoning.clear();
                            if (parse_tools) emit_tool_delta(tool_parser.push(ctail));
                            else {
                                ensure_role();
                                send_sse_delta("{\"content\":" + json_escape(ctail) + "}", nullptr);
                            }
                        }
                        // If the model finished cleanly with EOS without ever closing </think>
                        // (e.g. a direct answer under --think), promote reasoning to content so
                        // clients never receive an empty message.
                        if (stopped_eos && !saw_content_out && reason_parser.in_thinking() &&
                            !streamed_reasoning.empty()) {
                            if (parse_tools) emit_tool_delta(tool_parser.push(streamed_reasoning));
                            else {
                                ensure_role();
                                send_sse_delta("{\"content\":" + json_escape(streamed_reasoning) + "}", nullptr);
                            }
                        }
                        if (parse_tools) emit_tool_delta(tool_parser.finish());
                    }

                    const char* fr = "length";
                    if (parse_tools && tool_parser.has_tool_calls()) fr = "tool_calls";
                    else if (stopped_eos) {
                        fr = "stop";
                    }
                    send_sse_delta(is_chat ? "{}" : "\"\"", fr);

                    if (client_ok && include_usage) {
                        std::ostringstream u;
                        u << "data: {\"id\":\"cmpl-" << rid << "\",\"object\":\""
                          << (is_chat ? "chat.completion.chunk" : "text_completion")
                          << "\",\"created\":" << created << ",\"model\":" << json_escape(resp_model)
                          << ",\"choices\":[],\"usage\":{\"prompt_tokens\":" << st.prompt_tokens
                          << ",\"completion_tokens\":" << st.gen_tokens
                          << ",\"total_tokens\":" << (st.prompt_tokens + st.gen_tokens)
                          << ",\"prompt_tokens_details\":{\"cached_tokens\":" << st.cached_tokens << "}}}\n\n";
                        client_ok = writer.push(u.view());
                    }
                    if (client_ok && (!writer.push("data: [DONE]\n\n") || !writer.finish()))
                        std::fprintf(stderr, "Qwen stream delivery failed (cmpl-%llu)\n",
                                     static_cast<unsigned long long>(rid));
                }
                metrics.prompt_tokens_total.fetch_add(st.prompt_tokens);
                metrics.cached_tokens_total.fetch_add(st.cached_tokens);
                metrics.generated_tokens_total.fetch_add(st.gen_tokens);
                metrics.prefill_us_total.fetch_add(static_cast<uint64_t>(std::max(0.0, st.prefill_ms * 1000.0)));
                metrics.decode_us_total.fetch_add(static_cast<uint64_t>(std::max(0.0, st.decode_ms * 1000.0)));
            } else {
                std::vector<int32_t> out_toks;
                std::string full_safe;
                GenStats st = engine.generate_concurrent(prompt_toks, gp, out_toks,
                    [&](int32_t, const std::string& piece) -> bool {
                        if (cancelled()) {
                            client_ok = false;
                            return false;
                        }
                        if (!piece.empty()) {
                            std::string safe;
                            stop_filter.push(piece, safe);
                            full_safe += safe;
                        }
                        return true;
                    },
                    on_admit);
                full_safe += stop_filter.flush();

                const bool stopped_eos =
                    st.stopped_by_stop_seq || stop_filter.matched() ||
                    (!out_toks.empty() && engine.tokenizer().is_eos(out_toks.back()));

                std::string reasoning_out;
                std::string content_out;
                if (is_chat) {
                    std::string rtail, ctail, cbuf;
                    reason_parser.push(full_safe, reasoning_out, cbuf);
                    reason_parser.flush(rtail, ctail);
                    reasoning_out += rtail;
                    cbuf += ctail;
                    if (stopped_eos && cbuf.empty() && reason_parser.in_thinking() && !reasoning_out.empty()) {
                        cbuf = std::move(reasoning_out);
                        reasoning_out.clear();
                    }
                    if (parse_tools) {
                        auto td1 = tool_parser.push(cbuf);
                        auto td2 = tool_parser.finish();
                        content_out = td1.content_delta + td2.content_delta;
                    } else {
                        content_out = std::move(cbuf);
                    }
                } else {
                    content_out = std::move(full_safe);
                }

                const char* fr = "length";
                if (parse_tools && tool_parser.has_tool_calls()) fr = "tool_calls";
                else if (stopped_eos) {
                    fr = "stop";
                }

                std::ostringstream oss;
                oss << "{\"id\":\"cmpl-" << rid << "\",\"object\":\""
                    << (is_chat ? "chat.completion" : "text_completion")
                    << "\",\"created\":" << created << ",\"model\":" << json_escape(resp_model)
                    << ",\"choices\":[{\"index\":0,";
                if (is_chat) {
                    oss << "\"message\":{\"role\":\"assistant\",\"content\":"
                        << ((content_out.empty() && tool_parser.has_tool_calls()) ? "null" : json_escape(content_out));
                    if (!reasoning_out.empty()) {
                        oss << ",\"reasoning_content\":" << json_escape(reasoning_out);
                    }
                    if (parse_tools && tool_parser.has_tool_calls()) {
                        oss << ",\"tool_calls\":[";
                        const auto& calls = tool_parser.completed_calls();
                        for (size_t i = 0; i < calls.size(); ++i) {
                            if (i > 0) oss << ",";
                            oss << "{\"id\":" << json_escape(calls[i].id)
                                << ",\"type\":\"function\",\"function\":{\"name\":" << json_escape(calls[i].name)
                                << ",\"arguments\":" << json_escape(calls[i].arguments_json) << "}}";
                        }
                        oss << "]";
                    }
                    oss << "}";
                    if (gp.return_logprobs && !st.logprobs.empty()) {
                        oss << ",\"logprobs\":{\"content\":[";
                        for (size_t i = 0; i < st.logprobs.size(); ++i) {
                            if (i > 0) oss << ",";
                            oss << serialize_token_logprob_item(engine.tokenizer(), st.logprobs[i]);
                        }
                        oss << "]}";
                    }
                } else {
                    oss << "\"text\":" << json_escape(content_out);
                }
                oss << ",\"finish_reason\":" << json_escape(fr) << "}],"
                    << "\"usage\":{\"prompt_tokens\":" << st.prompt_tokens
                    << ",\"completion_tokens\":" << st.gen_tokens
                    << ",\"total_tokens\":" << (st.prompt_tokens + st.gen_tokens)
                    << ",\"prompt_tokens_details\":{\"cached_tokens\":" << st.cached_tokens << "}}}";
                if (client_ok && !g_stop_server.load()) send_json_response(cfd, 200, oss.str());

                metrics.prompt_tokens_total.fetch_add(st.prompt_tokens);
                metrics.cached_tokens_total.fetch_add(st.cached_tokens);
                metrics.generated_tokens_total.fetch_add(st.gen_tokens);
                metrics.prefill_us_total.fetch_add(static_cast<uint64_t>(std::max(0.0, st.prefill_ms * 1000.0)));
                metrics.decode_us_total.fetch_add(static_cast<uint64_t>(std::max(0.0, st.decode_ms * 1000.0)));
            }
        } catch (const std::exception& e) {
            if (!client_ok || g_stop_server.load()) return;
            metrics.errors_total.fetch_add(1);
            std::ostringstream oss;
            oss << "{\"error\":{\"message\":" << json_escape(e.what()) << "}}";
            if (!sse) {
                send_json_response(cfd, 400, oss.str());
            } else {
                // Headers already went out. Keep the error behind any pending deltas.
                sse->begin_finish();
                if (sse->push("data: " + oss.str() + "\n\n")) sse->finish();
            }
        }
    };

    cuda_engines::HttpClients clients;
    while (!g_stop_server.load()) {
        pollfd listener{srv, POLLIN, 0};
        if (::poll(&listener, 1, 200) <= 0 || g_stop_server.load()) continue;

        sockaddr_in cli{};
        socklen_t clilen = sizeof(cli);
        int cfd = ::accept(srv, reinterpret_cast<sockaddr*>(&cli), &clilen);
        if (cfd < 0) continue;
        ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &yes, sizeof(yes));

        clients.start(cfd, handle_connection);
    }

    ::close(srv);
    return 0;
}

}  // namespace qwen
