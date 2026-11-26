#include "http_server.hpp"
#include "json.hpp"
#include "parsers.hpp"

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
#include <mutex>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sstream>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace qwen {

namespace {

volatile sig_atomic_t g_stop_server = 0;

void handle_sig(int) {
    g_stop_server = 1;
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

bool socket_client_closed(int fd) {
    char tmp;
    ssize_t n = ::recv(fd, &tmp, 1, MSG_PEEK | MSG_DONTWAIT);
    if (n == 0) return true;
    if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return true;
    return false;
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
            while (ensure_line(tr) && !tr.empty()) {}
            return true;
        }
        if (out_body.size() + chunk_len > max_bytes) return false;
        while (rem.size() < chunk_len + 2) {
            char tmp[8192];
            ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
            if (n <= 0) {
                if (n < 0 && errno == EINTR) continue;
                return false;
            }
            rem.append(tmp, static_cast<size_t>(n));
        }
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
            ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
            if (n <= 0) {
                if (n < 0 && errno == EINTR) continue;
                return false;
            }
            req.body.append(tmp, static_cast<size_t>(n));
        }
        if (req.body.size() > content_length) req.body.resize(content_length);
    }
    return true;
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

std::string extract_content_string(const JsonValue* cv) {
    if (!cv || cv->is_null()) return {};
    if (cv->is_string()) return cv->str_val;
    if (cv->is_array()) {
        std::string out;
        for (const auto& part : cv->arr_val) {
            if (part.is_object()) {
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
    std::atomic<int> active_requests{0};
    std::atomic<int> prefix_checkpoints{0};
};

}  // namespace

int run_http_server(QwenEngine& engine, const ServerConfig& cfg) {
    std::signal(SIGINT, handle_sig);
    std::signal(SIGTERM, handle_sig);
    std::signal(SIGPIPE, SIG_IGN);

    int srv = ::socket(AF_INET, SOCK_STREAM, 0);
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

    std::fprintf(stderr, "HTTP server listening on http://%s:%d (model=%s, ctx=%d, kv=%s, mtp=%d, temp=%.2f)\n",
                 cfg.host.c_str(), cfg.port, cfg.served_model_name.c_str(), engine.max_ctx(),
                 engine.kv_type() == KvCacheType::INT8 ? "int8" : "bf16",
                 cfg.default_mtp_steps, cfg.default_temp);

    std::mutex engine_mu;
    std::atomic<uint64_t> req_counter{0};
    std::atomic<int> open_workers{0};
    ServerMetrics metrics;

    auto handle_connection = [&](int cfd) {
        open_workers.fetch_add(1);
        auto guard_dec = [&]() {
            ::close(cfd);
            open_workers.fetch_sub(1);
        };

        timeval rcv_tv{300, 0};
        ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &rcv_tv, sizeof(rcv_tv));

        HttpRequest req;
        if (!read_http_request(cfd, req)) {
            guard_dec();
            return;
        }

        if (req.method == "OPTIONS") {
            send_response(cfd, 204, "text/plain", "");
            guard_dec();
            return;
        }

        if (req.method == "GET" && (req.path == "/health" || req.path == "/healthz")) {
            send_json_response(cfd, 200, "{\"status\":\"ok\"}");
            guard_dec();
            return;
        }

        if (req.method == "GET" && req.path == "/metrics") {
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
                << "qwen_cuda_generated_tokens_total " << metrics.generated_tokens_total.load() << "\n"
                << "# TYPE qwen_cuda_active_requests gauge\n"
                << "qwen_cuda_active_requests " << metrics.active_requests.load() << "\n"
                << "# TYPE qwen_cuda_prefix_cache_checkpoints gauge\n"
                << "qwen_cuda_prefix_cache_checkpoints " << metrics.prefix_checkpoints.load() << "\n";
            send_response(cfd, 200, "text/plain; version=0.0.4", oss.str());
            guard_dec();
            return;
        }

        if (!cfg.api_key.empty()) {
            std::string expected = "Bearer " + cfg.api_key;
            if (req.auth_header != expected) {
                send_json_response(cfd, 401, "{\"error\":{\"message\":\"Unauthorized\"}}");
                guard_dec();
                return;
            }
        }

        if (req.method == "GET" && req.path == "/v1/models") {
            std::ostringstream oss;
            oss << "{\"object\":\"list\",\"data\":[{\"id\":" << json_escape(cfg.served_model_name)
                << ",\"object\":\"model\",\"owned_by\":\"local\","
                << "\"max_model_len\":" << engine.max_ctx() << "}]}";
            send_json_response(cfd, 200, oss.str());
            guard_dec();
            return;
        }

        bool is_chat = (req.method == "POST" && req.path == "/v1/chat/completions");
        bool is_comp = (req.method == "POST" && req.path == "/v1/completions");
        if (!is_chat && !is_comp) {
            send_json_response(cfd, 404, "{\"error\":{\"message\":\"Not found\"}}");
            guard_dec();
            return;
        }

        metrics.requests_total.fetch_add(1);
        metrics.active_requests.fetch_add(1);

        try {
            JsonValue body = parse_json(req.body);
            std::string resp_model = cfg.served_model_name;
            if (const auto* mv = body.get("model"); mv && mv->is_string() && !mv->str_val.empty()) {
                resp_model = mv->str_val;
            }

            GenParams gp;
            gp.temperature = body.get("temperature")
                ? static_cast<float>(body.get("temperature")->as_double(cfg.default_temp))
                : cfg.default_temp;
            gp.top_p = body.get("top_p")
                ? static_cast<float>(body.get("top_p")->as_double(cfg.default_top_p))
                : cfg.default_top_p;
            gp.top_k = body.get("top_k") ? static_cast<int>(body.get("top_k")->as_int(-1)) : -1;
            gp.min_p = body.get("min_p") ? static_cast<float>(body.get("min_p")->as_double(0.0)) : 0.0f;
            gp.repetition_penalty = body.get("repetition_penalty")
                ? static_cast<float>(body.get("repetition_penalty")->as_double(1.0)) : 1.0f;
            gp.presence_penalty = body.get("presence_penalty")
                ? static_cast<float>(body.get("presence_penalty")->as_double(0.0)) : 0.0f;
            gp.seed = body.get("seed")
                ? static_cast<uint64_t>(body.get("seed")->as_int(42))
                : static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
            gp.mtp_steps = cfg.default_mtp_steps;

            if (const auto* stv = body.get("stop")) {
                if (stv->is_string() && !stv->str_val.empty()) {
                    gp.stop_sequences.push_back(stv->str_val);
                } else if (stv->is_array()) {
                    for (const auto& s : stv->arr_val) {
                        if (s.is_string() && !s.str_val.empty()) gp.stop_sequences.push_back(s.str_val);
                    }
                }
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
            if (const auto* et = body.get("enable_thinking")) cf_opts.enable_thinking = et->as_bool(cf_opts.enable_thinking);
            if (const auto* re = body.get("reasoning_effort"); re && re->is_string()) {
                cf_opts.reasoning_effort = re->str_val;
            }
            if (const auto* ctk = body.get("chat_template_kwargs"); ctk && ctk->is_object()) {
                if (const auto* et = ctk->get("enable_thinking")) cf_opts.enable_thinking = et->as_bool(cf_opts.enable_thinking);
                if (const auto* pt = ctk->get("preserve_thinking")) cf_opts.preserve_thinking = pt->as_bool(true);
            }

            ToolSchemaMap tool_schemas;
            if (const auto* tools_v = body.get("tools"); tools_v && tools_v->is_array() && !tools_v->arr_val.empty()) {
                tool_schemas = extract_tool_schemas(tools_v);
                for (const auto& tj : tools_v->arr_val) {
                    cf_opts.tools_json.push_back(json_serialize(tj));
                }
            }
            bool parse_tools = is_chat && !cf_opts.tools_json.empty();

            std::string prompt_str;
            if (is_chat) {
                std::vector<ChatMessage> msgs;
                const JsonValue& jmsgs = body.at("messages");
                for (const auto& jm : jmsgs.arr_val) {
                    ChatMessage m;
                    m.role = jm.at("role").as_string();
                    m.content = extract_content_string(jm.get("content"));
                    if (const auto* rc = jm.get("reasoning_content"); rc && rc->is_string()) {
                        m.reasoning_content = rc->str_val;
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
                prompt_str = engine.tokenizer().format_chat_ex(msgs, cf_opts);
            } else {
                prompt_str = body.at("prompt").as_string();
            }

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

            std::lock_guard<std::mutex> lk(engine_mu);

            if (stream) {
                const char* sse_hdr =
                    "HTTP/1.1 200 OK\r\n"
                    "Content-Type: text/event-stream\r\n"
                    "Cache-Control: no-cache\r\n"
                    "Access-Control-Allow-Origin: *\r\n"
                    "Connection: close\r\n\r\n";
                bool client_ok = send_str(cfd, sse_hdr);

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
                    if (!send_str(cfd, oss.str())) client_ok = false;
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

                auto process_safe_text = [&](std::string_view safe_piece) {
                    if (safe_piece.empty() || !client_ok) return;
                    if (!is_chat) {
                        send_sse_delta(json_escape(safe_piece), nullptr);
                        return;
                    }
                    std::string rdelta, cdelta;
                    reason_parser.push(safe_piece, rdelta, cdelta);
                    if (!rdelta.empty()) {
                        ensure_role();
                        send_sse_delta("{\"reasoning_content\":" + json_escape(rdelta) + "}", nullptr);
                    }
                    if (!cdelta.empty()) {
                        if (parse_tools) {
                            emit_tool_delta(tool_parser.push(cdelta));
                        } else {
                            ensure_role();
                            send_sse_delta("{\"content\":" + json_escape(cdelta) + "}", nullptr);
                        }
                    }
                };

                std::vector<int32_t> out_toks;
                GenStats st = engine.generate(prompt_toks, gp, out_toks,
                    [&](int32_t, const std::string& piece) -> bool {
                        if (socket_client_closed(cfd)) {
                            client_ok = false;
                            return false;
                        }
                        if (!piece.empty()) {
                            std::string safe;
                            stop_filter.push(piece, safe);
                            process_safe_text(safe);
                        }
                        return client_ok;
                    });

                if (client_ok) {
                    process_safe_text(stop_filter.flush());
                    if (is_chat) {
                        std::string rtail, ctail;
                        reason_parser.flush(rtail, ctail);
                        if (!rtail.empty()) {
                            ensure_role();
                            send_sse_delta("{\"reasoning_content\":" + json_escape(rtail) + "}", nullptr);
                        }
                        if (!ctail.empty()) {
                            if (parse_tools) emit_tool_delta(tool_parser.push(ctail));
                            else {
                                ensure_role();
                                send_sse_delta("{\"content\":" + json_escape(ctail) + "}", nullptr);
                            }
                        }
                        if (parse_tools) emit_tool_delta(tool_parser.finish());
                    }

                    const char* fr = "length";
                    if (parse_tools && tool_parser.has_tool_calls()) fr = "tool_calls";
                    else if (st.stopped_by_stop_seq || stop_filter.matched() ||
                             (!out_toks.empty() && engine.tokenizer().is_eos(out_toks.back()))) {
                        fr = "stop";
                    }
                    send_sse_delta(is_chat ? "{}" : "\"\"", fr);

                    if (include_usage) {
                        std::ostringstream u;
                        u << "data: {\"id\":\"cmpl-" << rid << "\",\"object\":\""
                          << (is_chat ? "chat.completion.chunk" : "text_completion")
                          << "\",\"created\":" << created << ",\"model\":" << json_escape(resp_model)
                          << ",\"choices\":[],\"usage\":{\"prompt_tokens\":" << st.prompt_tokens
                          << ",\"completion_tokens\":" << st.gen_tokens
                          << ",\"total_tokens\":" << (st.prompt_tokens + st.gen_tokens)
                          << ",\"prompt_tokens_details\":{\"cached_tokens\":" << st.cached_tokens << "}}}\n\n";
                        send_str(cfd, u.str());
                    }
                    send_str(cfd, "data: [DONE]\n\n");
                }
                metrics.prompt_tokens_total.fetch_add(st.prompt_tokens);
                metrics.cached_tokens_total.fetch_add(st.cached_tokens);
                metrics.generated_tokens_total.fetch_add(st.gen_tokens);
                metrics.prefix_checkpoints.store(engine.prefix_cache_count());
            } else {
                std::vector<int32_t> out_toks;
                std::string full_safe;
                GenStats st = engine.generate(prompt_toks, gp, out_toks,
                    [&](int32_t, const std::string& piece) -> bool {
                        if (socket_client_closed(cfd)) return false;
                        if (!piece.empty()) {
                            std::string safe;
                            stop_filter.push(piece, safe);
                            full_safe += safe;
                        }
                        return true;
                    });
                full_safe += stop_filter.flush();

                std::string reasoning_out;
                std::string content_out;
                if (is_chat) {
                    std::string rtail, ctail, cbuf;
                    reason_parser.push(full_safe, reasoning_out, cbuf);
                    reason_parser.flush(rtail, ctail);
                    reasoning_out += rtail;
                    cbuf += ctail;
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
                else if (st.stopped_by_stop_seq || stop_filter.matched() ||
                         (!out_toks.empty() && engine.tokenizer().is_eos(out_toks.back()))) {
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
                } else {
                    oss << "\"text\":" << json_escape(content_out);
                }
                oss << ",\"finish_reason\":" << json_escape(fr) << "}],"
                    << "\"usage\":{\"prompt_tokens\":" << st.prompt_tokens
                    << ",\"completion_tokens\":" << st.gen_tokens
                    << ",\"total_tokens\":" << (st.prompt_tokens + st.gen_tokens)
                    << ",\"prompt_tokens_details\":{\"cached_tokens\":" << st.cached_tokens << "}}}";
                send_json_response(cfd, 200, oss.str());

                metrics.prompt_tokens_total.fetch_add(st.prompt_tokens);
                metrics.cached_tokens_total.fetch_add(st.cached_tokens);
                metrics.generated_tokens_total.fetch_add(st.gen_tokens);
                metrics.prefix_checkpoints.store(engine.prefix_cache_count());
            }
        } catch (const std::exception& e) {
            metrics.errors_total.fetch_add(1);
            std::ostringstream oss;
            oss << "{\"error\":{\"message\":" << json_escape(e.what()) << "}}";
            send_json_response(cfd, 400, oss.str());
        }
        metrics.active_requests.fetch_sub(1);
        guard_dec();
    };

    while (!g_stop_server) {
        fd_set fds;
        FD_ZERO(&fds);
        FD_SET(srv, &fds);
        timeval tv{1, 0};
        int ready = ::select(srv + 1, &fds, nullptr, nullptr, &tv);
        if (ready <= 0) continue;

        sockaddr_in cli{};
        socklen_t clilen = sizeof(cli);
        int cfd = ::accept(srv, reinterpret_cast<sockaddr*>(&cli), &clilen);
        if (cfd < 0) continue;
        ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &yes, sizeof(yes));

        std::thread(handle_connection, cfd).detach();
    }

    ::close(srv);
    while (open_workers.load() > 0) {
        ::usleep(10000);
    }
    return 0;
}

}  // namespace qwen
