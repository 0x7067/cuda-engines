#include "http_server.hpp"
#include "json.hpp"

#include <arpa/inet.h>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sstream>
#include <string>
#include <sys/socket.h>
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

struct HttpRequest {
    std::string method;
    std::string path;
    std::string body;
};

bool read_http_request(int fd, HttpRequest& req) {
    std::string buf;
    buf.reserve(4096);
    char tmp[4096];
    size_t header_end = std::string::npos;

    while ((header_end = buf.find("\r\n\r\n")) == std::string::npos) {
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) return false;
        buf.append(tmp, static_cast<size_t>(n));
        if (buf.size() > 16 * 1024 * 1024) return false;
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
    size_t pos = (line_end == std::string::npos) ? headers.size() : line_end + 2;
    while (pos < headers.size()) {
        size_t nxt = headers.find("\r\n", pos);
        std::string hline = (nxt == std::string::npos)
            ? headers.substr(pos)
            : headers.substr(pos, nxt - pos);
        size_t colon = hline.find(':');
        if (colon != std::string::npos) {
            std::string key = hline.substr(0, colon);
            for (char& c : key) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (key == "content-length") {
                std::string val = hline.substr(colon + 1);
                content_length = std::strtoull(val.c_str(), nullptr, 10);
            }
        }
        if (nxt == std::string::npos) break;
        pos = nxt + 2;
    }

    size_t body_start = header_end + 4;
    req.body = buf.substr(body_start);
    while (req.body.size() < content_length) {
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) return false;
        req.body.append(tmp, static_cast<size_t>(n));
    }
    if (req.body.size() > content_length) req.body.resize(content_length);
    return true;
}

void send_json_response(int fd, int status, const std::string& json_body) {
    const char* reason = (status == 200) ? "OK" : (status == 404 ? "Not Found" : "Bad Request");
    char hdr[512];
    int n = std::snprintf(
        hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: application/json\r\n"
        "Content-Length: %zu\r\n"
        "Connection: close\r\n\r\n",
        status, reason, json_body.size());
    send_all(fd, hdr, static_cast<size_t>(n));
    send_str(fd, json_body);
}

std::string extract_content_string(const JsonValue* cv) {
    if (!cv) return {};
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

}  // namespace

int run_http_server(QwenEngine& engine, const std::string& host, int port,
                    int default_mtp_steps) {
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
    addr.sin_port = htons(static_cast<uint16_t>(port));
    if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
        addr.sin_addr.s_addr = INADDR_ANY;
    }
    if (::bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        std::perror("bind");
        ::close(srv);
        return 1;
    }
    if (::listen(srv, 16) != 0) {
        std::perror("listen");
        ::close(srv);
        return 1;
    }

    std::fprintf(stderr, "HTTP server listening on http://%s:%d (ctx=%d, mtp=%d)\n",
                 host.c_str(), port, engine.max_ctx(), default_mtp_steps);

    std::mutex engine_mu;
    uint64_t req_counter = 0;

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

        HttpRequest req;
        if (!read_http_request(cfd, req)) {
            ::close(cfd);
            continue;
        }

        if (req.method == "GET" && (req.path == "/health" || req.path == "/healthz")) {
            send_json_response(cfd, 200, "{\"status\":\"ok\"}");
            ::close(cfd);
            continue;
        }

        if (req.method == "GET" && req.path == "/v1/models") {
            std::ostringstream oss;
            oss << "{\"object\":\"list\",\"data\":[{\"id\":\"qwen3.8-pi\","
                << "\"object\":\"model\",\"owned_by\":\"local\","
                << "\"max_model_len\":" << engine.max_ctx() << "}]}";
            send_json_response(cfd, 200, oss.str());
            ::close(cfd);
            continue;
        }

        bool is_chat = (req.method == "POST" && req.path == "/v1/chat/completions");
        bool is_comp = (req.method == "POST" && req.path == "/v1/completions");
        if (!is_chat && !is_comp) {
            send_json_response(cfd, 404, "{\"error\":{\"message\":\"Not found\"}}");
            ::close(cfd);
            continue;
        }

        try {
            JsonValue body = parse_json(req.body);
            GenParams gp;
            gp.max_tokens = static_cast<int>(body.get("max_tokens")
                ? body.get("max_tokens")->as_int(256)
                : (body.get("max_completion_tokens")
                    ? body.get("max_completion_tokens")->as_int(256)
                    : 256));
            gp.temperature = body.get("temperature") ? static_cast<float>(body.get("temperature")->as_double(0.0)) : 0.0f;
            gp.top_p = body.get("top_p") ? static_cast<float>(body.get("top_p")->as_double(1.0)) : 1.0f;
            gp.top_k = body.get("top_k") ? static_cast<int>(body.get("top_k")->as_int(-1)) : -1;
            gp.seed = body.get("seed") ? static_cast<uint64_t>(body.get("seed")->as_int(42)) : 42;
            gp.mtp_steps = default_mtp_steps;
            bool stream = body.get("stream") ? body.get("stream")->as_bool(false) : false;

            bool enable_thinking = false;
            if (const JsonValue* ctk = body.get("chat_template_kwargs")) {
                if (const JsonValue* et = ctk->get("enable_thinking")) {
                    enable_thinking = et->as_bool(false);
                }
            }

            std::string prompt_str;
            if (is_chat) {
                std::vector<ChatMessage> msgs;
                const JsonValue& jmsgs = body.at("messages");
                for (const auto& jm : jmsgs.arr_val) {
                    ChatMessage m;
                    m.role = jm.at("role").as_string();
                    m.content = extract_content_string(jm.get("content"));
                    msgs.push_back(std::move(m));
                }
                prompt_str = engine.tokenizer().format_chat(msgs, enable_thinking, true);
            } else {
                prompt_str = body.at("prompt").as_string();
            }

            std::lock_guard<std::mutex> lk(engine_mu);
            engine.reset_state();
            auto prompt_toks = engine.tokenizer().encode(prompt_str, true);
            uint64_t rid = ++req_counter;
            long created = static_cast<long>(std::time(nullptr));

            if (stream) {
                const char* sse_hdr =
                    "HTTP/1.1 200 OK\r\n"
                    "Content-Type: text/event-stream\r\n"
                    "Cache-Control: no-cache\r\n"
                    "Connection: close\r\n\r\n";
                send_str(cfd, sse_hdr);

                std::vector<int32_t> out_toks;
                bool client_ok = true;
                auto emit_chunk = [&](std::string_view text_delta, const char* finish_reason) {
                    std::ostringstream oss;
                    oss << "data: {\"id\":\"cmpl-" << rid << "\",\"object\":\""
                        << (is_chat ? "chat.completion.chunk" : "text_completion")
                        << "\",\"created\":" << created << ",\"model\":\"qwen3.8-pi\",\"choices\":[{\"index\":0,";
                    if (is_chat) {
                        oss << "\"delta\":";
                        if (finish_reason) {
                            oss << "{}";
                        } else {
                            oss << "{\"content\":" << json_escape(text_delta) << "}";
                        }
                    } else {
                        oss << "\"text\":" << (finish_reason ? "\"\"" : json_escape(text_delta));
                    }
                    oss << ",\"finish_reason\":"
                        << (finish_reason ? json_escape(finish_reason) : "null")
                        << "}]}\n\n";
                    if (!send_str(cfd, oss.str())) client_ok = false;
                };

                GenStats st = engine.generate(prompt_toks, gp, out_toks,
                    [&](int32_t, const std::string& piece) -> bool {
                        if (!piece.empty()) emit_chunk(piece, nullptr);
                        return client_ok;
                    });
                if (client_ok) {
                    const char* fr = (!out_toks.empty() && engine.tokenizer().is_eos(out_toks.back()))
                        ? "stop" : "length";
                    emit_chunk("", fr);
                    send_str(cfd, "data: [DONE]\n\n");
                }
                (void)st;
            } else {
                std::vector<int32_t> out_toks;
                std::string full_text;
                GenStats st = engine.generate(prompt_toks, gp, out_toks,
                    [&](int32_t, const std::string& piece) -> bool {
                        full_text += piece;
                        return true;
                    });
                const char* fr = (!out_toks.empty() && engine.tokenizer().is_eos(out_toks.back()))
                    ? "stop" : "length";

                std::ostringstream oss;
                oss << "{\"id\":\"cmpl-" << rid << "\",\"object\":\""
                    << (is_chat ? "chat.completion" : "text_completion")
                    << "\",\"created\":" << created << ",\"model\":\"qwen3.8-pi\",\"choices\":[{\"index\":0,";
                if (is_chat) {
                    oss << "\"message\":{\"role\":\"assistant\",\"content\":" << json_escape(full_text) << "}";
                } else {
                    oss << "\"text\":" << json_escape(full_text);
                }
                oss << ",\"finish_reason\":" << json_escape(fr) << "}],"
                    << "\"usage\":{\"prompt_tokens\":" << st.prompt_tokens
                    << ",\"completion_tokens\":" << st.gen_tokens
                    << ",\"total_tokens\":" << (st.prompt_tokens + st.gen_tokens) << "}}";
                send_json_response(cfd, 200, oss.str());
            }
        } catch (const std::exception& e) {
            std::ostringstream oss;
            oss << "{\"error\":{\"message\":" << json_escape(e.what()) << "}}";
            send_json_response(cfd, 400, oss.str());
        }
        ::close(cfd);
    }

    ::close(srv);
    return 0;
}

}  // namespace qwen
