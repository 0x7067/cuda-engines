// Test the private HTTP handlers and parser over local sockets. Link only
// tokenizer.o so a failed decode can be injected without a model or GPU.
#include "../src/http_server.cpp"

#include <cassert>
#include <future>
#include <latch>

#ifdef NDEBUG
#error This test requires assertions
#endif

namespace inkling {
static int disconnect_peer = -1;
static bool stop_on_generate = false;
static bool emit_stop_seq_tokens = false;

InklingWeights::~InklingWeights() = default;
VisionEncoder::~VisionEncoder() = default;
InklingModel::~InklingModel() = default;
InklingModel::InklingModel() {
    assert(tokenizer_.load_from_json_bytes(R"({"model":{"vocab":{"x":1,"f":2,"{}":3,"STOP":4,"AFTER_STOP":5},"merges":[]}})"));
}

bool decode_and_preprocess_image_url(const std::string&, PreprocessedImage&, std::string&) {
    return false;
}

GenerateResult InklingModel::generate(const std::vector<int32_t>&, const GenerateParams& params,
                                      const std::function<bool(int32_t)>& emit,
                                      const std::vector<PreprocessedImage>*) {
    GenerateResult result;
    if (stop_on_generate) {
        sig_handler(SIGTERM);
        assert(emit && !emit(1));
        return result;
    }
    if (disconnect_peer >= 0) {
        // No bytes will be sent during non-streaming or a buffered tool name.
        assert(emit);
        assert(shutdown(disconnect_peer, SHUT_RDWR) == 0);
        disconnect_peer = -1;
        for (int i = 0; i < 16; ++i) {
            if (!emit(i == 0 ? tokenizer_.message_model_id() : 2)) return result;
        }
        assert(false && "failed to cancel a disconnected request");
    }
    if (emit_stop_seq_tokens) {
        result.token_ids = {tokenizer_.content_text_id(), 1, 4, 5};
        if (emit) {
            for (int32_t id : result.token_ids) {
                if (!emit(id)) break;
            }
        }
        return result;
    }
    // Visible text followed by a tool call whose name is still buffered.
    // On success parser.finish() recovers the name from the message header.
    result.token_ids = {tokenizer_.content_text_id(), 1, tokenizer_.message_model_id(), 2,
                        tokenizer_.content_invoke_tool_json_id(), 3};
    if (emit) {
        for (int32_t id : result.token_ids) assert(emit(id));
    }
    if (!params.seed) result.finish_reason = "error";
    return result;
}

static void check_shutdown() {
    using namespace std::chrono_literals;
    int idle[2], partial[2], stalled[2];
    for (int* pair : {idle, partial, stalled}) {
        assert(socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0);
    }
    const int small = 4096;
    assert(setsockopt(stalled[0], SOL_SOCKET, SO_SNDBUF, &small, sizeof(small)) == 0);
    const std::string chunk(65536, 'x');
    assert(send_str(partial[1], "POST /v1/completions HTTP/1.1\r\nContent-Length: 64\r\n\r\n{}"));
    std::latch ready(3);
    std::atomic<int> finished{0};
    auto server = std::async(std::launch::async, [&] {
        cuda_engines::HttpClients clients;
        clients.start(idle[0], [&](int fd) {
            ready.count_down();
            char c;
            assert(recv(fd, &c, 1, 0) == 0);
            ++finished;
        });
        clients.start(partial[0], [&](int fd) {
            ready.count_down();
            HttpRequest req;
            assert(!read_http_request(fd, req));
            ++finished;
        });
        clients.start(stalled[0], [&](int fd) {
            ready.count_down();
            assert(!send_str(fd, chunk));
            ++finished;
        });
        ready.wait();
        // Ensure the writer actually filled its socket before stopping.
        char c;
        assert(recv(stalled[1], &c, 1, MSG_PEEK) == 1);
        sig_handler(SIGTERM);
    });
    assert(server.wait_for(3s) == std::future_status::ready);
    server.get();
    assert(g_stop_server.exchange(false) && finished.load() == 3);
    for (int* pair : {idle, partial, stalled}) close(pair[1]);

    // EOF after syntactically complete JSON is still a truncated request.
    int fd[2];
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, fd) == 0);
    assert(send_str(fd[1], "POST /v1/completions HTTP/1.1\r\nContent-Length: 15\r\n\r\n{\"prompt\":\"x\"}"));
    assert(shutdown(fd[1], SHUT_WR) == 0);
    HttpRequest req;
    assert(!read_http_request(fd[0], req));
    close(fd[0]);
    close(fd[1]);
}
}  // namespace inkling

int main() {
    using namespace inkling;
    check_shutdown();
    InklingModel model;
    ServerConfig cfg;
    auto request = [&](bool chat, bool stream, bool fail, bool disconnect = false) {
        int fd[2];
        assert(socketpair(AF_UNIX, SOCK_STREAM, 0, fd) == 0);
        if (disconnect) disconnect_peer = fd[1];
        else assert(shutdown(fd[1], SHUT_WR) == 0); // still reading the response
        if (chat) {
            std::string body = R"({"messages":[{"role":"user","content":"x"}],"tools":[{"name":"f"}],)"
                               R"("stream_options":{"include_usage":true},"stream":)";
            body += stream ? "true" : "false";
            body += fail ? "}" : R"(,"seed":7})";
            handle_chat_completions(fd[0], model, cfg, body);
        } else {
            handle_completions(fd[0], model, cfg, fail ? R"({"prompt":"x"})" : R"({"prompt":"x","seed":7})");
        }
        close(fd[0]);
        std::string response;
        char buf[1024];
        while (true) {
            ssize_t n = read(fd[1], buf, sizeof(buf));
            if (n < 0 && errno == EINTR) continue;
            assert(n >= 0);
            if (!n) break;
            response.append(buf, n);
        }
        close(fd[1]);
        return response;
    };
    const auto ok = request(true, true, false);
    assert(ok.find(R"("finish_reason":"tool_calls")") != std::string::npos);
    assert(ok.ends_with("data: [DONE]\n\n"));

    const auto sse = request(true, true, true);
    assert(sse.starts_with("HTTP/1.1 200 OK\r\n"));
    assert(sse.find("HTTP/1.1 ", 1) == std::string::npos);
    const auto error = sse.find("data: {\"error\"");
    assert(error != std::string::npos && sse.find(R"("content":"x")") < error);
    assert(sse.find("\n\n", error) == sse.size() - 2);
    for (auto forbidden : {"[DONE]", "\"usage\"", "\"tool_calls\""}) {
        assert(sse.find(forbidden) == std::string::npos);
    }
    const auto body = sse.substr(error + 6, sse.size() - error - 8);
    assert(qwen::parse_json(body).at("error").at("type").as_string() == "server_error");
    for (bool chat : {true, false}) {
        const auto reply = request(chat, false, true);
        assert(reply.starts_with("HTTP/1.1 503 Service Unavailable\r\n"));
        assert(reply.substr(reply.find("\r\n\r\n") + 4) == body);
    }
    for (bool chat : {false, true}) {
        for (bool stream : {false, true}) {
            if (stream && !chat) continue;
            assert(request(chat, stream, false).starts_with("HTTP/1.1 200 OK\r\n"));
            const auto disconnected = request(chat, stream, false, true);
            assert(disconnect_peer == -1 && disconnected.find("[DONE]") == std::string::npos);
            stop_on_generate = true;
            const auto stopped = request(chat, stream, false);
            stop_on_generate = false;
            assert(g_stop_server.exchange(false));
            assert(stream ? stopped.find("[DONE]") == std::string::npos : stopped.empty());
        }
    }
    // Stop sequences must truncate output and halt generation in both streaming and non-streaming chat
    emit_stop_seq_tokens = true;
    for (bool stream : {false, true}) {
        int fd[2];
        assert(socketpair(AF_UNIX, SOCK_STREAM, 0, fd) == 0);
        assert(shutdown(fd[1], SHUT_WR) == 0);
        std::string body = R"({"messages":[{"role":"user","content":"x"}],"stop":["STOP"],"seed":7,"stream":)";
        body += stream ? "true}" : "false}";
        handle_chat_completions(fd[0], model, cfg, body);
        close(fd[0]);
        std::string resp;
        char buf[1024];
        while (true) {
            ssize_t n = read(fd[1], buf, sizeof(buf));
            if (n < 0 && errno == EINTR) continue;
            assert(n >= 0);
            if (!n) break;
            resp.append(buf, n);
        }
        close(fd[1]);
        assert(resp.starts_with("HTTP/1.1 200 OK\r\n"));
        assert(resp.find(R"("content":"x")") != std::string::npos);
        assert(resp.find("STOP") == std::string::npos);
        assert(resp.find("AFTER_STOP") == std::string::npos);
        assert(resp.find(R"("finish_reason":"stop")") != std::string::npos);
        if (stream) assert(resp.ends_with("data: [DONE]\n\n"));
    }
    emit_stop_seq_tokens = false;

    std::puts("PASS [Inkling HTTP shutdown, short bodies, half-close, cancellation, stop sequences and inference errors]");
}
