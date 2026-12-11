// Exercise the private request handler directly, without binding a network port.
#include "../src/http_server.cpp"
#include <cassert>
#include <future>

using namespace qwen4;
using namespace std::chrono_literals;

static int stalled_socket(Workers& pool, int limit, std::future<void>& request) {
    int fd[2];
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, fd) == 0);
    int size = 4096;
    assert(setsockopt(fd[0], SOL_SOCKET, SO_SNDBUF, &size, sizeof(size)) == 0);
    request = std::async(std::launch::async, [&pool, socket = fd[0], limit] {
        handle_chat_completions(socket, pool,
            R"({"messages":[{"role":"user","content":[{"type":"text","text":"hi"}]}],)"
            R"("stream":true,"temperature":0,"reasoning_effort":"off","max_tokens":)" +
            std::to_string(limit) + "}");
        close(socket);
    });
    return fd[1];
}

static std::string drain(int fd) {
    std::string result;
    char buf[4096];
    for (;;) {
        ssize_t n = read(fd, buf, sizeof(buf));
        assert(n >= 0);
        if (!n) break;
        result.append(buf, n);
    }
    close(fd);
    return result;
}

int main() {
    alarm(60);
    ModelWeights weights;
    assert(weights.init_synthetic(4, 16, 4096, 64, false));
    Qwen4Model a, b;
    for (auto* model : {&a, &b}) assert(model->init(weights, 1024, 32, KvCacheMode::WHT4));
    // Large decoded pieces fill a small socket in just a few tokens.
    std::string vocab = R"({"model":{"merges":[],"vocab":{)";
    for (int i = 0; i < 4096; ++i) {
        if (i) vocab += ",";
        std::string piece;
        if (i < 256) engines::detail::append_utf8(piece, i);
        else piece = std::string(1024, 'x') + std::to_string(i);
        vocab += engines::json_escape(piece) + ":" + std::to_string(i);
    }
    Tokenizer tokenizer;
    assert(tokenizer.load_from_json_bytes(vocab + "}}}"));
    ServerConfig cfg;
    cfg.default_mtp_steps = 0;
    cfg.reuse_prefix = true;
    cfg.prefix_cache_slots = 2;
    ServerState primary{a, tokenizer, nullptr, cfg, {1}, {}};
    ServerState secondary{b, tokenizer, nullptr, cfg, {1}, {}};
    Workers pool{primary, &secondary, {}, {}, {}};
    std::future<void> first, second, short_request, overflow;
    int one = stalled_socket(pool, 64, first);
    int two = stalled_socket(pool, 64, second);
    // Both requests have started streaming before the third arrives.
    for (int fd : {one, two}) {
        char c;
        assert(recv(fd, &c, 1, MSG_PEEK) == 1);
    }
    int three = stalled_socket(pool, 1, short_request);
    assert(short_request.wait_for(3s) == std::future_status::ready);
    short_request.get();
    assert(drain(three).ends_with("data: [DONE]\n\n"));
    assert(first.wait_for(0s) != std::future_status::ready);
    assert(second.wait_for(0s) != std::future_status::ready);
    auto stream1 = drain(one);
    auto stream2 = drain(two);
    auto content = [](const std::string& stream) {
        assert(stream.ends_with("data: [DONE]\n\n"));
        std::string answer;
        size_t pos = 0;
        while ((pos = stream.find("data: {", pos)) != std::string::npos) {
            pos += 6;
            auto data = parse_json(stream.substr(pos, stream.find('\n', pos) - pos));
            const auto& delta = data.at("choices").arr_val.at(0).at("delta");
            if (auto* piece = delta.get("content")) answer += piece->str_val;
        }
        return answer;
    };
    auto result = content(stream1);
    assert(!result.empty() && result == content(stream2));
    first.get();
    second.get();
    int four = stalled_socket(pool, 512, overflow);
    assert(overflow.wait_for(4s) == std::future_status::ready);
    overflow.get();
    assert(!drain(four).ends_with("data: [DONE]\n\n"));
    assert(!pool.busy[0] && !pool.busy[1]);
    assert(!primary.prefix_pool.empty());
    for (const auto& slot : primary.prefix_pool) {
        assert(slot.tokens.size() == static_cast<size_t>(slot.snap.cur_pos));
        assert(slot.tokens.size() % a.prefill_chunk_size() == 0);
    }
    puts("PASS [two stalled streams, independent short completion, overflow cancellation, cache length]");
}
