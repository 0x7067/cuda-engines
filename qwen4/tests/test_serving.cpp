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

static void check_chunk_replay(Workers& pool) {
    auto& a = pool.primary.model;
    auto& b = pool.secondary->model;
    a.reset_state();
    b.reset_state();
    std::vector<int32_t> x(83, 301), y(83, 302);
    auto warm = [](Qwen4Model& m, const std::vector<int32_t>& ids) {
        m.prefill_prefix(ids.data(), 64);
        m.remember_chunk(ids);
        int32_t next = m.forward_tokens(ids.data() + 64, ids.size() - 64);
        m.remember_prompt(ids, next);
        for (int i = 0; i < 4; ++i) next = m.forward_tokens(&next, 1);
        assert(m.replay_prompt(ids, next));
    };
    warm(a, x);
    // The other idle worker can keep a second long conversation.
    {
        WorkerLease lease(pool, false, &y);
        assert(&lease.state().model == &b);
        warm(b, y);
    }
    for (int i : {0, 1}) {
        auto& m = i ? b : a;
        auto original = i ? y : x;
        auto longer = original;
        longer.insert(longer.end(), 35, 303);
        WorkerLease lease(pool, false, &longer);
        assert(&lease.state().model == &m);
        assert(!m.replay_chunk(std::vector<int32_t>(64, original[0])));
        auto changed = longer;
        changed[63]++;
        assert(!m.replay_chunk(changed));
        assert(m.matching_chunk(longer) == 64 && m.replay_chunk(longer));
        assert(!m.has_prompt(original));
        std::vector<float> hit, cold;
        m.forward_tokens(longer.data() + 64, longer.size() - 64, &hit);
        m.reset_state();
        assert(!m.has_chunk() && !m.replay_chunk(longer));
        m.forward_tokens(longer.data(), longer.size(), &cold);
        assert(!cold.empty() && hit.size() == cold.size());
        assert(!std::memcmp(hit.data(), cold.data(), cold.size() * sizeof(float)));
    }
    puts("PASS [two independent aligned GPU prefixes, divergent suffix, cold logits EXACT]");
}

static void check_greedy_verification(Qwen4Model& model) {
    // Cross the 16-token page and QSA compression boundaries. Use only
    // independent, single-row target calls for the reference trajectory.
    const std::vector<int32_t> prompt{301, 379, 812, 912, 458, 390, 396, 375, 348, 362, 339, 390, 302, 800, 381};
    model.reset_state();
    const int32_t first = model.forward_tokens(prompt.data(), prompt.size());
    model.remember_prompt(prompt, first);
    std::vector<int32_t> serial{first};
    std::vector<std::vector<float>> reference(10);
    for (auto& logits : reference) {
        serial.push_back(model.forward_tokens(&serial.back(), 1, &logits));
        assert(!logits.empty());
    }
    for (int depth = 0; depth <= 7; ++depth) {
        for (int matched = 0; matched <= depth; ++matched) {
            int32_t anchor;
            assert(model.replay_prompt(prompt, anchor) && anchor == first);
            std::vector<int32_t> draft(serial.begin()+1, serial.begin()+depth+1);
            if (matched < depth) draft[matched] ^= 1;
            const auto got = model.verify_draft_tokens_greedy(anchor, draft);
            assert(got.size() == size_t(matched + 1));
            assert(std::equal(got.begin(), got.end(), serial.begin()+1));
            assert(model.state().cur_pos == int(prompt.size() + got.size()));
            // Exercise state left over after rollback. Checking only the
            // emitted IDs could miss contamination from rejected rows.
            int32_t pending = got.back();
            for (size_t i = got.size(); i < got.size()+2; ++i) {
                std::vector<float> logits;
                pending = model.forward_tokens(&pending, 1, &logits);
                assert(pending == serial[i+1]);
                assert(logits.size() == reference[i].size());
                if (std::memcmp(logits.data(), reference[i].data(), logits.size()*sizeof(float))) {
                    std::fprintf(stderr, "post-verify logits differ depth=%d matched=%d row=%zu\n",
                                 depth, matched, i);
                    std::abort();
                }
            }
        }
    }
    puts("PASS [36 greedy accept/reject paths, position and 2 continuation logit rows EXACT]");
}

static void check_sampled_verification(Qwen4Model& model) {
    const std::vector<int32_t> prompt{301, 379, 812, 912, 458, 390};
    model.reset_state();
    auto first = model.forward_tokens(prompt.data(), prompt.size());
    model.remember_prompt(prompt, first);
    // Reuse the same verify graph across sampling settings. A rejection
    // must discard the speculative penalty mask and unused random draws.
    for (int k : {20, 1, 64, 256, 300}) {
        SamplingParams sp;
        sp.temperature = k == 1 ? 0.0f : 0.95f;
        sp.top_k = k;
        if (k != 20) {
            sp.presence_penalty = 0.75f;
            sp.repetition_penalty = 1.1f;
        }
        std::vector<int32_t> ref;
        uint64_t final_seed = 0;
        for (int reject : {-1, 0, 1, 2}) {
            int32_t token;
            assert(model.replay_prompt(prompt, token) && token == first);
            model.reset_sampling_seen();
            std::vector<int32_t> ids{token};
            model.mark_sampling_seen(token);
            uint64_t seed = 301;
            if (reject >= 0) {
                std::vector<int32_t> drafts{ref[1], ref[2]};
                if (reject < 2) drafts[reject] ^= 1;
                auto got = model.verify_draft_tokens_sampled(token, drafts, sp, ids, seed);
                assert(got.size() == static_cast<size_t>(reject + 1));
                for (auto id : got) {
                    ids.push_back(id);
                    model.mark_sampling_seen(id);
                }
            }
            while (ids.size() < 8) {
                ids.push_back(model.forward_token_and_sample(ids.back(), sp, ids, seed));
                model.mark_sampling_seen(ids.back());
            }
            assert(model.state().cur_pos == static_cast<int>(prompt.size() + ids.size() - 1));
            if (reject < 0) {
                assert(ids.size() == 8);
                ref = ids;
                final_seed = seed;
            } else {
                assert(ids == ref && seed == final_seed);
            }
        }
    }
    puts("PASS [seeded verification, penalties and RNG after acceptance or rejection EXACT]");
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
    secondary.cfg.prefix_cache_slots = 0;
    Workers pool{primary, &secondary, {}, {}, {}, 1, {}, {}, 0, {}, {}};
    check_greedy_verification(a);
    check_sampled_verification(a);
    check_chunk_replay(pool);
    a.reset_state();
    b.reset_state();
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
