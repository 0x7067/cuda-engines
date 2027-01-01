// Exercise the private request handler directly, without binding a network port.
#include "../src/http_server.cpp"
#include <cassert>
#include <future>
#include <utility>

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

static void check_half_close(Workers& pool) {
    // A client may finish writing its request, then read the entire response.
    // Token 16 runs the periodic connection check in both output modes.
    for (bool stream : {false, true}) {
        int fd[2];
        assert(socketpair(AF_UNIX, SOCK_STREAM, 0, fd) == 0);
        assert(shutdown(fd[1], SHUT_WR) == 0);
        auto request = std::async(std::launch::async, [&] {
            std::string body = R"({"messages":[{"role":"user","content":"hi"}],"temperature":0,)"
                               R"("reasoning_effort":"off","max_tokens":16,"stream_options":{"include_usage":true},"stream":)";
            body += stream ? "true}" : "false}";
            handle_chat_completions(fd[0], pool, body);
            close(fd[0]);
        });
        const auto reply = drain(fd[1]);
        request.get();
        assert(reply.starts_with("HTTP/1.1 200 OK\r\n"));
        assert(reply.find(R"("completion_tokens":16)") != std::string::npos);
        if (stream) assert(reply.ends_with("data: [DONE]\n\n"));
    }
    puts("PASS [half-closed HTTP clients receive all 16 tokens and SSE completion]");
}

static void check_paged_requests(const ModelWeights& weights, const Tokenizer& tokenizer) {
    // This tokenizer has no merges. End the prompt on both a checkpoint
    // and a page boundary, with spare logical context but no spare pages.
    constexpr int chunk = 32;
    ChatFormatOptions fmt;
    fmt.reasoning_effort = "off";
    std::string text(64, 'q');
    auto encode = [&](const std::string& body) { return tokenizer.encode_chat_tokens({{"user", body}}, fmt); };
    text.append((chunk - encode(text).size() % chunk) % chunk, 'q');
    const auto prompt = encode(text);
    const int capacity = static_cast<int>(prompt.size());
    assert(capacity % chunk == 0 && encode(text + "q").size() == prompt.size() + 1);
    PagedKvPool pages;
    Qwen4Model model;
    assert(pages.init(capacity, 1, KvCacheMode::WHT4));
    assert(model.init(weights, capacity + 64, chunk, KvCacheMode::WHT4, false, false, &pages));
    ServerConfig cfg;
    cfg.default_mtp_steps = 0;
    cfg.reuse_prefix = false;
    ServerState st{model, tokenizer, nullptr, cfg, {1}};
    Workers pool{st};
    auto dispatch = [&](Workers& workers, int extra, int limit, int top_k, bool stream, char fill = 'q') {
        const auto body = R"({"messages":[{"role":"user","content":)" +
            engines::json_escape(std::string(text.size() + extra, fill)) +
            R"(}],"reasoning_effort":"off","presence_penalty":0,"seed":42,"temperature":)" +
            (top_k ? "0.9" : "0") + R"(,"top_k":)" + std::to_string(top_k) +
            R"(,"stream":)" + (stream ? "true" : "false") + R"(,"max_tokens":)" + std::to_string(limit) + "}";
        int fd[2];
        assert(socketpair(AF_UNIX, SOCK_STREAM, 0, fd) == 0);
        const bool primary_reserved = workers.busy[0];
        handle_chat_completions(fd[0], workers, body);
        close(fd[0]);
        auto reply = drain(fd[1]);
        assert(workers.last_used == int(primary_reserved) && workers.busy[0] == primary_reserved);
        assert(!workers.busy[1] && workers.active_decoders == 0 && workers.pending.empty());
        for (int i = 0; i < workers.num_workers(); ++i) {
            auto& m = workers.worker_at(i).model;
            assert(m.state().cur_pos == 0 && !m.has_chunk() && !m.has_prompt(prompt));
        }
        auto free = pages.free_blocks;
        std::sort(free.begin(), free.end());
        assert(static_cast<int>(free.size()) == pages.total_blocks);
        for (int i = 0; i < pages.total_blocks; ++i) assert(free[i] == i);
        assert(cudaGetLastError() == cudaSuccess);
        return reply;
    };
    auto request = [&](int extra, int limit, int top_k, bool stream) {
        return dispatch(pool, extra, limit, top_k, stream);
    };
    auto unavailable = [](const std::string& reply) {
        assert(reply.starts_with("HTTP/1.1 503 Service Unavailable\r\n"));
        auto body = reply.substr(reply.find("\r\n\r\n") + 4);
        auto error = parse_json(body);
        assert(error.at("error").at("message").is_string() && !error.get("choices") && !error.get("usage"));
        assert(body == engines::json_serialize(error));  // parse_json accepts trailing bytes
    };
    unavailable(request(1, 1, 0, true));   // fail before opening the event stream
    unavailable(request(0, 2, 0, false));  // no partial JSON completion
    for (int k : {20, 300}) {
        // GPU top-k and CPU fallback can sample the pending token. Only
        // advancing the model for a second token requires another page.
        auto reply = request(0, 2, k, true);
        assert(reply.starts_with("HTTP/1.1 200 OK\r\n") && reply.find("HTTP/1.1 ", 1) == std::string::npos);
        auto error = reply.find("data: {\"error\"");
        assert(error != std::string::npos && reply.find("\n\n", error) == reply.size() - 2);
        assert(parse_json(reply.substr(error + 6)).at("error").at("message").is_string());
        assert(reply.find("[DONE]") == std::string::npos && reply.find("\"usage\"") == std::string::npos);
        auto retry = request(0, 1, k, false);
        assert(retry.starts_with("HTTP/1.1 200 OK\r\n"));
        auto usage = parse_json(retry.substr(retry.find("\r\n\r\n") + 4)).at("usage");
        assert(usage.at("prompt_tokens").as_int() == capacity && usage.at("completion_tokens").as_int() == 1);
    }
    // A successful resident prefix followed by a failed tail must be
    // invalidated. Also exercise failure of the checkpoint prefill itself.
    st.cfg.reuse_prefix = true;
    unavailable(request(1, 1, 0, false));
    unavailable(request(chunk + 1, 1, 0, false));
    puts("PASS [paged HTTP exhaustion, terminal SSE error, sampled retry and page release]");

    // One request fills the entire shared pool. Reserve the primary while
    // the secondary uses those pages, then retry from the primary's host copy.
    Qwen4Model other;
    assert(other.init(weights, capacity + 64, chunk, KvCacheMode::WHT4, false, false, &pages));
    ServerState primary{model, tokenizer, nullptr, st.cfg, {1}};
    ServerState secondary{other, tokenizer, nullptr, st.cfg, {1}};
    // The two profiles share all pages, but never a host prefix or a batch.
    // Even a single worker in each profile must return its pages immediately.
    {
        primary.cfg.model_name = "stock";
        secondary.cfg.model_name = "peer";
        Workers stock{primary, {}, true}, peer{secondary, {}, true};
        auto route = [&](std::string field) {
            int fd[2];
            assert(socketpair(AF_UNIX, SOCK_STREAM, 0, fd) == 0);
            handle_chat_completions(fd[0], stock, "{" + field +
                R"("messages":[{"role":"user","content":)" + engines::json_escape(text) +
                R"(}],"temperature":0,"reasoning_effort":"off","max_tokens":1})", &peer);
            close(fd[0]);
            auto reply = drain(fd[1]);
            assert(int(pages.free_blocks.size()) == pages.total_blocks);
            return reply;
        };
        for (auto field : {"", "\"model\":null,", "\"model\":3,", "\"model\":\"wrong\","})
            assert(route(field).starts_with("HTTP/1.1 400 "));
        assert(stock.prefix_pool.empty() && peer.prefix_pool.empty());
        auto hit = [&](const std::string& name, int cached) {
            auto response = route("\"model\":" + engines::json_escape(name) + ",");
            assert(response.starts_with("HTTP/1.1 200 "));
            auto body = parse_json(response.substr(response.find("\r\n\r\n") + 4));
            assert(body.at("model").str_val == name);
            assert(body.at("usage").at("prompt_tokens_details").at("cached_tokens").as_int() == cached);
            return body.at("id").str_val;
        };
        auto first = hit("stock", 0);
        assert(!stock.prefix_pool.empty() && peer.prefix_pool.empty());
        auto second = hit("peer", 0);
        assert(first != second && !peer.prefix_pool.empty());
        hit("stock", capacity - chunk);
        hit("peer", capacity - chunk);
        puts("PASS [strict peer routing, disjoint prefix caches, shared page release, unique IDs]");
    }
    secondary.cfg = primary.cfg;
    Workers shared{primary, {&secondary}};
    auto success = [&](int cached, char fill = 'q') {
        auto reply = dispatch(shared, 0, 1, 0, false, fill);
        assert(reply.starts_with("HTTP/1.1 200 OK\r\n"));
        auto response = parse_json(reply.substr(reply.find("\r\n\r\n") + 4));
        const auto& usage = response.at("usage");
        assert(usage.at("prompt_tokens").as_int() == capacity && usage.at("completion_tokens").as_int() == 1);
        assert(usage.at("prompt_tokens_details").at("cached_tokens").as_int() == cached);
        return engines::json_serialize(response.at("choices"));
    };
    const auto cold = success(0);
    const int aligned = capacity - chunk;  // Keep the final chunk for logits.
    auto saved = best_host_prefix(shared, prompt, 0);
    assert(saved && saved->snap.cur_pos == aligned && int(saved->tokens.size()) == aligned);
    {
        RequestMetrics metrics;
        WorkerLease reserve(shared, metrics, true);
        // Secondary worker now shares the host prefix pool even while primary is busy!
        assert(success(aligned) == cold);
    }
    unavailable(dispatch(shared, 0, 2, 0, false));  // Failed append after restore also releases all pages.
    assert(success(aligned) == cold);
    puts("PASS [oversubscribed paged workers, shared host prefix on secondary, idle page release]");

    // Three equally sized keys. Touch q before adding s, so r must go first.
    const size_t bytes = model.snapshot_bytes(aligned);
    auto check_pool = [&](size_t count) {
        assert(shared.prefix_pool.size() == count && shared.prefix_pool_bytes == count * bytes);
        for (const auto& slot : shared.prefix_pool)
            assert(slot->snap.total_bytes() == bytes && slot->snap.cur_pos == aligned);
    };
    primary.cfg.prefix_cache_slots = 2;
    check_pool(1);
    const auto other_reply = success(0, 'r');
    check_pool(2);
    assert(success(aligned) == cold);
    success(0, 's');
    check_pool(2);
    assert(best_host_prefix(shared, prompt, 0));
    assert(!best_host_prefix(shared, encode(std::string(text.size(), 'r')), 0));

    constexpr size_t mib = 1024 * 1024;
    primary.cfg.prefix_cache_max_mb = (bytes + mib - 1) / mib;
    assert(primary.cfg.prefix_cache_max_mb * mib < 2 * bytes);
    assert(success(0, 'r') == other_reply);
    check_pool(1);
    assert(success(aligned, 'r') == other_reply);
    check_pool(1);
    puts("PASS [host prefix LRU, slot limit and byte accounting]");
}

static void check_chunk_replay(Workers& pool) {
    auto& a = pool.primary.model;
    auto& b = pool.worker_at(1).model;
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
        RequestMetrics metrics;
        WorkerLease lease(pool, metrics, false, &y);
        assert(&lease.state().model == &b);
        warm(b, y);
    }
    for (int i : {0, 1}) {
        auto& m = i ? b : a;
        auto original = i ? y : x;
        auto longer = original;
        longer.insert(longer.end(), 35, 303);
        RequestMetrics metrics;
        WorkerLease lease(pool, metrics, false, &longer);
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

static void check_multimodal_rejection(const ModelWeights& weights) {
    // Exercise sparse selection past the 2048-token budget. Use the actual
    // image layout with stand-in embeddings from the small synthetic vocab.
    constexpr int block = ModelConfig::IDX_COMPRESS_RATIO;
    constexpr int start = ModelConfig::IDX_BUDGET_TOKENS + block;
    std::vector<PreprocessedImage> images(1);
    images[0].rows = 4;
    images[0].cols = 8;
    std::vector<int32_t> prompt(start, 301);
    prompt[0] = VisionConfig::START;
    std::fill_n(prompt.begin() + 1, images[0].num_tokens(), VisionConfig::PAD);
    prompt[1 + images[0].num_tokens()] = VisionConfig::END;
    std::unordered_map<uint64_t, int32_t> cache_ids;
    ImageTokenLayout layout;
    layout.layout(prompt.data(), start, 0, block, &images, cache_ids);
    const int delta = layout.next_position - start;
    assert(delta == -24);
    std::fill_n(prompt.begin(), images[0].num_tokens() + 2, 302);

    Qwen4Model model;
    assert(model.init(weights, 2112, 64, KvCacheMode::WHT4));
    const auto& state = model.state();
    assert(state.num_full == 1);
    const int32_t first = model.forward_multimodal(prompt.data(), start, layout.positions.data(),
                                                   nullptr, nullptr, nullptr, delta);
    Qwen4StateSnapshot prefix;
    assert(first >= 0 && model.capture_state_snapshot(prefix) && prefix.rope_delta == delta);
    // Only the live tail is defined until all four rows form a compressed key.
    auto keys = [&](int n) {
        constexpr int width = ModelConfig::IDX_HEAD_DIM;
        auto* src = n < block ? state.idx_tail_k : state.idx_compressed_k + start / block * width;
        std::vector<uint16_t> bits((n < block ? n : 1) * width);
        assert(cudaMemcpy(bits.data(), src, bits.size() * sizeof(uint16_t),
                          cudaMemcpyDeviceToHost) == cudaSuccess);
        return bits;
    };
    std::vector<int32_t> serial{first};
    std::vector<std::vector<uint16_t>> reference;
    for (int n = 1; n <= block; ++n) {
        serial.push_back(model.forward_tokens(&serial.back(), 1));
        reference.push_back(keys(n));
    }

    bool exact = true;
    for (int n = 1; n <= block; ++n) {
        assert(model.restore_state_snapshot(prefix));
        std::vector<int32_t> drafts(serial.begin() + 1, serial.end());
        drafts[n - 1] ^= 1;  // force rejection after consuming n target inputs
        auto got = model.verify_draft_tokens_greedy(first, drafts);
        assert(int(got.size()) == n && std::equal(got.begin(), got.end(), serial.begin() + 1));
        assert(state.cur_pos == start + n);
        if (n < block) {
            int3 pos[block];
            assert(cudaMemcpy(pos, state.idx_tail_pos, n * sizeof(int3), cudaMemcpyDeviceToHost) == cudaSuccess);
            assert(keys(n) == reference[n - 1]);
            for (int j = 0; j < n; ++j) {
                const int expected = layout.next_position + j;
                if (pos[j].x != expected || pos[j].y != expected || pos[j].z != expected) {
                    std::fprintf(stderr, "QSA replay n=%d tail[%d]=(%d,%d,%d) expected %d\n",
                                 n, j, pos[j].x, pos[j].y, pos[j].z, expected);
                    exact = false;
                }
            }
            for (int j = n; j < block; ++j) model.forward_tokens(&serial[j], 1);
        }
        if (keys(block) != reference.back()) {
            std::fprintf(stderr, "QSA compressed key differs from serial decode after replay n=%d\n", n);
            exact = false;
        }
    }
    assert(exact);
    puts("PASS [QSA rejection after image layout, M-RoPE tail positions and compressed keys EXACT]");
}

namespace qwen4 {
struct VerifierTest {
    static void check_failures(Qwen4Model& m) {
        constexpr uint64_t initial = 301;
        const auto sp = chat_sampling_defaults(true);
        auto step = [&](uint64_t& seed) {
            return m.verify_draft_tokens_sampled(307, {309, 311}, sp, {307}, seed);
        };
        // Reject one CUDA copy at each stage, without launching a kernel
        // with invalid memory. Like a failed request, reset before reuse.
        auto reject = [&](auto& destination) {
            m.reset_state();
            uint64_t seed = initial;
            auto* saved = std::exchange(destination, nullptr);
            auto ids = step(seed);
            destination = saved;
            assert(ids.empty() && seed == initial && m.state_.cur_pos == 0);
            assert(m.ple_ctx_host_[0] == ModelConfig::EOS_TOKEN_ID &&
                   m.ple_ctx_host_[1] == ModelConfig::EOS_TOKEN_ID);
            assert(cudaGetLastError() == cudaSuccess && cudaStreamQuery(m.stream_) == cudaSuccess);
        };
        auto retry = [&] {
            m.reset_state();
            uint64_t seed = initial;
            auto ids = step(seed);
            assert(!ids.empty() && seed != initial && m.state_.cur_pos == int(ids.size()));
            return std::make_pair(ids, seed);
        };
        reject(m.d_ple_conv_bak_);  // first graph capture
        const auto expected = retry();
        reject(m.h_sample_buf_);    // pinned candidate readback
        assert(retry() == expected);
        reject(m.state_.last_hc_hidden);  // commit after sampling
        assert(retry() == expected);
        puts("PASS [verifier capture, readback and commit failures, seeded retry EXACT]");
    }
};
}  // namespace qwen4

static void check_sampled_verification(Qwen4Model& model) {
    const std::vector<int32_t> prompt{301, 379, 812, 912, 458, 390};
    model.reset_state();
    auto first = model.forward_tokens(prompt.data(), prompt.size());
    model.remember_prompt(prompt, first);
    // Reuse the same verify graph across sampling settings. A rejection
    // must discard the speculative penalty mask and unused random draws.
    std::vector<SamplingParams> presets{chat_sampling_defaults(true), chat_sampling_defaults(false)};
    for (int k : {1, 64, 256, 300}) {
        SamplingParams sp;
        sp.temperature = k == 1 ? 0.0f : 0.95f;
        sp.top_k = k;
        sp.presence_penalty = 0.75f;
        sp.repetition_penalty = 1.1f;
        presets.push_back(sp);
    }
    for (const auto& sp : presets) {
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

static void check_admission() {
    AdmissionGate gate(2);
    auto first = gate.try_acquire();
    assert(first);
    {
        auto second = gate.try_acquire();
        assert(second);
        auto held = std::move(*second);
        second.reset();
        assert(!gate.try_acquire());
        int fd[2];
        assert(socketpair(AF_UNIX, SOCK_STREAM, 0, fd) == 0);
        assert(!admit_client(fd[0], gate));
        const auto reply = drain(fd[1]);
        assert(reply.starts_with("HTTP/1.1 429 Too Many Requests\r\n"));
        assert(reply.find("Content-Type: application/json") != std::string::npos);
        assert(parse_json(reply.substr(reply.find("\r\n\r\n") + 4)).get("error"));
    }
    auto replacement = gate.try_acquire();
    assert(replacement && !gate.try_acquire());
}

static void check_metrics(Workers& pool) {
    RequestMetrics immediate, queued;
    std::optional<WorkerLease> held;
    held.emplace(pool, immediate, true);
    assert(immediate.queue_ms == 0 && immediate.waiting == 0 && !immediate.ttft_ms);
    auto waiter = std::async(std::launch::async, [&] {
        WorkerLease lease(pool, queued, true);
    });
    // Observe the blocked waiter under the pool lock before releasing the worker.
    for (;;) {
        {
            std::lock_guard lock(pool.mutex);
            if (pool.waiting == 1) break;
        }
        std::this_thread::yield();
    }
    held.reset();
    waiter.get();
    assert(pool.waiting == 0 && queued.waiting == 1 && queued.queue_ms > 0);
    assert(!queued.ttft_ms);
    queued.first_token(queued.start + 7ms);
    queued.first_token(queued.start + 12ms);
    assert(queued.ttft_ms == 7.0);
}

static void check_loop_tail_analysis(const Tokenizer& tokenizer) {
    auto mk_call = [](const std::string& cmd, const std::string& think = "") {
        ChatMessage m;
        m.role = "assistant";
        m.reasoning_content = think;
        m.tool_calls.push_back({"call_1", "bash", std::string("{\"command\":\"") + cmd + "\"}"});
        return m;
    };
    ChatMessage user{"user", "continue"};
    ChatMessage tool{"tool", "FileNotFoundError"};

    // Model-switch case: prior assistant turn had empty thinking before a user "continue".
    {
        std::vector<ChatMessage> msgs = {mk_call("ls", ""), tool, user};
        auto tail = analyze_conversation_tail(msgs);
        assert(tail.last_assistant_empty_think);
        assert(tail.repeat_streak == 0 && tail.repeated_assistant == nullptr);
    }
    // Non-empty thinking clears empty-think flag.
    {
        std::vector<ChatMessage> msgs = {mk_call("ls", "Checking files."), tool, user};
        auto tail = analyze_conversation_tail(msgs);
        assert(!tail.last_assistant_empty_think);
        assert(tail.repeat_streak == 0);
    }
    // Cross-turn identical tool-call loop separated by tool results.
    {
        std::vector<ChatMessage> msgs = {
            user,
            mk_call("cd /tmp && cat a.html", ""), tool,
            mk_call("cd /tmp && cat b.html", ""), tool,
            mk_call("cd /tmp && cat b.html", ""), tool,
            mk_call("cd /tmp && cat b.html", ""), tool,
        };
        auto tail = analyze_conversation_tail(msgs);
        assert(tail.last_assistant_empty_think);
        assert(tail.repeat_streak == 3);
        assert(tail.repeated_assistant == &msgs[7]);
        size_t ban_pos = std::string::npos;
        auto body = encode_repeated_body(tokenizer, *tail.repeated_assistant, ban_pos);
        assert(ban_pos != std::string::npos && ban_pos < body.size());
        assert(body[ban_pos] < ModelConfig::EOS_TOKEN_ID);
    }
    // Intervening user turn resets repeat_streak.
    {
        std::vector<ChatMessage> msgs = {
            mk_call("cd /tmp && cat b.html", ""), tool,
            user,
            mk_call("cd /tmp && cat b.html", ""), tool,
        };
        auto tail = analyze_conversation_tail(msgs);
        assert(tail.repeat_streak == 1 && tail.repeated_assistant == nullptr);
    }
    puts("PASS [conversation tail empty-think & cross-turn repeat analysis]");
}

int main() {
    alarm(60);
    check_admission();
    ModelWeights weights;
    assert(weights.init_synthetic(4, 16, 4096, 64, false));
    check_multimodal_rejection(weights);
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
    check_loop_tail_analysis(tokenizer);
    check_paged_requests(weights, tokenizer);
    ServerConfig cfg;
    cfg.default_mtp_steps = 0;
    cfg.reuse_prefix = true;
    cfg.prefix_cache_slots = 2;
    ServerState primary{a, tokenizer, nullptr, cfg, {1}};
    ServerState secondary{b, tokenizer, nullptr, cfg, {1}};
    Workers pool{primary, {&secondary}};
    check_metrics(pool);
    VerifierTest::check_failures(a);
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
    assert(!pool.prefix_pool.empty());
    for (const auto& slot : pool.prefix_pool) {
        assert(slot->tokens.size() == static_cast<size_t>(slot->snap.cur_pos));
        assert(slot->tokens.size() % a.prefill_chunk_size() == 0);
    }
    puts("PASS [two stalled streams, independent short completion, overflow cancellation, cache length]");
    check_half_close(pool);
}
