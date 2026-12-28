// A retired slot may be reused by a different request. A matched but
// unconsumed suffix must never leak into the state saved under its key.
#include "model.hpp"
#include "cache_lifetime.hpp"
#include "penalty_history.hpp"
#include "../../common/test_verifier.hpp"

#include <array>
#include <bit>
#include <cstring>
#include <numeric>
#include <limits>
#include <stdexcept>

namespace qwen {
using verifier_test::Tokens;
using verifier_test::require;

struct VerifierTest {
    static void admission() {
        QwenEngine m(QwenEngine::Batching::Single);
        Tokens out;
        auto invalid = [&](const GenParams& gp) {
            for (bool concurrent : {false,true}) {
                try {
                    if (concurrent) m.generate_concurrent({}, gp, out);
                    else m.generate({}, gp, out);
                } catch (const std::invalid_argument&) { continue; }
                throw std::runtime_error("Admitted invalid sampling parameters");
            }
        };
        GenParams{}.validate_sampling();
        for (float bad : {std::numeric_limits<float>::quiet_NaN(),
                          std::numeric_limits<float>::infinity(),
                          std::numeric_limits<float>::denorm_min()}) {
            GenParams gp;
            gp.temperature = bad;
            invalid(gp);
            gp.temperature = 0.f;
            gp.repetition_penalty = bad;
            invalid(gp);
        }
        GenParams zero;
        zero.repetition_penalty = 0.f;
        invalid(zero);
        for (int row : {-1, 8}) {
            try { m.top_logprobs(1, row); }
            catch (const std::out_of_range&) { continue; }
            throw std::runtime_error("Read outside the verifier logits");
        }
        try { m.forward_tokens(nullptr, 9, true, true); }
        catch (const std::invalid_argument&) {
            require(m.cur_pos() == 0, "Oversized verifier mutated state");
            std::puts("Qwen sampling and verifier bounds PASS");
            return;
        }
        throw std::runtime_error("Admitted oversized verifier input");
    }

    static void cancelled_admission() {
        // A one-token prompt is deliberately too long for this context.
        // Entering prefill would throw, without requiring model weights.
        QwenEngine m;
        m.max_ctx_ = 1;
        const Tokens prompt{42};
        Tokens output{99};
        auto fail = []() -> bool { throw std::domain_error("admission failed"); };
        auto stats = m.generate_concurrent(prompt, {}, output, nullptr, [] { return false; });
        require(output.empty() && !stats.prompt_tokens && !stats.gen_tokens,
                "Cancelled solo request reached prefill");
        bool caught = false;
        try {
            m.generate_concurrent(prompt, {}, output, nullptr, fail);
        } catch (const std::domain_error&) {
            caught = true;
        }
        require(caught, "Solo admission error not returned to caller");
        m.stop_scheduler();

        // Queue both before starting the scheduler to force direct batch
        // admission. A throwing callback must leave the second runnable.
        m.num_batch_slots_ = 2;
        QwenEngine::ConcurrentReq req[2];
        Tokens outputs[2]{{99}, {99}};
        for (int i = 0; i < 2; ++i) {
            req[i].prompt_tokens = &prompt;
            req[i].out_tokens = &outputs[i];
            m.pending_reqs_.push_back(&req[i]);
            ++m.pending_count_;
        }
        req[0].on_admit = fail;
        req[1].on_admit = [] { return false; };
        m.start_scheduler_if_needed();
        m.stop_scheduler();
        require(req[0].done && req[0].error && outputs[0].empty(), "Batch admission error lost");
        try {
            std::rethrow_exception(req[0].error);
        } catch (const std::domain_error&) {}
        require(req[1].done && !req[1].error && !req[1].stats.prompt_tokens &&
                outputs[1].empty() && m.pending_count_.load() == 0,
                "Cancelled batch request reached prefill or remained queued");
        std::puts("Qwen queued cancellation and admission exceptions PASS");
    }

    static void uniform_endpoint() {
        // With five MTP drafts draw seven decides acceptance of the first.
        // Its 53-bit numerator is 2^53 - 1, which rounded to 1.0f.
        uint64_t state = 6363741353521137ULL;
        const uint32_t expected[] = {
            0x3f60b6f6, 0x3f1a59ad, 0x3e2a6e82, 0x3f541940,
            0x3f53e3df, 0x3e9e8d1f, 0x3f7fffff, 0x3e822e3f,
        };
        for (auto word : expected) {
            const float u = QwenEngine::rand_uniform01(state);
            require(std::bit_cast<uint32_t>(u) == word, "Wrong binary32 sampling draw");
            require(static_cast<double>(u) * 0.5 < 0.5, "Rejected an equal-probability draft");
        }
        require(state == 0x6a92af1489fdb15eULL, "Endpoint changed RNG consumption");
        std::puts("Qwen binary32 uniform endpoint and RNG state EXACT");
    }

    // Exercise every possible match count and boundary, including the
    // bonus, for each batch size. Use distinct tokens to detect an off by one.
    static void boundaries() {
        static_assert(QwenEngine::batch_pages(4096, 2032, 2, true, 0) == 128);
        static_assert(QwenEngine::batch_pages(4096, 2048, 2, true, 0) == 129);
        static_assert(QwenEngine::batch_pages(4096, 58, 3, true, 0) == 5);
        static_assert(QwenEngine::batch_pages(4096, 58, 3, false, 0) == 4);
        static_assert(QwenEngine::batch_pages(4096, 58, 3, true, 6) == 6);
        static_assert(QwenEngine::batch_pages(4096, 1, INT32_MAX, true, 0) == 256);
        const Tokenizer tokenizer{};
        int cases = 0;
        for (int batch : {2, 3, 4}) {
            const int depth = QwenEngine::batch_spec_k_for_b(batch);
            const int end = 128 - (depth + 1);
            require(!QwenEngine::batch_full_splits(4096, end, depth + 1) &&
                    QwenEngine::batch_full_splits(4096, end + 1, depth + 1) &&
                    QwenEngine::batch_full_splits(63, 1, depth + 1), "Wrong attention bucket");
            for (int matches = 0; matches <= depth; ++matches) {
                for (int cut = 1; cut <= matches + 1; ++cut) {
                    for (bool eos : {false, true}) {
                        Tokens proposed;
                        for (int i = 0; i <= matches; ++i) proposed.push_back(101 + i);
                        if (eos) proposed[cut-1] = Tokenizer::TOK_IM_END;
                        Tokens history{99}, output;
                        int32_t pending = 100;
                        const int rows = QwenEngine::consume_verified_batch(
                            history, pending, proposed.data(), matches, proposed.back(),
                            [&](int32_t t) {
                                output.push_back(t);
                                return eos ? !tokenizer.is_eos(t) : int(output.size()) < cut;
                            });
                        Tokens expected{99, 100};
                        expected.insert(expected.end(), proposed.begin(), proposed.begin() + cut - 1);
                        require(rows == cut && history == expected &&
                                pending == proposed[cut-1] &&
                                output == Tokens(proposed.begin(), proposed.begin() + cut),
                                "Incorrect pending token or checkpoint prefix");
                        ++cases;
                    }
                }
            }
        }
        std::printf("Qwen batch EOS and callback boundaries %d EXACT\n", cases);
    }

    using Pair = std::array<Tokens, 2>;
    template<size_t B> struct Result {
        std::array<Tokens, B> output;
        std::array<GenStats, B> stats;
    };

    // Queue requests up front or from the first emission to test handoff
    // without sleeps, racing callers or a live HTTP server.
    template<size_t B>
    static Result<B> run(QwenEngine& m, const std::array<Tokens, B>& prompts, int depth, int limit,
                         bool cancel, bool thinking = false, const GenParams* settings = nullptr,
                         bool* second_deferred = nullptr, bool enqueue_on_first = false) {
        Result<B> result;
        QwenEngine::ConcurrentReq req[B];
        for (size_t i = 0; i < B; ++i) {
            req[i].prompt_tokens = &prompts[i];
            req[i].out_tokens = &result.output[i];
            auto& params = req[i].params;
            if (settings) params = settings[i];
            params.max_tokens = limit;
            params.mtp_steps = depth;
            params.stop_on_eos = false;
            if (thinking) {
                params.start_in_thinking = true;
                params.reasoning_budget = 2;
            }
            if (i == 0 && cancel)
                req[i].on_piece = [&](int32_t, const std::string&) {
                    return result.output[0].size() < 2;
                };
            if (i == 1 && second_deferred)
                req[i].on_admit = [&] { *second_deferred = req[0].done; return true; };
            if (!enqueue_on_first || i == 0) {
                m.pending_reqs_.push_back(&req[i]);
                ++m.pending_count_;
            }
        }
        if (enqueue_on_first) {
            require(B == 2 && !cancel, "Late admission test requires a pair");
            req[0].on_piece = [&](int32_t, const std::string&) {
                if (result.output[0].size() == 1) {
                    std::lock_guard<std::mutex> lk(m.sched_mu_);
                    m.pending_reqs_.push_back(&req[1]);
                    ++m.pending_count_;
                }
                return true;
            };
        }
        m.start_scheduler_if_needed();
        m.stop_scheduler(); // drains pending and active requests before joining
        for (size_t i = 0; i < B; ++i) {
            if (req[i].error) std::rethrow_exception(req[i].error);
            require(req[i].done && !result.output[i].empty(), "Scheduler did not finish");
            result.stats[i] = req[i].stats;
        }
        return result;
    }

    static void pressure(QwenEngine& m, const Pair& seeds) {
        require(m.max_ctx() == 4096, "Expected exactly 256 KV pages");
        for (int length : {2032, 2048}) {
            Pair prompts, expected;
            GenParams gp;
            gp.max_tokens = 2;
            gp.enable_prefix_cache = false;
            gp.stop_on_eos = false;
            for (int i = 0; i < 2; ++i) {
                for (int j = 0; j < length; ++j)
                    prompts[i].push_back(seeds[i][j % seeds[i].size()]);
                m.generate(prompts[i], gp, expected[i]);
            }
            m.clear_prefix_cache();
            bool deferred = length == 2032;
            const auto result = run(m, prompts, 5, 2, false, false, nullptr, &deferred);
            require(deferred == (length == 2048), "Wrong admission at KV capacity");
            if (deferred)
                require(result.stats[0].draft_proposed >= 5, "Full pool disabled solo MTP");
            require(result.output == expected && result.output[0].size() == 2 &&
                    result.output[1].size() == 2, "Page pressure changed the output");
            m.reset_state();
            require(CacheLifetimeTest::references(m) == 0, "Batch leaked a page under pressure");
            std::printf("Two %d-token prompts, second %s, both outputs EXACT\n",
                        length, deferred ? "queued" : "concurrent");
        }
        m.clear_prefix_cache();
    }

    static void handoff(QwenEngine& m, const Pair& prompts) {
        Pair expected;
        GenParams params[2];
        for (int i = 0; i < 2; ++i) {
            params[i].max_tokens = 6;
            params[i].stop_on_eos = false;
            params[i].enable_prefix_cache = false;
            m.generate(prompts[i], params[i], expected[i]);
        }
        for (bool late : {false, true}) {
            for (bool logs : {false, true}) {
                params[1].return_logprobs = logs;
                bool deferred = !logs;
                const auto result = run(m, prompts, 5, 6, false, false, params, &deferred, late);
                require(deferred == logs, "Wrong FIFO handoff decision");
                require(result.output == expected, "Handoff changed greedy output");
                require(result.stats[0].draft_proposed >= 5, "Waiting peer disabled solo MTP");
                if (logs)
                    require(result.stats[1].logprobs.size() == 6, "Deferred logprobs missing");
            }
        }
        std::puts("Qwen queued and mid-generation MTP handoff EXACT");
    }

    static void toggle(QwenEngine& m, Tokens prompt) {
        m.reset_state();
        m.clear_prefix_cache();
        GenParams p;
        p.max_tokens = 1;
        p.stop_on_eos = false;
        p.mtp_steps = 5;
        Tokens ids;
        m.generate(prompt, p, ids);
        const int saved = static_cast<int>(prompt.size());
        require(ids.size() == 1 && m.mtp_kv_valid_len_ == saved, "No live MTP pair");
        // An ordinary session tip is replaced by a short extension. Keep a
        // valid fallback so that the expected hit is exactly this prefix.
        m.save_prefix_checkpoint(prompt, true, true);
        prompt.push_back((ids[0] + 1) % ModelConfig::VOCAB_SIZE);
        p.mtp_steps = 0;
        const auto target = m.generate(prompt, p, ids);
        require(target.cached_tokens == saved, "Target-only extension missed the live prefix");
        require(m.mtp_kv_valid_len_ < saved, "Target-only extension kept the wrong last pair");
        prompt.push_back(198);
        p.mtp_steps = 5;
        const auto resumed = m.generate(prompt, p, ids);
        require(resumed.cached_tokens == saved, "Reused a stale pair across MTP on/off/on");
        std::puts("MTP on/off/on retained only the valid prefix");
    }

    // A greedy target can mask a bad draft. Compare the exact hidden row
    // used by the draft head, including syncs crossing a 16-token KV page.
    static void mtp_rows(QwenEngine& m, const Tokens& prompt) {
        using Output = QwenEngine::MtpOutput;
        constexpr int width = ModelConfig::HIDDEN_SIZE;
        constexpr int prefix = 47;
        constexpr int count = prefix + QwenEngine::MAX_T_VER + 1;
        require(prompt.size() >= count && m.w_.mtp.loaded, "Need MTP and a 56-token prompt");
        auto check = [](cudaError_t status) {
            if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
        };
        m.clear_prefix_cache();
        m.reset_state();
        m.ensure_blocks_writable(0, count, true);
        check(cudaMemcpyAsync(m.d_tok_ids_, prompt.data(), count * sizeof(int32_t),
                              cudaMemcpyHostToDevice, m.stream_));
        // Stand in for the target with distinct fixed hidden inputs.
        const auto& emb = m.w_.embed_tokens;
        launch_embed_lookup_w8(m.d_tok_ids_, count, emb.packed, emb.scale, m.d_last_hid_, m.stream_);
        m.emit_mtp_forward_ops_slot(0, prefix, m.d_tok_ids_ + 1, m.d_last_hid_, 0);
        for (int rows = 1; rows <= QwenEngine::MAX_T_VER; ++rows) {
            auto run = [&](Output mode) {
                auto* last = m.d_mtp_out_ + (rows - 1) * width;
                std::vector<uint16_t> result(width);
                check(cudaMemsetAsync(last, mode == Output::Hidden ? 0xa5 : 0x5a, width * 2, m.stream_));
                check(cudaMemcpyAsync(m.d_mtp_pos_in_, &prefix, sizeof(int32_t), cudaMemcpyHostToDevice, m.stream_));
                m.emit_mtp_forward_ops(rows, m.d_tok_ids_ + prefix + 1, m.d_last_hid_ + prefix * width,
                                       mode, m.d_mtp_pos_in_, 0);
                check(cudaMemcpyAsync(result.data(), last, width * 2, cudaMemcpyDeviceToHost, m.stream_));
                check(cudaStreamSynchronize(m.stream_));
                return result;
            };
            const auto full = run(Output::Hidden);
            require(full == run(Output::LastHidden), "MTP sync changed the last hidden row");
        }
        m.reset_state();
        std::puts("MTP sync final hidden row vs full forward T=1..8 EXACT");
    }

    struct Snapshot {
        std::vector<uint16_t> conv, hidden;
        std::vector<float> ssm;
    };

    static Snapshot snapshot(QwenEngine& m, const Tokens& key) {
        m.wait_ckpt_inflight();
        require(m.prefix_cache_count() == static_cast<int>(m.prefix_checkpoints_.size()),
                "Published checkpoint count differs after retirement");
        for (const auto& ck : m.prefix_checkpoints_) {
            if (ck.tokens != key) continue;
            Snapshot out;
            out.conv.resize(ModelConfig::NUM_LINEAR * 10240ULL * 3);
            out.hidden.resize(ModelConfig::HIDDEN_SIZE);
            out.ssm.resize(ModelConfig::NUM_LINEAR * 48ULL * 128 * 128);
            std::memcpy(out.conv.data(), ck.conv_host, out.conv.size()*sizeof(uint16_t));
            std::memcpy(out.hidden.data(), ck.last_hid_host, out.hidden.size()*sizeof(uint16_t));
            std::memcpy(out.ssm.data(), ck.ssm_host, out.ssm.size()*sizeof(float));
            return out;
        }
        throw std::runtime_error("Missing retired checkpoint for emitted prefix");
    }

    template<size_t B>
    static void checkpoints(QwenEngine& m, const std::array<Tokens, B>& prompts) {
        constexpr int k = QwenEngine::batch_spec_k_for_b(B);
        require(m.max_batch_slots() >= int(B) && m.weights().mtp.loaded, "Need batch slots and MTP");
        std::array<Tokens, B> expected, continuation;
        std::array<Snapshot, B> reference;
        int clipped = 0;
        for (int depth : {0, k}) {
            m.clear_prefix_cache();
            // Cancel slot 0 after the first decode prediction.
            // All other slots stop at max_tokens.
            const auto first = run(m, prompts, depth, 3, true);
            if (!depth) expected = first.output;
            require(first.output == expected, "Early exit changed the generated tokens");
            auto extended = prompts;
            for (size_t i = 0; i < B; ++i) {
                const auto& ids = first.output[i];
                const auto& stats = first.stats[i];
                require(ids.size() == (i == 0 ? 2 : 3) && stats.cached_tokens == 0, "Wrong early exit");
                auto& key = extended[i];
                key.insert(key.end(), ids.begin(), ids.end() - 1);
                auto state = snapshot(m, key);
                if (!depth) {
                    reference[i] = std::move(state);
                } else {
                    require(stats.draft_proposed == k, "Batched MTP did not run");
                    std::printf("slot %zu accepted %d, returned %zu, saved %zu inputs\n",
                                i, stats.draft_accepted, ids.size(), key.size());
                    require(state.conv == reference[i].conv, "Stale convolution after clipped drafts");
                    require(std::memcmp(state.ssm.data(), reference[i].ssm.data(),
                                        state.ssm.size()*sizeof(float)) == 0, "Stale GDN after clipped drafts");
                    require(state.hidden == reference[i].hidden &&
                            std::any_of(state.hidden.begin(), state.hidden.end(), [](auto x) { return x != 0; }),
                            "Missing or stale last hidden row");
                    require(stats.draft_accepted <= int(ids.size()) - 1, "Counted unused matches");
                    if (stats.draft_accepted == int(ids.size()) - 1) ++clipped;
                }
                key.push_back(ids.back());
            }
            const auto next = run(m, extended, 0, 4, false);
            for (size_t i = 0; i < B; ++i)
                require(next.stats[i].cached_tokens == int(extended[i].size()) - 1,
                        "Continuation missed the retired slot's checkpoint");
            if (!depth) continuation = next.output;
            require(next.output == continuation, "Restored output differs from single-step control");
        }
        require(clipped > 0, "No slot stopped on an accepted draft");
        std::printf("%zu-slot checkpoint bytes and resumed tokens EXACT (%d clipped slots)\n", B, clipped);
    }

    static void exercise(QwenEngine& m, const Pair& prompts) {
        checkpoints(m, prompts);

        m.clear_prefix_cache();
        const auto serial = run(m, prompts, 0, 8, false, true);
        m.clear_prefix_cache();
        const auto spec = run(m, prompts, 5, 8, false, true);
        require(spec.output == serial.output, "Reasoning budget changed the sequence");
        for (const auto& s : spec.stats)
            require(s.draft_proposed >= 5 && s.reasoning_budget_triggered,
                    "Did not exercise reasoning cutoff during batched MTP");
        std::puts("Two-slot reasoning cutoff EXACT");

        // Slot 0 overwrites the solo buffers. An old live key would let a
        // later request reuse these unrelated activations as its prefix.
        m.clear_prefix_cache();
        GenParams solo;
        solo.max_tokens = 1;
        solo.enable_prefix_cache = false;
        Tokens ids;
        m.generate(prompts[0], solo, ids);
        require(m.active_tokens_ == prompts[0], "No live solo prefix");
        run(m, Pair{prompts[1], prompts[0]}, 0, 1, false);
        require(m.cur_pos() == 0 && m.active_tokens_.empty() && m.active_blocks_.empty(),
                "Retired batch left an obsolete solo prefix");
        std::puts("Slot zero released the solo prefix");
    }

    static void sampling(QwenEngine& m, const Pair& prompts) {
        // The old 32K limit could leave an unlisted bit set after reset,
        // suppressing that token in the next request's penalty list.
        Tokens all(ModelConfig::VOCAB_SIZE);
        std::iota(all.begin(), all.end(), 0);
        m.sync_seen_tokens_from_prefix(all);
        require(m.unique_seen_toks_ == all, "Incomplete vocabulary penalty list");
        m.sync_seen_tokens_from_prefix({all.back(), all.back()});
        require(m.unique_seen_toks_ == Tokens{all.back()}, "Leaked token mask after reset");
        m.clear_prefix_cache();
        GenParams params[2];
        Pair expected, plain;
        for (int i = 0; i < 2; ++i) {
            auto& p = params[i];
            p.max_tokens = 6;
            p.temperature = 0.8f;
            p.top_k = 1;
            p.stop_on_eos = false;
            p.enable_prefix_cache = false;
            m.generate(prompts[i], p, plain[i]);
            p.presence_penalty = 50.0f;
            p.repetition_penalty = 1.2f;
            m.generate(prompts[i], p, expected[i]);
        }
        require(plain != expected, "Penalty fixture has no effect");
        m.reset_state();
        // Deliberately leave the other prompt's tokens in the scratch.
        m.sync_seen_tokens_from_prefix(prompts[1]);
        int uploaded = 0;
        m.upload_new_seen_tokens(uploaded);
        require(cudaStreamSynchronize(m.stream_) == cudaSuccess, "Penalty setup failed");
        const auto actual = run(m, prompts, 0, 6, false, false, params);
        require(actual.output == expected, "Batch sampling used another request's penalty list");
        params[1].return_logprobs = true;
        params[1].top_logprobs = 2;
        const auto logs = run(m, prompts, 0, 6, false, false, params);
        require(logs.output == expected && logs.stats[1].logprobs.size() == 6,
                "Queued logprobs missing or changed output");
        std::puts("Batch penalties and queued logprobs EXACT");
    }

    static void widths(QwenEngine& m, std::vector<Tokens> rows) {
        for (auto& row : rows) {
            require(row.size() >= 64, "Need four 64-token prefixes");
            row.resize(64);
        }
        // With 20 pages the old eight-split graph rounded differently
        // from the serial graph. Exercise both sides of the short bucket.
        auto repeated = [](const Tokens& row, int copies) {
            Tokens out;
            while (copies-- > 0) out.insert(out.end(), row.begin(), row.end());
            return out;
        };
        checkpoints(m, Pair{repeated(rows[1], 5), repeated(rows[0], 5)});
        checkpoints(m, std::array<Tokens, 3>{rows[0], rows[1], rows[2]});
        checkpoints(m, std::array<Tokens, 4>{rows[0], repeated(rows[1], 2), rows[2], rows[3]});
    }
};
} // namespace qwen

int main(int argc, char** argv) try {
    qwen::VerifierTest::admission();
    qwen::VerifierTest::cancelled_admission();
    qwen::VerifierTest::uniform_endpoint();
    qwen::VerifierTest::boundaries();
    qwen::CacheLifetimeTest::page_index();
    if (argc == 1) return 0;
    if (argc == 2 && std::strcmp(argv[1], "--bench-pages") == 0) {
        qwen::CacheLifetimeTest::bench_pages();
        return 0;
    }
    verifier_test::require(argc == 3 || argc == 4,
        "Usage: test_batch_retirement [--bench-pages | PACK.qbin panel.i32.txt [bf16|int8|wht4]]");
    const std::string mode = argc == 4 ? argv[3] : "bf16";
    verifier_test::require(mode == "bf16" || mode == "int8" || mode == "wht4", "Unknown KV type");
    const auto kv = mode == "bf16" ? qwen::KvCacheType::BF16 :
                    mode == "int8" ? qwen::KvCacheType::INT8 : qwen::KvCacheType::WHT4;
    auto rows = verifier_test::load_panel(argv[2], qwen::ModelConfig::VOCAB_SIZE);
    qwen::VerifierTest::Pair prompts{rows[1], rows[0]};
    for (auto& p : prompts) {
        verifier_test::require(p.size() >= 64, "Need 64-token prefixes for checkpoints");
        p.resize(64);
    }
    qwen::QwenEngine model;
    verifier_test::require(model.init_from_qbin(argv[1], 4096, true, true, kv, 8, 0.01),
                           "Model load failed");
    if (kv == qwen::KvCacheType::BF16) qwen::CacheLifetimeTest::run(model);
    qwen::VerifierTest::mtp_rows(model, prompts[0]);
    qwen::VerifierTest::exercise(model, prompts);
    qwen::VerifierTest::widths(model, rows);
    qwen::VerifierTest::sampling(model, prompts);
    qwen::VerifierTest::handoff(model, prompts);
    qwen::CacheLifetimeTest::exact_fit(model);
    qwen::VerifierTest::pressure(model, prompts);
    qwen::VerifierTest::toggle(model, prompts[0]);
    qwen::verify_penalty_history(model, rows);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
