// Full-model test. Run on an exclusive GPU after make check.
#include "model.hpp"
#include "../../common/test_continuations.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#include <cuda_runtime.h>

namespace inkling {

struct TargetTrace {
    using Logits = InklingModel::Logits;
    using Row = std::vector<int32_t>;
    static constexpr int vocab = InklingConfig::UNPADDED_VOCAB_SIZE;

    static void check(bool ok, const char* msg) {
        if (!ok) throw std::runtime_error(msg);
    }

    // Replay the exact timed greedy history, including an emitted stop ID.
    static void replay(InklingModel& model, Continuations& out, const Row& prompt, const Row& ids) {
        model.reset_sequence();
        check(!prompt.empty() && prompt.size() <= InklingModel::MAX_PREFILL_CHUNK &&
              model.ensure_pages_for_len(int(prompt.size()+ids.size())+16), "Invalid greedy prefix");
        model.forward_target(prompt.data(), int(prompt.size()), 0, Logits::Last);
        std::vector<float> scores(vocab);
        for (size_t i = 0; i < ids.size(); ++i) {
            if (i) model.forward_target(&ids[i-1], 1, int(prompt.size()+i-1), Logits::Last);
            check(cudaMemcpyAsync(scores.data(), model.ws_logits_, vocab * sizeof(float),
                                  cudaMemcpyDeviceToHost, model.stream_) == cudaSuccess &&
                  cudaStreamSynchronize(model.stream_) == cudaSuccess, "Serial readback failed");
            out.scores(scores.data(), vocab, ids[i]);
        }
    }

    // Exercise the real input copies, including graph replays, with the
    // stream deliberately behind the CPU. Observe what the GPU received.
    static bool staging(InklingModel& model) {
        model.reset_sequence();
        check(model.ensure_pages_for_len(2048), "Page allocation failed");
        constexpr int chunk = InklingModel::MAX_PREFILL_CHUNK;
        Row tokens(2*chunk+9);
        for (size_t i = 0; i < tokens.size(); ++i) tokens[i] = 200 + int(i);
        model.forward_target(tokens.data(), 1, 0, Logits::Last);
        check(cudaStreamSynchronize(model.stream_) == cudaSuccess, "Graph warmup failed");
        model.reset_sequence();
        check(model.ensure_pages_for_len(2048), "Page allocation failed");
        int32_t* received = nullptr;
        check(cudaHostAlloc(&received, (tokens.size()+9)*sizeof(int32_t), cudaHostAllocDefault)
              == cudaSuccess, "Host staging allocation failed");
        check(cudaLaunchHostFunc(model.stream_, [](void*) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }, nullptr) == cudaSuccess, "Queue delay failed");
        const auto copy = [&](int32_t* dst, const int32_t* src, int n) {
            check(cudaMemcpyAsync(dst, src, n*sizeof(int32_t), cudaMemcpyDeviceToHost,
                                  model.stream_) == cudaSuccess, "Input readback failed");
        };
        for (int i = 0; i < int(tokens.size());) {
            int n = i < 2*chunk ? chunk : 1;
            model.forward_target(tokens.data()+i, n, i, Logits::Last);
            copy(received+i, model.d_token_ids_, n);
            if (n == 1) copy(received+tokens.size()+i-2*chunk, model.d_step_pos_, 1);
            i += n;
        }
        check(cudaStreamSynchronize(model.stream_) == cudaSuccess, "Asynchronous prefill failed");
        int ids = 0, positions = 0;
        for (size_t i = 0; i < tokens.size(); ++i) ids += received[i] != tokens[i];
        for (int i = 0; i < 9; ++i) positions += received[tokens.size()+i] != 2*chunk+i;
        check(cudaFreeHost(received) == cudaSuccess, "Input readback release failed");
        std::printf("queued inputs wrong IDs=%d/%zu positions=%d/9\n", ids, tokens.size(), positions);
        return !ids && !positions;
    }

    struct Checkpoint {
        std::vector<uint16_t> hidden, kv, taps;
        std::vector<uint32_t> scores;
        bool operator==(const Checkpoint&) const = default;
    };

    static Checkpoint checkpoint(InklingModel& model) {
        // Capture the actual committed history before consuming the pending
        // token. A matching host prefix alone cannot detect a wrong rollback.
        using C = InklingConfig;
        Checkpoint state;
        check(cudaStreamSynchronize(model.stream_) == cudaSuccess, "Commit failed");
        auto save = [](auto& dest, const __nv_bfloat16* src, size_t size) {
            size_t offset = dest.size();
            dest.resize(offset + size);
            check(cudaMemcpy(dest.data() + offset, src, size * sizeof(*src), cudaMemcpyDeviceToHost)
                  == cudaSuccess, "State readback failed");
        };
        constexpr size_t rows = C::NUM_VISITS * 2 * 3;
        save(state.hidden, model.hidden_conv_states_, rows * C::HIDDEN);
        save(state.kv, model.kv_conv_states_, rows * C::KV_DIM);
        if (model.dspark_enabled()) {
            for (auto* tap : model.ws_dflare_taps_) save(state.taps, tap, C::HIDDEN);
        }
        return state;
    }

    static Checkpoint resume(InklingModel& model, Row visible) {
        auto state = checkpoint(model);
        // No reset. The entire prompt except the final token must be cached.
        // Two one-output requests expose the first and second serial rows.
        GenerateParams next;
        next.use_dspark = false;
        next.temperature = 0;
        next.max_tokens = 1;
        next.reasoning_budget = 0;
        next.seed = 42;
        state.scores.resize(2 * vocab);
        std::vector<float> row(vocab);
        for (int i = 0; i < 2; ++i) {
            auto r = model.generate(visible, next);
            check(r.cached_tokens == int(visible.size()) - 1 && model.seq_.tokens == visible &&
                  r.finish_reason != "error" && r.token_ids.size() == 1 && r.completion_tokens == 1 &&
                  r.dspark_draft_tokens == 0, "Serial resume missed the committed prefix");
            check(cudaMemcpy(row.data(), model.ws_logits_, vocab * sizeof(float),
                             cudaMemcpyDeviceToHost) == cudaSuccess, "Resume score readback failed");
            const float* scores = row.data();
            check(std::all_of(scores, scores + vocab, [](float x) { return std::isfinite(x); }) &&
                  std::max_element(scores, scores + vocab) - scores == r.token_ids[0],
                  "Invalid score row after resume");
            std::memcpy(state.scores.data() + i * vocab, scores, vocab * sizeof(float));
            visible.push_back(r.token_ids[0]);
        }
        return state;
    }

    static void prefix_cache(InklingModel& model) {
        constexpr size_t MiB = 1024 * 1024;
        const bool draft = model.dspark_enabled();
        ChatMessage msg;
        msg.role = "user";
        msg.content = "Write a Python function that merges two sorted lists. Return only code.";
        RenderOptions opt;
        opt.reasoning_effort = 0;
        const Row chat = model.tokenizer().render_chat_messages({msg}, nullptr, opt);
        check(!chat.empty() && chat.size() < 64, "Unexpected prefix test template");
        auto prompt = [&](int n, int base) {
            Row ids(n + 1);
            for (int i = 0; i < n; ++i) ids[i] = base + i;
            std::copy(chat.begin(), chat.end(), ids.end() - chat.size());
            return ids;
        };
        auto clear = [&](size_t budget) {
            model.reset_sequence();
            model.saved_sessions_.clear();
            model.host_kv_used_bytes_ = 0;
            model.host_kv_budget_bytes_ = budget * MiB;
        };
        struct Trace {
            Checkpoint state;
            Row ids, proposals;
            int accepted = 0;
            std::string finish;
            double wall_ms = 0;
        };
        auto request = [&](const char* name, const Row& ids, int cached, int limit, int round = 0,
                           uint64_t sample_seed = 0, bool cancel_first = false) {
            GenerateParams gp;
            gp.max_tokens = cancel_first ? 8 : limit;
            gp.temperature = sample_seed ? 4.0f : 0.0f;
            gp.reasoning_budget = 0;
            gp.seed = sample_seed ? sample_seed : 42;
            if (sample_seed) {
                // Every finite softcapped score enters the overflow fallback.
                gp.top_k = 64;
                gp.min_p = 0;
            }
            gp.use_dspark = draft;
            const auto& stats = model.stats();
            auto hits = stats.cached_tokens_total.load();
            auto generated = stats.generated_tokens_total.load();
            auto proposals = stats.dspark_draft_total.load();
            using Clock = std::chrono::steady_clock;
            check(cudaStreamSynchronize(model.stream_) == cudaSuccess, "Prefix setup failed");
            std::vector<float> prefill(limit == 2 ? vocab : 0);
            auto start = Clock::now();
            bool first = true;
            auto r = model.generate(ids, gp, [&](int32_t) {
                // Observe the first row before decode reuses the device logits.
                // The greedy engine itself now transfers only token IDs.
                if (first && limit == 2) {
                    check(cudaMemcpy(prefill.data(), model.ws_logits_, vocab * sizeof(float),
                                     cudaMemcpyDeviceToHost) == cudaSuccess, "Prefill readback failed");
                }
                first = false;
                return !cancel_first;
            });
            check(cudaStreamSynchronize(model.stream_) == cudaSuccess, "Prefix generation failed");
            double wall = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
            std::printf("prefix %s draft=%d round=%d prompt=%d cached=%d expected=%d "
                        "host_bytes=%zu budget_MiB=%zu prefill_ms=%.3f wall_ms=%.3f\n",
                        name, draft, round, r.prompt_tokens, r.cached_tokens, cached,
                        model.host_kv_used_bytes_, model.host_kv_budget_bytes_ / MiB, r.prefill_ms, wall);
            check(r.finish_reason != "error" && r.prompt_tokens == int(ids.size()) &&
                  r.cached_tokens == cached && int(r.token_ids.size()) == limit &&
                  r.completion_tokens == limit && r.dspark_draft_tokens == (draft && limit == 2 ? 7 : 0),
                  "Unexpected prefix hit, completion length or draft count");
            if (cancel_first) check(r.finish_reason == "stop", "Cancellation failed");
            check(stats.requests_active == 0 && stats.cached_tokens_total == hits + cached &&
                  stats.generated_tokens_total == generated + limit &&
                  stats.dspark_draft_total == proposals + r.dspark_draft_tokens &&
                  model.host_kv_used_bytes_ <= model.host_kv_budget_bytes_, "Invalid cache accounting");
            Row committed = ids;
            committed.insert(committed.end(), r.token_ids.begin(), r.token_ids.end() - 1);
            check(model.seq_.tokens == committed, "Wrong committed prefix");

            Trace trace;
            trace.wall_ms = wall;
            trace.ids = r.token_ids;
            if (limit == 1) return trace;  // Leave exactly the prompt in the active cache.
            trace.state = checkpoint(model);
            trace.accepted = r.dspark_accepted_tokens;
            trace.finish = r.finish_reason;
            if (draft) trace.proposals.assign(model.h_spec_pinned_, model.h_spec_pinned_ + 7);
            // The GPU holds one serial row or eight verification rows.
            const int rows = draft ? 8 : 1;
            trace.state.scores.resize((rows + 1) * vocab);
            auto record = [&](int row, const float* scores) {
                check(std::all_of(scores, scores + vocab, [](float x) { return std::isfinite(x); }),
                      "Non-finite prefix score");
                if (!sample_seed && row < limit)
                    check(std::max_element(scores, scores + vocab) - scores == trace.ids[row],
                          "Prefix argmax disagrees with emitted token");
                std::memcpy(trace.state.scores.data() + row * vocab, scores, vocab * sizeof(float));
            };
            record(0, prefill.data());
            constexpr int stride = InklingConfig::VOCAB_SIZE;
            std::vector<float> logits(rows * stride);
            check(cudaMemcpy(logits.data(), model.ws_logits_, rows * stride * sizeof(float),
                             cudaMemcpyDeviceToHost) == cudaSuccess, "Prefix score readback failed");
            for (int i = 0; i < rows; ++i) record(i + 1, logits.data() + i * stride);
            if (round == 0) {
                // These two rows correspond to the same history in both processes.
                unsigned long long bits = 14695981039346656037ull;
                for (int i = 0; i < 2 * vocab; ++i)
                    bits = (bits ^ trace.state.scores[i]) * 1099511628211ull;
                std::printf("prefix %s ids=%d,%d first_two_rows=%016llx\n",
                            name, trace.ids[0], trace.ids[1], bits);
            }
            return trace;
        };
        auto compare = [&](const Trace& ref, const Trace& got) {
            check(ref.ids == got.ids && ref.finish == got.finish, "Prefix completion changed");
            check(ref.proposals == got.proposals && ref.accepted == got.accepted, "Prefix draft changed");
            check(ref.state.hidden == got.state.hidden && ref.state.kv == got.state.kv,
                  "Prefix convolution state changed");
            check(ref.state.taps == got.state.taps, "Prefix DFlare taps changed");
            check(ref.state.scores == got.state.scores, "Prefix score bits changed");
        };

        // Four full chunks wrap the SWA ring. Cold and restored requests have
        // exactly the same one-token final chunk and arithmetic.
        constexpr int chunk = InklingModel::MAX_PREFILL_CHUNK, n = 4 * chunk;
        const Row full_a = prompt(n, 200), full_b = prompt(n, 10000);
        const Row a(full_a.begin(), full_a.end() - 1), b(full_b.begin(), full_b.end() - 1);
        clear(0);
        const auto cold_a = request("cold-A", full_a, 0, 2);
        const auto cold_b = request("cold-B", full_b, 0, 2);
        // Independent control for generate() skipping intermediate LM heads.
        clear(0);
        check(model.ensure_pages_for_len(n), "Control prefill allocation failed");
        for (int pos = 0; pos < n; pos += chunk) {
            model.forward_target(a.data() + pos, chunk, pos, Logits::Last);
            if (draft) model.draft_store_context(chunk, pos);
        }
        model.seq_.tokens = a;
        compare(cold_a, request("all-heads-A", full_a, n, 2));

        clear(512);
        request("save-A", a, 0, 1);
        request("save-B", b, 0, 1);
        check(model.saved_sessions_.size() == 2, "Expected two prompt snapshots");
        for (int round = 1; round <= 4; ++round) {
            // Keep the two original host snapshots. Discard only the extended
            // active sequence, leaving the other request's KV bytes in place.
            if (round > 1) model.reset_sequence();
            compare(cold_a, request("restore-A", full_a, n, 2, round));
            model.reset_sequence();
            compare(cold_b, request("restore-B", full_b, n, 2, round));
        }
        std::printf("prefix long draft=%d rows=%d vocab=%d IDs, scores and state EXACT\n",
                    draft, draft ? 9 : 2, vocab);

        // One 64-token snapshot fits in 16 MiB. Saving B must not evict the
        // matching A before restore. Use a 64+1 split for both control and hit.
        const Row small = prompt(64, 300);
        const Row short_a(small.begin(), small.end() - 1), short_b(b.begin(), b.begin() + 64);
        clear(0);
        request("short-cold-A", short_a, 0, 1);
        const auto control = request("short-active-A", small, 64, 2);
        clear(16);
        request("short-A", short_a, 0, 1);
        request("short-B", short_b, 0, 1);
        check(model.saved_sessions_.size() == 1, "Expected one short snapshot");
        compare(control, request("short-restore-A", small, 64, 2));
        std::printf("prefix 16 MiB A/B/A+1 draft=%d IDs, scores and state EXACT\n", draft);

        auto resumed = [&](const Trace& trace) {
            Row visible = model.seq_.tokens;
            visible.push_back(trace.ids.back());
            return resume(model, std::move(visible));
        };
        auto poison_logits = [&] {
            check(cudaMemsetAsync(model.ws_logits_, 0xff, InklingConfig::VOCAB_SIZE * sizeof(float),
                                  model.stream_) == cudaSuccess, "Could not invalidate old logits");
        };
        // Compare the retry and two later serial rows with a cold sampled
        // request. Open the assistant turn so the first draw can change.
        constexpr uint64_t seed = 0x9e3779b97f4a7c15ULL;
        bool changed = false;
        for (int len : {chunk - 1, chunk, chunk + 1}) {
            Row retry = prompt(len - 3, 800);
            retry.push_back(model.tokenizer().message_model_id());
            retry.push_back(model.tokenizer().content_text_id());
            clear(0);
            const auto cold = request("retry-cold", retry, 0, 2, 0, seed);
            const auto reference = resumed(cold);

            clear(256);
            const auto prime = request("retry-prime", retry, 0, 1, 0, 0, len == chunk);
            changed |= prime.ids[0] != cold.ids[0];
            // Independent payload accounting for these sub-window prompts.
            // DSpark includes the LM row among its four saved taps.
            using C = InklingConfig;
            const size_t padded = (len + 15) / 16 * 16;
            const size_t global = padded * (16 * (C::KV_DIM / 2 + 2 * C::NUM_KV_HEADS)
                                             + (draft ? 2 * C::KV_DIM : 0));
            const size_t local = size_t(len) * (draft ? 84 : 80) * C::KV_DIM * 2;
            const size_t conv = C::NUM_VISITS * 2 * 3 * (C::HIDDEN + C::KV_DIM) * 2;
            const size_t bytes = global + local + conv + (draft ? 4 : 1) * C::HIDDEN * 2;
            check(model.saved_sessions_.size() == 1 && model.host_kv_used_bytes_ == bytes,
                  "Retry snapshot payload charged incorrectly");

            poison_logits();
            const auto active = request("retry-active", retry, len, 2, 0, seed);
            compare(cold, active);
            check(resumed(active) == reference, "Active retry changed resumed rows");
            request("retry-displace", short_b, 0, 1);
            poison_logits();
            const auto host = request("retry-host", retry, len, 2, 0, seed);
            compare(cold, host);
            check(resumed(host) == reference, "Host retry changed resumed rows");
            std::printf("retry draft=%d len=%d bytes=%zu cold_ms=%.3f active_ms=%.3f host_ms=%.3f "
                        "IDs, scores, state and resume EXACT\n", draft, len, bytes,
                        cold.wall_ms, active.wall_ms, host.wall_ms);

            if (len == chunk - 1) {
                // A 64+447 partition is valid for continuation, but is not
                // interchangeable with a fresh 511-token prefill.
                clear(256);
                request("retry-split", Row(retry.begin(), retry.begin() + 64), 0, 1);
                request("retry-extend", retry, 64, 1);
                compare(cold, request("retry-split-miss", retry, 0, 2, 0, seed));
                compare(cold, request("retry-upgraded", retry, len, 2, 0, seed));
            }
            if (!draft && len == chunk) {
                // A budget one byte short of a full retry still admits the
                // original KV payload for an ordinary extension.
                clear(256);
                model.host_kv_budget_bytes_ = bytes - 1;
                request("retry-tight", retry, 0, 1);
                check(model.host_kv_used_bytes_ == bytes - C::HIDDEN * 2,
                      "Tight budget discarded the extension snapshot");
                request("retry-tight-switch", short_b, 0, 1);
                retry.push_back(prime.ids[0]);
                request("retry-tight-extend", retry, len, 1);
            }
            if (len == chunk + 1) {
                clear(0);
                request("retry-aligned", Row(retry.begin(), retry.end() - 1), 0, 1);
                request("retry-tail", retry, chunk, 1);
                poison_logits();
                compare(cold, request("retry-no-host", retry, len, 2, 0, seed));
            }
        }
        check(changed, "Retry did not exercise a different first draw");

        // A generated checkpoint with matching tokens can only be extended.
        clear(64);
        request("retry-decode", prompt(63, 700), 0, 2);
        const Row generated_prompt = model.seq_.tokens;
        request("retry-switch", short_b, 0, 1);
        check(model.saved_sessions_.size() == 1, "Missing generated checkpoint");
        request("retry-generated-miss", generated_prompt, 0, 1);
        check(!model.reuse_prefix(generated_prompt, {123}), "Retry ignored an added image");
    }

    static void sampled(InklingModel& model) {
        ChatMessage msg;
        msg.role = "user";
        msg.content = "Write a Python function that merges two sorted lists. Return only code.";
        RenderOptions opt;
        opt.reasoning_effort = 0;
        const auto prompt = model.tokenizer().render_chat_messages({msg}, nullptr, opt);
        GenerateParams gp;
        gp.max_tokens = 16;
        gp.seed = 42;
        gp.reasoning_budget = 0;
        auto run = [&] {
            model.reset_sequence();
            auto r = model.generate(prompt, gp);
            check(r.finish_reason != "error" && !r.token_ids.empty() &&
                  r.cached_tokens == 0 && (!gp.use_dspark || r.dspark_draft_tokens > 0),
                  "Sample did not exercise the requested path");
            return r.token_ids;
        };
        // With a singleton support the residual and target are deterministic.
        gp.temperature = 0;
        gp.use_dspark = false;
        const Row greedy = run();
        gp.use_dspark = true;
        gp.temperature = 0.6f;
        gp.top_k = 1;
        check(run() == greedy, "DSpark top-k=1 changed greedy output");
        // For larger supports test reproducibility within each sampler.
        // The GPU and CPU consume different random draws.
        for (int k : {32, 0}) {
            gp.top_k = k;
            const Row first = run();
            check(run() == first, "DSpark sampled replay changed at a fixed seed");
            std::printf("Inkling sampled DSpark top_k=%d seed=42 repeated %zu IDs EXACT\n", k, first.size());
        }
    }

    static bool boundaries(InklingModel& model) {
        int failures = !staging(model);
        const int capacity = model.max_model_len_;
        int proposals = 0, accepted = 0, closures = 0, resumed = 0;
        Row stop_at;
        for (int i = 0; i < 17; ++i) {
            const bool reasoning = i >= 9 && i != 15;
            RenderOptions opt;
            opt.reasoning_effort = reasoning ? 1 : 0;
            ChatMessage msg;
            msg.role = "user";
            msg.content = "Write a Python function that merges two sorted lists. Return only code.";
            auto prompt = model.tokenizer().render_chat_messages({msg}, nullptr, opt);
            GenerateParams gp;
            gp.temperature = 0;
            gp.seed = 42;
            gp.max_tokens = i == 0 ? 0 : i >= 9 && i < 15 ? i-6 : 16;
            gp.reasoning_budget = reasoning ? 1 : 0;
            if (i == 15) gp.stop_token_ids = stop_at;
            // Stop at the first injected reasoning marker. The second
            // marker, message_model, can also open the completion.
            if (i == 16) gp.stop_token_ids = {model.tokenizer().end_message_id()};
            int cancel_at = i >= 5 && i <= 8 ? i-3 : -1;
            Checkpoint serial;
            auto run = [&](bool draft) {
                model.reset_sequence();
                model.max_model_len_ = i >= 1 && i <= 4 ? int(prompt.size())+8+i : capacity;
                gp.use_dspark = draft;
                Row out;
                auto r = model.generate(prompt, gp, [&](int32_t id) {
                    out.push_back(id);
                    return int(out.size()) != cancel_at;
                });
                model.max_model_len_ = capacity;
                const size_t committed = model.seq_.tokens.size();
                Row expected;
                if (!out.empty()) {
                    expected = prompt;
                    expected.insert(expected.end(), out.begin(), out.end()-1);
                }
                bool ok = r.finish_reason != "error" && out == r.token_ids && r.cached_tokens == 0 &&
                          r.completion_tokens == int(out.size()) && r.completion_tokens <= gp.max_tokens &&
                          (i == 0 || !out.empty()) && (cancel_at < 0 || int(out.size()) == cancel_at) &&
                          model.seq_.tokens == expected;
                if (i <= 4) ok &= r.finish_reason == "length";
                if (i >= 1 && i <= 4) ok &= r.completion_tokens == 1+i;
                if (cancel_at > 0) ok &= r.finish_reason == "stop";
                if (i == 8 && !draft && !out.empty()) {
                    // Force a stop after at least one verified output using
                    // a real token from the serial cancellation run.
                    auto it = std::find_if(out.rbegin(), out.rend(),
                                           [&](int32_t x) { return x != out.front(); });
                    check(it != out.rend(), "No noninitial stop candidate");
                    stop_at = {*it};
                }
                if (i >= 15)
                    ok &= !gp.stop_token_ids.empty() && out.size() > 1 && r.finish_reason == "stop" &&
                          out.back() == gp.stop_token_ids.front();
                if (reasoning && std::find(out.begin(), out.end(), model.tokenizer().end_message_id())
                                 != out.end()) ++closures;
                proposals += r.dspark_draft_tokens;
                accepted += r.dspark_accepted_tokens;
                if (ok && !out.empty()) {
                    expected.push_back(out.back());
                    auto snapshot = resume(model, expected);
                    expected.pop_back();
                    if (!draft) serial = std::move(snapshot);
                    else {
                        ++resumed;
                        auto same = [&](const char* name, const auto& a, const auto& b) {
                            if (a == b) return;
                            auto m = std::mismatch(a.begin(), a.end(), b.begin(), b.end());
                            std::fprintf(stderr, "case %d %s mismatch at %td\n", i, name, m.first-a.begin());
                            ok = false;
                        };
                        same("hidden conv", serial.hidden, snapshot.hidden);
                        same("KV conv", serial.kv, snapshot.kv);
                        same("DFlare", serial.taps, snapshot.taps);
                        same("resumed logits", serial.scores, snapshot.scores);
                    }
                }
                if (!ok) {
                    std::printf("case %d draft=%d emitted=%zu limit=%d cached prefix=%zu expected=%zu FAIL\n",
                                i, int(draft), out.size(), gp.max_tokens, committed, expected.size());
                    ++failures;
                }
                return r;
            };
            auto ref = run(false);
            auto got = run(true);
            if (ref.token_ids != got.token_ids || ref.finish_reason != got.finish_reason) {
                std::printf("case %d serial=%zu DSpark=%zu FAIL\n", i, ref.token_ids.size(), got.token_ids.size());
                ++failures;
            }
        }
        sampled(model);
        std::printf("Inkling checkpoint pairs=%d resumed rows=%d vocab=%d\n", resumed, 2*resumed, vocab);
        std::printf("Inkling limits, cancellation and reasoning closures=%d accepted=%d/%d failures=%d\n",
                    closures, accepted, proposals, failures);
        return failures == 0 && resumed == 16 && closures > 0 && accepted > 0;
    }

    static bool run(InklingModel& model, const char* input, const char* output) {
        std::ifstream file(input);
        std::vector<Row> rows;
        std::string line;
        while (std::getline(file, line)) {
            std::istringstream stream(line);
            auto& row = rows.emplace_back();
            for (int32_t id; stream >> id;) {
                check(id >= 0 && id < vocab, "Invalid Inkling token");
                row.push_back(id);
            }
            check(stream.eof() && row.size() > 33 && row.size() <= 128, "Bad Inkling panel row");
        }
        check(rows.size() == 4, "Expected four Inkling prompts");
        check(!std::filesystem::exists(output), "Refusing to overwrite Inkling logits");
        std::ofstream out(output, std::ios::binary);
        check(bool(out), "Cannot open logit file");
        struct Mode {
            int width;
            bool graph;
            int changed_rows = 0, changed_picks = 0;
        };
        Mode modes[] = {{1, true}, {8, true}, {1, false}, {8, false}};
        std::vector<float> reference(32 * vocab), logits(8 * InklingConfig::VOCAB_SIZE);
        for (size_t p = 0; p < rows.size(); ++p) {
            const auto& row = rows[p];
            const int start = int(row.size()) - 33;
            // Same prefill, forced tokens and causal positions. Compare every
            // score before argmax, even beyond the first different prediction.
            for (auto& mode : modes) {
                const int width = mode.width;
                model.reset_sequence();
                check(model.ensure_pages_for_len(int(row.size())), "Page allocation failed");
                model.forward_target(row.data(), start, 0, Logits::Last);
                check(cudaStreamSynchronize(model.stream_) == cudaSuccess, "Prefill failed");
                for (int i = 0; i < 32; i += width) {
                    model.forward_target(&row[start+i], width, start+i, width == 8 ? Logits::All : Logits::Last, width == 8,
                                         nullptr, nullptr, mode.graph);
                    if (mode.graph)
                        check(width == 1 ? model.graph_t1_exec_ : model.graph_t8_exec_,
                              "Expected a captured target graph");
                    constexpr int stride = InklingConfig::VOCAB_SIZE;
                    check(cudaMemcpyAsync(logits.data(), model.ws_logits_, width * stride * sizeof(float),
                                      cudaMemcpyDeviceToHost, model.stream_) == cudaSuccess &&
                          cudaStreamSynchronize(model.stream_) == cudaSuccess, "Target scoring failed");
                    for (int j = 0; j < width; ++j) {
                        const float* got = logits.data() + j * stride;
                        float* ref = reference.data() + (i+j) * vocab;
                        check(std::all_of(got, got + vocab, [](float x) { return std::isfinite(x); }),
                              "Non-finite Inkling logits");
                        if (width == 1 && mode.graph) {
                            std::copy_n(got, vocab, ref);
                            out.write(reinterpret_cast<const char*>(ref), vocab * sizeof(float));
                        } else if (std::memcmp(ref, got, vocab * sizeof(float))) {
                            mode.changed_picks += (std::max_element(ref, ref + vocab) - ref !=
                                                   std::max_element(got, got + vocab) - got);
                            if (++mode.changed_rows == 1) {
                                int t = 0;
                                while (!std::memcmp(ref+t, got+t, sizeof(float))) ++t;
                                std::fprintf(stderr, "First mismatch T=%d graph=%d prompt=%zu row=%d pos=%d "
                                             "token=%d serial=%.9g verify=%.9g\n",
                                             width, int(mode.graph), p, i+j, start+i+j, t, ref[t], got[t]);
                            }
                        }
                    }
                }
            }
        }
        out.close();
        check(bool(out), "Inkling logit write failed");
        model.reset_sequence();
        bool ok = true;
        for (auto& mode : modes) {
            if (mode.width == 1 && mode.graph) continue;
            std::printf("Inkling T=1 graph vs T=%d %s %s rows=%d/128 top1=%d/128 vocab=%d\n",
                        mode.width, mode.graph ? "graph" : "eager", mode.changed_rows ? "FAIL" : "EXACT",
                        128-mode.changed_rows, 128-mode.changed_picks, vocab);
            ok &= mode.changed_rows == 0;
        }
        return ok;
    }
};

}  // namespace inkling

int main(int argc, char** argv) try {
    if (argc >= 4 && std::string(argv[3]) == "--prefix-cache") {
        bool draft = argc == 4;
        if (!draft && (argc != 5 || std::string(argv[4]) != "--no-dspark")) return 2;
        inkling::InklingModel model;
        if (!model.init(argv[1], argv[2], 4096, draft, 4096, 512) ||
            model.dspark_enabled() != draft) return 2;
        inkling::TargetTrace::prefix_cache(model);
        return 0;
    }
    std::unique_ptr<Continuations> capture;
    if (argc >= 6 && std::string(argv[argc-2]) == "--continuations") {
        if (std::string(argv[argc-3]) != "--bench") return 2;
        capture = std::make_unique<Continuations>(argv[argc-1], inkling::TargetTrace::vocab);
        argc -= 2;
    }
    const bool limits = argc == 4 && std::string(argv[3]) == "--boundaries";
    if (limits) --argc;
    bool bench = argc >= 4 && std::string(argv[argc-1]) == "--bench";
    if (bench) --argc;
    if (argc != 3 && argc != 5) {
        std::fprintf(stderr, "Usage: test_greedy MODEL.ibin TOKENIZER.json [--boundaries | --prefix-cache [--no-dspark] | [PANEL_IDS OUTPUT.panel] [--bench [--continuations DIR]]]\n");
        return 2;
    }
    inkling::InklingModel model;
    if (!model.init(argv[1], argv[2], 4096, true, 4096, 0) || !model.dspark_enabled()) return 2;
    if (limits) return inkling::TargetTrace::boundaries(model) ? 0 : 1;
    int failures = 0, proposals = 0, accepted = 0;
    if (argc == 5 && !inkling::TargetTrace::run(model, argv[3], argv[4])) ++failures;
    inkling::RenderOptions render;
    render.reasoning_effort = 0;
    std::vector<std::pair<Continuations::Row, Continuations::Row>> histories;
    auto compare = [&](const char* name, const char* text, int limit, int stop_at = -1, int round = 0) {
        inkling::ChatMessage user;
        user.role = "user";
        user.content = text;
        auto prompt = model.tokenizer().render_chat_messages({user}, nullptr, render);
        inkling::GenerateParams gp;
        gp.temperature = 0;
        gp.max_tokens = limit;
        gp.use_dspark = false;
        gp.seed = 42;
        inkling::GenerateResult got;
        if (round % 2) {
            gp.use_dspark = true;
            got = model.generate(prompt, gp);
            gp.use_dspark = false;
        }
        auto ref = model.generate(prompt, gp);
        if (stop_at >= 0) {
            if (stop_at >= int(ref.token_ids.size())) {
                std::fprintf(stderr, "FAIL %s: missing reference stop\n", name);
                ++failures;
                return;
            }
            gp.stop_token_ids = {ref.token_ids[stop_at]};
            ref = model.generate(prompt, gp);
        }
        gp.use_dspark = true;
        if (round % 2 == 0) got = model.generate(prompt, gp);
        proposals += got.dspark_draft_tokens;
        accepted += got.dspark_accepted_tokens;
        bool ok = ref.finish_reason != "error" && !ref.token_ids.empty() &&
                  ref.cached_tokens == 0 && got.cached_tokens == 0 &&
                  ref.token_ids == got.token_ids && ref.finish_reason == got.finish_reason &&
                  got.completion_tokens == ref.completion_tokens && got.completion_tokens <= limit;
        if (stop_at >= 0)
            ok = ok && ref.finish_reason == "stop" && ref.token_ids.back() == gp.stop_token_ids.front();
        std::printf("%s %s greedy=%zu DSpark=%zu accepted=%d/%d finish=%s/%s "
                    "pair=%d plain_ms=%.6f spec_ms=%.6f\n",
                    name, ok ? "EXACT" : "FAIL", ref.token_ids.size(), got.token_ids.size(),
                    got.dspark_accepted_tokens, got.dspark_draft_tokens, ref.finish_reason.c_str(),
                    got.finish_reason.c_str(), round, ref.decode_ms, got.decode_ms);
        if (capture && round && ok) {
            if (round == 1) {
                histories.emplace_back(prompt, ref.token_ids);
                capture->record(name, "prompt", prompt);
            }
            capture->record(name, ("serial" + std::to_string(round)).c_str(), ref.token_ids);
            capture->record(name, ("dspark" + std::to_string(round)).c_str(), got.token_ids);
        }
        if (!ok) {
            auto [a, b] = std::mismatch(ref.token_ids.begin(), ref.token_ids.end(),
                                        got.token_ids.begin(), got.token_ids.end());
            std::fprintf(stderr, "first difference at %td, reference=%d candidate=%d\n",
                         a-ref.token_ids.begin(), a == ref.token_ids.end() ? -1 : *a,
                         b == got.token_ids.end() ? -1 : *b);
            ++failures;
        }
    };
    const char* code = "Write a Python function that merges two sorted lists. Return only code.";
    compare("python", code, 64);
    compare("portuguese", "Explique em português a diferença entre média e mediana.", 49);
    compare("arithmetic", "What is 2 + 2? Answer with just the number.", 24);
    compare("short budget", code, 6);
    compare("stop in block", code, 32, 4);
    if (bench && !failures) {
        for (int round = 1; round <= 5; ++round) {
            compare("python", code, 64, -1, round);
            compare("portuguese", "Explique em português a diferença entre média e mediana.", 64, -1, round);
            compare("arithmetic", "What is 2 + 2? Answer with just the number.", 64, -1, round);
        }
        if (capture && !failures) {
            for (const auto& [prompt, ids] : histories)
                inkling::TargetTrace::replay(model, *capture, prompt, ids);
            capture->finish(64 + 64 + 39);
        }
    }
    if (proposals == 0 || accepted == 0 || proposals == accepted) {
        std::fprintf(stderr, "Expected to exercise proposal, acceptance and rejection\n");
        return 1;
    }
    return failures ? 1 : 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "FAIL %s\n", error.what());
    return 1;
}
