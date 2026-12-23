// One shared pack. Compare every forced decision with a standalone decode
// graph, then consume the last answer ID serially to expose stale state.
#include "model.hpp"
#include "../../common/test_verifier.hpp"

#include <array>
#include <bit>
#include <chrono>

namespace qwen4 {
using namespace verifier_test;
using Model = Qwen4Model;
using Panel = std::vector<Tokens>;
constexpr int workers = 4, steps = 32, ctx = 128, chunk = 64;
constexpr int page = ModelConfig::KV_BLOCK_SIZE, vocab = ModelConfig::VOCAB_SIZE;
static_assert(steps == 2 * page && workers <= Model::MAX_BATCH_DECODE);

static void check(cudaError_t error) {
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

struct Observation {
    int32_t id;
    Row logits;
};
// Prefix, 32 answer decisions and one subsequent serial row per worker.
using Trace = std::array<std::array<Observation, steps + 2>, workers>;

struct Comparison {
    std::string label;
    int rows = 0, changed = 0, cells = 0, ids = 0;

    void compare(const Observation& ref, const Observation& got, const std::string& where) {
        ++rows;
        if (ref.id != got.id && ++ids == 1)
            std::fprintf(stderr, "%s first ID drift %s reference=%d actual=%d\n",
                         label.c_str(), where.c_str(), ref.id, got.id);
        require(ref.logits.size() == vocab, "Missing reference row");
        int first = -1, count = 0;
        for (int v = 0; v < vocab; ++v) {
            if (ref.logits[v] != got.logits[v]) {
                if (first < 0) first = v;
                ++count;
            }
        }
        cells += count;
        if (count && ++changed == 1)
            std::fprintf(stderr, "%s first BF16 drift %s token=%d reference=%04x actual=%04x "
                         "changed=%d/%d\n", label.c_str(), where.c_str(), first,
                         unsigned(ref.logits[first]), unsigned(got.logits[first]), count, vocab);
    }

    bool report() const {
        require(rows == workers * (steps + 2), "Incomplete replay");
        std::printf("%s rows=%d ID_drift=%d BF16_drift_rows=%d cells=%d/%d %s\n",
                    label.c_str(), rows, ids, changed, cells, rows * vocab,
                    ids || changed ? "DIFFERENT" : "EXACT");
        return !ids && !changed;
    }
};

struct VerifierTest {
    using Bank = std::array<Model, workers>;
    static void init(Model& m, const ModelWeights& weights, PagedKvPool* pool) {
        require(m.init(weights, ctx, chunk, KvCacheMode::K8V5, true, false, pool),
                "Worker initialization failed");
        require(m.state_.num_full == ModelConfig::NUM_FULL && m.state_.owns_kv == !pool &&
                !m.state_.has_mtp && !m.dflash2_ && !m.fast_verify_, "Wrong worker configuration");
    }

    static Observation read(Model& m, int32_t id, int pos, const std::string& where) {
        check(cudaGetLastError());
        require(m.state_.cur_pos == pos, "Wrong committed position " + where);
        Observation obs{id, Row(vocab)};
        check(cudaMemcpy(obs.logits.data(), m.d_logits_, vocab * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        float best = -INFINITY;
        int winner = -1;
        for (int v = 0; v < vocab; ++v) {
            const float x = std::bit_cast<float>(uint32_t(obs.logits[v]) << 16);
            if (!std::isfinite(x)) throw std::runtime_error("Nonfinite logit " + where);
            if (x > best) {
                winner = v;
                best = x;
            }
        }
        require(id == winner, "Greedy ID disagrees with own logits " + where);
        return obs;
    }

    static Trace reference(const ModelWeights& weights, const Panel& panel) {
        Model m;
        init(m, weights, nullptr);
        Trace expected;
        for (int w = 0; w < workers; ++w) {
            m.reset_state();
            const auto& row = panel[w];
            const int prefix = int(row.size()) - steps - 1;
            int start = 0;
            for (int i = 0; i <= steps + 1; ++i) {
                const int end = prefix + i;
                int32_t id = m.forward_tokens(row.data() + start, end - start);
                expected[w][i] = read(m, id, end, "reference worker=" + std::to_string(w)
                                      + " pos=" + std::to_string(end));
                start = end;
            }
            require(m.decode_graphs_[false][true].exec != nullptr, "Reference decode graph missing");
        }
        return expected;
    }

    // The physical pages and free list must partition the shared pool.
    static bool pages(const Bank& bank, const PagedKvPool& pool) {
        std::vector<bool> seen(pool.total_blocks);
        auto mark = [&](int block) {
            require(block >= 0 && block < pool.total_blocks && !seen[block], "Invalid or shared page");
            seen[block] = true;
        };
        for (int b : pool.free_blocks) mark(b);
        bool scattered = false;
        for (const auto& m : bank) {
            const auto& table = m.h_block_table_;
            require(int(table.size()) == (m.state_.cur_pos + page - 1) / page, "Wrong page count");
            if (table.empty()) continue;
            Tokens device(table.size());
            check(cudaMemcpy(device.data(), m.d_block_table_, device.size() * sizeof(int32_t),
                             cudaMemcpyDeviceToHost));
            require(device == table, "Stale device page table");
            for (size_t i = 0; i < table.size(); ++i) {
                mark(table[i]);
                if (i && table[i] != table[i-1] + 1) scattered = true;
            }
        }
        require(std::count(seen.begin(), seen.end(), true) == pool.total_blocks, "Page leak");
        return scattered;
    }

    static cudaGraphExec_t graph(Model* const* slots, int width) {
        for (const auto& bg : slots[0]->batch_graphs_) {
            if (bg.matches(slots, width)) {
                require(bg.graph && bg.exec, "Invalid batch graph");
                return bg.exec;
            }
        }
        return nullptr;
    }

    static bool run(Bank& bank, PagedKvPool* pool, const Panel& panel,
                    const Trace& expected, int width, Trace& flat) {
        // Reuse each tuple immediately and again after changing order.
        // The first two tuples keep the leader but change its followers.
        constexpr int orders[4][workers] = {{0,1,2,3}, {0,2,3,1}, {1,0,3,2}, {2,0,1,3}};
        const auto label = std::string(pool ? "paged" : "static") + " B=" + std::to_string(width);
        Comparison serial{label + " vs static serial"}, paging{label + " vs static batch"};
        int captures = 0, replays = 0, crossings = 0;
        for (auto& m : bank) m.reset_state();
        if (pool) pages(bank, *pool);
        for (int step = -1; step <= steps; ++step) {
            const bool batch = width > 1 && step >= 0 && step < steps;
            const int n = batch ? width : 1;
            const auto& order = orders[batch ? (step / 2) % 4 : 0];
            for (int base = 0; base < workers; base += n) {
                Model* slots[workers];
                int32_t input[workers], output[workers];
                for (int lane = 0; lane < n; ++lane) {
                    int w = order[base + lane];
                    slots[lane] = &bank[w];
                    const int pos = bank[w].state_.cur_pos;
                    require(pos >= 0 && pos < int(panel[w].size()), "Invalid replay position");
                    input[lane] = panel[w][pos];
                    if (pool && step >= 0 && step < steps && pos % page == 0) ++crossings;
                }
                if (batch) {
                    const auto prior = graph(slots, n);
                    require(Model::forward_batch_decode(slots, input, n, output), "Batch launch failed");
                    check(cudaGetLastError());
                    const auto exec = graph(slots, n);
                    require(exec && (!prior || exec == prior), "Batch graph missing or recaptured");
                    if (prior) ++replays;
                    else ++captures;
                } else {
                    const auto& row = panel[order[base]];
                    output[0] = step == -1 ? slots[0]->forward_tokens(row.data(), int(row.size()) - steps - 1)
                                           : slots[0]->forward_tokens(input, 1);
                }
                for (int lane = 0; lane < n; ++lane) {
                    const int w = order[base + lane];
                    const int end = int(panel[w].size()) - steps + step;
                    const auto where = "worker=" + std::to_string(w) + " leader=" + std::to_string(order[base])
                        + " lane=" + std::to_string(lane) + " step=" + std::to_string(step)
                        + " pos=" + std::to_string(end - 1) + " input=" + std::to_string(panel[w][end - 1]);
                    auto got = read(bank[w], output[lane], end, where);
                    if (lane) {
                        Row leader(vocab);
                        check(cudaMemcpy(leader.data(), slots[0]->d_logits_ + lane * vocab,
                                         vocab * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                        require(leader == got.logits, "Wrong follower logits " + where);
                    }
                    serial.compare(expected[w][step+1], got, where);
                    if (!pool) flat[w][step+1] = std::move(got);
                    else if (width > 1) paging.compare(flat[w][step+1], got, where);
                }
            }
            if (pool) {
                const bool scattered = pages(bank, *pool);
                if (step == steps - 1) require(scattered, "No fragmented page table exercised");
            }
        }
        if (pool) require(crossings == 2 * workers, "Missing page crossings");
        if (width > 1)
            require(captures == 4 * workers / width && replays == (steps - 4) * workers / width,
                    "Missing captures or replays");
        std::printf("%s batch_captures=%d batch_replays=%d page_crossings=%d\n",
                    label.c_str(), captures, replays, crossings);
        bool ok = serial.report();
        if (pool && width > 1) ok &= paging.report();
        return ok;
    }

    using Snapshot = Qwen4StateSnapshot;
    static void capture(Model& m, Snapshot& s, int pos) {
        require(m.capture_state_snapshot(s) && s.cur_pos == pos, "Snapshot capture failed");
        check(cudaGetLastError());
        const size_t heads = size_t(pos) * ModelConfig::NUM_FULL * ModelConfig::ATTN_KV_HEADS;
        const size_t keys = heads * ModelConfig::ATTN_HEAD_DIM;
        require(s.kv_mode == KvCacheMode::K8V5 && s.k_cache.size() == keys &&
                s.v_cache.size() == keys * 5 / 8 && s.k_scale.size() == heads * sizeof(uint16_t) &&
                s.v_scale.size() == heads * sizeof(uint16_t) && s.total_bytes() == m.snapshot_bytes(pos),
                "Snapshot size does not match logical K8V5 prefix at " + std::to_string(pos));
    }

    static void same(const Snapshot& a, const Snapshot& b, const std::string& where) {
        require(a.k_cache == b.k_cache && a.v_cache == b.v_cache &&
                a.k_scale == b.k_scale && a.v_scale == b.v_scale, "KV or scale drift " + where);
        require(a.cur_pos == b.cur_pos && a.rope_delta == b.rope_delta &&
                a.num_linear == b.num_linear && a.total_full == b.total_full && a.kv_mode == b.kv_mode &&
                a.ple_ctx_host[0] == b.ple_ctx_host[0] && a.ple_ctx_host[1] == b.ple_ctx_host[1] &&
                a.gdn_conv == b.gdn_conv && a.gdn_ssm == b.gdn_ssm && a.ple_conv == b.ple_conv &&
                a.idx_compressed_k == b.idx_compressed_k && a.idx_tail_k == b.idx_tail_k &&
                a.idx_tail_pos == b.idx_tail_pos && a.last_hc_hidden == b.last_hc_hidden &&
                a.draft_rings == b.draft_rings, "Snapshot state drift " + where);
    }

    static void snapshots(Bank& fixed, Bank& paged, PagedKvPool& pool,
                          const Panel& panel, const Trace& expected) {
        // Prefill every worker first, then cross page boundaries independently
        // using T=1 only. Keep the private workers at the saved positions.
        constexpr int extra = 5;
        std::array<int, workers> pos;
        std::array<Tokens, workers> original;
        auto reset = [](Model& m) {
            m.reset_state();
            // Equalize the unwritten partial group's padding. On restore
            // also erase the old completed keys so reuse cannot mask a missed copy.
            const auto& st = m.state_;
            check(cudaMemsetAsync(st.idx_compressed_k, 0, size_t(st.num_full) * st.max_blocks *
                                  ModelConfig::IDX_HEAD_DIM * sizeof(__nv_bfloat16), m.stream_));
        };
        for (auto* bank : {&fixed, &paged}) {
            for (auto& m : *bank) reset(m);
            for (int w = 0; w < workers; ++w) {
                const int prefix = int(panel[w].size()) - steps - 1;
                pos[w] = prefix + extra;
                require((*bank)[w].forward_tokens(panel[w].data(), prefix) == expected[w][0].id,
                        "Snapshot prefill drift");
            }
            for (int i = 1; i <= extra; ++i) for (int w = 0; w < workers; ++w) {
                auto& m = (*bank)[w];
                const int at = pos[w] - extra + i - 1;
                require(m.state_.cur_pos == at && m.forward_tokens(&panel[w][at], 1) == expected[w][i].id,
                        "Snapshot input drift");
            }
        }
        require(pages(paged, pool), "Missing fragmented snapshot");
        int target = -1;
        Snapshot ref, got, saved;
        for (int w = 0; w < workers; ++w) {
            capture(fixed[w], ref, pos[w]);
            capture(paged[w], got, pos[w]);
            same(ref, got, "before restore worker=" + std::to_string(w));
            const auto& table = paged[w].h_block_table_;
            original[w] = table;
            if (target < 0 && table.front() != 0 && pos[w] % page &&
                std::adjacent_find(table.begin(), table.end(), [](int a, int b) { return b != a + 1; })
                    != table.end()) {
                target = w;
                saved = std::move(got);
            }
        }
        require(target >= 0, "Missing off-zero fragmented worker");
        auto& m = paged[target];
        require(m.forward_tokens(&panel[target][pos[target]], 1) == expected[target][extra+1].id,
                "Failed to advance beyond saved prefix");

        // A failed overwrite must leave the previous checkpoint restorable.
        const int last = m.h_block_table_.back();
        m.h_block_table_.pop_back();
        const bool accepted = m.capture_state_snapshot(saved);
        m.h_block_table_.push_back(last);
        require(!accepted, "Captured incomplete page table");
        capture(fixed[target], ref, pos[target]);
        same(ref, saved, "previous snapshot after rejected capture");
        reset(m);

        // The pool is LIFO. Keep the just-released pages occupied so a
        // successful restore cannot read the original bytes by accident.
        const int need = int(original[target].size());
        Tokens held;
        require(pool.allocate_blocks(int(pool.free_blocks.size()) - need + 1, held) &&
                int(held.size()) >= need, "Cannot set up page pressure");
        require(!m.restore_state_snapshot(saved) && m.state_.cur_pos == 0 && m.h_block_table_.empty() &&
                int(pool.free_blocks.size()) == need - 1, "Partial restore at insufficient capacity");
        Tokens spare(held.begin() + need, held.end());
        held.resize(need);
        pool.release_blocks(spare);
        require(m.restore_state_snapshot(saved), "Paged restore failed");
        for (int b : m.h_block_table_)
            require(std::find(original[target].begin(), original[target].end(), b) == original[target].end(),
                    "Restored onto an original page");
        pool.release_blocks(held);
        pages(paged, pool);
        for (int w = 0; w < workers; ++w) {
            const auto where = "after restore worker=" + std::to_string(w);
            require(w == target || paged[w].h_block_table_ == original[w], "Peer pages changed " + where);
            capture(fixed[w], ref, pos[w]);
            capture(paged[w], got, pos[w]);
            same(ref, got, where);
        }
        for (int w = 0; w < workers; ++w) {
            const auto where = "after restore worker=" + std::to_string(w);
            const int32_t id = paged[w].forward_tokens(&panel[w][pos[w]], 1);
            const auto next = read(paged[w], id, pos[w] + 1, where);
            const auto& want = expected[w][extra+1];
            require(next.id == want.id && next.logits == want.logits, "Continuation drift " + where);
        }
        std::puts("K8V5 fragmented snapshots, capacity failure, remap and four serial continuations EXACT");
    }

    // Time the same fresh host allocation and KV page reuse as cache turnover.
    // Keep prefill, reset, comparisons and the continuation outside the timers.
    static void bench_snapshots(const ModelWeights& weights, const Panel& panel, bool dense) {
        using Clock = std::chrono::steady_clock;
        using Millis = std::chrono::duration<double, std::milli>;
        constexpr int capacity = 16384 + page, prefill = 512, repeats = 6;
        Tokens ids;
        while (int(ids.size()) < capacity)
            for (const auto& row : panel) ids.insert(ids.end(), row.begin(), row.end());

        PagedKvPool pool;
        Model m;
        require(pool.init(capacity, ModelConfig::NUM_FULL, KvCacheMode::K8V5) &&
                m.init(weights, capacity, prefill, KvCacheMode::K8V5, true, false, &pool),
                "Snapshot benchmark initialization failed");
        std::printf("Qwen4 paged K8V5 radix ctx=%d chunk=%d dense8=%d greedy no draft\n",
                    capacity, prefill, dense);
        auto runs = [&] {
            const auto& table = m.h_block_table_;
            int count = 0;
            for (size_t i = 0; i < table.size(); ++i)
                if (!i || table[i] != table[i-1] + 1) ++count;
            return count;
        };
        for (int n : {512, 4096, 16384}) {
            m.reset_state();
            require(m.prefill_prefix(ids.data(), n), "Prefix prefill failed");
            check(cudaStreamSynchronize(m.stream_));
            Snapshot ref;
            capture(m, ref, n);
            auto continuation = [&] { return read(m, m.forward_tokens(ids.data() + n, 1), n + 1, "suffix"); };
            const auto expected = continuation();
            m.reset_state();
            require(m.restore_state_snapshot(ref), "Warm restore failed");

            std::array<double, repeats> saves, restores, totals;
            for (int i = 0; i < repeats; ++i) {
                const int save_runs = runs();
                Snapshot fresh;
                auto start = Clock::now();
                const bool saved = m.capture_state_snapshot(fresh);
                saves[i] = Millis(Clock::now() - start).count();
                require(saved, "Timed capture failed");
                same(ref, fresh, "after host restore");

                m.reset_state();
                check(cudaStreamSynchronize(m.stream_));
                start = Clock::now();
                const bool restored = m.restore_state_snapshot(fresh);
                restores[i] = Millis(Clock::now() - start).count();
                require(restored, "Timed restore failed");
                totals[i] = saves[i] + restores[i];
                std::printf("prefix=%d run=%d save_runs=%d restore_runs=%d save_ms=%.3f restore_ms=%.3f\n",
                            n, i + 1, save_runs, runs(), saves[i], restores[i]);
            }
            Snapshot got;
            capture(m, got, n);
            same(ref, got, "after final restore");
            const auto actual = continuation();
            require(actual.id == expected.id && actual.logits == expected.logits,
                    "Snapshot continuation differs from cold prefill");
            unsigned long long digest = 14695981039346656037ULL;
            for (auto value : actual.logits) digest = (digest ^ value) * 1099511628211ULL;
            auto median = [](auto values) {
                std::sort(values.begin(), values.end());
                return (values[repeats / 2 - 1] + values[repeats / 2]) * 0.5;
            };
            std::printf("prefix=%d bytes=%zu median_save_ms=%.3f median_restore_ms=%.3f "
                        "median_sum_ms=%.3f next=%d bf16_digest=%016llx EXACT\n",
                        n, ref.total_bytes(), median(saves), median(restores), median(totals),
                        actual.id, digest);
        }
    }

    static void recycle(const ModelWeights& weights, Bank& bank, PagedKvPool& pool,
                        const Panel& panel, const Trace& expected) {
        Model* slots[] = {&bank[0], &bank[1], &bank[2]};
        int32_t input[3] = {100, 101, 102}, output[3] = {-1, -1, -1};
        for (auto& m : bank) m.reset_state();
        // Releasing a worker should leave consecutive physical pages usable
        // in a single copy, including after several different-sized requests.
        Tokens released;
        require(pool.allocate_blocks(pool.total_blocks, released), "Leaked pages before recycle");
        std::rotate(released.begin(), released.begin() + 1, released.end());
        for (int count : {pool.total_blocks, 5, 9, pool.total_blocks}) {
            pool.release_blocks(released);
            require(pool.allocate_blocks(count, released), "Could not reuse released pages");
            for (int i = 0; i < count; ++i)
                require(released[i] == i, "Lost contiguous pages on reuse");
        }
        pool.release_blocks(released);
        // A failure at the last follower must not advance any participant.
        Tokens held;
        require(pool.allocate_blocks(pool.total_blocks - 2, held), "Could not reserve guard pages");
        require(!Model::forward_batch_decode(slots, input, 3, output), "Accepted oversized batch");
        for (int i = 0; i < 3; ++i) {
            require(bank[i].state_.cur_pos == 0 && output[i] == -1, "Partial batch result");
            bank[i].reset_state();
        }
        pool.release_blocks(held);
        pages(bank, pool);
        // A graph captured on the leader must not survive replacement of
        // the follower's allocations, even at the same C++ object address.
        const auto old = graph(slots, 2);
        require(old, "Missing graph before follower replacement");
        init(bank[1], weights, &pool);
        require(!graph(slots, 2), "Stale follower graph");
        for (int i = 0; i < 2; ++i) {
            const int prefix = int(panel[i].size()) - steps - 1;
            require(bank[i].forward_tokens(panel[i].data(), prefix) == expected[i][0].id, "Retry prefill");
            input[i] = panel[i][prefix];
        }
        require(Model::forward_batch_decode(slots, input, 2, output), "Retry failed");
        require(graph(slots, 2) && graph(slots, 2) != old, "Stale graph replayed");
        for (int i = 0; i < 2; ++i) {
            const auto row = read(bank[i], output[i], int(panel[i].size()) - steps, "after replacement");
            require(row.id == expected[i][1].id && row.logits == expected[i][1].logits, "Stale state");
        }
        pages(bank, pool);
        std::puts("K8V5 partial reservation, follower replacement and two retry rows EXACT");
    }

    static bool exercise(const ModelWeights& weights, const Panel& panel, bool test_snapshots) {
        const auto expected = reference(weights, panel);
        PagedKvPool pool;
        require(pool.init(workers * ctx, ModelConfig::NUM_FULL, KvCacheMode::K8V5), "Pool init failed");
        Bank paged, fixed;
        for (auto& m : paged) init(m, weights, &pool);
        for (auto& m : fixed) init(m, weights, nullptr);
        Trace flat;
        bool ok = run(paged, &pool, panel, expected, 1, flat);
        for (int width : {2, 4}) {
            ok &= run(fixed, nullptr, panel, expected, width, flat);
            ok &= run(paged, &pool, panel, expected, width, flat);
        }
        if (test_snapshots) {
            snapshots(fixed, paged, pool, panel, expected);
            recycle(weights, paged, pool, panel, expected);
        }
        for (auto& m : paged) m.reset_state();
        pages(paged, pool);
        check(cudaDeviceSynchronize());
        return ok;
    }
};
} // namespace qwen4

int main(int argc, char** argv) try {
    using namespace qwen4;
    const bool snapshots = argc >= 4 && std::string(argv[argc-1]) == "--snapshots";
    const bool bench = argc >= 4 && std::string(argv[argc-1]) == "--bench-snapshots";
    const int positional = argc - int(snapshots || bench);
    const bool dense = positional == 4;
    require(positional == 3 || (dense && *argv[3] && !std::string(argv[3]).starts_with("--")),
            "Usage: test_paged_replay PACK.qbin PANEL_IDS [dense.w8] [--snapshots|--bench-snapshots]");
    const auto panel = load_panel(argv[2], vocab);
    ModelWeights weights;
    require(weights.load_from_qbin(argv[1], false, dense ? argv[3] : ""), "Weight load failed");
    require(!weights.mtp.loaded && weights.vocab_size == vocab && weights.num_layers == ModelConfig::NUM_LAYERS &&
            std::all_of(weights.layers.begin(), weights.layers.end(), [&](const auto& layer) {
                return layer.attention_w8 == dense && layer.shared_w8 == dense;
            }), "Unexpected pack or overlay");
    if (bench) {
        VerifierTest::bench_snapshots(weights, panel, dense);
        return 0;
    }
    std::printf("Qwen4 K8V5 radix ctx=%d chunk=%d dense8=%d no draft, four forced histories\n",
                ctx, chunk, dense);
    return VerifierTest::exercise(weights, panel, snapshots) ? 0 : 1;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
}
