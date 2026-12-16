// Forced replay keeps each worker's inputs fixed across serial and batched
// timings. The untimed pass checks every BF16 row against a standalone model.
#include "model.hpp"
#include "../../common/test_verifier.hpp"

#include <array>
#include <bit>
#include <chrono>

namespace qwen4 {
using namespace verifier_test;
using Model = Qwen4Model;
using Clock = std::chrono::steady_clock;
using Panel = std::vector<Tokens>;
constexpr int workers = 8, histories = 4, steps = 32, ctx = 128, chunk = 64;
constexpr int vocab = ModelConfig::VOCAB_SIZE;
static_assert(workers <= Model::MAX_BATCH_DECODE && steps == 2 * ModelConfig::KV_BLOCK_SIZE);
using Ids = std::array<int32_t, workers>;

static void check(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

struct Observation {
    int32_t id;
    Row logits;
};

struct VerifierTest {
    // Row 0 scores the prefix. Rows 1..32 score forced decode inputs. The
    // final input is consumed serially to check the state left by a batch.
    std::array<std::array<Observation, steps + 2>, histories> reference;
    std::array<Ids, steps + 1> inputs;
    const Panel& panel;
    PagedKvPool pool;
    std::array<Model, workers> bank;
    std::array<Model*, workers> slots;
    std::array<cudaGraphExec_t, workers> serial_graph{};
    std::array<cudaGraphExec_t, workers + 1> batch_graph{};

    explicit VerifierTest(const Panel& rows) : panel(rows) {
        require(panel.size() == histories, "Expected four forced histories");
        for (int w = 0; w < workers; ++w) {
            slots[w] = &bank[w];
            const auto& row = panel[w % histories];
            for (int i = 0; i <= steps; ++i) inputs[i][w] = row[prefix(w) + i];
        }
    }

    int prefix(int w) const { return int(panel[w % histories].size()) - steps - 1; }

    static void init(Model& m, const ModelWeights& weights, PagedKvPool* pages) {
        require(m.init(weights, ctx, chunk, KvCacheMode::K8V5, true, false, pages) &&
                m.state_.owns_kv == !pages && m.state_.num_full == ModelConfig::NUM_FULL &&
                !m.state_.has_mtp && !m.dflash2_ && !m.fast_verify_, "Worker initialization failed");
        check(cudaGetLastError());
    }

    static Row scores(Model& m, int expected_pos) {
        check(cudaGetLastError());
        require(m.state_.cur_pos == expected_pos, "Incorrect committed position");
        Row values(vocab);
        check(cudaMemcpy(values.data(), m.d_logits_, values.size() * sizeof(uint16_t),
                         cudaMemcpyDeviceToHost));
        return values;
    }

    void collect_reference(const ModelWeights& weights) {
        // Release this model before allocating the eight paged workers.
        Model serial;
        init(serial, weights, nullptr);
        for (int w = 0; w < histories; ++w) {
            serial.reset_state();
            for (int r = 0; r <= steps + 1; ++r) {
                auto& ref = reference[w][r];
                ref.id = r ? serial.forward_tokens(&inputs[r-1][w], 1)
                           : serial.forward_tokens(panel[w].data(), prefix(w));
                ref.logits = scores(serial, prefix(w) + r);
                float best = -INFINITY;
                int winner = -1;
                for (int v = 0; v < vocab; ++v) {
                    const float x = std::bit_cast<float>(uint32_t(ref.logits[v]) << 16);
                    if (!std::isfinite(x)) throw std::runtime_error("Nonfinite reference logit");
                    if (x > best) {
                        best = x;
                        winner = v;
                    }
                }
                require(winner == ref.id, "Standalone greedy ID disagrees with lowest-index maximum");
            }
        }
        require(serial.decode_graph_exec_, "Missing standalone decode graph");
    }

    void compare(int width, int w, int r, int32_t id, bool logits) {
        const auto& ref = reference[w % histories][r];
        if (id != ref.id) {
            std::fprintf(stderr, "ID drift B=%d worker=%d row=%d reference=%d actual=%d\n",
                         width, w, r, ref.id, id);
            throw std::runtime_error("Greedy IDs differ");
        }
        if (!logits) return;
        const auto actual = scores(bank[w], prefix(w) + r);
        if (actual != ref.logits) {
            auto it = std::mismatch(actual.begin(), actual.end(), ref.logits.begin()).first;
            const int v = int(it - actual.begin());
            std::fprintf(stderr, "BF16 drift B=%d worker=%d row=%d token=%d reference=%04x actual=%04x\n",
                         width, w, r, v, unsigned(ref.logits[v]), unsigned(actual[v]));
            throw std::runtime_error("Logits differ");
        }
    }

    void prefill(int width) {
        for (auto& m : bank) m.reset_state();
        require(pool.free_blocks.size() == size_t(pool.total_blocks), "Leaked KV pages");
        for (int w = 0; w < width; ++w) {
            const int32_t id = bank[w].forward_tokens(panel[w % histories].data(), prefix(w));
            compare(width, w, 0, id, true);
        }
        check(cudaDeviceSynchronize());
    }

    void step(int width, bool batch, const Ids& input, Ids& output) {
        if (batch) {
            if (!Model::forward_batch_decode(slots.data(), input.data(), width, output.data()))
                throw std::runtime_error("Batch decode failed");
        } else {
            for (int w = 0; w < width; ++w)
                output[w] = bank[w].forward_tokens(&input[w], 1);
        }
    }

    void check_graphs(int width, bool batch) {
        auto verify = [](cudaGraphExec_t& saved, cudaGraphExec_t current) {
            require(current && (!saved || saved == current), "Decode graph missing or recaptured");
            saved = current;
        };
        if (!batch) {
            for (int w = 0; w < width; ++w)
                verify(serial_graph[w], bank[w].decode_graph_exec_);
            return;
        }
        for (const auto& g : bank[0].batch_graphs_) {
            if (g.B == width && std::equal(slots.begin(), slots.begin() + width, g.slots)) {
                verify(batch_graph[width], g.exec);
                return;
            }
        }
        throw std::runtime_error("Missing graph for worker tuple");
    }

    void warm(int width, bool batch) {
        prefill(width);
        Ids output{};
        for (int i = 0; i <= steps; ++i) {
            const bool use_batch = batch && i < steps;
            step(width, use_batch, inputs[i], output);
            check_graphs(width, use_batch);
            for (int w = 0; w < width; ++w) compare(width, w, i+1, output[w], true);
        }
        std::printf("batch_parity B=%d batch=%d prefix=%d decode=%d continuation=%d vocab=%d EXACT\n",
                    width, int(batch), width, steps * width, width, vocab);
    }

    void time(int width, int pair, int order) {
        const bool batch = (pair + order) % 2;
        prefill(width);
        check_graphs(width, batch);
        std::array<Ids, steps> outputs{};
        // Both production calls return greedy IDs synchronously. Include
        // ordinary page growth and the final D2H, exclude score copies.
        const auto start = Clock::now();
        for (int i = 0; i < steps; ++i) step(width, batch, inputs[i], outputs[i]);
        const auto stop = Clock::now();
        const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(stop - start).count();
        check(cudaGetLastError());
        check(cudaDeviceSynchronize());
        check_graphs(width, batch);
        for (int i = 0; i < steps; ++i)
            for (int w = 0; w < width; ++w)
                compare(width, w, i+1, outputs[i][w], i+1 == steps);
        require(ns > 0, "Invalid decode timing");
        std::printf("batch_decode B=%d steps=%d pair=%d order=%d batch=%d ns=%lld EXACT\n",
                    width, steps, pair, order, int(batch), static_cast<long long>(ns));
    }

    void run(const ModelWeights& weights) {
        collect_reference(weights);
        require(pool.init(workers * ctx, ModelConfig::NUM_FULL, KvCacheMode::K8V5), "Pool init failed");
        for (auto& m : bank) init(m, weights, &pool);
        warm(workers, false);
        for (int width = 2; width <= workers; ++width) warm(width, true);
        for (int width : {2, 4, 8})
            for (int pair = 1; pair <= 5; ++pair)
                for (int order = 0; order < 2; ++order) time(width, pair, order);
    }
};
} // namespace qwen4

int main(int argc, char** argv) try {
    using namespace qwen4;
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    require(argc == 3 || (argc == 4 && *argv[3]), "Usage: bench_batch_decode PACK.qbin PANEL_IDS [dense.w8]");
    const auto panel = load_panel(argv[2], vocab);
    ModelWeights weights;
    require(weights.load_from_qbin(argv[1], false, argc == 4 ? argv[3] : "") &&
            !weights.mtp.loaded && weights.vocab_size == vocab && weights.num_layers == ModelConfig::NUM_LAYERS &&
            std::all_of(weights.layers.begin(), weights.layers.end(), [&](const auto& layer) {
                return layer.attention_w8 == (argc == 4) && layer.shared_w8 == (argc == 4);
            }), "Unexpected pack or overlay");
    std::printf("Qwen4 paged K8V5 ctx=%d chunk=%d pool_tokens=%d dense8=%d no draft, forced histories\n",
                ctx, chunk, workers * ctx, argc == 4);
    VerifierTest(panel).run(weights);
    return std::fflush(stdout) == 0 && !std::ferror(stdout) ? 0 : 1;
} catch (const std::exception& e) {
    std::fprintf(stderr, "Batch benchmark failed: %s\n", e.what());
    return 1;
}
