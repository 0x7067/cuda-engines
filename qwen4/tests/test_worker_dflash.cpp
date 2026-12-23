// Reuse the same worker addresses through two DFlash attachments. A stale
// batch graph can produce correct target logits while failing to save taps.
#include "model.hpp"
#include "../../common/test_verifier.hpp"

#include <array>
#include <bit>

namespace qwen4 {
using namespace verifier_test;
using Model = Qwen4Model;
using Panel = std::vector<Tokens>;
using Bytes = std::vector<uint8_t>;
constexpr int ctx = 128, chunk = 64, vocab = ModelConfig::VOCAB_SIZE;
constexpr int forced = 16, sampled = 4, depth = 2, post = 8;

static void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

static int prefix(const Tokens& row) {
    // A one-token prefill would capture the solo graph and preclude attachment.
    return std::max(2, int(row.size()) - 33);
}

struct Observation {
    int32_t id;
    uint64_t rng;
    Row logits;
};

struct Trace {
    std::vector<Observation> rows;
    Bytes after_batch, after_verify;
};

struct Sampler {
    Tokens history;
    SamplingParams params;
    uint64_t rng;
    int lane;

    explicit Sampler(int worker) : rng(301 + 17 * worker), lane(worker) {
        params.temperature = worker ? 0.85f : 1.1f;
        params.presence_penalty = worker ? 0.75f : 0.5f;
        params.repetition_penalty = worker ? 1.1f : 1.05f;
    }

    void consume(Model& m, int32_t input) {
        // Switch between the GPU candidate list and full-vocabulary fallback.
        params.top_k = (history.size() / 2 + lane) % 2 ? 300 : 20;
        history.push_back(input);
        m.mark_sampling_seen(input);
    }
};

struct VerifierTest {
    static void check_uninitialized(DFlash2Drafter& draft) {
        Model m;
        require(!m.attach_dflash2(&draft) && m.capture_id_ == 0 && !m.dflash2() &&
                !m.d_df_taps_, "DFlash admitted an uninitialized target");
        Model* slots[] = {&m};
        int32_t token = 1, next = -1;
        require(!Model::forward_batch_decode(slots, &token, 1, &next) && next == -1,
                "Batch accepted an uninitialized target");
    }

    static void init(Model& m, const ModelWeights& weights, PagedKvPool* pool) {
        require(m.init(weights, ctx, chunk, KvCacheMode::K8V5, true, false, pool) &&
                m.state_.owns_kv == !pool && m.state_.num_full == ModelConfig::NUM_FULL &&
                !m.state_.has_mtp && !m.fast_verify_, "Worker init failed");
        check(cudaGetLastError());
    }

    static Bytes rings(Model& m) {
        Bytes result(m.dflash2_->ring_bytes());
        require(m.dflash2_->snapshot_rings(result.data(), cudaMemcpyDeviceToHost, m.stream_),
                "DFlash ring copy failed");
        check(cudaGetLastError());
        check(cudaStreamSynchronize(m.stream_));
        require(std::any_of(result.begin(), result.end(), [](uint8_t b) { return b != 0; }),
                "Empty DFlash rings");
        return result;
    }

    static Row scores(Model& m, int slot = 0) {
        Row row(vocab);
        check(cudaGetLastError());
        check(cudaMemcpy(row.data(), m.d_logits_ + slot * vocab, row.size() * sizeof(uint16_t),
                         cudaMemcpyDeviceToHost));
        return row;
    }

    static int32_t begin(Model& m, const Tokens& row) {
        m.reset_state();
        m.reset_sampling_seen();
        int32_t id = m.forward_tokens(row.data(), prefix(row));
        require(id >= 0 && id < vocab && m.state_.cur_pos == prefix(row), "Prefill failed");
        return id;
    }

    // One independent, contiguous-KV model supplies all four serial references.
    // It never runs a draft and is freed before allocating the two paged models.
    static std::array<Trace, 4> reference(const ModelWeights& weights, DFlash2Drafter& draft,
                                          const Panel& panel) {
        Model m;
        init(m, weights, nullptr);
        require(m.attach_dflash2(&draft), "Serial attachment failed");
        std::array<Trace, 4> result;
        for (int p = 0; p < 4; ++p) {
            const auto& row = panel[p];
            auto& trace = result[p];
            Sampler sample(p % 2);
            int32_t id = begin(m, row);
            const int steps = p < 2 ? forced : sampled;
            for (int r = 0; r <= steps + (p < 2 ? post : 0); ++r) {
                if (r && p >= 2) {
                    sample.consume(m, id);
                    id = m.forward_token_and_sample(id, sample.params, sample.history, sample.rng);
                } else if (r) {
                    const int32_t token = r <= forced ? row[prefix(row) + r - 1] : id;
                    id = m.forward_tokens(&token, 1);
                }
                require(id >= 0 && id < vocab && m.state_.cur_pos == prefix(row) + r, "Serial step failed");
                auto logits = scores(m);
                float best = -INFINITY;
                int winner = -1;
                for (int v = 0; v < vocab; ++v) {
                    const float x = std::bit_cast<float>(uint32_t(logits[v]) << 16);
                    if (!std::isfinite(x)) throw std::runtime_error("Nonfinite serial logit");
                    if (x > best) { best = x; winner = v; }
                }
                if (p < 2 || !r) require(id == winner, "Serial argmax drift");
                trace.rows.push_back({id, sample.rng, std::move(logits)});
                if (r == steps) trace.after_batch = rings(m);
            }
            if (p < 2) trace.after_verify = rings(m);
        }
        require(result[0].after_batch != result[1].after_batch &&
                result[2].after_batch != result[3].after_batch, "Worker histories must be distinct");
        return result;
    }

    const Panel& panel;
    const std::array<Trace, 4>& ref;
    Model* slots[2];
    int rows = 0, ring_checks = 0, rng_checks = 0;

    cudaGraphExec_t graph() const {
        for (const auto& g : slots[0]->batch_graphs_) {
            if (g.matches(slots, 2)) {
                require(g.graph && g.exec, "Incomplete batch graph");
                return g.exec;
            }
        }
        return nullptr;
    }

    void compare(int p, int row, int32_t id, int slot = 0) {
        const auto& expected = ref[p].rows.at(row);
        auto actual = scores(*slots[p % 2], slot);
        if (expected.logits != actual) {
            const auto [a, b] = std::mismatch(expected.logits.begin(), expected.logits.end(), actual.begin());
            std::fprintf(stderr, "BF16 drift panel=%d row=%d token=%td serial=%04x batch=%04x\n",
                         p, row, a - expected.logits.begin(), unsigned(*a), unsigned(*b));
            throw std::runtime_error("Target logits differ");
        }
        require(id == expected.id, "ID drift panel=" + std::to_string(p) + " row=" + std::to_string(row));
        ++rows;
    }

    void compare_rings(int p, bool after_verify = false) {
        const auto& expected = after_verify ? ref[p].after_verify : ref[p].after_batch;
        auto actual = rings(*slots[p % 2]);
        require(actual.size() == expected.size(), "DFlash ring size changed");
        auto diff = std::mismatch(expected.begin(), expected.end(), actual.begin());
        if (diff.first != expected.end()) {
            std::fprintf(stderr, "Ring drift panel=%d after_verify=%d byte=%td serial=%02x batch=%02x\n",
                         p, int(after_verify), diff.first - expected.begin(),
                         unsigned(*diff.first), unsigned(*diff.second));
            throw std::runtime_error("DFlash rings differ");
        }
        ++ring_checks;
    }

    void run(DFlash2Drafter* draft) {
        // Capture at fixed addresses with zero, one and then both drafters.
        // The last transition changes only the follower's capture key.
        std::array<cudaGraphExec_t, 3> exec{};
        int32_t input[2], output[2];
        for (int stage = 0; stage < 3; ++stage) {
            if (stage) {
                auto& m = *slots[stage - 1];
                m.reset_state();
                const auto before = m.capture_id_;
                require(m.attach_dflash2(&draft[stage - 1]) && before != m.capture_id_,
                        "Attachment did not change worker key");
            }
            require(!graph(), "Stale worker graph still matches");
            for (int w : {0, 1}) compare(w, 0, begin(*slots[w], panel[w]));
            for (int r = 1; r <= (stage == 2 ? forced : 1); ++r) {
                for (int w : {0, 1}) input[w] = panel[w][prefix(panel[w]) + r - 1];
                require(Model::forward_batch_decode(slots, input, 2, output), "Greedy batch failed");
                auto current = graph();
                if (r == 1) {
                    require(current && std::find(exec.begin(), exec.end(), current) == exec.end(),
                            "Expected a fresh graph for the new worker keys");
                    exec[stage] = current;
                }
                require(current == exec[stage], "Unexpected graph recapture");
                for (int w : {0, 1}) {
                    require(slots[w]->state_.cur_pos == prefix(panel[w]) + r, "Batch position drift");
                    compare(w, r, output[w]);
                }
            }
        }
        for (int w : {0, 1}) compare_rings(w);

        int verified[2];
        for (int w : {0, 1}) {
            auto& m = *slots[w];
            auto ids = m.decode_step_dflash2_greedy(output[w], depth);
            verified[w] = int(ids.size());
            const int pos = prefix(panel[w]) + forced;
            require(!ids.empty() && verified[w] <= depth + 1 && m.verify_graphs_[true][depth + 1].exec &&
                    m.state_.cur_pos == pos + verified[w], "Missing DFlash verification");
            for (int j = 0; j < verified[w]; ++j) compare(w, forced + j + 1, ids[j], j);
            // Rejected proposals can leave scratch beyond the committed cursor.
            // Consume the rest of the block serially before comparing all bytes.
            int32_t id = ids.back();
            for (int j = verified[w]; j < post; ++j) {
                id = m.forward_tokens(&id, 1);
                compare(w, forced + j + 1, id);
            }
            require(m.state_.cur_pos == pos + post, "Continuation position drift");
        }
        for (int w : {0, 1}) compare_rings(w, true);

        Sampler sample[]{Sampler(0), Sampler(1)};
        const SamplingParams* params[]{&sample[0].params, &sample[1].params};
        const Tokens* histories[]{&sample[0].history, &sample[1].history};
        uint64_t* seeds[]{&sample[0].rng, &sample[1].rng};
        for (int w : {0, 1}) {
            output[w] = begin(*slots[w], panel[w + 2]);
            compare(w + 2, 0, output[w]);
        }
        for (int r = 1; r <= sampled; ++r) {
            for (int w : {0, 1}) {
                input[w] = output[w];
                sample[w].consume(*slots[w], input[w]);
            }
            require(Model::forward_batch_decode(slots, input, 2, output, params, histories, seeds),
                    "Sampled batch failed");
            require(graph() == exec[2], "Sampling changed the batch graph");
            for (int w : {0, 1}) {
                compare(w + 2, r, output[w]);
                require(*seeds[w] == ref[w + 2].rows[r].rng &&
                        slots[w]->state_.cur_pos == prefix(panel[w + 2]) + r, "Sample RNG or position drift");
                ++rng_checks;
            }
        }
        for (int w : {0, 1}) compare_rings(w + 2);
        check(cudaDeviceSynchronize());
        std::printf("worker_dflash B=2 ctx=%d chunk=%d graphs=3 rekeys=2 forced=%d sampled=%d "
                    "depth=%d verified=%d,%d post=%d bf16_rows=%d vocab=%d rng_checks=%d "
                    "ring_checks=%d ring_bytes=%zu EXACT\n",
                    ctx, chunk, forced, sampled, depth, verified[0], verified[1], post, rows,
                    vocab, rng_checks, ring_checks, draft[0].ring_bytes());
    }
};
} // namespace qwen4

int main(int argc, char** argv) try {
    using namespace qwen4;
    require(argc == 5 && *argv[3] && *argv[4], "Usage: test_worker_dflash PACK.qbin PANEL_IDS DENSE.w8 DF2_DIR");
    auto panel = load_panel(argv[2], vocab);
    ModelWeights weights;
    require(weights.load_from_qbin(argv[1], false, argv[3]) && !weights.mtp.loaded &&
            weights.vocab_size == vocab && weights.num_layers == ModelConfig::NUM_LAYERS &&
            std::all_of(weights.layers.begin(), weights.layers.end(), [](const auto& layer) {
                return layer.attention_w8 && layer.shared_w8;
            }), "Expected full Swift target and dense W8 overlay");
    DFlash2Drafter draft[2];
    require(draft[0].load(argv[4], chunk, true) && draft[0].max_drafts() >= depth &&
            draft[0].config().block_size <= post, "DFlash load failed or unsupported block size");
    VerifierTest::check_uninitialized(draft[0]);
    const auto reference = VerifierTest::reference(weights, draft[0], panel);
    require(draft[1].init_worker(draft[0]), "DFlash worker init failed");
    PagedKvPool pool;
    require(pool.init(2 * ctx, ModelConfig::NUM_FULL, KvCacheMode::K8V5), "Paged pool init failed");
    Model a, b;
    for (auto* m : {&a, &b}) VerifierTest::init(*m, weights, &pool);
    VerifierTest{panel, reference, {&a, &b}}.run(draft);
    return std::fflush(stdout) == 0 && !std::ferror(stdout) ? 0 : 1;
} catch (const std::exception& e) {
    std::fprintf(stderr, "Worker DFlash failed: %s\n", e.what());
    return 1;
}
