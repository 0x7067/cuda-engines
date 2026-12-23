// Teacher-forced Qwen3.8 trace for comparison to CPU controls. Requires
// the exclusive GPU after make check.
#include "model.hpp"
#include "../../common/test_verifier.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace fs = std::filesystem;
using Tokens = std::vector<int32_t>;

static void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

namespace qwen {
// Drive the production graph and compact commit kernels with known
// proposals. No drafter has to get lucky to exercise all eight lengths.
struct VerifierTest {
    QwenEngine& m;
    static constexpr int vocab = ModelConfig::VOCAB_SIZE;
    bool stop(int) const { return false; }  // raw token IDs, EOS disabled

    void begin(const int32_t* ids, int n) {
        m.reset_state();
        if (n) m.forward_tokens(ids, n, false);
        check(m.cur_pos_ == n, "Prefix failed");
    }

    std::vector<float> forward(int32_t id) {
        m.forward_tokens(&id, 1, true);
        check(cudaGetLastError() == cudaSuccess, "Forward failed");
        return m.last_logits();
    }

    Tokens step(const Tokens& input) {
        int width = int(input.size());
        m.ensure_blocks_writable(m.cur_pos_, width, m.w_.mtp.loaded);
        check(cudaMemcpyAsync(m.d_tok_ids_, input.data(), width * sizeof(int32_t),
                              cudaMemcpyHostToDevice, m.stream_) == cudaSuccess &&
              cudaMemcpyAsync(m.d_pos_, &m.cur_pos_, sizeof(int32_t),
                              cudaMemcpyHostToDevice, m.stream_) == cudaSuccess, "Input upload failed");
        if (width == 1) m.run_target_t1_graph();
        else m.run_target_ver_graph(width, true);
        Tokens picks(width);
        check(cudaMemcpyAsync(picks.data(), m.d_argmax_out_, width * sizeof(int32_t),
                              cudaMemcpyDeviceToHost, m.stream_) == cudaSuccess &&
              cudaStreamSynchronize(m.stream_) == cudaSuccess, "Argmax failed");
        int keep = 1;
        while (keep < width && picks[keep-1] == input[keep]) ++keep;
        if (width > 1) {
            launch_conv_commit_compact(m.conv_state_buf_, m.d_conv_raw_in_, keep, m.stream_);
            launch_gdn_commit_compact(m.ssm_state_buf_, m.d_gdn_decay_, m.d_gdn_knorm_,
                                      m.d_gdn_delta_, keep, m.stream_);
        }
        picks.resize(keep);
        m.cur_pos_ += keep;
        return picks;
    }

    verifier_test::Row read(int i) {
        verifier_test::Row row(vocab);
        check(cudaGetLastError() == cudaSuccess &&
              cudaMemcpyAsync(row.data(), m.d_logits_ + i*vocab, vocab * sizeof(uint16_t),
                              cudaMemcpyDeviceToHost, m.stream_) == cudaSuccess &&
              cudaStreamSynchronize(m.stream_) == cudaSuccess, "Failed to read verifier row");
        return row;
    }
};
}  // namespace qwen

// Independent free-running greedy control. Feed the winning ID back
// through the one-token graph, never a forced answer or draft token.
static void capture_greedy(qwen::VerifierTest& driver, const std::vector<Tokens>& rows,
                           const fs::path& root) {
    auto path = root / "serial.greedy";
    check(!fs::exists(path) && !fs::is_symlink(path), "Refusing to overwrite greedy rows");
    std::ofstream out(path, std::ios::binary);
    check(bool(out), "Could not create greedy control");
    for (const auto& row : rows) {
        driver.m.reset_state();
        driver.m.forward_tokens(row.data(), int(row.size()) - 32, true);
        int32_t previous = -1;
        for (int j = 0; j < 64; ++j) {
            const int32_t gpu_id = j ? driver.step({previous}).at(0) : -1;
            auto logits = driver.m.last_logits();
            check(logits.size() == driver.vocab &&
                  std::all_of(logits.begin(), logits.end(), [](float x){ return std::isfinite(x); }),
                  "Bad greedy logits");
            previous = int32_t(std::max_element(logits.begin(), logits.end()) - logits.begin());
            check(!j || previous == gpu_id, "GPU disagrees with greedy replay");
            out.write(reinterpret_cast<const char*>(logits.data()), logits.size() * sizeof(float));
        }
    }
    out.close();
    check(bool(out), "Greedy control write failed");
}

static void compare_greedy(qwen::QwenEngine& model, const std::vector<Tokens>& rows) {
    // Keep the weights, KV precision, prompts and process fixed. Warm each
    // path and alternate order. Exclude prefill and the first prediction.
    std::vector<Tokens> reference(rows.size());
    std::vector<double> rates[2];
    int proposals = 0, accepted = 0, tokens = 0;
    for (int round = 0; round <= 5; ++round) {
        for (int order = 0; order < 2; ++order) {
            const int spec = order ^ (round & 1);
            double elapsed = 0;
            int decoded = 0;
            for (size_t i = 0; i < rows.size(); ++i) {
                Tokens prompt(rows[i].begin(), rows[i].end()-32), output;
                model.reset_state();
                qwen::GenParams params;
                params.max_tokens = 64;
                params.mtp_steps = spec ? 4 : 0;
                params.enable_prefix_cache = false;
                auto stats = model.generate(prompt, params, output);
                check(!output.empty() && output.size() == size_t(stats.gen_tokens) &&
                      stats.cached_tokens == 0, "Unexpected generation result");
                if (round == 0 && !spec) reference[i] = output;
                if (round) {
                    std::printf("generated %d %d %d %zu", round, order, params.mtp_steps, i);
                    for (int id : output) std::printf(" %d", id);
                    std::putchar('\n');
                }
                if (reference[i] != output) {
                    auto first = std::mismatch(reference[i].begin(), reference[i].end(), output.begin(), output.end());
                    std::fprintf(stderr, "row %zu round %d mtp %d at token %td\n", i, round, params.mtp_steps,
                                 first.first-reference[i].begin());
                    throw std::runtime_error("Greedy mismatch");
                }
                elapsed += stats.decode_ms;
                decoded += stats.gen_tokens-1;
                if (round && spec) {
                    proposals += stats.draft_proposed;
                    accepted += stats.draft_accepted;
                }
            }
            check(decoded > 0 && std::isfinite(elapsed) && elapsed > 0, "Missing decode measurement");
            if (round)
                std::printf("Qwen pair=%d order=%d mtp=%d tokens=%d ms=%.6f EXACT\n",
                            round, order, spec ? 4 : 0, decoded, elapsed);
            if (round) rates[spec].push_back(1000.0 * decoded / elapsed);
            tokens = decoded;
        }
    }
    check(proposals > 0 && accepted > 0, "MTP was not exercised");
    for (auto& samples : rates) std::sort(samples.begin(), samples.end());
    std::printf("Qwen greedy EXACT, 4 prompts x 5 pairs, %d decode tokens per run, MTP accepted %d/%d\n"
                "median tokens/s plain %.2f MTP4 %.2f ratio %.3f\n",
                tokens, accepted, proposals, rates[0][2], rates[1][2], rates[1][2]/rates[0][2]);
}

int main(int argc, char** argv) try {
    const bool codecs = argc == 5 && std::string(argv[4]) == "--codecs";
    const bool greedy = argc == 5 && std::string(argv[4]) == "--trace-greedy";
    check(argc == 4 || codecs || greedy || (argc == 5 && std::string(argv[4]) == "--trace-only"),
          "Usage: test_reference PACK.qbin EVAL_DIR panel.i32.txt [--trace-only|--trace-greedy|--codecs] or "
          "test_reference PACK.qbin --audit panel.i32.txt");
    constexpr int vocab = qwen::ModelConfig::VOCAB_SIZE;
    auto rows = verifier_test::load_panel(argv[3], vocab);
    if (argc == 4 && std::string(argv[2]) == "--audit") {
        qwen::QwenEngine model(qwen::QwenEngine::Batching::Single);
        check(model.init_from_qbin(argv[1], 4096, true, true, qwen::KvCacheType::BF16, 0), "Init failed");
        qwen::VerifierTest driver{model};
        verifier_test::exercise(driver, rows);
        compare_greedy(model, rows);
        return 0;
    }
    const fs::path root(argv[2]);
    auto ids = verifier_test::trace_inputs(root, vocab);
    using K = qwen::KvCacheType;
    auto modes = codecs ? std::vector{K::INT8, K::WHT4} : std::vector{K::BF16};
    for (auto mode : modes) {
        qwen::QwenEngine model(qwen::QwenEngine::Batching::Single);
        check(model.init_from_qbin(argv[1], 4096, true, true, mode, 0), "Init failed");
        qwen::VerifierTest driver{model};
        auto name = codecs ? std::string("kv-") + qwen::kv_cache_type_name(mode) : "native";
        verifier_test::capture(driver, ids, rows, root, name);
        if (greedy) capture_greedy(driver, rows, root);
        if (codecs) verifier_test::exercise(driver, rows);
        if (argc == 4) compare_greedy(model, rows);
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
