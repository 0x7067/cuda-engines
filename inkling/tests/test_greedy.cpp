// Full-model test. Run on an exclusive GPU after make check.
#include "model.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <cuda_runtime.h>

namespace inkling {

struct TargetTrace {
    using Row = std::vector<int32_t>;
    static constexpr int vocab = InklingConfig::UNPADDED_VOCAB_SIZE;

    static void check(bool ok, const char* msg) {
        if (!ok) throw std::runtime_error(msg);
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
        std::vector<float> reference(32 * vocab);
        for (size_t p = 0; p < rows.size(); ++p) {
            const auto& row = rows[p];
            const int start = int(row.size()) - 33;
            // Same prefill, forced tokens and causal positions. Compare every
            // score before argmax, even beyond the first different prediction.
            for (auto& mode : modes) {
                const int width = mode.width;
                model.reset_sequence();
                check(model.ensure_pages_for_len(int(row.size())), "Page allocation failed");
                model.forward_target(row.data(), start, 0, false);
                check(cudaStreamSynchronize(model.stream_) == cudaSuccess, "Prefill failed");
                for (int i = 0; i < 32; i += width) {
                    model.forward_target(&row[start+i], width, start+i, width == 8, width == 8,
                                         nullptr, nullptr, mode.graph);
                    if (mode.graph)
                        check(width == 1 ? model.graph_t1_exec_ : model.graph_t8_exec_,
                              "Expected a captured target graph");
                    constexpr int stride = InklingConfig::VOCAB_SIZE;
                    check(cudaMemcpyAsync(model.h_logits_, model.ws_logits_, width * stride * sizeof(float),
                                      cudaMemcpyDeviceToHost, model.stream_) == cudaSuccess &&
                          cudaStreamSynchronize(model.stream_) == cudaSuccess, "Target scoring failed");
                    for (int j = 0; j < width; ++j) {
                        const float* got = model.h_logits_ + j * stride;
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
    bool bench = argc >= 4 && std::string(argv[argc-1]) == "--bench";
    if (bench) --argc;
    if (argc != 3 && argc != 5) {
        std::fprintf(stderr, "Usage: test_greedy MODEL.ibin TOKENIZER.json [PANEL_IDS OUTPUT.panel] [--bench]\n");
        return 2;
    }
    inkling::InklingModel model;
    if (!model.init(argv[1], argv[2], 4096, true, 4096, 0) || !model.dspark_enabled()) return 2;
    int failures = 0, proposals = 0, accepted = 0;
    if (argc == 5 && !inkling::TargetTrace::run(model, argv[3], argv[4])) ++failures;
    inkling::RenderOptions render;
    render.reasoning_effort = 0;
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
