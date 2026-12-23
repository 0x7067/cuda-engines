// Separate processes for serial and DFlash so the serial graphs cannot
// capture taps and the draft graphs cannot inherit a missing tap copy.
#include "model.hpp"
#include "../../common/test_verifier.hpp"

using verifier_test::require;
using verifier_test::Tokens;

int main(int argc, char** argv) try {
    require(argc == 5, "Usage: bench_draft PACK PANEL DFLASH_OR_DASH forward|reverse");
    const std::string direction = argv[4];
    require(direction == "forward" || direction == "reverse", "Expected run order");
    const bool reverse = direction == "reverse";
    const bool draft = std::string(argv[3]) != "-";
    const auto rows = verifier_test::load_panel(argv[2], qwen::ModelConfig::VOCAB_SIZE);
    qwen::QwenEngine engine(qwen::QwenEngine::Batching::Single);
    require(engine.init_from_qbin(argv[1], 4096, true, false, qwen::KvCacheType::BF16, 0),
            "Target load failed");
    if (draft) require(engine.load_dflash2(argv[3]), "DFlash load failed");
    require(draft == engine.has_dflash2(), "Wrong drafter");
    std::vector<Tokens> first(rows.size());
    auto trial = [&](int round, bool suffix, bool point) {
        int proposed = 0, accepted = 0, copied = 0, kept = 0;
        int64_t ns = 0;
        for (size_t i = 0; i < rows.size(); ++i) {
            Tokens prompt(rows[i].begin(), rows[i].end()-32), output;
            engine.reset_state();
            qwen::GenParams params;
            params.max_tokens = 64;
            params.stop_on_eos = false;
            params.enable_prefix_cache = false;
            params.spec_suffix = suffix;
            if (point) {
                // Acceptance and residual sampling execute, but the target
                // has only one possible output even if RNG draws differ.
                params.temperature = 0.6f;
                params.top_k = 1;
            }
            auto stats = engine.generate(prompt, params, output);
            require(output.size() == 64 && stats.gen_tokens == 64 && !stats.cached_tokens,
                    "Wrong generation length or prefix reuse");
            require(std::isfinite(stats.decode_ms) && stats.decode_ms > 0, "Bad duration");
            ns += std::llround(stats.decode_ms * 1e6);
            proposed += stats.draft_proposed;
            accepted += stats.draft_accepted;
            copied += stats.spec_suffix_proposed;
            kept += stats.spec_suffix_accepted;
            std::printf("choices %zu", i);
            for (int token : output) std::printf(" %d", token);
            std::putchar('\n');
            if (first[i].empty()) first[i] = output;
            require(first[i] == output, "Changed generation on the same target");
        }
        require((draft ? proposed > 0 : proposed == 0) && (suffix || copied == 0),
                "Unexpected speculative path");
        std::printf("draft %s %d %d %d %d %lld %d %d %d %d\n",
                    direction.c_str(), round, int(draft), int(suffix), int(point),
                    static_cast<long long>(ns), proposed, accepted, copied, kept);
    };
    for (int r = 0; r <= 2; ++r)
        for (int pos = 0; pos < 2; ++pos)
            trial(r, (pos ^ int(reverse) ^ (r & 1)) != 0, false);
    // Keep this separate from the timed greedy workloads.
    trial(3, false, true);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "Draft benchmark failed – %s\n", e.what());
    return 1;
}
