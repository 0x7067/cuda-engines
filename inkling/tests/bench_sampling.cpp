// Opt-in full-model benchmark. Run on an exclusive GPU after make check.
#include "model.hpp"
#include "../../common/bench_tokens.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
struct Sampler {
    const char* name;
    float temperature;
    int top_k;
    float top_p, min_p, penalty;
    int budget = 0;
};

constexpr Sampler cases[] = {
    {"greedy",    0.0f,  0, 1.00f, 0.02f, 1.00f},
    {"top1",      0.6f,  1, 1.00f, 0.02f, 1.00f},
    {"default",   0.6f,  0, 1.00f, 0.02f, 1.00f},
    {"k20p90",    0.8f, 20, 0.90f, 0.02f, 1.00f},
    {"k64min05",  0.8f, 64, 1.00f, 0.05f, 1.00f},
    {"repeat110", 0.8f, 64, 0.95f, 0.02f, 1.10f},
    // Scores are capped at ±30. At T=4 every finite score survives the
    // 16*T cutoff. Check both the top-1 shortcut and full-row fallback.
    {"overflow1", 4.0f,  1, 1.00f, 0.00f, 1.00f},
    {"overflowK", 4.0f, 64, 0.90f, 0.00f, 1.00f},
    {"budget1",   0.6f, 20, 0.90f, 0.02f, 1.00f, 1},
};

void run(inkling::InklingModel& model, const char* name, const char* text, bool exercise_budget = false) {
    inkling::ChatMessage msg;
    msg.role = "user";
    msg.content = text;
    inkling::RenderOptions opt;
    opt.reasoning_effort = 0;
    const auto& tok = model.tokenizer();
    const auto plain = tok.render_chat_messages({msg}, nullptr, opt);
    inkling::GenerateParams gp;
    gp.reasoning_budget = 0;
    gp.seed = 42;
    // Warm the serial and speculative graphs outside the measured requests.
    gp.max_tokens = 4;
    for (bool draft : {false, true}) {
        gp.use_dspark = draft;
        if (model.generate(plain, gp).completion_tokens != gp.max_tokens)
            throw std::runtime_error("Sampling warmup failed");
    }
    gp.max_tokens = 24;
    std::vector<int32_t> greedy;
    for (auto c : cases) {
        if (c.budget && !exercise_budget) continue;
        gp.reasoning_budget = c.budget;
        opt.reasoning_effort = c.budget ? 1 : 0;
        const auto prompt = tok.render_chat_messages({msg}, nullptr, opt);
        gp.temperature = c.temperature;
        gp.top_k = c.top_k;
        gp.top_p = c.top_p;
        gp.min_p = c.min_p;
        gp.repetition_penalty = c.penalty;
        std::array<inkling::GenerateResult, 2> first;
        for (int round = 0; round < 2; ++round) {
            for (int order = 0; order < 2; ++order) {
                gp.use_dspark = (round + order) % 2;
                const bool active = model.dspark_enabled() && gp.use_dspark && c.penalty == 1.f;
                auto r = model.generate(prompt, gp);
                auto require = [&](bool ok, const char* message) {
                    if (!ok) throw std::runtime_error(std::string(name) + "/" + c.name +
                        (gp.use_dspark ? "/dspark " : "/serial ") + message);
                };
                require(r.finish_reason != "error" && r.cached_tokens == 0 &&
                        r.prompt_tokens == int(prompt.size()) && r.completion_tokens > 1 &&
                        r.completion_tokens == int(r.token_ids.size()) && r.completion_tokens <= gp.max_tokens &&
                        std::isfinite(r.prefill_ms) && std::isfinite(r.decode_ms), "invalid generation");
                require((r.dspark_draft_tokens > 0) == active && r.dspark_accepted_tokens >= 0 &&
                        r.dspark_accepted_tokens <= r.dspark_draft_tokens, "unexpected proposal counts");
                if (c.budget) {
                    // One thinking token, then all three forced markers and a fresh draw.
                    const auto end = r.token_ids.end();
                    auto it = std::find(r.token_ids.begin(), end, tok.content_thinking_id());
                    while (it != end && tok.is_control_token(*it)) ++it;
                    require(end - it >= 5 && it[1] == tok.end_message_id() &&
                            it[2] == tok.message_model_id() && it[3] == tok.content_text_id(),
                            "missing forced reasoning transition or resumed sample");
                }
                // Serial and DSpark draw differently on nonsingleton supports.
                // Repetition penalties force the serial path even when requested.
                if (c.temperature == 0 && !gp.use_dspark && !round) greedy = r.token_ids;
                if (c.temperature == 0 || c.top_k == 1)
                    require(r.token_ids == greedy, "singleton output changed");
                if (gp.use_dspark && !active)
                    require(r.token_ids == first[0].token_ids, "serial fallback changed");
                auto& ref = first[gp.use_dspark];
                if (!round) ref = r;
                else require(r.token_ids == ref.token_ids && r.finish_reason == ref.finish_reason &&
                             r.dspark_draft_tokens == ref.dspark_draft_tokens &&
                             r.dspark_accepted_tokens == ref.dspark_accepted_tokens, "fixed-seed replay changed");
                std::printf("SAMPLE %s %s round=%d dspark=%d n=%d ids=%016llx proposed=%d accepted=%d "
                            "finish=%s prefill_ms=%.3f decode_ms=%.3f\n", name, c.name, round + 1,
                            gp.use_dspark, r.completion_tokens, cuda_engines::token_digest(r.token_ids),
                            r.dspark_draft_tokens,
                            r.dspark_accepted_tokens, r.finish_reason.c_str(), r.prefill_ms, r.decode_ms);
            }
        }
    }
}
}  // namespace

int main(int argc, char** argv) try {
    const bool disable = argc == 4 && std::string(argv[3]) == "--no-dspark";
    if (argc != 3 && !disable) {
        std::fprintf(stderr, "Usage: bench_sampling MODEL.ibin TOKENIZER.json [--no-dspark]\n");
        return 2;
    }
    inkling::InklingModel model;
    if (!model.init(argv[1], argv[2], 4096, !disable, 4096, 0) || model.dspark_enabled() == disable) return 2;
    run(model, "python", "Write a Python function that merges two sorted lists. Return only code.", true);
    run(model, "portuguese", "Explique em português a diferença entre média e mediana.");
    std::puts(disable ? "Inkling seed=42 --no-dspark replays EXACT"
                      : "Inkling seed=42 serial and DSpark replays EXACT");
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
}
