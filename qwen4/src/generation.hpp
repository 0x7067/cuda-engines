#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace qwen4 {

// Detect exact P-token repetition cycles (P in 1..128) repeated at least
// max(4, 64 / P) consecutive times at the tail of `history`.
inline bool detect_repetition_loop(const std::vector<int32_t>& history) {
    const size_t n = history.size();
    if (n < 64) return false;
    const size_t max_p = std::min<size_t>(128, n / 4);
    for (size_t p = 1; p <= max_p; ++p) {
        const size_t reps = std::max<size_t>(4, 64 / p);
        const size_t need = p * reps;
        if (n < need) continue;
        const int32_t* tail = history.data() + (n - p);
        bool match = true;
        for (size_t r = 1; r < reps && match; ++r) {
            const int32_t* prev = history.data() + (n - (r + 1) * p);
            for (size_t j = 0; j < p; ++j) {
                if (prev[j] != tail[j]) {
                    match = false;
                    break;
                }
            }
        }
        if (match) return true;
    }
    return false;
}

// Reserve room for at least one generated token before starting prefill.
inline int completion_limit(int context, size_t prompt, int requested) {
    if (context <= 0 || !prompt || prompt >= static_cast<size_t>(context)) return 0;
    return std::min(requested, context - static_cast<int>(prompt));
}

// A verify step returns accepted drafts plus a pending token. Leave the
// boundary token pending so the main loop can enforce EOS and close thinking.
inline int draft_limit(int remaining, bool thinking = false, int budget = 0, int used = 0) {
    if (thinking && budget > 0) remaining = std::min(remaining, budget - used);
    return std::clamp(remaining - 1, 0, 7);
}

// Picks how many drafts each step verifies. The drafter always proposes
// depth() tokens in one pass, because its own cost barely depends on depth.
// Every verified row costs target time, so only rows that are likely to be
// reached are worth it. Any choice emits the same tokens.
//
// Costs are Swift W8 step times on an RTX 3090. Only their ratios matter.
// No state is shared across requests, cached prompts or workers.
class DraftSchedule {
public:
    explicit DraftSchedule(int depth) : depth_(depth) {}

    int depth() const { return depth_; }

    // Most drafts this step may verify. Zero skips the drafter.
    int next(int limit) {
        if (pause_ > 0) {
            --pause_;
            return 0;
        }
        return std::min(limit, depth_);
    }

    // confidence[i] is the drafter's probability for draft i given the drafts
    // before it. Maximize expected tokens minus the value of the time spent.
    int choose(const float* confidence, int limit) {
        float reach = 1.0f, gain = 0.0f, best = 0.0f;
        verified_ = 0;
        for (int k = 1; k <= limit; ++k) {
            reach *= confidence[k - 1];
            gain += reach;
            const float value = gain - TOKENS_PER_MS * extra_ms(k);
            if (value > best) {
                best = value;
                verified_ = k;
            }
        }
        return verified_;
    }

    // Compare each step with plain decoding over the same time. Back off when
    // drafting keeps losing, including when its confidence is misleading.
    void observe(int emitted) {
        credit_ = std::min(4.0f, credit_ + (emitted - 1) - (DRAFT_MS + extra_ms(verified_)) / PLAIN_MS);
        if (credit_ <= -3.0f) {
            pause_ = backoff_;
            backoff_ = std::min(64, 2 * backoff_);
            credit_ = -2.0f;
        } else if (credit_ > 0.0f) {
            backoff_ = 8;
        }
    }

private:
    static constexpr float PLAIN_MS = 4.8f, DRAFT_MS = 1.3f;
    static constexpr float TOKENS_PER_MS = 0.36f;

    // Time to verify k drafts beyond a plain step.
    static constexpr float extra_ms(int k) { return k > 0 ? 0.55f + 1.2f * (k - 1) : 0.0f; }

    int depth_;
    int verified_ = 0;
    int pause_ = 0;
    int backoff_ = 8;
    float credit_ = 1.0f;
};

}  // namespace qwen4
