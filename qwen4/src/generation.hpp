#pragma once

#include <algorithm>
#include <cstddef>

namespace qwen4 {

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

// Swift's two-proposal step breaks even at about two emitted tokens on
// SM86. Give a successful run a small credit, then pause after sustained
// misses. No state is shared across requests, cached prompts or workers.
class DraftSchedule {
public:
    explicit DraftSchedule(int depth) : depth_(depth) {}

    int next(int limit) {
        if (pause_ > 0) {
            --pause_;
            return 0;
        }
        // Avoid capturing a one-off graph at the generation boundary.
        if (depth_ == 2 && limit < 2) return 0;
        return std::min(limit, depth_);
    }

    void observe(int emitted) {
        if (depth_ == 2) {
            credit_ = std::min(4, credit_ + emitted - 2);
            if (credit_ <= -2) {
                pause_ = 24;
                credit_ = 0;
            }
        } else {
            // Retain the existing gate for other Qwen4 checkpoints.
            mean_ = 0.6f * mean_ + 0.4f * emitted;
            if (mean_ < 3.0f && emitted < 3) pause_ = 16;
        }
    }

private:
    int depth_;
    int pause_ = 0;
    int credit_ = 1;
    float mean_ = 4.0f;
};

}  // namespace qwen4
