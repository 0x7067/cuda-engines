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

}  // namespace qwen4
