#pragma once

#include <cstdint>
#include <span>

namespace cuda_engines {

// Keep the Qwen4 benchmark convention. Mix each token as one integer
// so a log can be compared across machines without a byte-order choice.
inline unsigned long long token_digest(std::span<const int32_t> ids) {
    uint64_t h = 14695981039346656037ULL;
    for (int32_t id : ids) h = (h ^ uint32_t(id)) * 1099511628211ULL;
    return h;
}

}  // namespace cuda_engines
