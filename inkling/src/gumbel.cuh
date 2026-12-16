#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace inkling {

// The high 24 hash bits form one bucket. See proofs/Midpoint.lean.
__device__ __forceinline__ float gumbel_from_bucket(uint32_t r24) {
    // The last midpoint rounds to 1 in binary32. Clamp only this bucket.
    const float u = fminf((static_cast<float>(r24) + 0.5f) * 0x1p-24f, 0x1.fffffep-1f);
    // __logf(1 - 2^-24) on SM86 gives -8.20e-9 instead of -5.96e-8.
    // The second logarithm amplifies that error by almost two logit units.
    return -logf(-logf(u));
}

}  // namespace inkling
