#pragma once
#include <cuda_runtime.h>
#include <cstdint>

// Strata's R4 IQ3_S block has a 16-byte header and eight 32-value groups.
// Each uint32 packs four low-half and four high-half values of a group.
// Score eight consecutive values per lane, matching the order and final
// scale multiplication in the original IQ3_S dot product.
static __device__ __forceinline__ float nemo_r4_iq3s_dot(
        const uint8_t * block, const float (&x)[8], int lane) {
    const int group = lane >> 2;
    const int half_shift = (lane & 2) * 8;
    const uint2 pair = reinterpret_cast<const uint2 *>(block + 16)[2 * group + (lane & 1)];
    const uint32_t codes = ((pair.x >> half_shift) & 0xffffu) | ((pair.y >> half_shift) << 16);
    float sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t nibble = (codes >> (4 * j)) & 15u;
        const int mag = 1 + 2 * (nibble & 7u);
        sum = fmaf(float((nibble & 8u) ? -mag : mag), x[j], sum);
    }
    return sum * (*reinterpret_cast<const float *>(block) * float(block[4 + group]));
}
