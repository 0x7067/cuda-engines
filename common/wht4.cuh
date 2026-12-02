#pragma once

#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

// ============================================================================
// Shared Rademacher Walsh-Hadamard 4-bit Lloyd-Max KV codec (Single Source of Truth)
//
// Used by both `qwen/` (256-dim WHT-KV4) and `inkling/` (128-dim WHT-KV4).
//
// IMPORTANT: Never index a `__constant__` LUT directly inside an inner KV loop!
// Divergent 4-bit nibbles across a 32-lane warp serialize constant-cache
// broadcasts up to 16x. Always call `wht4_load_lut_reg(lane)` once before the
// loop and `wht4_dequant_nibble(lut_reg, nibble)` inside the loop (single-cycle
// register warp shuffle).
// ============================================================================

namespace cuda_engines {

namespace wht4_detail {

// Unit-Gaussian 16-level symmetric Lloyd-Max codebook (from construct-llama-hive / Eris)
__device__ __constant__ float WHT4_CODEBOOK[16] = {
    -2.7326f, -2.0690f, -1.6180f, -1.2562f,
    -0.9424f, -0.6568f, -0.3881f, -0.1284f,
     0.1284f,  0.3881f,  0.6568f,  0.9424f,
     1.2562f,  1.6180f,  2.0690f,  2.7326f,
};

}  // namespace wht4_detail

// Load the 16-entry codebook into warp registers once before an attention loop.
// Lanes 0..15 and 16..31 each hold a full copy of the 16 centroids.
__device__ __forceinline__ float wht4_load_lut_reg(int lane) {
    return wht4_detail::WHT4_CODEBOOK[lane & 15];
}

// Single-cycle register-shuffle 4-bit centroid lookup.
// Precondition: all 32 lanes of the warp must execute this call together.
__device__ __forceinline__ float wht4_dequant_nibble(float lut_reg, uint32_t nibble) {
    return __shfl_sync(0xffffffffu, lut_reg, static_cast<int>(nibble & 0xFu));
}

// Scalar 4-bit Lloyd-Max quantizer for a unit-variance transformed coordinate.
__device__ __forceinline__ uint32_t quant_wht4_scalar(float u) {
    float a = fabsf(u);
    uint32_t mag = static_cast<uint32_t>(a >= 0.25825f) +
                   static_cast<uint32_t>(a >= 0.52245f) +
                   static_cast<uint32_t>(a >= 0.79960f) +
                   static_cast<uint32_t>(a >= 1.09930f) +
                   static_cast<uint32_t>(a >= 1.43710f) +
                   static_cast<uint32_t>(a >= 1.84350f) +
                   static_cast<uint32_t>(a >= 2.40080f);
    return (u >= 0.0f) ? (8u + mag) : (7u - mag);
}

__device__ __forceinline__ uint16_t pack_wht4_4(
    float y0, float y1, float y2, float y3, float inv_scale) {
    uint32_t c0 = quant_wht4_scalar(y0 * inv_scale);
    uint32_t c1 = quant_wht4_scalar(y1 * inv_scale);
    uint32_t c2 = quant_wht4_scalar(y2 * inv_scale);
    uint32_t c3 = quant_wht4_scalar(y3 * inv_scale);
    return static_cast<uint16_t>(c0 | (c1 << 4) | (c2 << 8) | (c3 << 12));
}

__device__ __forceinline__ uint32_t pack_wht4_8(const float y[8], float inv_scale) {
    uint32_t packed = 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        packed |= (quant_wht4_scalar(y[i] * inv_scale) << (i * 4));
    }
    return packed;
}

// Orthonormal Rademacher-signed 128-point Walsh-Hadamard transform:
//   T(x) = D * H_128 * D * x,  D = diag(+-1),  T = T^T = T^-1.
// 1 warp (32 lanes), lane l holds contiguous elements 4*l .. 4*l+3.
__device__ __forceinline__ void wht128_rademacher_warp(
    float& x0, float& x1, float& x2, float& x3, int lane) {
    constexpr uint64_t SIGN_LO = 0xd53a14921020e1cdull;
    constexpr uint64_t SIGN_HI = 0x9327923f37b82f9bull;
    const uint64_t word = (lane < 16) ? SIGN_LO : SIGN_HI;
    const unsigned int sm = static_cast<unsigned int>((word >> (4 * (lane & 15))) & 0xFu);
    if (sm & 1u) x0 = -x0;
    if (sm & 2u) x1 = -x1;
    if (sm & 4u) x2 = -x2;
    if (sm & 8u) x3 = -x3;

    // In-register butterflies: strides 1 and 2
    const float a = x0 + x1, b = x0 - x1, c = x2 + x3, e = x2 - x3;
    x0 = a + c; x1 = b + e; x2 = a - c; x3 = b - e;

    // Cross-lane butterflies: strides 4, 8, 16, 32, 64
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const bool lo = (lane & off) == 0;
        const float p0 = __shfl_xor_sync(0xFFFFFFFFu, x0, off);
        const float p1 = __shfl_xor_sync(0xFFFFFFFFu, x1, off);
        const float p2 = __shfl_xor_sync(0xFFFFFFFFu, x2, off);
        const float p3 = __shfl_xor_sync(0xFFFFFFFFu, x3, off);
        x0 = lo ? (x0 + p0) : (p0 - x0);
        x1 = lo ? (x1 + p1) : (p1 - x1);
        x2 = lo ? (x2 + p2) : (p2 - x2);
        x3 = lo ? (x3 + p3) : (p3 - x3);
    }

    constexpr float inv_sqrt128 = 0.08838834764831845f;
    x0 *= inv_sqrt128; x1 *= inv_sqrt128; x2 *= inv_sqrt128; x3 *= inv_sqrt128;
    if (sm & 1u) x0 = -x0;
    if (sm & 2u) x1 = -x1;
    if (sm & 4u) x2 = -x2;
    if (sm & 8u) x3 = -x3;
}

// Orthonormal Rademacher-signed 256-point Walsh-Hadamard transform:
//   T(x) = D * H_256 * D * x,  D = diag(+-1),  T = T^T = T^-1.
// 1 warp (32 lanes), lane l holds contiguous elements 8*l .. 8*l+7.
__device__ __forceinline__ void wht256_rademacher_warp(float x[8], int lane) {
    constexpr uint64_t S0 = 0xd53a14921020e1cdull;
    constexpr uint64_t S1 = 0x9327923f37b82f9bull;
    constexpr uint64_t S2 = 0x6c8e9cf570932bd5ull;
    constexpr uint64_t S3 = 0xa54ff53a5f1d36f1ull;
    const uint64_t word = (lane < 8) ? S0 : (lane < 16) ? S1 : (lane < 24) ? S2 : S3;
    const unsigned int sm = static_cast<unsigned int>((word >> (8 * (lane & 7))) & 0xFFu);

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (sm & (1u << i)) x[i] = -x[i];
    }

    // In-register butterflies: strides 1, 2, 4
    {
        float a0 = x[0] + x[1], b0 = x[0] - x[1];
        float a1 = x[2] + x[3], b1 = x[2] - x[3];
        float a2 = x[4] + x[5], b2 = x[4] - x[5];
        float a3 = x[6] + x[7], b3 = x[6] - x[7];

        float c0 = a0 + a1, c1 = b0 + b1, c2 = a0 - a1, c3 = b0 - b1;
        float c4 = a2 + a3, c5 = b2 + b3, c6 = a2 - a3, c7 = b2 - b3;

        x[0] = c0 + c4; x[1] = c1 + c5; x[2] = c2 + c6; x[3] = c3 + c7;
        x[4] = c0 - c4; x[5] = c1 - c5; x[6] = c2 - c6; x[7] = c3 - c7;
    }

    // Cross-lane butterflies: strides 8, 16, 32, 64, 128
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const bool lo = (lane & off) == 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float p = __shfl_xor_sync(0xFFFFFFFFu, x[i], off);
            x[i] = lo ? (x[i] + p) : (p - x[i]);
        }
    }

    // 1 / sqrt(256) == 0.0625f (exact)
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float v = x[i] * 0.0625f;
        if (sm & (1u << i)) v = -v;
        x[i] = v;
    }
}

}  // namespace cuda_engines
