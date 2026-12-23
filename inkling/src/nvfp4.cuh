#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace inkling::nvfp4 {

// Select four magnitudes from eight bytes and restore each sign bit,
// including the sign of zero. PRMT uses the low four nibbles as indices.
__device__ __forceinline__ uint32_t signed_bytes(uint32_t q, uint32_t magnitudes) {
    const uint32_t s = __byte_perm(q, 0, 0x1100);
    return magnitudes | (s & 0x80008000u) | ((s & 0x00080008u) << 4);
}

// E2M1 magnitudes 0, .5, 1, 1.5, 2, 3, 4, 6 have zero FP16 low bytes.
__device__ __forceinline__ void unpack4(uint32_t q, float* f) {
    const uint32_t hi = signed_bytes(q, __byte_perm(0x3e3c3800u, 0x46444240u, q & 0x7777u));
    const uint32_t a = __byte_perm(0, hi, 0x5040);
    const uint32_t b = __byte_perm(0, hi, 0x7060);
    const float2 x = __half22float2(*reinterpret_cast<const __half2*>(&a));
    const float2 y = __half22float2(*reinterpret_cast<const __half2*>(&b));
    f[0] = x.x;
    f[1] = x.y;
    f[2] = y.x;
    f[3] = y.y;
}

__device__ __forceinline__ void unpack16(uint2 w, float (&f)[16]) {
    unpack4(w.x, f);
    unpack4(w.x >> 16, f + 4);
    unpack4(w.y, f + 8);
    unpack4(w.y >> 16, f + 12);
}

// E2M1 finite magnitude codes 0 through 7 have these BF16 bit patterns in order.
//   0000, 3f00, 3f80, 3fc0, 4000, 4040, 4080, 40c0.
// The products of E2M1 and E4M3 are normal BF16 or signed zero, and
// require fewer than 8 significant bits. FMA with -0 in __hmul2 on
// Ampere retains the sign of a zero product.
__device__ __forceinline__ void scale4(uint32_t q, float sc, __nv_bfloat162* out) {
    const auto scale = __float2bfloat162_rn(sc);
    const uint32_t sel = q & 0x7777u;
    const uint32_t hi = signed_bytes(q, __byte_perm(0x3f3f3f00u, 0x40404040u, sel));
    const uint32_t lo = __byte_perm(0xc0800000u, 0xc0804000u, sel);
    const uint32_t a = __byte_perm(lo, hi, 0x5140);
    const uint32_t b = __byte_perm(lo, hi, 0x7362);
    out[0] = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a), scale);
    out[1] = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&b), scale);
}

} // namespace inkling::nvfp4
