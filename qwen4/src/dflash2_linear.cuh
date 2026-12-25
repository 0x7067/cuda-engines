#pragma once

// W4 projections of the DFlash 2 drafter. Proposals need no bit parity with
// anything, so the weights are stored as tensor core fragments and every load
// is contiguous for a warp. The generic W4 kernels read rows instead, which
// keeps decode parity but takes about three times the bandwidth-bound time.

#include "dflash2.hpp"
#include "mma.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <vector>

namespace qwen4 {

// Eight tokens of activations as B fragments: [tokens / 8][K / 32][32 lanes][2 steps][4].
// K is a multiple of 32.
__host__ __device__ __forceinline__ size_t draft_x_index(int token, int k, int K) {
    const int lane = (token & 7) * 4 + ((k & 7) >> 1);
    return static_cast<size_t>(token >> 3) * 8 * K + (k >> 5) * 256 + lane * 8 +
           ((k >> 4) & 1) * 4 + ((k >> 3) & 1) * 2 + (k & 1);
}

// Append a row-major [N, K] offset-binary W4 matrix as fragments. Matrices
// that share an input can be appended one after another.
inline void pack_draft_w4(const uint32_t* packed, const uint16_t* scales, int N, int K,
                          std::vector<uint32_t>& w, std::vector<uint16_t>& s) {
    auto nibble = [&](int row, int k) {
        return packed[static_cast<size_t>(row) * (K / 8) + k / 8] >> (k % 8 * 4) & 15u;
    };
    for (int tile = 0; tile < N / 16; ++tile) {
        for (int unit = 0; unit < K / 128; ++unit) {
            for (int i = 0; i < 256; ++i) {  // half, lane, step
                const int step = i / 128 * 4 + i % 4, lane = i / 4 % 32;
                const int row = tile * 16 + lane / 4, k = unit * 128 + step * 16 + lane % 4 * 2;
                uint32_t word = 0;
                for (int j = 0; j < 4; ++j) {
                    const int r = row + j % 2 * 8, c = k + j / 2 * 8;
                    word |= nibble(r, c) << (j * 4) | nibble(r, c + 1) << (j * 4 + 16);
                }
                w.push_back(word);
            }
            for (int g = 0; g < 8; ++g)
                for (int row : {tile * 16 + g, tile * 16 + g + 8})
                    s.push_back(scales[static_cast<size_t>(row) * (K / 128) + unit]);
        }
    }
}

// 0x4300 | n is 128 + n in BF16, so the difference is exactly n - 8.
__device__ __forceinline__ uint32_t draft_weight_pair(uint32_t word) {
    const uint32_t bits = (word & 0x000F000Fu) | 0x43004300u;
    const __nv_bfloat162 v = __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&bits),
                                     __float2bfloat162_rn(136.0f));
    return *reinterpret_cast<const uint32_t*>(&v);
}

// The two-tap convolution and residual that follow a sublayer.
struct DraftConv {
    const __nv_bfloat16* dyn;    // [tokens, ld]
    const __nv_bfloat16* base;   // [2, H]
    int ld;
    int groups;
    int group;
};

enum class DraftOut {
    Rows,    // out[token][row]
    Swiglu,  // fragments of silu(w * x) * (up * x)
    Conv,    // out[token][row] += conv(w * x), at most eight tokens
};

// Warps split the units of one tile, and each issues Ahead units of loads
// before it waits. FragmentX is false for row-major activations.
template <int Warps, int Ahead, DraftOut Out, bool FragmentX = true>
__global__ void __launch_bounds__(32 * Warps) draft_linear_kernel(
    const __nv_bfloat16* __restrict__ x, const DraftLinear w, const uint4* __restrict__ up_w,
    const half2* __restrict__ up_s, __nv_bfloat16* __restrict__ out, const DraftConv conv, int tokens) {
    constexpr int Mats = Out == DraftOut::Swiglu ? 2 : 1;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const int token = blockIdx.x * 8, tile = blockIdx.y, K = w.units * 128;
    x += static_cast<size_t>(token) * K;
    const uint4* wp[2] = {w.w, up_w};
    const half2* sp[2] = {w.s, up_s};
#pragma unroll
    for (int m = 0; m < Mats; ++m) {
        wp[m] += static_cast<size_t>(tile) * w.units * 64 + lane;
        sp[m] += static_cast<size_t>(tile) * w.units * 8 + g;
    }

    float sum[Mats][4] = {};
#pragma unroll Ahead
    for (int u = warp; u < w.units; u += Warps) {
        uint4 a[Mats][2], b[4];
        float2 scale[Mats];
#pragma unroll
        for (int m = 0; m < Mats; ++m) {
            a[m][0] = __ldg(wp[m] + u * 64);
            a[m][1] = __ldg(wp[m] + u * 64 + 32);
            scale[m] = __half22float2(__ldg(sp[m] + u * 8));
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if constexpr (FragmentX) {
                b[i] = __ldg(reinterpret_cast<const uint4*>(x) + (u * 4 + i) * 32 + lane);
            } else {
                b[i] = {};
                if (token + g < tokens) {
                    const auto* row = reinterpret_cast<const uint32_t*>(x + static_cast<size_t>(g) * K) +
                                      u * 64 + i * 16 + t;
                    b[i] = make_uint4(__ldg(row), __ldg(row + 4), __ldg(row + 8), __ldg(row + 12));
                }
            }
        }
#pragma unroll
        for (int m = 0; m < Mats; ++m) {
            float c[4] = {};
#pragma unroll
            for (int step = 0; step < 8; ++step) {
                const uint32_t word = reinterpret_cast<const uint32_t*>(&a[m][step / 4])[step % 4];
                const uint32_t* bs = reinterpret_cast<const uint32_t*>(&b[step / 2]) + step % 2 * 2;
                mma_m16n8k16_bf16_f32(c[0], c[1], c[2], c[3],
                                      draft_weight_pair(word), draft_weight_pair(word >> 4),
                                      draft_weight_pair(word >> 8), draft_weight_pair(word >> 12),
                                      bs[0], bs[1]);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) sum[m][i] += c[i] * (i < 2 ? scale[m].x : scale[m].y);
        }
    }

    if constexpr (Warps > 1) {
        __shared__ float parts[Warps - 1][Mats * 4][32];
        if (warp) {
#pragma unroll
            for (int i = 0; i < Mats * 4; ++i) parts[warp - 1][i][lane] = sum[i / 4][i % 4];
        }
        __syncthreads();
        if (warp) return;
#pragma unroll
        for (int j = 0; j < (Warps - 1) * Mats * 4; ++j)
            sum[j / 4 % Mats][j % 4] += parts[j / (Mats * 4)][j % (Mats * 4)][lane];
    }

    // sum[m][i] is row g + 8 * (i / 2) for token 2t + i % 2.
    const int N = w.tiles * 16;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int row = tile * 16 + g + i / 2 * 8, m = token + 2 * t + i % 2;
        float v = sum[0][i];
        if constexpr (Out == DraftOut::Swiglu) {
            v = v / (1.0f + expf(-v)) * sum[1][i];
            out[draft_x_index(m, row, N)] = __float2bfloat16(v);
        } else if constexpr (Out == DraftOut::Conv) {
            // The previous token is in this lane or the one before it.
            const float last = i % 2 ? sum[0][i - 1] : __shfl_sync(0xffffffffu, sum[0][i + 1], (lane + 31) & 31);
            if (m >= tokens) continue;
            const __nv_bfloat16* dyn = conv.dyn + m * conv.ld + row / conv.group;
            v *= __bfloat162float(conv.base[row]) + __bfloat162float(dyn[0]);
            if (m) v += last * (__bfloat162float(conv.base[N + row]) + __bfloat162float(dyn[conv.groups]));
            __nv_bfloat16& dst = out[static_cast<size_t>(m) * N + row];
            dst = __float2bfloat16(__bfloat162float(dst) + v);
        } else if (m < tokens) {
            out[static_cast<size_t>(m) * N + row] = __float2bfloat16(v);
        }
    }
}

// out[token][row] = w * x for any number of tokens.
template <int Warps, int Ahead, bool FragmentX>
inline void launch_draft_linear(const __nv_bfloat16* x, const DraftLinear& w, __nv_bfloat16* out,
                                int tokens, cudaStream_t s) {
    draft_linear_kernel<Warps, Ahead, DraftOut::Rows, FragmentX>
        <<<dim3((tokens + 7) / 8, w.tiles), 32 * Warps, 0, s>>>(x, w, nullptr, nullptr, out, DraftConv{}, tokens);
}

}  // namespace qwen4
