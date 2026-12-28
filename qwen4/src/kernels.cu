#include "kernels.cuh"
#include "mma.cuh"
#include "config.hpp"
#include "../../common/wht4.cuh"

#include <mma.h>
#include <cooperative_groups.h>
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cfloat>
#include <cstdio>

namespace qwen4 {

// ============================================================================
// Device helpers
// ============================================================================

__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
    __nv_bfloat16 v = *reinterpret_cast<const __nv_bfloat16*>(&bits);
    return __bfloat162float(v);
}

__device__ __forceinline__ float f16_to_f32(uint16_t bits) {
    __half h = *reinterpret_cast<const __half*>(&bits);
    return __half2float(h);
}

__device__ __forceinline__ float sigmoidf_fast(float x) {
    return __frcp_rn(1.0f + __expf(-x));
}

__device__ __forceinline__ float siluf_fast(float x) {
    return x * __frcp_rn(1.0f + __expf(-x));
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float half_warp_reduce_sum(float v) {
    unsigned mask = (threadIdx.x & 16) ? 0xffff0000u : 0x0000ffffu;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        v += __shfl_xor_sync(mask, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

// Interleaved 3D M-RoPE position selector for frequency index i in [0, 32)
// mrope_section = [11, 11, 10]
__device__ __forceinline__ int mrope_select_pos(int i, int3 p) {
    if ((i % 3) == 1 && i < 3 * ModelConfig::MROPE_SEC_H) return p.y;
    if ((i % 3) == 2 && i < 3 * ModelConfig::MROPE_SEC_W) return p.z;
    return p.x;
}

__device__ __forceinline__ int3 resolve_token_pos(
    int t, const int32_t* d_pos_arr, int host_pos_start,
    const int3* positions, const int32_t* d_rope_delta) {
    if (positions != nullptr) {
        return positions[t];
    }
    int base = (d_pos_arr != nullptr) ? d_pos_arr[0] : host_pos_start;
    int delta = (d_rope_delta != nullptr) ? d_rope_delta[0] : 0;
    int p = base + t + delta;
    return make_int3(p, p, p);
}

__device__ __forceinline__ int resolve_kv_slot(int logical_pos, const int32_t* block_table) {
    if (block_table == nullptr) return logical_pos;
    int blk = logical_pos / ModelConfig::KV_BLOCK_SIZE;
    int off = logical_pos % ModelConfig::KV_BLOCK_SIZE;
    return block_table[blk] * ModelConfig::KV_BLOCK_SIZE + off;
}

// ============================================================================
// Core primitives: embed_lookup_w8, gemma_rmsnorm, grouped_gemma_rmsnorm
// ============================================================================

__global__ void embed_lookup_w8_kernel(
    const int32_t* __restrict__ tok_ids, int T,
    const uint32_t* __restrict__ packed, const uint16_t* __restrict__ scale_bf16,
    __nv_bfloat16* __restrict__ out, int hidden) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tok = tok_ids[t];
    int packed_stride = hidden >> 2;
    int scale_stride = hidden >> 7;
    const uint32_t* row_p = packed + static_cast<int64_t>(tok) * packed_stride;
    const uint16_t* row_s = scale_bf16 + static_cast<int64_t>(tok) * scale_stride;
    __nv_bfloat16* dst = out + static_cast<int64_t>(t) * hidden;

    for (int col4 = threadIdx.x; col4 < packed_stride; col4 += blockDim.x) {
        uint32_t w = row_p[col4];
        int grp = (col4 << 2) >> 7;
        float sc = bf16_to_f32(row_s[grp]);
        int c = col4 << 2;
        dst[c + 0] = __float2bfloat16((static_cast<float>(static_cast<int>((w >> 0) & 0xFFu) - 128)) * sc);
        dst[c + 1] = __float2bfloat16((static_cast<float>(static_cast<int>((w >> 8) & 0xFFu) - 128)) * sc);
        dst[c + 2] = __float2bfloat16((static_cast<float>(static_cast<int>((w >> 16) & 0xFFu) - 128)) * sc);
        dst[c + 3] = __float2bfloat16((static_cast<float>(static_cast<int>((w >> 24) & 0xFFu) - 128)) * sc);
    }
}

void launch_embed_lookup_w8(
    const int32_t* d_tok_ids, int T,
    const uint32_t* packed, const uint16_t* scale_bf16,
    __nv_bfloat16* out, int hidden, cudaStream_t s) {
    if (T <= 0) return;
    embed_lookup_w8_kernel<<<T, 256, 0, s>>>(d_tok_ids, T, packed, scale_bf16, out, hidden);
}

__global__ void grouped_gemma_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint16_t* __restrict__ weight_bf16,
    __nv_bfloat16* __restrict__ out,
    int T, int groups, int group_size, float eps) {
    int idx = blockIdx.x;
    int t = idx / groups;
    int g = idx % groups;
    if (t >= T) return;

    const __nv_bfloat16* xr = x + (static_cast<int64_t>(t) * groups + g) * group_size;
    const uint16_t* wr = weight_bf16 + static_cast<int64_t>(g) * group_size;
    __nv_bfloat16* yr = out + (static_cast<int64_t>(t) * groups + g) * group_size;

    float sum_sq = 0.0f;
    if ((group_size & 7) == 0) {
        const uint4* xr4 = reinterpret_cast<const uint4*>(xr);
        int n4 = group_size >> 3;
        for (int i = threadIdx.x; i < n4; i += blockDim.x) {
            uint4 xv = xr4[i];
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
            float2 f0 = __bfloat1622float2(xp[0]);
            float2 f1 = __bfloat1622float2(xp[1]);
            float2 f2 = __bfloat1622float2(xp[2]);
            float2 f3 = __bfloat1622float2(xp[3]);
            sum_sq = fmaf(f0.x, f0.x, sum_sq); sum_sq = fmaf(f0.y, f0.y, sum_sq);
            sum_sq = fmaf(f1.x, f1.x, sum_sq); sum_sq = fmaf(f1.y, f1.y, sum_sq);
            sum_sq = fmaf(f2.x, f2.x, sum_sq); sum_sq = fmaf(f2.y, f2.y, sum_sq);
            sum_sq = fmaf(f3.x, f3.x, sum_sq); sum_sq = fmaf(f3.y, f3.y, sum_sq);
        }
    } else {
        for (int i = threadIdx.x; i < group_size; i += blockDim.x) {
            float v = __bfloat162float(xr[i]);
            sum_sq += v * v;
        }
    }

    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    sum_sq = warp_reduce_sum(sum_sq);
    if (lane == 0) smem[warp] = sum_sq;
    __syncthreads();

    float total = 0.0f;
    int nwarps = (blockDim.x + 31) >> 5;
    if (warp == 0) {
        total = (lane < nwarps) ? smem[lane] : 0.0f;
        total = warp_reduce_sum(total);
        if (lane == 0) smem[0] = rsqrtf(total / static_cast<float>(group_size) + eps);
    }
    __syncthreads();
    float inv_rms = smem[0];

    if ((group_size & 7) == 0) {
        const uint4* xr4 = reinterpret_cast<const uint4*>(xr);
        const uint4* wr4 = reinterpret_cast<const uint4*>(wr);
        uint4* yr4 = reinterpret_cast<uint4*>(yr);
        int n4 = group_size >> 3;
        for (int i = threadIdx.x; i < n4; i += blockDim.x) {
            uint4 xv = xr4[i];
            uint4 wv = wr4[i];
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
            const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
            uint4 out4;
            __nv_bfloat162* yp = reinterpret_cast<__nv_bfloat162*>(&out4);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = __bfloat1622float2(xp[j]);
                float2 wf = __bfloat1622float2(wp[j]);
                yp[j] = __floats2bfloat162_rn(xf.x * inv_rms * (1.0f + wf.x),
                                              xf.y * inv_rms * (1.0f + wf.y));
            }
            yr4[i] = out4;
        }
    } else {
        for (int i = threadIdx.x; i < group_size; i += blockDim.x) {
            float v = __bfloat162float(xr[i]);
            float w = 1.0f + bf16_to_f32(wr[i]);
            yr[i] = __float2bfloat16(v * inv_rms * w);
        }
    }
}

void launch_gemma_rmsnorm(
    const __nv_bfloat16* x, const uint16_t* weight_bf16,
    __nv_bfloat16* out, int T, int hidden, float eps, cudaStream_t s) {
    if (T <= 0) return;
    int threads = (hidden >= 1024) ? 256 : 128;
    grouped_gemma_rmsnorm_kernel<<<T, threads, 0, s>>>(x, weight_bf16, out, T, 1, hidden, eps);
}

void launch_grouped_gemma_rmsnorm(
    const __nv_bfloat16* x, const uint16_t* weight_bf16,
    __nv_bfloat16* out, int T, int groups, int group_size, float eps, cudaStream_t s) {
    if (T <= 0 || groups <= 0) return;
    int threads = (group_size >= 1024) ? 256 : 128;
    grouped_gemma_rmsnorm_kernel<<<T * groups, threads, 0, s>>>(x, weight_bf16, out, T, groups, group_size, eps);
}

// ============================================================================
// Linear kernels: W4A16, W8A16, BF16
// ============================================================================

struct Deq8 { float w[8]; };
struct Deq4 { float w[4]; };

__device__ __forceinline__ Deq8 dequant_q4_u32(uint32_t pw) {
    uint32_t u04 = (pw & 0x000F000Fu) | 0x43004300u;
    uint32_t u15 = ((pw >> 4) & 0x000F000Fu) | 0x43004300u;
    uint32_t u26 = ((pw >> 8) & 0x000F000Fu) | 0x43004300u;
    uint32_t u37 = ((pw >> 12) & 0x000F000Fu) | 0x43004300u;
    float2 q04 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u04));
    float2 q15 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u15));
    float2 q26 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u26));
    float2 q37 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u37));
    return {{ q04.x - 136.0f, q15.x - 136.0f, q26.x - 136.0f, q37.x - 136.0f,
              q04.y - 136.0f, q15.y - 136.0f, q26.y - 136.0f, q37.y - 136.0f }};
}

__device__ __forceinline__ float dot8_bf16_u4_pre(uint4 xv, const Deq8& q) {
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&xv);
    float2 f0 = __bfloat1622float2(p[0]);
    float2 f1 = __bfloat1622float2(p[1]);
    float2 f2 = __bfloat1622float2(p[2]);
    float2 f3 = __bfloat1622float2(p[3]);
    float s = f0.x * q.w[0];
    s = fmaf(f0.y, q.w[1], s);
    s = fmaf(f1.x, q.w[2], s);
    s = fmaf(f1.y, q.w[3], s);
    s = fmaf(f2.x, q.w[4], s);
    s = fmaf(f2.y, q.w[5], s);
    s = fmaf(f3.x, q.w[6], s);
    s = fmaf(f3.y, q.w[7], s);
    return s;
}

__device__ __forceinline__ Deq4 dequant_q8_u32(uint32_t pw) {
    uint32_t u02 = (pw & 0x00FF00FFu) | 0x64006400u;
    uint32_t u13 = ((pw >> 8) & 0x00FF00FFu) | 0x64006400u;
    float2 q02 = __half22float2(*reinterpret_cast<const __half2*>(&u02));
    float2 q13 = __half22float2(*reinterpret_cast<const __half2*>(&u13));
    return {{ q02.x - 1152.0f, q13.x - 1152.0f, q02.y - 1152.0f, q13.y - 1152.0f }};
}

__device__ __forceinline__ float dot4_bf16_u2_pre(uint2 xv, const Deq4& q) {
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&xv);
    float2 f0 = __bfloat1622float2(p[0]);
    float2 f1 = __bfloat1622float2(p[1]);
    float s = f0.x * q.w[0];
    s = fmaf(f0.y, q.w[1], s);
    s = fmaf(f1.x, q.w[2], s);
    s = fmaf(f1.y, q.w[3], s);
    return s;
}

__device__ __forceinline__ float dot8_bf16_u4_q4(uint4 xv, uint32_t pw) {
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&xv);
    float2 f0 = __bfloat1622float2(p[0]);
    float2 f1 = __bfloat1622float2(p[1]);
    float2 f2 = __bfloat1622float2(p[2]);
    float2 f3 = __bfloat1622float2(p[3]);
    uint32_t u04 = (pw & 0x000F000Fu) | 0x43004300u;
    uint32_t u15 = ((pw >> 4) & 0x000F000Fu) | 0x43004300u;
    uint32_t u26 = ((pw >> 8) & 0x000F000Fu) | 0x43004300u;
    uint32_t u37 = ((pw >> 12) & 0x000F000Fu) | 0x43004300u;
    float2 q04 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u04));
    float2 q15 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u15));
    float2 q26 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u26));
    float2 q37 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u37));
    float s = f0.x * (q04.x - 136.0f);
    s = fmaf(f0.y, q15.x - 136.0f, s);
    s = fmaf(f1.x, q26.x - 136.0f, s);
    s = fmaf(f1.y, q37.x - 136.0f, s);
    s = fmaf(f2.x, q04.y - 136.0f, s);
    s = fmaf(f2.y, q15.y - 136.0f, s);
    s = fmaf(f3.x, q26.y - 136.0f, s);
    s = fmaf(f3.y, q37.y - 136.0f, s);
    return s;
}

__device__ __forceinline__ float dot4_bf16_u2_q8(uint2 xv, uint32_t pw) {
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&xv);
    float2 f0 = __bfloat1622float2(p[0]);
    float2 f1 = __bfloat1622float2(p[1]);
    uint32_t u02 = (pw & 0x00FF00FFu) | 0x64006400u;
    uint32_t u13 = ((pw >> 8) & 0x00FF00FFu) | 0x64006400u;
    float2 q02 = __half22float2(*reinterpret_cast<const __half2*>(&u02));
    float2 q13 = __half22float2(*reinterpret_cast<const __half2*>(&u13));
    float s = f0.x * (q02.x - 1152.0f);
    s = fmaf(f0.y, q13.x - 1152.0f, s);
    s = fmaf(f1.x, q02.y - 1152.0f, s);
    s = fmaf(f1.y, q13.y - 1152.0f, s);
    return s;
}

template <int M_TILE, bool FullTile = false>
__global__ void w4a16_linear_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint32_t* __restrict__ W_packed,
    const uint16_t* __restrict__ scales_f16,
    __nv_bfloat16* __restrict__ out,
    int M, int N, int K) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 4 + warp;
    int m0 = FullTile ? 0 : blockIdx.y * M_TILE;
    if constexpr (FullTile) M = M_TILE;
    if (n >= N || m0 >= M) return;

    const uint4* wn4 = reinterpret_cast<const uint4*>(W_packed + static_cast<int64_t>(n) * (K >> 3));
    const uint16_t* sn = scales_f16 + static_cast<int64_t>(n) * (K >> 7);

    float acc[M_TILE];
#pragma unroll
    for (int i = 0; i < M_TILE; ++i) acc[i] = 0.0f;

    int n_u4 = K >> 5;  // 32 INT4 weights (4 uint32 words) per uint4, all within one group-128
    for (int idx = lane; idx < n_u4; idx += 32) {
        uint4 pw4 = wn4[idx];
        float sc = f16_to_f32(sn[idx >> 2]);
        int wbase = idx << 2;
        if constexpr (M_TILE == 1) {
            const uint4* x4 = reinterpret_cast<const uint4*>(x) + wbase;
            float s = dot8_bf16_u4_q4(x4[0], pw4.x)
                    + dot8_bf16_u4_q4(x4[1], pw4.y)
                    + dot8_bf16_u4_q4(x4[2], pw4.z)
                    + dot8_bf16_u4_q4(x4[3], pw4.w);
            acc[0] += s * sc;
        } else {
            uint32_t words[4] = {pw4.x, pw4.y, pw4.z, pw4.w};
            float sum_t[M_TILE];
#pragma unroll
            for (int i = 0; i < M_TILE; ++i) sum_t[i] = 0.0f;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                Deq8 q = dequant_q4_u32(words[p]);
#pragma unroll
                for (int i = 0; i < M_TILE; ++i) {
                    int mi = m0 + i;
                    if (mi < M) {
                        const uint4* x4 = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(mi) * K) + wbase;
                        sum_t[i] += dot8_bf16_u4_pre(x4[p], q);
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < M_TILE; ++i) acc[i] += sum_t[i] * sc;
        }
    }
#pragma unroll
    for (int i = 0; i < M_TILE; ++i) {
        acc[i] = warp_reduce_sum(acc[i]);
        int mi = m0 + i;
        if (lane == 0 && mi < M) {
            out[static_cast<int64_t>(mi) * N + n] = __float2bfloat16(acc[i]);
        }
    }
}

// Half-warp W4A16 GEMV for M=1, K<=512 (e.g. shared_down_proj K=512: 16 uint4s/row -> 0 idle lanes)
__global__ void w4a16_linear_m1_shortk_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint32_t* __restrict__ W_packed,
    const uint16_t* __restrict__ scales_f16,
    __nv_bfloat16* __restrict__ out,
    int N, int K) {
    int hw = threadIdx.x >> 4;
    int hlane = threadIdx.x & 15;
    int n = blockIdx.x * 8 + hw;
    if (n >= N) return;

    const uint4* wn4 = reinterpret_cast<const uint4*>(W_packed + static_cast<int64_t>(n) * (K >> 3));
    const uint16_t* sn = scales_f16 + static_cast<int64_t>(n) * (K >> 7);
    const uint4* x4 = reinterpret_cast<const uint4*>(x);

    int n_u4 = K >> 5;
    float acc = 0.0f;
    if (hlane < n_u4) {
        uint4 pw4 = wn4[hlane];
        float sc = f16_to_f32(sn[hlane >> 2]);
        int wbase = hlane << 2;
        float s = dot8_bf16_u4_q4(x4[wbase + 0], pw4.x)
                + dot8_bf16_u4_q4(x4[wbase + 1], pw4.y)
                + dot8_bf16_u4_q4(x4[wbase + 2], pw4.z)
                + dot8_bf16_u4_q4(x4[wbase + 3], pw4.w);
        acc = s * sc;
    }
    acc = half_warp_reduce_sum(acc);
    if (hlane == 0) {
        out[n] = __float2bfloat16(acc);
    }
}

template <int BM>
__global__ void w4a16_gemm_wmma_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint32_t* __restrict__ W_packed,
    const uint16_t* __restrict__ scales_f16,
    __nv_bfloat16* __restrict__ out,
    int M, int N, int K) {
    using namespace nvcuda;
    constexpr int BN = 64;
    constexpr int BK = 64;
    constexpr int LDA = 72;

    __shared__ __nv_bfloat16 s_A[BM][LDA];
    __shared__ __nv_bfloat16 s_B[BN][LDA];
    __shared__ float s_C[BM][BN];

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int m0 = blockIdx.y * BM;
    int n0 = blockIdx.x * BN;
    if (n0 >= N || m0 >= M) return;

    int wm = (BM == 16) ? 0 : ((warp >> 1) * 16);
    int wn = (BM == 16) ? (warp * 16) : ((warp & 1) * 32);

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc0, acc1;
    wmma::fill_fragment(acc0, 0.0f);
    if constexpr (BM == 32) wmma::fill_fragment(acc1, 0.0f);

    int K_u4 = K >> 5;
    int n_groups = K >> 7;
    const uint4* W_u4 = reinterpret_cast<const uint4*>(W_packed);
    const __half* S_h = reinterpret_cast<const __half*>(scales_f16);

    constexpr int A_U4S = BM * 8;
    for (int k0 = 0; k0 < K; k0 += BK) {
        for (int i = tid; i < A_U4S; i += 128) {
            int rm = i >> 3;
            int ck = (i & 7) * 8;
            int gm = m0 + rm;
            uint4 val = (gm < M)
                ? *reinterpret_cast<const uint4*>(x + static_cast<int64_t>(gm) * K + k0 + ck)
                : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&s_A[rm][ck]) = val;
        }
        {
            int rn = tid >> 1;
            int half_k = tid & 1;
            int gn = n0 + rn;
            __nv_bfloat16* dst = &s_B[rn][half_k * 32];
            if (gn < N) {
                uint4 w4 = W_u4[static_cast<int64_t>(gn) * K_u4 + (k0 >> 5) + half_k];
                float s = __half2float(S_h[static_cast<int64_t>(gn) * n_groups + (k0 >> 7)]);
                uint32_t words[4] = {w4.x, w4.y, w4.z, w4.w};
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    uint32_t w = words[p];
                    uint32_t u04 = (w & 0x000F000Fu) | 0x43004300u;
                    uint32_t u15 = ((w >> 4) & 0x000F000Fu) | 0x43004300u;
                    uint32_t u26 = ((w >> 8) & 0x000F000Fu) | 0x43004300u;
                    uint32_t u37 = ((w >> 12) & 0x000F000Fu) | 0x43004300u;
                    float2 q04 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u04));
                    float2 q15 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u15));
                    float2 q26 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u26));
                    float2 q37 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u37));
                    dst[p * 8 + 0] = __float2bfloat16((q04.x - 136.0f) * s);
                    dst[p * 8 + 1] = __float2bfloat16((q15.x - 136.0f) * s);
                    dst[p * 8 + 2] = __float2bfloat16((q26.x - 136.0f) * s);
                    dst[p * 8 + 3] = __float2bfloat16((q37.x - 136.0f) * s);
                    dst[p * 8 + 4] = __float2bfloat16((q04.y - 136.0f) * s);
                    dst[p * 8 + 5] = __float2bfloat16((q15.y - 136.0f) * s);
                    dst[p * 8 + 6] = __float2bfloat16((q26.y - 136.0f) * s);
                    dst[p * 8 + 7] = __float2bfloat16((q37.y - 136.0f) * s);
                }
            } else {
                uint4 zero4 = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(dst + 0) = zero4;
                *reinterpret_cast<uint4*>(dst + 8) = zero4;
                *reinterpret_cast<uint4*>(dst + 16) = zero4;
                *reinterpret_cast<uint4*>(dst + 24) = zero4;
            }
        }
        __syncthreads();

        wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fa;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> fb0, fb1;
#pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            wmma::load_matrix_sync(fa, &s_A[wm][ks], LDA);
            wmma::load_matrix_sync(fb0, &s_B[wn][ks], LDA);
            wmma::mma_sync(acc0, fa, fb0, acc0);
            if constexpr (BM == 32) {
                wmma::load_matrix_sync(fb1, &s_B[wn + 16][ks], LDA);
                wmma::mma_sync(acc1, fa, fb1, acc1);
            }
        }
        __syncthreads();
    }

    wmma::store_matrix_sync(&s_C[wm][wn], acc0, BN, wmma::mem_row_major);
    if constexpr (BM == 32) {
        wmma::store_matrix_sync(&s_C[wm][wn + 16], acc1, BN, wmma::mem_row_major);
    }
    __syncthreads();

    for (int i = tid; i < BM * BN; i += 128) {
        int rm = i / BN;
        int cn = i % BN;
        int gm = m0 + rm;
        int gn = n0 + cn;
        if (gm < M && gn < N) {
            out[static_cast<int64_t>(gm) * N + gn] = __float2bfloat16(s_C[rm][cn]);
        }
    }
}

// SM86 Tensor Core (mma.sync.aligned.m16n8k16) W4A16 GEMM for small M (2..8), exact integer BF16 dequant.
// Computes Y^T = W @ X^T: A = 16 rows of W (exact -8..+7 in BF16), B = up to 8 tokens of X.
// Group-128 scale is applied in FP32 once per 128-element group -> zero weight/scale rounding loss!
__device__ __forceinline__ uint32_t deq2_q4_to_bf162(uint32_t pw, int shift) {
    uint32_t q0 = (pw >> shift) & 0xFu;
    uint32_t q1 = (pw >> (shift + 4)) & 0xFu;
    uint32_t raw = (q0 | 0x4300u) | ((q1 | 0x4300u) << 16);
    __nv_bfloat162 v = __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&raw),
                               __float2bfloat162_rn(136.0f));
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ uint32_t deq2_q8_to_bf162(uint32_t pw, int byte_shift) {
    uint32_t pair = (pw >> byte_shift) & 0xFFFFu;
    uint32_t u = (pair & 0x00FFu) | ((pair & 0xFF00u) << 8) | 0x64006400u;
    float2 q = __half22float2(*reinterpret_cast<const __half2*>(&u));
    __nv_bfloat162 v = __floats2bfloat162_rn(q.x - 1152.0f, q.y - 1152.0f);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__global__ void __launch_bounds__(64, 8) w4a16_mma_m8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint32_t* __restrict__ W_packed,
    const uint16_t* __restrict__ scales_f16,
    __nv_bfloat16* __restrict__ out,
    int M, int N, int K) {
    // 2 warps/block -> 32 output rows/block (16 rows/warp), up to 8 tokens/tile
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;      // 0..7
    int tid = lane & 3;       // 0..3
    int n0 = (blockIdx.x * 2 + warp) * 16;
    int m0 = blockIdx.y * 8;
    if (n0 >= N || m0 >= M) return;

    int row0 = n0 + gid;
    int row1 = n0 + gid + 8;
    int words_per_row = K >> 3;
    int groups_per_row = K >> 7;
    const uint4* w0 = (row0 < N) ? reinterpret_cast<const uint4*>(W_packed + static_cast<int64_t>(row0) * words_per_row) : nullptr;
    const uint4* w1 = (row1 < N) ? reinterpret_cast<const uint4*>(W_packed + static_cast<int64_t>(row1) * words_per_row) : nullptr;
    const uint16_t* s0 = (row0 < N) ? (scales_f16 + static_cast<int64_t>(row0) * groups_per_row) : nullptr;
    const uint16_t* s1 = (row1 < N) ? (scales_f16 + static_cast<int64_t>(row1) * groups_per_row) : nullptr;

    int gm = m0 + gid;
    const uint32_t* x_row = (gm < M) ? reinterpret_cast<const uint32_t*>(x + static_cast<int64_t>(gm) * K) : nullptr;
    int shift = tid * 8;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int g = 0; g < groups_per_row; ++g) {
        float sc0 = s0 ? f16_to_f32(__ldg(&s0[g])) : 0.0f;
        float sc1 = s1 ? f16_to_f32(__ldg(&s1[g])) : 0.0f;
        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        int w_base = g * 4;
        int x_base = g * 64 + tid;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            uint4 p0 = w0 ? __ldg(&w0[w_base + q]) : uint4{0x88888888u, 0x88888888u, 0x88888888u, 0x88888888u};
            uint4 p1 = w1 ? __ldg(&w1[w_base + q]) : uint4{0x88888888u, 0x88888888u, 0x88888888u, 0x88888888u};
            {
                int xb = x_base + q * 16;
                uint32_t b0 = x_row ? __ldg(&x_row[xb + 0]) : 0u;
                uint32_t b1 = x_row ? __ldg(&x_row[xb + 4]) : 0u;
                mma_m16n8k16_bf16_f32(g0, g1, g2, g3,
                    deq2_q4_to_bf162(p0.x, shift), deq2_q4_to_bf162(p1.x, shift),
                    deq2_q4_to_bf162(p0.y, shift), deq2_q4_to_bf162(p1.y, shift), b0, b1);
            }
            {
                int xb = x_base + q * 16 + 8;
                uint32_t b0 = x_row ? __ldg(&x_row[xb + 0]) : 0u;
                uint32_t b1 = x_row ? __ldg(&x_row[xb + 4]) : 0u;
                mma_m16n8k16_bf16_f32(g0, g1, g2, g3,
                    deq2_q4_to_bf162(p0.z, shift), deq2_q4_to_bf162(p1.z, shift),
                    deq2_q4_to_bf162(p0.w, shift), deq2_q4_to_bf162(p1.w, shift), b0, b1);
            }
        }
        acc0 = fmaf(g0, sc0, acc0);
        acc1 = fmaf(g1, sc0, acc1);
        acc2 = fmaf(g2, sc1, acc2);
        acc3 = fmaf(g3, sc1, acc3);
    }

    int c_m0 = m0 + 2 * tid;
    int c_m1 = c_m0 + 1;
    if (row0 < N) {
        if (c_m0 < M) out[static_cast<int64_t>(c_m0) * N + row0] = __float2bfloat16(acc0);
        if (c_m1 < M) out[static_cast<int64_t>(c_m1) * N + row0] = __float2bfloat16(acc1);
    }
    if (row1 < N) {
        if (c_m0 < M) out[static_cast<int64_t>(c_m0) * N + row1] = __float2bfloat16(acc2);
        if (c_m1 < M) out[static_cast<int64_t>(c_m1) * N + row1] = __float2bfloat16(acc3);
    }
}

__global__ void __launch_bounds__(64, 8) w8a16_mma_m8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint32_t* __restrict__ W_packed,
    const uint16_t* __restrict__ scales_f16,
    __nv_bfloat16* __restrict__ out,
    int M, int N, int K) {
    // 2 warps/block -> 32 output rows/block (16 rows/warp), up to 8 tokens/tile
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;      // 0..7
    int tid = lane & 3;       // 0..3
    int n0 = (blockIdx.x * 2 + warp) * 16;
    int m0 = blockIdx.y * 8;
    if (n0 >= N || m0 >= M) return;

    int row0 = n0 + gid;
    int row1 = n0 + gid + 8;
    int words_per_row = K >> 2;
    int groups_per_row = K >> 7;
    const uint4* w0 = (row0 < N) ? reinterpret_cast<const uint4*>(W_packed + static_cast<int64_t>(row0) * words_per_row) : nullptr;
    const uint4* w1 = (row1 < N) ? reinterpret_cast<const uint4*>(W_packed + static_cast<int64_t>(row1) * words_per_row) : nullptr;
    const uint16_t* s0 = (row0 < N) ? (scales_f16 + static_cast<int64_t>(row0) * groups_per_row) : nullptr;
    const uint16_t* s1 = (row1 < N) ? (scales_f16 + static_cast<int64_t>(row1) * groups_per_row) : nullptr;

    int gm = m0 + gid;
    const uint32_t* x_row = (gm < M) ? reinterpret_cast<const uint32_t*>(x + static_cast<int64_t>(gm) * K) : nullptr;
    int w_sub = tid >> 1;          // 0 for tid=0,1; 1 for tid=2,3
    int byte_shift = (tid & 1) * 16;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int g = 0; g < groups_per_row; ++g) {
        float sc0 = s0 ? f16_to_f32(__ldg(&s0[g])) : 0.0f;
        float sc1 = s1 ? f16_to_f32(__ldg(&s1[g])) : 0.0f;
        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        int w_base = g * 8;
        int x_base = g * 64 + tid;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            uint4 p0 = w0 ? __ldg(&w0[w_base + ks]) : uint4{0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u};
            uint4 p1 = w1 ? __ldg(&w1[w_base + ks]) : uint4{0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u};
            uint32_t pw0_lo = w_sub ? p0.y : p0.x;
            uint32_t pw0_hi = w_sub ? p0.w : p0.z;
            uint32_t pw1_lo = w_sub ? p1.y : p1.x;
            uint32_t pw1_hi = w_sub ? p1.w : p1.z;
            uint32_t b0 = x_row ? __ldg(&x_row[x_base + ks * 8 + 0]) : 0u;
            uint32_t b1 = x_row ? __ldg(&x_row[x_base + ks * 8 + 4]) : 0u;
            mma_m16n8k16_bf16_f32(g0, g1, g2, g3,
                deq2_q8_to_bf162(pw0_lo, byte_shift), deq2_q8_to_bf162(pw1_lo, byte_shift),
                deq2_q8_to_bf162(pw0_hi, byte_shift), deq2_q8_to_bf162(pw1_hi, byte_shift), b0, b1);
        }
        acc0 = fmaf(g0, sc0, acc0);
        acc1 = fmaf(g1, sc0, acc1);
        acc2 = fmaf(g2, sc1, acc2);
        acc3 = fmaf(g3, sc1, acc3);
    }

    int c_m0 = m0 + 2 * tid;
    int c_m1 = c_m0 + 1;
    if (row0 < N) {
        if (c_m0 < M) out[static_cast<int64_t>(c_m0) * N + row0] = __float2bfloat16(acc0);
        if (c_m1 < M) out[static_cast<int64_t>(c_m1) * N + row0] = __float2bfloat16(acc1);
    }
    if (row1 < N) {
        if (c_m0 < M) out[static_cast<int64_t>(c_m0) * N + row1] = __float2bfloat16(acc2);
        if (c_m1 < M) out[static_cast<int64_t>(c_m1) * N + row1] = __float2bfloat16(acc3);
    }
}

void launch_w4a16_linear(
    const __nv_bfloat16* x, const uint32_t* W_packed, const uint16_t* scales_f16,
    __nv_bfloat16* out, int M, int N, int K, cudaStream_t s, bool match_decode) {
    if (M <= 0 || N <= 0) return;
    if (M == 1) {
        if (K <= 512 && (K & 31) == 0) {
            w4a16_linear_m1_shortk_kernel<<<(N + 7) / 8, 128, 0, s>>>(x, W_packed, scales_f16, out, N, K);
        } else {
            dim3 grid((N + 3) / 4, 1);
            w4a16_linear_kernel<1><<<grid, 128, 0, s>>>(x, W_packed, scales_f16, out, M, N, K);
        }
    } else if (!match_decode && M >= 4 && M <= 15 && N >= 512 && (K & 127) == 0) {
        dim3 grid((N + 31) / 32, (M + 7) / 8);
        w4a16_mma_m8_kernel<<<grid, 64, 0, s>>>(x, W_packed, scales_f16, out, M, N, K);
    } else if (M == 2) {
        w4a16_linear_kernel<2, true><<<(N + 3) / 4, 128, 0, s>>>(x, W_packed, scales_f16, out, M, N, K);
    } else if (M == 3) {
        w4a16_linear_kernel<3, true><<<(N + 3) / 4, 128, 0, s>>>(x, W_packed, scales_f16, out, M, N, K);
    } else if (M <= 4) {
        dim3 grid((N + 3) / 4, 1);
        w4a16_linear_kernel<4><<<grid, 128, 0, s>>>(x, W_packed, scales_f16, out, M, N, K);
    } else if (match_decode || M < 16 || (K & 63) != 0) {
        dim3 grid((N + 3) / 4, (M + 7) / 8);
        w4a16_linear_kernel<8><<<grid, 128, 0, s>>>(x, W_packed, scales_f16, out, M, N, K);
    } else if (M == 16) {
        dim3 grid((N + 63) / 64, 1);
        w4a16_gemm_wmma_kernel<16><<<grid, 128, 0, s>>>(x, W_packed, scales_f16, out, M, N, K);
    } else {
        dim3 grid((N + 63) / 64, (M + 31) / 32);
        w4a16_gemm_wmma_kernel<32><<<grid, 128, 0, s>>>(x, W_packed, scales_f16, out, M, N, K);
    }
}

template<class Launch>
static void dispatch_verify_w8_rows(int rows, Launch launch) {
    switch (rows) {
        case 2: return launch.template operator()<2>();
        case 3: return launch.template operator()<3>();
        case 4: return launch.template operator()<4>();
        case 5: return launch.template operator()<5>();
        case 6: return launch.template operator()<6>();
        case 7: return launch.template operator()<7>();
        case 8: return launch.template operator()<8>();
    }
}

template <int M_TILE, bool FullTile = false, int Unroll = 1, bool AttnOut = false>
__global__ void w8a16_linear_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint32_t* __restrict__ W_packed,
    const uint16_t* __restrict__ scales_f16,
    __nv_bfloat16* __restrict__ out,
    int M, int N, int K) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 4 + warp;
    int m0 = FullTile ? 0 : blockIdx.y * M_TILE;
    if constexpr (FullTile) M = M_TILE;
    if constexpr (AttnOut) {
        static_assert(FullTile && ModelConfig::HIDDEN_SIZE % 4 == 0 &&
                      ModelConfig::LIN_VAL_DIM % 512 == 0);
        K = ModelConfig::LIN_VAL_DIM;
        N = ModelConfig::HIDDEN_SIZE;
    } else if (n >= N || m0 >= M) return;

    const uint4* wn4 = reinterpret_cast<const uint4*>(W_packed + static_cast<int64_t>(n) * (K >> 2));
    const uint16_t* sn = scales_f16 + static_cast<int64_t>(n) * (K >> 7);

    float acc[M_TILE];
#pragma unroll
    for (int i = 0; i < M_TILE; ++i) acc[i] = 0.0f;

    int n_u4 = K >> 4;  // 16 INT8 weights (4 uint32 words) per uint4, all within one group-128
#pragma unroll Unroll
    for (int i = AttnOut ? 0 : lane; i < n_u4; i += 32) {
        // The fixed 4096-column projection has only complete warp stripes.
        // Count those independently of lane so ptxas can unroll pairs.
        const int idx = AttnOut ? i + lane : i;
        uint4 pw4 = __ldg(&wn4[idx]);
        float sc = f16_to_f32(__ldg(&sn[idx >> 3]));
        int wbase = idx << 1;  // 2 uint4s = 16 BF16s per idx
        if constexpr (M_TILE == 1) {
            const uint4* x4 = reinterpret_cast<const uint4*>(x) + wbase;
            uint4 xv0 = __ldg(&x4[0]), xv1 = __ldg(&x4[1]);
            float s = dot4_bf16_u2_q8(make_uint2(xv0.x, xv0.y), pw4.x)
                    + dot4_bf16_u2_q8(make_uint2(xv0.z, xv0.w), pw4.y)
                    + dot4_bf16_u2_q8(make_uint2(xv1.x, xv1.y), pw4.z)
                    + dot4_bf16_u2_q8(make_uint2(xv1.z, xv1.w), pw4.w);
            acc[0] += s * sc;
        } else {
            Deq4 q0 = dequant_q8_u32(pw4.x);
            Deq4 q1 = dequant_q8_u32(pw4.y);
            Deq4 q2 = dequant_q8_u32(pw4.z);
            Deq4 q3 = dequant_q8_u32(pw4.w);
#pragma unroll
            for (int i = 0; i < M_TILE; ++i) {
                int mi = m0 + i;
                if (mi < M) {
                    const uint4* x4 = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(mi) * K) + wbase;
                    uint4 xv0 = __ldg(&x4[0]), xv1 = __ldg(&x4[1]);
                    float st = dot4_bf16_u2_pre(make_uint2(xv0.x, xv0.y), q0)
                             + dot4_bf16_u2_pre(make_uint2(xv0.z, xv0.w), q1)
                             + dot4_bf16_u2_pre(make_uint2(xv1.x, xv1.y), q2)
                             + dot4_bf16_u2_pre(make_uint2(xv1.z, xv1.w), q3);
                    acc[i] += st * sc;
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < M_TILE; ++i) {
        acc[i] = warp_reduce_sum(acc[i]);
        int mi = m0 + i;
        if (lane == 0 && mi < M) {
            out[static_cast<int64_t>(mi) * N + n] = __float2bfloat16(acc[i]);
        }
    }
}

// Decode/verifier projections. Reuse one group of BF16 inputs across
// multiple channels, but keep each channel's four independent dot4 chains,
// three additions, scale FMA and descending XOR tree unchanged.
__device__ __forceinline__ float4 w8_expand4(uint2 raw) {
    const auto* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
    const float2 a = __bfloat1622float2(p[0]), b = __bfloat1622float2(p[1]);
    return make_float4(a.x, a.y, b.x, b.y);
}

// Insert each offset-binary byte into the low mantissa of 2^23. The
// float is exactly 2^23 + byte, so subtract 2^23 + 128 to recover q.
__device__ __forceinline__ Deq4 w8_unpack4(uint32_t word) {
    Deq4 q;
#pragma unroll
    for (int j = 0; j < 4; ++j)
        q.w[j] = __uint_as_float(__byte_perm(word, 0x4b000000u, 0x7650 + j)) - 8388736.f;
    return q;
}

__device__ __forceinline__ float w8_dot4(float4 x, const Deq4& q) {
    float v = x.x * q.w[0];
    v = fmaf(x.y, q.w[1], v);
    v = fmaf(x.z, q.w[2], v);
    return fmaf(x.w, q.w[3], v);
}

// After each XOR, either half of the lanes could carry the result.
// Keep one half for each of two different rows, exchanging only their
// discarded halves. The eight-row reduction needs 9 shuffles, down from 40.
template<int T>
__device__ __forceinline__ void w8_reduce_rows(
    float (&values)[T], __nv_bfloat16* out, int n, int N, int rows) {
    static_assert(T >= 4 && T <= 8);
    constexpr int R = T == 4 ? 4 : 8;
    const int lane = threadIdx.x & 31;
    float v[R] = {};
#pragma unroll
    for (int r = 0; r < T; ++r) v[r] = values[r];
#pragma unroll
    for (int len = R/2; len > 0; len /= 2) {
        const int d = len * (32/R);
        const bool upper = lane & d;
#pragma unroll
        for (int r = 0; r < len; ++r) {
            const float a = v[r], b = v[r+len];
            const float peer = __shfl_xor_sync(0xffffffffu, upper ? a : b, d);
            v[r] = upper ? peer + b : a + peer;
        }
    }
#pragma unroll
    for (int d = 16/R; d > 0; d /= 2) v[0] += __shfl_xor_sync(0xffffffffu, v[0], d);
    const int row = lane / (32/R);
    if (lane % (32/R) == 0 && row < T && row < rows)
        out[row*N+n] = __float2bfloat16_rn(v[0]);
}

// Each warp projects C adjacent output channels. All supported shapes have
// complete 512-column stripes and a full T rows except the last HC-down tile.
template<int T, int C, bool HC = false>
__device__ __forceinline__ void w8a16_multi_channels(
    const __nv_bfloat16* __restrict__ input, const uint32_t* __restrict__ packed,
    const uint16_t* __restrict__ scales, __nv_bfloat16* __restrict__ out,
    int M, int N, int K, int n0) {
    static_assert(C == 2 || C == 4);
    static_assert(!HC || (T == 8 && C == 2));
    const auto* x = reinterpret_cast<const uint4*>(input);
    const auto* w = reinterpret_cast<const uint4*>(packed);
    const int tid = threadIdx.x, lane = tid & 31;
    const int m0 = HC ? blockIdx.y * T : 0, rows = HC ? M - m0 : T;
    const int steps = K/512;
    // On HC-down, eight warps share one coalesced input read. The XOR
    // separates adjacent halves into disjoint bank groups for 16B writes.
    __shared__ uint4 tile[2][HC ? T : 1][2][32];
    auto stage = [&](int g) {
#pragma unroll
        for (int i = tid; i < T*64; i += 8*32) {
            const int r = i/64, h = i&1, l = (i/2)&31;
            const auto* src = x + ((m0 + (r < rows ? r : 0))*steps + g)*64 + (i&63);
            const auto dst = static_cast<unsigned>(__cvta_generic_to_shared(
                &tile[g&1][r][h][l ^ (h*4)]));
            asm volatile("cp.async.cg.shared.global [%0],[%1],16;" :: "r"(dst), "l"(src) : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    if constexpr (HC) stage(0);
    uint4 pw[C];
    uint16_t sc[C];
    auto preload = [&](int g) {
#pragma unroll
        for (int c = 0; c < C; ++c) {
            pw[c] = __ldg(w + (n0+c)*(K/16) + g*32 + lane);
            sc[c] = __ldg(scales + (n0+c)*(K/128) + g*4 + lane/8);
        }
    };
    // Prefetch the next stripe only for pairs. Four-channel warps have
    // enough independent work and need those registers for accumulators.
    if constexpr (C == 2) preload(0);
    float sum[C][T] = {};
#pragma unroll 1
    for (int g = 0; g < steps; ++g) {
        if constexpr (C == 4) preload(g);
        uint4 qv[C];
        float s[C];
#pragma unroll
        for (int c = 0; c < C; ++c) {
            qv[c] = pw[c];
            s[c] = f16_to_f32(sc[c]);
        }
        if constexpr (C == 2) {
            if (g+1 < steps) preload(g+1);
        }
        if constexpr (HC) {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            // All warps finished reading g-1 before we reuse its slot.
            __syncthreads();
            if (g+1 < steps) stage(g+1);
        }
        Deq4 q[C][4];
#pragma unroll
        for (int c = 0; c < C; ++c) {
            q[c][0] = w8_unpack4(qv[c].x);
            q[c][1] = w8_unpack4(qv[c].y);
            q[c][2] = w8_unpack4(qv[c].z);
            q[c][3] = w8_unpack4(qv[c].w);
        }
#pragma unroll
        for (int r = 0; r < T; ++r) {
            if (HC && r >= rows) continue;
            const auto* p = x + ((m0+r)*steps + g)*64 + lane*2;
            const auto u = HC ? tile[g&1][r][0][lane] : __ldg(p);
            const auto v = HC ? tile[g&1][r][1][lane^4] : __ldg(p+1);
            const auto a0 = w8_expand4(make_uint2(u.x, u.y)), a1 = w8_expand4(make_uint2(u.z, u.w));
            const auto a2 = w8_expand4(make_uint2(v.x, v.y)), a3 = w8_expand4(make_uint2(v.z, v.w));
#pragma unroll
            for (int c = 0; c < C; ++c) {
                const float dot = w8_dot4(a0, q[c][0]) + w8_dot4(a1, q[c][1])
                                + w8_dot4(a2, q[c][2]) + w8_dot4(a3, q[c][3]);
                sum[c][r] = fmaf(dot, s[c], sum[c][r]);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < C; ++c)
        w8_reduce_rows<T>(sum[c], out + m0*N, n0+c, N, rows);
}

template<int T, int C, bool HC = false>
__global__ void w8a16_multi_kernel(
    const __nv_bfloat16* __restrict__ input, const uint32_t* __restrict__ packed,
    const uint16_t* __restrict__ scales, __nv_bfloat16* __restrict__ out,
    int M, int N, int K) {
    constexpr int warps = HC ? 8 : 4;
    const int n0 = (blockIdx.x * warps + threadIdx.x / 32) * C;
    w8a16_multi_channels<T, C, HC>(input, packed, scales, out, M, N, K, n0);
}

// The HC down projection is only 256 rows wide but 8192 columns long.
// A warp per row leaves it latency-bound; a block per row exposes 8x more
// independent work. Keep the same partitioning for decode and verification.
__global__ void w8a16_long_row_kernel(
    const __nv_bfloat16* __restrict__ x, const uint32_t* __restrict__ packed,
    const uint16_t* __restrict__ scales, __nv_bfloat16* __restrict__ out,
    int N, int K) {
    int n = blockIdx.x, m = blockIdx.y;
    const uint4* w = reinterpret_cast<const uint4*>(packed + static_cast<int64_t>(n) * (K >> 2));
    const uint16_t* sc = scales + static_cast<int64_t>(n) * (K >> 7);
    const uint4* xr = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(m) * K);
    float acc = 0.0f;
    for (int idx = threadIdx.x; idx < (K >> 4); idx += blockDim.x) {
        uint4 pw = __ldg(&w[idx]);
        int b = idx << 1;
        uint4 xv0 = __ldg(&xr[b]), xv1 = __ldg(&xr[b + 1]);
        float v = dot4_bf16_u2_q8(make_uint2(xv0.x, xv0.y), pw.x)
                + dot4_bf16_u2_q8(make_uint2(xv0.z, xv0.w), pw.y)
                + dot4_bf16_u2_q8(make_uint2(xv1.x, xv1.y), pw.z)
                + dot4_bf16_u2_q8(make_uint2(xv1.z, xv1.w), pw.w);
        acc += v * f16_to_f32(__ldg(&sc[idx >> 3]));
    }
    __shared__ float partial[8];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    acc = warp_reduce_sum(acc);
    if (lane == 0) partial[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        acc = warp_reduce_sum(lane < 8 ? partial[lane] : 0.0f);
        if (lane == 0) out[static_cast<int64_t>(m) * N + n] = __float2bfloat16(acc);
    }
}

// Batched long-row W8A16 GEMV (reads 160 MiB/step of HC down weights ONCE across all M tokens!)
// Preserves exact per-thread idx accumulation and 8-warp block reduction -> 100% bit-exact parity.
template <int M_TILE>
__global__ void w8a16_long_row_batched_kernel(
    const __nv_bfloat16* __restrict__ x, const uint32_t* __restrict__ packed,
    const uint16_t* __restrict__ scales, __nv_bfloat16* __restrict__ out,
    int M, int N, int K) {
    int n = blockIdx.x;
    const uint4* w = reinterpret_cast<const uint4*>(packed + static_cast<int64_t>(n) * (K >> 2));
    const uint16_t* sc = scales + static_cast<int64_t>(n) * (K >> 7);
    float acc[M_TILE];
#pragma unroll
    for (int m = 0; m < M_TILE; ++m) acc[m] = 0.0f;

    int n_u4 = K >> 4;
    for (int idx = threadIdx.x; idx < n_u4; idx += 256) {
        uint4 pw = __ldg(&w[idx]);
        float s = f16_to_f32(__ldg(&sc[idx >> 3]));
        Deq4 q0 = dequant_q8_u32(pw.x), q1 = dequant_q8_u32(pw.y),
             q2 = dequant_q8_u32(pw.z), q3 = dequant_q8_u32(pw.w);
        int b = idx << 1;
#pragma unroll
        for (int m = 0; m < M_TILE; ++m) {
            if (m < M) {
                const uint4* xr = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(m) * K) + b;
                uint4 xv0 = __ldg(&xr[0]), xv1 = __ldg(&xr[1]);
                float v = dot4_bf16_u2_pre(make_uint2(xv0.x, xv0.y), q0)
                        + dot4_bf16_u2_pre(make_uint2(xv0.z, xv0.w), q1)
                        + dot4_bf16_u2_pre(make_uint2(xv1.x, xv1.y), q2)
                        + dot4_bf16_u2_pre(make_uint2(xv1.z, xv1.w), q3);
                acc[m] += v * s;
            }
        }
    }
    __shared__ float partial[M_TILE][8];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int m = 0; m < M_TILE; ++m) {
        if (m < M) {
            float v = warp_reduce_sum(acc[m]);
            if (lane == 0) partial[m][warp] = v;
        }
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int m = 0; m < M_TILE; ++m) {
            if (m < M) {
                float tot = warp_reduce_sum(lane < 8 ? partial[m][lane] : 0.0f);
                if (lane == 0) out[static_cast<int64_t>(m) * N + n] = __float2bfloat16(tot);
            }
        }
    }
}

// Half-warp W8A16 GEMV for M=1, K<=256 (e.g. hc_up K=256: 16 uint4s/row -> 0 idle lanes)
__global__ void w8a16_linear_m1_shortk_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint32_t* __restrict__ W_packed,
    const uint16_t* __restrict__ scales_f16,
    __nv_bfloat16* __restrict__ out,
    int N, int K) {
    int hw = threadIdx.x >> 4;
    int hlane = threadIdx.x & 15;
    int n = blockIdx.x * 8 + hw;
    if (n >= N) return;

    const uint4* wn4 = reinterpret_cast<const uint4*>(W_packed + static_cast<int64_t>(n) * (K >> 2));
    const uint16_t* sn = scales_f16 + static_cast<int64_t>(n) * (K >> 7);
    const uint2* x2 = reinterpret_cast<const uint2*>(x);

    int n_u4 = K >> 4;
    float acc = 0.0f;
    if (hlane < n_u4) {
        uint4 pw4 = wn4[hlane];
        float sc = f16_to_f32(sn[hlane >> 3]);
        int wbase = hlane << 2;
        float s = dot4_bf16_u2_q8(x2[wbase + 0], pw4.x)
                + dot4_bf16_u2_q8(x2[wbase + 1], pw4.y)
                + dot4_bf16_u2_q8(x2[wbase + 2], pw4.z)
                + dot4_bf16_u2_q8(x2[wbase + 3], pw4.w);
        acc = s * sc;
    }
    acc = half_warp_reduce_sum(acc);
    if (hlane == 0) {
        out[n] = __float2bfloat16(acc);
    }
}

// At 2^23, a float ULP is 1. Insert the unsigned weight byte directly
// into the mantissa, then subtract 2^23 + the offset-binary zero point.
// All 256 integers are exact before scaling and the original BF16 round.
__device__ __forceinline__ uint2 w8_scaled_bf16x4(uint32_t w, float scale) {
    float v0 = __uint_as_float(__byte_perm(w, 0x4b000000u, 0x7650)) - 8388736.f;
    float v1 = __uint_as_float(__byte_perm(w, 0x4b000000u, 0x7651)) - 8388736.f;
    float v2 = __uint_as_float(__byte_perm(w, 0x4b000000u, 0x7652)) - 8388736.f;
    float v3 = __uint_as_float(__byte_perm(w, 0x4b000000u, 0x7653)) - 8388736.f;
    auto lo = __floats2bfloat162_rn(v0 * scale, v1 * scale);
    auto hi = __floats2bfloat162_rn(v2 * scale, v3 * scale);
    return make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
}

template <int BM>
__global__ void w8a16_gemm_wmma_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint32_t* __restrict__ W_packed,
    const uint16_t* __restrict__ scales_f16,
    __nv_bfloat16* __restrict__ out,
    int M, int N, int K) {
    using namespace nvcuda;
    constexpr int BN = 64;
    constexpr int BK = 64;
    constexpr int LDA = 72;

    constexpr int threads = BM == 64 ? 256 : 128;
    // The output tile is written only after the last A/B barrier. Reuse
    // their shared memory to keep the larger tile under 19 KiB per CTA.
    constexpr int words = (BM + BN) * LDA / 2;
    static_assert(words >= BM * BN);
    __shared__ __align__(32) float storage[words];
    auto* s_A = reinterpret_cast<__nv_bfloat16 (*)[LDA]>(storage);
    auto* s_B = s_A + BM;
    auto* s_C = reinterpret_cast<float (*)[BN]>(storage);

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int m0 = blockIdx.y * BM;
    int n0 = blockIdx.x * BN;
    if (n0 >= N || m0 >= M) return;

    int wm = (BM == 16) ? 0 : ((warp >> 1) * 16);
    int wn = (BM == 16) ? (warp * 16) : ((warp & 1) * 32);

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc0, acc1;
    wmma::fill_fragment(acc0, 0.0f);
    if constexpr (BM >= 32) wmma::fill_fragment(acc1, 0.0f);

    int K_u4 = K >> 4;
    int n_groups = K >> 7;
    const uint4* W_u4 = reinterpret_cast<const uint4*>(W_packed);
    const __half* S_h = reinterpret_cast<const __half*>(scales_f16);

    constexpr int A_U4S = BM * 8;
    for (int k0 = 0; k0 < K; k0 += BK) {
#pragma unroll
        for (int i = tid; i < A_U4S; i += threads) {
            int rm = i >> 3;
            int ck = (i & 7) * 8;
            int gm = m0 + rm;
            uint4 val = (gm < M)
                ? *reinterpret_cast<const uint4*>(x + static_cast<int64_t>(gm) * K + k0 + ck)
                : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&s_A[rm][ck]) = val;
        }
#pragma unroll
        for (int i = tid; i < 256; i += threads) {
            int rn = i >> 2;
            int qk = i & 3;
            int gn = n0 + rn;
            __nv_bfloat16* dst = &s_B[rn][qk * 16];
            if (gn < N) {
                uint4 w4 = W_u4[static_cast<int64_t>(gn) * K_u4 + (k0 >> 4) + qk];
                float s = __half2float(S_h[static_cast<int64_t>(gn) * n_groups + (k0 >> 7)]);
                auto* packed = reinterpret_cast<uint4*>(dst);
                uint2 a = w8_scaled_bf16x4(w4.x, s), b = w8_scaled_bf16x4(w4.y, s);
                uint2 c = w8_scaled_bf16x4(w4.z, s), d = w8_scaled_bf16x4(w4.w, s);
                packed[0] = make_uint4(a.x, a.y, b.x, b.y);
                packed[1] = make_uint4(c.x, c.y, d.x, d.y);
            } else {
                uint4 zero4 = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(dst + 0) = zero4;
                *reinterpret_cast<uint4*>(dst + 8) = zero4;
            }
        }
        __syncthreads();

        wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fa;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> fb0, fb1;
#pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            wmma::load_matrix_sync(fa, &s_A[wm][ks], LDA);
            wmma::load_matrix_sync(fb0, &s_B[wn][ks], LDA);
            wmma::mma_sync(acc0, fa, fb0, acc0);
            if constexpr (BM >= 32) {
                wmma::load_matrix_sync(fb1, &s_B[wn + 16][ks], LDA);
                wmma::mma_sync(acc1, fa, fb1, acc1);
            }
        }
        __syncthreads();
    }

    wmma::store_matrix_sync(&s_C[wm][wn], acc0, BN, wmma::mem_row_major);
    if constexpr (BM >= 32) {
        wmma::store_matrix_sync(&s_C[wm][wn + 16], acc1, BN, wmma::mem_row_major);
    }
    __syncthreads();

    for (int i = tid; i < BM * BN; i += threads) {
        int rm = i / BN;
        int cn = i % BN;
        int gm = m0 + rm;
        int gn = n0 + cn;
        if (gm < M && gn < N) {
            out[static_cast<int64_t>(gm) * N + gn] = __float2bfloat16(s_C[rm][cn]);
        }
    }
}

__device__ __forceinline__ uint4 w8_ld4(const void* ptr) {
    uint4 q;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(q.x), "=r"(q.y), "=r"(q.z), "=r"(q.w)
        : "r"(static_cast<unsigned>(__cvta_generic_to_shared(ptr))) : "memory");
    return q;
}

__device__ __forceinline__ void w8_copy16(void* dst, const void* src, int bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
        :: "r"(static_cast<unsigned>(__cvta_generic_to_shared(dst))), "l"(src), "r"(bytes) : "memory");
}

__device__ __forceinline__ void w8_commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}
__device__ __forceinline__ void w8_wait() {
    asm volatile("cp.async.wait_group 0;" ::: "memory");
}

// 8 x 16B segments per X row. XOR by row mod 8 maintains 16B alignment
// and spreads each eight-row ldmatrix access over all 32 banks.
template<int BM, int NT>
__device__ __forceinline__ void w8_x_preload(uint4 (*a)[8], const __nv_bfloat16* x, int m, int K) {
#pragma unroll
    for (int i = int(threadIdx.x); i < BM * 8; i += NT) {
        const int r = i / 8, j = i % 8;
        const auto* src = x + (r < m ? r : 0) * K + j * 8;
        w8_copy16(&a[r][j ^ (r & 7)], src, r < m ? 16 : 0);
    }
}
__device__ __forceinline__ uint4 w8_x_read(const uint4 (*a)[8], int k16) {
    const int r = int(threadIdx.x) & 15;
    const int j = k16 * 2 + ((threadIdx.x >> 4) & 1);
    return w8_ld4(&a[r][j ^ (r & 7)]);
}

template<int BM>
__device__ __forceinline__ void w8_step(const uint4 (*a)[8], int k16, uint2 b, float (&c)[BM/16][4]) {
#pragma unroll
    for (int i = 0; i < BM/16; ++i) {
        const uint4 ax = w8_x_read(a + i * 16, k16);
        mma_m16n8k16_bf16_f32(c[i][0], c[i][1], c[i][2], c[i][3],
                               ax.x, ax.y, ax.z, ax.w, b.x, b.y);
    }
}

// MMA D ordering is two adjacent columns in row lane/4 and row+8.
template<int BM>
__device__ __forceinline__ void w8_epilogue(__nv_bfloat16* y, int m, int N, float (&c)[BM/16][4]) {
    const int lane = threadIdx.x & 31;
    const int col = (threadIdx.x / 32) * 8 + (lane % 4) * 2;
#pragma unroll
    for (int i = 0; i < BM/16; ++i) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = i * 16 + lane / 4 + h * 8;
            if (r < m) *reinterpret_cast<__nv_bfloat162*>(y + r * N + col)
                = __floats2bfloat162_rn(c[i][2*h], c[i][2*h+1]);
        }
    }
}

// One warp owns 8 columns across every prompt row in this CTA. Load
// 16 consecutive packed bytes in each lane, pair K=i and K=i+8 before
// staging, then ldmatrix.x4 produces four MMA-ready words per lane.
// No decoded B loads/stores, C shared storage or CTA epilogue barrier.
template<int BM, int BN>
__global__ void w8a16_striped_kernel(
    const __nv_bfloat16* __restrict__ X, const uint32_t* __restrict__ W,
    const uint16_t* __restrict__ S, __nv_bfloat16* __restrict__ Y, int M, int N, int K) {
    static_assert(BM % 16 == 0 && BN % 8 == 0);
    static_assert((BM * 8) % (BN * 4) == 0);
    constexpr int NT = BN * 4;
    __shared__ uint4 A[2][BM][8];
    // Eight aligned 16-byte reads in each ldmatrix row group rotate
    // through all banks. At larger BM, ping-pong B alongside A.
    constexpr int BSlots = BM >= 64 ? 2 : 1;
    __shared__ uint4 B[BSlots][BN][4];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int m0 = int(blockIdx.y) * BM, n0 = int(blockIdx.x) * BN;
    const int m = M - m0, n = n0 + tid / 4;
    const auto* x = X + int64_t(m0) * K;
    const auto* w = reinterpret_cast<const uint4*>(W) + int64_t(n)*(K/16) + tid%4;
    const auto* s = reinterpret_cast<const __half*>(S) + int64_t(n)*(K/128);
    float c[BM/16][4] = {};
    w8_x_preload<BM,NT>(A[0], x, m, K);
    w8_commit();
    uint4 q = __ldg(w);
    float sc = __half2float(*s);
    // The 32-row tile can unroll long projections (HC down) while
    // staying at 64 registers on SM86. Keep the larger MMA bodies compact.
#pragma unroll (BM == 32 ? 8 : 1)
    for (int k = 0; k < K; k += 64) {
        const int slot = (k / 64) & 1;
        const uint4 v = make_uint4(
            __byte_perm(q.x,q.z,0x5410), __byte_perm(q.x,q.z,0x7632),
            __byte_perm(q.y,q.w,0x5410), __byte_perm(q.y,q.w,0x7632));
        const float scale = sc;
        if (k+64 < K) {
            q = __ldg(w + (k+64)/16);
            sc = __half2float(s[(k+64)/128]);
        }
        // Each warp owns its eight B rows. Before single-buffer reuse,
        // retire that warp's previous ldmatrix. A has a CTA barrier.
        if constexpr (BSlots == 1) __syncwarp();
        const int bs = BSlots == 1 ? 0 : slot;
        B[bs][tid/4][(tid%4) ^ ((lane/8)&3)] = v;
        w8_wait();
        __syncthreads();
        if (k+64 < K) {
            w8_x_preload<BM,NT>(A[slot^1], x + k + 64, m, K);
            w8_commit();
        }
        const uint4 b = w8_ld4(&B[bs][warp*8 + (lane & 7)][(lane/8) ^ ((lane/2)&3)]);
        w8_step<BM>(A[slot], 0, w8_scaled_bf16x4(b.x, scale), c);
        w8_step<BM>(A[slot], 1, w8_scaled_bf16x4(b.y, scale), c);
        w8_step<BM>(A[slot], 2, w8_scaled_bf16x4(b.z, scale), c);
        w8_step<BM>(A[slot], 3, w8_scaled_bf16x4(b.w, scale), c);
    }
    w8_epilogue<BM>(Y + int64_t(m0)*N + n0, m, N, c);
}

// Use only from the existing prefill WMMA branches. Leave the
// verifier and the M<16 non-WMMA paths unchanged.
template<int BM>
static void launch_w8a16_prefill(const __nv_bfloat16* x, const uint32_t* W,
                                const uint16_t* scales, __nv_bfloat16* out,
                                int M, int N, int K, cudaStream_t s) {
    if ((N & 63) || (K & 127) || (reinterpret_cast<uintptr_t>(out) & 3)) {
        const dim3 grid((N+63)/64, (M+BM-1)/BM);
        w8a16_gemm_wmma_kernel<BM><<<grid, BM==64 ? 256 : 128, 0, s>>>(x, W, scales, out, M, N, K);
        return;
    }
    // Reuse each weight across twice as many rows when the last tile
    // can use more than half its rows.
    const dim3 wide(N/64, (M+BM*2-1)/(BM*2));
    if constexpr (BM == 16) {
        if (wide.x * wide.y < 64) {
            const dim3 small(N/32, (M+15)/16);
            w8a16_striped_kernel<16, 32><<<small, 128, 0, s>>>(x, W, scales, out, M, N, K);
            return;
        }
    } else {
        // The short HC up projection also benefits from more resident
        // CTAs. Keep full-length attention and expert tiles wide.
        const bool short_tail = (M - 1) % (2 * BM) < BM;
        if (short_tail || (BM == 64 && K == ModelConfig::HC_LOWRANK)) {
            const dim3 split(N/64, (M+BM-1)/BM);
            w8a16_striped_kernel<BM, 64><<<split, 256, 0, s>>>(x, W, scales, out, M, N, K);
            return;
        }
    }
    w8a16_striped_kernel<BM*2, 64><<<wide, 256, 0, s>>>(x, W, scales, out, M, N, K);
}

void launch_w8a16_linear(
    const __nv_bfloat16* x, const uint32_t* W_packed, const uint16_t* scales_f16,
    __nv_bfloat16* out, int M, int N, int K, cudaStream_t s, bool match_decode) {
    if (M <= 0 || N <= 0) return;
    // Both Swift attention paths end with a 2048 x 4096 projection.
    // Matched heads use the same reduction. Keep unmatched heads on
    // their existing MMA path with its distinct rounding.
    static_assert(ModelConfig::HIDDEN_SIZE % 512 == 0 && ModelConfig::LIN_VAL_DIM % 512 == 0);
    const bool attention = N == ModelConfig::HIDDEN_SIZE && K == ModelConfig::LIN_VAL_DIM;
    const bool head = match_decode && N >= 16384 && N <= ModelConfig::VOCAB_SIZE
                   && N % 64 == 0 && K == ModelConfig::HIDDEN_SIZE;
    if (M <= 8 && ((attention && M >= 2) || (head && M >= 4))) {
        return dispatch_verify_w8_rows(M, [&]<int Rows>() {
            if constexpr (Rows < 4) {
                w8a16_linear_kernel<Rows, true, 2><<<N / 4, 128, 0, s>>>(
                    x, W_packed, scales_f16, out, M, N, K);
            } else {
                constexpr int channels = Rows == 8 ? 4 : 2;
                w8a16_multi_kernel<Rows, channels><<<N / (4*channels), 128, 0, s>>>(
                    x, W_packed, scales_f16, out, M, N, K);
            }
        });
    }
    if (N <= 512 && K >= 4096 && M <= 8) {
        if (M == 1)      w8a16_long_row_kernel<<<dim3(N, 1), 256, 0, s>>>(x, W_packed, scales_f16, out, N, K);
        else if (M == 2) w8a16_long_row_batched_kernel<2><<<N, 256, 0, s>>>(x, W_packed, scales_f16, out, M, N, K);
        else if (M == 3) w8a16_long_row_batched_kernel<3><<<N, 256, 0, s>>>(x, W_packed, scales_f16, out, M, N, K);
        else if (M == 4) w8a16_long_row_batched_kernel<4><<<N, 256, 0, s>>>(x, W_packed, scales_f16, out, M, N, K);
        else if (M == 5) w8a16_long_row_batched_kernel<5><<<N, 256, 0, s>>>(x, W_packed, scales_f16, out, M, N, K);
        else             w8a16_long_row_batched_kernel<8><<<N, 256, 0, s>>>(x, W_packed, scales_f16, out, M, N, K);
    } else if (M == 1) {
        if (K <= 256 && (K & 15) == 0) {
            w8a16_linear_m1_shortk_kernel<<<(N + 7) / 8, 128, 0, s>>>(x, W_packed, scales_f16, out, N, K);
        } else if (N >= 16384) {
            w8a16_linear_kernel<1, true, 2><<<(N + 3) / 4, 128, 0, s>>>(x, W_packed, scales_f16, out, M, N, K);
        } else {
            dim3 grid((N + 3) / 4, 1);
            w8a16_linear_kernel<1><<<grid, 128, 0, s>>>(x, W_packed, scales_f16, out, M, N, K);
        }
    } else if (!match_decode && M >= 4 && M <= 16 && N >= 16384 && (K & 63) == 0) {
        dim3 grid((N + 63) / 64, 1);
        w8a16_gemm_wmma_kernel<16><<<grid, 128, 0, s>>>(x, W_packed, scales_f16, out, M, N, K);
    } else if (!match_decode && M >= 5 && M <= 15 && N >= 8192 && (K & 127) == 0) {
        dim3 grid((N + 31) / 32, (M + 7) / 8);
        w8a16_mma_m8_kernel<<<grid, 64, 0, s>>>(x, W_packed, scales_f16, out, M, N, K);
    } else if (M == 2) {
        if (N >= 16384)
            w8a16_linear_kernel<2, true, 2><<<(N + 3) / 4, 128, 0, s>>>(x, W_packed, scales_f16, out, M, N, K);
        else
            w8a16_linear_kernel<2, true><<<(N + 3) / 4, 128, 0, s>>>(x, W_packed, scales_f16, out, M, N, K);
    } else if (M == 3) {
        // Two proposals plus the anchor. The full-vocabulary head benefits
        // from keeping a second group of packed weights in flight.
        if (N >= 16384)
            w8a16_linear_kernel<3, true, 2><<<(N + 3) / 4, 128, 0, s>>>(x, W_packed, scales_f16, out, M, N, K);
        else
            w8a16_linear_kernel<3, true><<<(N + 3) / 4, 128, 0, s>>>(x, W_packed, scales_f16, out, M, N, K);
    } else if (M == 4) {
        if (N >= 16384)
            w8a16_linear_kernel<4, true, 2><<<(N + 3) / 4, 128, 0, s>>>(x, W_packed, scales_f16, out, M, N, K);
        else
            w8a16_linear_kernel<4, true><<<(N + 3) / 4, 128, 0, s>>>(x, W_packed, scales_f16, out, M, N, K);
    } else if (M == 5) {
        w8a16_linear_kernel<5, true><<<(N + 3) / 4, 128, 0, s>>>(x, W_packed, scales_f16, out, M, N, K);
    } else if (M == 8) {
        w8a16_linear_kernel<8, true><<<(N + 3) / 4, 128, 0, s>>>(x, W_packed, scales_f16, out, M, N, K);
    } else if (match_decode || M < 16 || (K & 63) != 0 || ((N + 63) / 64) * ((M + 31) / 32) < 16) {
        // HC-down uses the warp reduction here (9..96 prompt rows).
        // Smaller tiles above use a block reduction, larger ones use MMA.
        static_assert(ModelConfig::HC_LOWRANK % 16 == 0 && ModelConfig::HC_HIDDEN_SIZE % 512 == 0);
        if (N == ModelConfig::HC_LOWRANK && K == ModelConfig::HC_HIDDEN_SIZE) {
            dim3 grid(N / 16, (M + 7) / 8);
            w8a16_multi_kernel<8, 2, true><<<grid, 256, 0, s>>>(x, W_packed, scales_f16, out, M, N, K);
            return;
        }
        dim3 grid((N + 3) / 4, (M + 7) / 8);
        w8a16_linear_kernel<8><<<grid, 128, 0, s>>>(x, W_packed, scales_f16, out, M, N, K);
    } else if (M <= 32 || N <= 512 || (M <= 128 && N <= 2048)) {
        launch_w8a16_prefill<16>(x, W_packed, scales_f16, out, M, N, K, s);
    } else if (M >= 128 && ((N + 63) / 64) * ((M + 63) / 64) >= 128) {
        // Amortize each weight unpack across twice as many prompt rows
        // once there are enough tiles to keep the 3090 busy.
        launch_w8a16_prefill<64>(x, W_packed, scales_f16, out, M, N, K, s);
    } else {
        launch_w8a16_prefill<32>(x, W_packed, scales_f16, out, M, N, K, s);
    }
}

__global__ void bf16_linear_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint16_t* __restrict__ W_bf16,
    __nv_bfloat16* __restrict__ out,
    int M, int N, int K) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 4 + warp;
    int m = blockIdx.y;
    if (m >= M || n >= N) return;

    const __nv_bfloat16* xm = x + static_cast<int64_t>(m) * K;
    const uint16_t* wn = W_bf16 + static_cast<int64_t>(n) * K;

    float acc = 0.0f;
    if ((K & 7) == 0) {
        const uint4* xm4 = reinterpret_cast<const uint4*>(xm);
        const uint4* wn4 = reinterpret_cast<const uint4*>(wn);
        int n_u4 = K >> 3;
        for (int idx = lane; idx < n_u4; idx += 32) {
            uint4 xv = xm4[idx], wv = wn4[idx];
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
            const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
            float2 x0 = __bfloat1622float2(xp[0]), w0 = __bfloat1622float2(wp[0]);
            float2 x1 = __bfloat1622float2(xp[1]), w1 = __bfloat1622float2(wp[1]);
            float2 x2 = __bfloat1622float2(xp[2]), w2 = __bfloat1622float2(wp[2]);
            float2 x3 = __bfloat1622float2(xp[3]), w3 = __bfloat1622float2(wp[3]);
            acc = fmaf(x0.x, w0.x, acc); acc = fmaf(x0.y, w0.y, acc);
            acc = fmaf(x1.x, w1.x, acc); acc = fmaf(x1.y, w1.y, acc);
            acc = fmaf(x2.x, w2.x, acc); acc = fmaf(x2.y, w2.y, acc);
            acc = fmaf(x3.x, w3.x, acc); acc = fmaf(x3.y, w3.y, acc);
        }
    } else {
        for (int k = lane; k < K; k += 32) {
            acc += __bfloat162float(xm[k]) * bf16_to_f32(wn[k]);
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        out[static_cast<int64_t>(m) * N + n] = __float2bfloat16(acc);
    }
}

void launch_bf16_linear(
    const __nv_bfloat16* x, const uint16_t* W_bf16,
    __nv_bfloat16* out, int M, int N, int K, cudaStream_t s) {
    if (M <= 0 || N <= 0) return;
    dim3 grid((N + 3) / 4, M);
    bf16_linear_kernel<<<grid, 128, 0, s>>>(x, W_bf16, out, M, N, K);
}

__global__ void swiglu_split_kernel(
    const __nv_bfloat16* __restrict__ gate_up,
    __nv_bfloat16* __restrict__ out,
    int T, int interm) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = T * interm;
    if (idx >= total) return;
    int t = idx / interm;
    int d = idx % interm;
    float g = __bfloat162float(gate_up[static_cast<int64_t>(t) * (2 * interm) + d]);
    float u = __bfloat162float(gate_up[static_cast<int64_t>(t) * (2 * interm) + interm + d]);
    out[idx] = __float2bfloat16(siluf_fast(g) * u);
}

void launch_swiglu_split(
    const __nv_bfloat16* gate_up, __nv_bfloat16* out,
    int T, int interm, cudaStream_t s) {
    int total = T * interm;
    if (total <= 0) return;
    swiglu_split_kernel<<<(total + 255) / 256, 256, 0, s>>>(gate_up, out, T, interm);
}

__global__ void argmax_bf16_kernel(
    const __nv_bfloat16* __restrict__ logits, int V, int32_t* __restrict__ out_idx) {
    __shared__ float smax[32];
    __shared__ int sidx[32];
    float best_v = -FLT_MAX;
    int best_i = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < V; i += blockDim.x * gridDim.x) {
        float v = __bfloat162float(logits[i]);
        if (v > best_v) { best_v = v; best_i = i; }
    }
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        int oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (lane == 0) { smax[warp] = best_v; sidx[warp] = best_i; }
    __syncthreads();
    if (warp == 0) {
        int nwarps = (blockDim.x + 31) >> 5;
        best_v = (lane < nwarps) ? smax[lane] : -FLT_MAX;
        best_i = (lane < nwarps) ? sidx[lane] : 0;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
            int oi = __shfl_xor_sync(0xffffffffu, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
        }
        if (lane == 0) {
            if (gridDim.x == 1) {
                out_idx[0] = best_i;
            } else {
                // Compare the original BF16 logits, not a lossy packed score.
                // atomicCAS also makes ties deterministic across block order.
                int old = atomicCAS(out_idx, 0, 0);
                while (true) {
                    // Match the serial reduction: ignore NaNs and -infinity;
                    // an all-invalid row returns zero.
                    float v = fmaxf(-FLT_MAX, __bfloat162float(logits[old]));
                    if (v > best_v || (v == best_v && old <= best_i)) break;
                    int seen = atomicCAS(out_idx, old, best_i);
                    if (seen == old) break;
                    old = seen;
                }
            }
        }
    }
}

void launch_argmax_bf16(const __nv_bfloat16* logits, int V, int32_t* out_idx, cudaStream_t s) {
    int blocks = V >= 8192 ? 128 : 1;
    if (blocks > 1) cudaMemsetAsync(out_idx, 0, sizeof(int32_t), s);
    argmax_bf16_kernel<<<blocks, 256, 0, s>>>(logits, V, out_idx);
}

// ============================================================================
// Hyper-Connections / Gated Residual
// ============================================================================

__global__ void hc_expand_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ hc_out,
    int T, int hc_count, int hidden) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = T * hc_count * hidden;
    if (idx >= total) return;
    int t = idx / (hc_count * hidden);
    int d = idx % hidden;
    hc_out[idx] = x[static_cast<int64_t>(t) * hidden + d];
}

void launch_hc_expand(
    const __nv_bfloat16* x, __nv_bfloat16* hc_out,
    int T, int hc_count, int hidden, cudaStream_t s) {
    int total = T * hc_count * hidden;
    if (total <= 0) return;
    hc_expand_kernel<<<(total + 255) / 256, 256, 0, s>>>(x, hc_out, T, hc_count, hidden);
}

__global__ void hc_silu_div_kernel(__nv_bfloat16* __restrict__ mid, int total, float inv_hc) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float v = __bfloat162float(mid[i]) * inv_hc;
    mid[i] = __float2bfloat16(siluf_fast(v));
}

template<bool Native>
__global__ void hc_sigmoid_mix_mean_kernel(
    const __nv_bfloat16* __restrict__ up,      // [T, hc_count, hidden]
    const __nv_bfloat16* __restrict__ H_norm,  // [T, hc_count, hidden]
    __nv_bfloat16* __restrict__ mixed_out,     // [T, hidden]
    int T, int hc_count, int hidden) {
    if constexpr (Native) {
        hc_count = ModelConfig::HC_COUNT;
        hidden = ModelConfig::HIDDEN_SIZE;
    }
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = T * hidden;
    if (idx >= total) return;
    int t = idx / hidden;
    int d = idx % hidden;
    float sum = 0.0f;
    for (int s = 0; s < hc_count; ++s) {
        int64_t off = (static_cast<int64_t>(t) * hc_count + s) * hidden + d;
        float w = sigmoidf_fast(__bfloat162float(up[off]));
        float h = __bfloat162float(H_norm[off]);
        sum += w * h;
    }
    mixed_out[idx] = __float2bfloat16(sum / static_cast<float>(hc_count));
}

template<bool Native>
__global__ void hc_inject_weights_kernel(
    const __nv_bfloat16* __restrict__ H_norm,  // [T, hc_count * hidden]
    const uint16_t* __restrict__ W_inject,     // [hc_count, hc_count * hidden]
    float* __restrict__ inject_out,            // [T, hc_count]
    int T, int hc_count, int hc_hidden) {
    if constexpr (Native) {
        hc_count = ModelConfig::HC_COUNT;
        hc_hidden = ModelConfig::HC_HIDDEN_SIZE;
    }
    int t = blockIdx.y;
    int s = blockIdx.x;
    if (t >= T || s >= hc_count) return;

    const __nv_bfloat16* ht = H_norm + static_cast<int64_t>(t) * hc_hidden;
    const uint16_t* ws = W_inject + static_cast<int64_t>(s) * hc_hidden;

    float acc = 0.0f;
#pragma unroll (Native ? 32 : 1)
    for (int i = threadIdx.x; i < hc_hidden; i += Native ? 256 : blockDim.x) {
        acc += __bfloat162float(ht[i]) * bf16_to_f32(ws[i]);
    }
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    acc = warp_reduce_sum(acc);
    if (lane == 0) smem[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        int nwarps = (blockDim.x + 31) >> 5;
        float tot = (lane < nwarps) ? smem[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) {
            inject_out[t * hc_count + s] = 2.0f * sigmoidf_fast(tot / static_cast<float>(hc_count));
        }
    }
}

// One CTA per token. Read each normalized pair once for the mixed
// residual and all four injection projections.
__global__ void __launch_bounds__(128, 8) hc_prefill_mix_gates_kernel(
    const __nv_bfloat162* __restrict__ up,
    const __nv_bfloat162* __restrict__ H_norm,
    const __nv_bfloat162* __restrict__ W_inject,
    __nv_bfloat162* __restrict__ mixed,
    float* __restrict__ gates) {
    constexpr int C = ModelConfig::HC_COUNT, H = ModelConfig::HIDDEN_SIZE / 2, D = C * H;
    static_assert(C == 4 && H == 1024);
    const int t = blockIdx.x, tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    float2 mix[H/128] = {}, dot[C] = {};
#pragma unroll
    for (int s = 0; s < C; ++s) {
#pragma unroll
        for (int p = 0; p < H/128; ++p) {
            const int i = s * H + p * 128 + tid;
            const float2 h = __bfloat1622float2(H_norm[t*D + i]);
            const float2 u = __bfloat1622float2(up[t*D + i]);
            mix[p].x += sigmoidf_fast(u.x) * h.x;
            mix[p].y += sigmoidf_fast(u.y) * h.y;
#pragma unroll
            for (int j = 0; j < C; ++j) {
                const float2 w = __bfloat1622float2(W_inject[j*D + i]);
                dot[j].x += h.x * w.x;
                dot[j].y += h.y * w.y;
            }
        }
    }
#pragma unroll
    for (int p = 0; p < H/128; ++p)
        mixed[t*H + p*128 + tid] = __floats2bfloat162_rn(mix[p].x * 0.25f, mix[p].y * 0.25f);

    // The original 256 threads accumulate at stride 256. Thread i now
    // owns lanes 2i and 2i+1. Reduce each parity first, then combine them
    // at the original XOR-1 step and finish with the same eight warp sums.
    __shared__ float partial[C][8];
#pragma unroll
    for (int j = 0; j < C; ++j) {
        const float x = half_warp_reduce_sum(dot[j].x);
        const float y = half_warp_reduce_sum(dot[j].y);
        if ((lane & 15) == 0) partial[j][tid/16] = x + y;
    }
    __syncthreads();
    const float sum = warp_reduce_sum(lane < 8 ? partial[warp][lane] : 0.0f);
    if (!lane) gates[t*C + warp] = 2.0f * sigmoidf_fast(sum * 0.25f);
}

static void launch_hc_mix_and_gates(
    const __nv_bfloat16* up, const __nv_bfloat16* H_norm, const uint16_t* W_inject,
    __nv_bfloat16* mixed, float* gates,
    int T, int hc_count, int hidden, cudaStream_t s) {
    const bool native = hc_count == ModelConfig::HC_COUNT && hidden == ModelConfig::HIDDEN_SIZE;
    const bool inject = W_inject && gates;
    // Keep independent blocks for short prompts and scalar loads for unaligned buffers.
    if (native && inject && T >= 128 &&
        !((reinterpret_cast<uintptr_t>(up) | reinterpret_cast<uintptr_t>(H_norm) |
           reinterpret_cast<uintptr_t>(W_inject) | reinterpret_cast<uintptr_t>(mixed)) & 3)) {
        hc_prefill_mix_gates_kernel<<<T, 128, 0, s>>>(
            reinterpret_cast<const __nv_bfloat162*>(up), reinterpret_cast<const __nv_bfloat162*>(H_norm),
            reinterpret_cast<const __nv_bfloat162*>(W_inject), reinterpret_cast<__nv_bfloat162*>(mixed), gates);
        return;
    }
    auto separate = [&]<bool Native>() {
        hc_sigmoid_mix_mean_kernel<Native><<<(T * hidden + 255) / 256, 256, 0, s>>>(
            up, H_norm, mixed, T, hc_count, hidden);
        if (inject)
            hc_inject_weights_kernel<Native><<<dim3(hc_count, T), 256, 0, s>>>(
                H_norm, W_inject, gates, T, hc_count, hc_count * hidden);
    };
    if (native) separate.template operator()<true>();
    else separate.template operator()<false>();
}

void launch_hc_mix_and_inject_bf16(
    const __nv_bfloat16* H_norm,
    const uint16_t* W_down_bf16,
    const uint16_t* W_up_bf16,
    const uint16_t* W_inject_bf16,
    __nv_bfloat16* d_mid,
    __nv_bfloat16* d_up,
    __nv_bfloat16* mixed_out,
    float* inject_out,
    int T, int hc_count, int hidden, int lowrank, cudaStream_t s) {
    if (T <= 0) return;
    int hc_hidden = hc_count * hidden;
    launch_bf16_linear(H_norm, W_down_bf16, d_mid, T, lowrank, hc_hidden, s);
    int mid_n = T * lowrank;
    hc_silu_div_kernel<<<(mid_n + 255) / 256, 256, 0, s>>>(d_mid, mid_n, 1.0f / static_cast<float>(hc_count));
    launch_bf16_linear(d_mid, W_up_bf16, d_up, T, hc_hidden, lowrank, s);
    launch_hc_mix_and_gates(d_up, H_norm, W_inject_bf16, mixed_out, inject_out, T, hc_count, hidden, s);
}

// Fused HC down_proj (W8 [lowrank, hc_hidden]) + silu(/hc_count) AND optional W_inject (BF16 [hc_count, hc_hidden])
// Blocks [0 .. lowrank-1] compute W_down + silu; blocks [lowrank .. lowrank+hc_count-1] compute W_inject in parallel.
template <int M_TILE>
__global__ void hc_down_silu_inject_w8_kernel(
    const __nv_bfloat16* __restrict__ H_norm,
    const uint32_t* __restrict__ W_down_packed,
    const uint16_t* __restrict__ W_down_scale,
    const uint16_t* __restrict__ W_inject_bf16,
    __nv_bfloat16* __restrict__ d_mid,
    float* __restrict__ inject_out,
    int T, int lowrank, int hc_count, int hc_hidden) {
    int bx = blockIdx.x;
    int m0 = blockIdx.y * M_TILE;
    float inv_hc = 1.0f / static_cast<float>(hc_count);
    __shared__ float partial[M_TILE][8];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int nwarps = blockDim.x >> 5;

    if (bx < lowrank) {
        const uint4* w = reinterpret_cast<const uint4*>(W_down_packed + static_cast<int64_t>(bx) * (hc_hidden >> 2));
        const uint16_t* sc = W_down_scale + static_cast<int64_t>(bx) * (hc_hidden >> 7);
        float acc[M_TILE];
#pragma unroll
        for (int tm = 0; tm < M_TILE; ++tm) acc[tm] = 0.0f;
        for (int idx = threadIdx.x; idx < (hc_hidden >> 4); idx += blockDim.x) {
            uint4 pw = w[idx];
            float s_val = f16_to_f32(sc[idx >> 3]);
            int b = idx * 4;
            if constexpr (M_TILE == 1) {
                if (m0 < T) {
                    const uint2* xr = reinterpret_cast<const uint2*>(H_norm + static_cast<int64_t>(m0) * hc_hidden);
                    float v = dot4_bf16_u2_q8(xr[b], pw.x) + dot4_bf16_u2_q8(xr[b + 1], pw.y)
                            + dot4_bf16_u2_q8(xr[b + 2], pw.z) + dot4_bf16_u2_q8(xr[b + 3], pw.w);
                    acc[0] += v * s_val;
                }
            } else {
                uint32_t words[4] = {pw.x, pw.y, pw.z, pw.w};
                float sum_t[M_TILE];
#pragma unroll
                for (int tm = 0; tm < M_TILE; ++tm) sum_t[tm] = 0.0f;
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    Deq4 q = dequant_q8_u32(words[p]);
#pragma unroll
                    for (int tm = 0; tm < M_TILE; ++tm) {
                        if (m0 + tm < T) {
                            const uint2* xr = reinterpret_cast<const uint2*>(H_norm + static_cast<int64_t>(m0 + tm) * hc_hidden);
                            sum_t[tm] += dot4_bf16_u2_pre(xr[b + p], q);
                        }
                    }
                }
#pragma unroll
                for (int tm = 0; tm < M_TILE; ++tm) acc[tm] += sum_t[tm] * s_val;
            }
        }
#pragma unroll
        for (int tm = 0; tm < M_TILE; ++tm) {
            float v = warp_reduce_sum(acc[tm]);
            if (lane == 0) partial[tm][warp] = v;
        }
        __syncthreads();
        if (warp == 0) {
#pragma unroll
            for (int tm = 0; tm < M_TILE; ++tm) {
                if (m0 + tm < T) {
                    float tot = warp_reduce_sum(lane < nwarps ? partial[tm][lane] : 0.0f);
                    if (lane == 0) {
                        d_mid[static_cast<int64_t>(m0 + tm) * lowrank + bx] = __float2bfloat16(siluf_fast(tot * inv_hc));
                    }
                }
            }
        }
    } else if (W_inject_bf16 != nullptr && inject_out != nullptr) {
        int s = bx - lowrank;
        if (s >= hc_count) return;
        const uint4* ws4 = reinterpret_cast<const uint4*>(W_inject_bf16 + static_cast<int64_t>(s) * hc_hidden);
        float acc[M_TILE];
#pragma unroll
        for (int tm = 0; tm < M_TILE; ++tm) acc[tm] = 0.0f;
        for (int i = threadIdx.x; i < (hc_hidden >> 3); i += blockDim.x) {
            uint4 wv = ws4[i];
            const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
            float2 w0 = __bfloat1622float2(wp[0]), w1 = __bfloat1622float2(wp[1]);
            float2 w2 = __bfloat1622float2(wp[2]), w3 = __bfloat1622float2(wp[3]);
#pragma unroll
            for (int tm = 0; tm < M_TILE; ++tm) {
                if (m0 + tm < T) {
                    uint4 xv = reinterpret_cast<const uint4*>(H_norm + static_cast<int64_t>(m0 + tm) * hc_hidden)[i];
                    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    float2 x0 = __bfloat1622float2(xp[0]), x1 = __bfloat1622float2(xp[1]);
                    float2 x2 = __bfloat1622float2(xp[2]), x3 = __bfloat1622float2(xp[3]);
                    acc[tm] = fmaf(x0.x, w0.x, acc[tm]); acc[tm] = fmaf(x0.y, w0.y, acc[tm]);
                    acc[tm] = fmaf(x1.x, w1.x, acc[tm]); acc[tm] = fmaf(x1.y, w1.y, acc[tm]);
                    acc[tm] = fmaf(x2.x, w2.x, acc[tm]); acc[tm] = fmaf(x2.y, w2.y, acc[tm]);
                    acc[tm] = fmaf(x3.x, w3.x, acc[tm]); acc[tm] = fmaf(x3.y, w3.y, acc[tm]);
                }
            }
        }
#pragma unroll
        for (int tm = 0; tm < M_TILE; ++tm) {
            float v = warp_reduce_sum(acc[tm]);
            if (lane == 0) partial[tm][warp] = v;
        }
        __syncthreads();
        if (warp == 0) {
#pragma unroll
            for (int tm = 0; tm < M_TILE; ++tm) {
                if (m0 + tm < T) {
                    float tot = warp_reduce_sum(lane < nwarps ? partial[tm][lane] : 0.0f);
                    if (lane == 0) {
                        inject_out[(m0 + tm) * hc_count + s] = 2.0f * sigmoidf_fast(tot * inv_hc);
                    }
                }
            }
        }
    }
}

template <int M_TILE>
__global__ void hc_up_sigmoid_mix_w8_kernel(
    const __nv_bfloat16* __restrict__ d_mid,
    const uint32_t* __restrict__ W_up_packed,
    const uint16_t* __restrict__ W_up_scale,
    const __nv_bfloat16* __restrict__ H_norm,
    __nv_bfloat16* __restrict__ mixed_out,
    int T, int hc_count, int hidden, int lowrank) {
    int m0 = blockIdx.y * M_TILE;
    int m_cnt = T - m0;
    if (m_cnt <= 0) return;
    if (m_cnt > M_TILE) m_cnt = M_TILE;

    __shared__ __nv_bfloat16 s_mid[M_TILE > 1 ? (M_TILE * 256) : 1];
    if constexpr (M_TILE > 1) {
        for (int tm = 0; tm < m_cnt; ++tm) {
            const __nv_bfloat16* mid_t = d_mid + static_cast<int64_t>(m0 + tm) * lowrank;
            for (int i = threadIdx.x; i < (lowrank >> 3); i += blockDim.x) {
                reinterpret_cast<uint4*>(s_mid + tm * 256)[i] = reinterpret_cast<const uint4*>(mid_t)[i];
            }
        }
        __syncthreads();
    }

    int hw = threadIdx.x >> 4;
    int hlane = threadIdx.x & 15;
    int d = blockIdx.x * 8 + hw;
    if (d >= hidden) return;

    int n_u4 = lowrank >> 4;
    int words_per_row = lowrank >> 2;
    int scales_per_row = lowrank >> 7;
    int wbase = hlane << 2;
    uint2 m1_0 = {}, m1_1 = {}, m1_2 = {}, m1_3 = {};
    if constexpr (M_TILE == 1) {
        if (hlane < n_u4) {
            const uint2* mid2 = reinterpret_cast<const uint2*>(d_mid);
            m1_0 = mid2[wbase + 0];
            m1_1 = mid2[wbase + 1];
            m1_2 = mid2[wbase + 2];
            m1_3 = mid2[wbase + 3];
        }
    }

    float sum[M_TILE];
#pragma unroll
    for (int tm = 0; tm < M_TILE; ++tm) sum[tm] = 0.0f;

    for (int s = 0; s < hc_count; ++s) {
        int row = s * hidden + d;
        uint4 pw4 = {};
        float sc = 0.0f;
        if (hlane < n_u4) {
            const uint4* wn4 = reinterpret_cast<const uint4*>(W_up_packed + static_cast<int64_t>(row) * words_per_row);
            const uint16_t* sn = W_up_scale + static_cast<int64_t>(row) * scales_per_row;
            pw4 = wn4[hlane];
            sc = f16_to_f32(sn[hlane >> 3]);
        }
        if constexpr (M_TILE == 1) {
            float acc = 0.0f;
            if (0 < m_cnt && hlane < n_u4) {
                float v = dot4_bf16_u2_q8(m1_0, pw4.x)
                        + dot4_bf16_u2_q8(m1_1, pw4.y)
                        + dot4_bf16_u2_q8(m1_2, pw4.z)
                        + dot4_bf16_u2_q8(m1_3, pw4.w);
                acc = v * sc;
            }
            acc = half_warp_reduce_sum(acc);
            if (hlane == 0 && 0 < m_cnt) {
                const __nv_bfloat16* H_t = H_norm + static_cast<int64_t>(m0) * (hc_count * hidden);
                sum[0] += sigmoidf_fast(acc) * __bfloat162float(H_t[row]);
            }
        } else {
            float acc_t[M_TILE];
#pragma unroll
            for (int tm = 0; tm < M_TILE; ++tm) acc_t[tm] = 0.0f;
            if (hlane < n_u4) {
                uint32_t words[4] = {pw4.x, pw4.y, pw4.z, pw4.w};
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    Deq4 q = dequant_q8_u32(words[p]);
#pragma unroll
                    for (int tm = 0; tm < M_TILE; ++tm) {
                        if (tm < m_cnt) {
                            const uint2* mid2 = reinterpret_cast<const uint2*>(s_mid + tm * 256);
                            acc_t[tm] += dot4_bf16_u2_pre(mid2[wbase + p], q);
                        }
                    }
                }
            }
#pragma unroll
            for (int tm = 0; tm < M_TILE; ++tm) {
                float acc = half_warp_reduce_sum(acc_t[tm] * sc);
                if (hlane == 0 && tm < m_cnt) {
                    const __nv_bfloat16* H_t = H_norm + static_cast<int64_t>(m0 + tm) * (hc_count * hidden);
                    sum[tm] += sigmoidf_fast(acc) * __bfloat162float(H_t[row]);
                }
            }
        }
    }
    if (hlane == 0) {
        float inv_hc = 1.0f / static_cast<float>(hc_count);
#pragma unroll
        for (int tm = 0; tm < M_TILE; ++tm) {
            if (tm < m_cnt) {
                mixed_out[static_cast<int64_t>(m0 + tm) * hidden + d] = __float2bfloat16(sum[tm] * inv_hc);
            }
        }
    }
}

// Both projections use one scale per 128 weights, and sum four FP32
// dot products before applying that scale. Unpack once for all input rows.
struct HcW8x16 {
    Deq4 q0, q1, q2, q3;

    __device__ __forceinline__ explicit HcW8x16(uint4 w)
        : q0(dequant_q8_u32(w.x)), q1(dequant_q8_u32(w.y)),
          q2(dequant_q8_u32(w.z)), q3(dequant_q8_u32(w.w)) {}

    __device__ __forceinline__ float dot(uint4 lo, uint4 hi) const {
        float sum = 0.0f;
        sum += dot4_bf16_u2_pre(make_uint2(lo.x, lo.y), q0);
        sum += dot4_bf16_u2_pre(make_uint2(lo.z, lo.w), q1);
        sum += dot4_bf16_u2_pre(make_uint2(hi.x, hi.y), q2);
        sum += dot4_bf16_u2_pre(make_uint2(hi.z, hi.w), q3);
        return sum;
    }
};

// One block per down-projection channel. Keep the original 256-way K
// partition and both reduction trees, with one finishing warp per input row.
template<int Rows>
__global__ void hc_down_silu_inject_w8_rows_kernel(
    const __nv_bfloat16* __restrict__ H_norm,
    const uint32_t* __restrict__ packed, const uint16_t* __restrict__ scales,
    const uint16_t* __restrict__ inject,
    __nv_bfloat16* __restrict__ mid, float* __restrict__ inject_out) {
    constexpr int D = ModelConfig::HC_HIDDEN_SIZE, R = ModelConfig::HC_LOWRANK;
    constexpr int C = ModelConfig::HC_COUNT;
    static_assert(D == 8192 && C == 4 && Rows >= 2 && Rows <= 8);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int row = int(blockIdx.x) - (int(gridDim.x) - R);
    const auto* x = reinterpret_cast<const uint4*>(H_norm);
    __shared__ float partial[Rows][8];

    // Issue the optional injection work first. Each block computes one
    // (token, stream) dot, so the four long BF16 rows cannot serialize a tile.
    if (row < 0) {
        const int t = blockIdx.x / C, stream = blockIdx.x % C;
        const auto* w = reinterpret_cast<const uint4*>(inject) + stream * (D / 8);
        float acc = 0.0f;
#pragma unroll
        for (int j = 0; j < D / (8 * 256); ++j) {
            const int k = j * 256 + tid;
            uint4 xv = x[t * (D / 8) + k], wv = w[k];
            const auto* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
            const auto* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 xf = __bfloat1622float2(xp[p]), wf = __bfloat1622float2(wp[p]);
                acc = fmaf(xf.x, wf.x, acc);
                acc = fmaf(xf.y, wf.y, acc);
            }
        }
        acc = warp_reduce_sum(acc);
        if (!lane) partial[0][warp] = acc;
        __syncthreads();
        if (!warp) {
            const float total = warp_reduce_sum(lane < 8 ? partial[0][lane] : 0.0f);
            if (!lane) inject_out[blockIdx.x] = 2.0f * sigmoidf_fast(total * 0.25f);
        }
        return;
    }

    float acc[Rows] = {};
#pragma unroll 1
    for (int j = 0; j < D / (16 * 256); ++j) {
        const int k = j * 256 + tid;
        const HcW8x16 w(reinterpret_cast<const uint4*>(packed)[row * (D / 16) + k]);
        const float scale = f16_to_f32(scales[row * (D / 128) + k / 8]);
#pragma unroll
        for (int t = 0; t < Rows; ++t) {
            const auto* a = x + t * (D / 8) + k * 2;
            acc[t] += w.dot(a[0], a[1]) * scale;
        }
    }
#pragma unroll
    for (int t = 0; t < Rows; ++t) {
        float v = warp_reduce_sum(acc[t]);
        if (!lane) partial[t][warp] = v;
    }
    __syncthreads();
    if (warp < Rows) {
        const float total = warp_reduce_sum(lane < 8 ? partial[warp][lane] : 0.0f);
        if (!lane) mid[warp * R + row] = __float2bfloat16(siluf_fast(total * 0.25f));
    }
}

// Each half-warp owns a (stream, channel) projection. The four streams
// run in parallel, but their gates still mix in ascending stream order.
template<int Rows>
__global__ void hc_up_sigmoid_mix_w8_rows_kernel(
    const __nv_bfloat16* __restrict__ mid,
    const uint32_t* __restrict__ packed, const uint16_t* __restrict__ scales,
    const __nv_bfloat16* __restrict__ H_norm, __nv_bfloat16* __restrict__ mixed) {
    constexpr int H = ModelConfig::HIDDEN_SIZE, C = ModelConfig::HC_COUNT, cols = 4;
    static_assert(C == 4 && ModelConfig::HC_LOWRANK == 256 && Rows >= 2 && Rows <= 8);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, half_lane = tid & 15;
    const int first = blockIdx.x * cols, col = (tid >> 4) % cols, stream = (tid >> 4) / cols;
    const int row = stream * H + first + col;
    __shared__ uint4 tile[Rows][2][16];
    __shared__ float projected[C][Rows * cols];

    // One warp per token. Separate the two vectors consumed by each
    // half-warp lane so neighboring lanes read consecutive shared vectors.
    if (warp < Rows)
        tile[warp][lane >> 4][half_lane] =
            reinterpret_cast<const uint4*>(mid)[warp * 32 + half_lane * 2 + (lane >> 4)];
    const HcW8x16 w(reinterpret_cast<const uint4*>(packed)[row * 16 + half_lane]);
    const float scale = f16_to_f32(scales[row * 2 + half_lane / 8]);
    const int t_out = tid / cols, d_out = first + tid % cols;
    float h[C];
    if (tid < Rows * cols) {
#pragma unroll
        for (int s = 0; s < C; ++s)
            h[s] = __bfloat162float(H_norm[(t_out * C + s) * H + d_out]);
    }
    __syncthreads();
#pragma unroll
    for (int t = 0; t < Rows; ++t) {
        float v = w.dot(tile[t][0][half_lane], tile[t][1][half_lane]);
        v = half_warp_reduce_sum(v * scale);
        if (!half_lane) projected[stream][t * cols + col] = v;
    }
    __syncthreads();
    if (tid < Rows * cols) {
        float sum = 0.0f;
#pragma unroll
        for (int s = 0; s < C; ++s)
            sum += sigmoidf_fast(projected[s][tid]) * h[s];
        mixed[t_out * H + d_out] = __float2bfloat16(sum * 0.25f);
    }
}

void launch_hc_mix_and_inject_w8(
    const __nv_bfloat16* H_norm,
    const uint32_t* W_down_packed, const uint16_t* W_down_scale,
    const uint32_t* W_up_packed, const uint16_t* W_up_scale,
    const uint16_t* W_inject_bf16,
    __nv_bfloat16* d_mid,
    __nv_bfloat16* d_up,
    __nv_bfloat16* mixed_out,
    float* inject_out,
    int T, int hc_count, int hidden, int lowrank, cudaStream_t s,
    bool match_decode) {
    if (T <= 0) return;
    if (T >= 2 && T <= 8 && hc_count == ModelConfig::HC_COUNT &&
        hidden == ModelConfig::HIDDEN_SIZE && lowrank == ModelConfig::HC_LOWRANK &&
        (reinterpret_cast<uintptr_t>(H_norm) & 15) == 0) {
        const int blocks = lowrank + ((W_inject_bf16 && inject_out) ? hc_count * T : 0);
        auto launch = [&]<int Rows>() {
            hc_down_silu_inject_w8_rows_kernel<Rows><<<blocks, 256, 0, s>>>(
                H_norm, W_down_packed, W_down_scale, W_inject_bf16, d_mid, inject_out);
            hc_up_sigmoid_mix_w8_rows_kernel<Rows><<<hidden / 4, 256, 0, s>>>(
                d_mid, W_up_packed, W_up_scale, H_norm, mixed_out);
        };
        switch (T) {
            case 2: return launch.template operator()<2>();
            case 3: return launch.template operator()<3>();
            case 4: return launch.template operator()<4>();
            case 5: return launch.template operator()<5>();
            case 6: return launch.template operator()<6>();
            case 7: return launch.template operator()<7>();
            case 8: return launch.template operator()<8>();
        }
    }
    int hc_hidden = hc_count * hidden;
    if ((match_decode || T < 16) && lowrank <= 512 && hc_hidden >= 4096 && (hc_hidden & 15) == 0 &&
        lowrank <= 256 && (lowrank & 15) == 0) {
        int down_blocks = lowrank + ((W_inject_bf16 != nullptr && inject_out != nullptr) ? hc_count : 0);
        if (T == 1) {
            hc_down_silu_inject_w8_kernel<1><<<dim3(down_blocks, 1), 256, 0, s>>>(
                H_norm, W_down_packed, W_down_scale, W_inject_bf16, d_mid, inject_out, T, lowrank, hc_count, hc_hidden);
            hc_up_sigmoid_mix_w8_kernel<1><<<dim3((hidden + 7) / 8, 1), 128, 0, s>>>(
                d_mid, W_up_packed, W_up_scale, H_norm, mixed_out, T, hc_count, hidden, lowrank);
        } else if (T <= 5) {
            hc_down_silu_inject_w8_kernel<5><<<dim3(down_blocks, 1), 256, 0, s>>>(
                H_norm, W_down_packed, W_down_scale, W_inject_bf16, d_mid, inject_out, T, lowrank, hc_count, hc_hidden);
            hc_up_sigmoid_mix_w8_kernel<5><<<dim3((hidden + 7) / 8, 1), 128, 0, s>>>(
                d_mid, W_up_packed, W_up_scale, H_norm, mixed_out, T, hc_count, hidden, lowrank);
        } else {
            hc_down_silu_inject_w8_kernel<8><<<dim3(down_blocks, (T + 7) / 8), 256, 0, s>>>(
                H_norm, W_down_packed, W_down_scale, W_inject_bf16, d_mid, inject_out, T, lowrank, hc_count, hc_hidden);
            hc_up_sigmoid_mix_w8_kernel<8><<<dim3((hidden + 7) / 8, (T + 7) / 8), 128, 0, s>>>(
                d_mid, W_up_packed, W_up_scale, H_norm, mixed_out, T, hc_count, hidden, lowrank);
        }
        return;
    }
    launch_w8a16_linear(H_norm, W_down_packed, W_down_scale, d_mid, T, lowrank, hc_hidden, s);
    int mid_n = T * lowrank;
    hc_silu_div_kernel<<<(mid_n + 255) / 256, 256, 0, s>>>(d_mid, mid_n, 1.0f / static_cast<float>(hc_count));
    launch_w8a16_linear(d_mid, W_up_packed, W_up_scale, d_up, T, hc_hidden, lowrank, s);
    launch_hc_mix_and_gates(d_up, H_norm, W_inject_bf16, mixed_out, inject_out, T, hc_count, hidden, s);
}

__global__ void hc_inject_add_vec8_kernel(
    __nv_bfloat16* __restrict__ H,
    const __nv_bfloat16* __restrict__ block_out,
    const float* __restrict__ inject_w,
    int T, int hc_count, int hidden) {
    int n4 = hidden >> 3;
    int idx4 = blockIdx.x * blockDim.x + threadIdx.x;
    int total4 = T * hc_count * n4;
    if (idx4 >= total4) return;
    int t = idx4 / (hc_count * n4);
    int rem = idx4 % (hc_count * n4);
    int s = rem / n4;
    int d4 = rem % n4;
    float w = inject_w[t * hc_count + s];
    uint4 hv = reinterpret_cast<uint4*>(H)[idx4];
    uint4 yv = reinterpret_cast<const uint4*>(block_out + static_cast<int64_t>(t) * hidden)[d4];
    __nv_bfloat162* hp = reinterpret_cast<__nv_bfloat162*>(&hv);
    const __nv_bfloat162* yp = reinterpret_cast<const __nv_bfloat162*>(&yv);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 hf = __bfloat1622float2(hp[j]);
        float2 yf = __bfloat1622float2(yp[j]);
        hp[j] = __floats2bfloat162_rn(fmaf(w, yf.x, hf.x), fmaf(w, yf.y, hf.y));
    }
    reinterpret_cast<uint4*>(H)[idx4] = hv;
}

__global__ void hc_inject_add_kernel(
    __nv_bfloat16* __restrict__ H,
    const __nv_bfloat16* __restrict__ block_out,
    const float* __restrict__ inject_w,
    int T, int hc_count, int hidden) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = T * hc_count * hidden;
    if (idx >= total) return;
    int t = idx / (hc_count * hidden);
    int rem = idx % (hc_count * hidden);
    int s = rem / hidden;
    int d = rem % hidden;
    float h = __bfloat162float(H[idx]);
    float y = __bfloat162float(block_out[static_cast<int64_t>(t) * hidden + d]);
    H[idx] = __float2bfloat16(h + inject_w[t * hc_count + s] * y);
}

// Fused HC inject_add + grouped Gemma RMSNorm:
// Updates H[t,s,d] += inject_w[t,s] * block_out[t,d] and immediately computes
// H_norm_out[t,s,d] = rmsnorm(H[t,s,:]) * (1 + hc_norm[s,d]) in a single pass!
template<bool Fixed>
__global__ void hc_inject_and_gemma_rmsnorm_kernel(
    __nv_bfloat16* __restrict__ H,
    const __nv_bfloat16* __restrict__ block_out,
    const float* __restrict__ inject_w,
    const uint16_t* __restrict__ hc_norm_bf16,
    __nv_bfloat16* __restrict__ H_norm_out,
    int T, int hc_count, int hidden, float eps) {
    if constexpr (Fixed) {
        hidden = 2048;
        hc_count = 4;
    }
    int s = blockIdx.x % hc_count;
    int t = blockIdx.x / hc_count;
    if (t >= T) return;

    int64_t row_off = (static_cast<int64_t>(t) * hc_count + s) * hidden;
    uint4* h4 = reinterpret_cast<uint4*>(H + row_off);
    const uint4* y4 = reinterpret_cast<const uint4*>(block_out + static_cast<int64_t>(t) * hidden);
    const uint4* w4 = reinterpret_cast<const uint4*>(hc_norm_bf16 + static_cast<int64_t>(s) * hidden);
    uint4* n4 = reinterpret_cast<uint4*>(H_norm_out + row_off);
    float iw = inject_w[t * hc_count + s];
    int n_u4 = hidden >> 3;

    const int stride = Fixed ? 256 : blockDim.x;
    const bool cache = n_u4 <= stride;
    // One 256-thread block covers the entire fixed-width row. Load
    // the norm weights before reducing so the second pass can stay in registers.
    uint4 norm;
    if constexpr (Fixed) norm = w4[threadIdx.x];

    // Pass 1: update H in-place and accumulate sum_sq
    float sum_sq = 0.0f;
    uint4 hv_cached = make_uint4(0, 0, 0, 0);
    for (int i = threadIdx.x; i < n_u4; i += stride) {
        uint4 hv = h4[i];
        uint4 yv = y4[i];
        __nv_bfloat162* hp = reinterpret_cast<__nv_bfloat162*>(&hv);
        const __nv_bfloat162* yp = reinterpret_cast<const __nv_bfloat162*>(&yv);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 hf = __bfloat1622float2(hp[j]);
            float2 yf = __bfloat1622float2(yp[j]);
            float nx = fmaf(iw, yf.x, hf.x);
            float ny = fmaf(iw, yf.y, hf.y);
            __nv_bfloat162 bn = __floats2bfloat162_rn(nx, ny);
            hp[j] = bn;
            float2 bf = __bfloat1622float2(bn);
            sum_sq = fmaf(bf.x, bf.x, sum_sq);
            sum_sq = fmaf(bf.y, bf.y, sum_sq);
        }
        h4[i] = hv;
        if (cache) hv_cached = hv;
    }

    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    sum_sq = warp_reduce_sum(sum_sq);
    if (lane == 0) smem[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < ((blockDim.x + 31) >> 5)) ? smem[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) smem[0] = rsqrtf(tot / static_cast<float>(hidden) + eps);
    }
    __syncthreads();
    float inv_rms = smem[0];

    // Pass 2: normalize H (register-cached when n_u4 <= blockDim.x) -> H_norm_out
    for (int i = threadIdx.x; i < n_u4; i += stride) {
        uint4 hv = cache ? hv_cached : h4[i];
        uint4 wv = Fixed ? norm : w4[i];
        const __nv_bfloat162* hp = reinterpret_cast<const __nv_bfloat162*>(&hv);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        uint4 out4;
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out4);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 hf = __bfloat1622float2(hp[j]);
            float2 wf = __bfloat1622float2(wp[j]);
            op[j] = __floats2bfloat162_rn(hf.x * inv_rms * (1.0f + wf.x),
                                          hf.y * inv_rms * (1.0f + wf.y));
        }
        n4[i] = out4;
    }
}

void launch_hc_inject_and_gemma_rmsnorm(
    __nv_bfloat16* H, const __nv_bfloat16* block_out, const float* inject_w,
    const uint16_t* hc_norm_bf16, __nv_bfloat16* H_norm_out,
    int T, int hc_count, int hidden, float eps, cudaStream_t s) {
    if (T <= 0 || hc_count <= 0) return;
    if (T <= 8 && hidden == 2048 && hc_count == 4) {
        hc_inject_and_gemma_rmsnorm_kernel<true><<<T * hc_count, 256, 0, s>>>(
            H, block_out, inject_w, hc_norm_bf16, H_norm_out, T, hc_count, hidden, eps);
    } else if ((hidden & 7) == 0) {
        hc_inject_and_gemma_rmsnorm_kernel<false><<<T * hc_count, 256, 0, s>>>(
            H, block_out, inject_w, hc_norm_bf16, H_norm_out, T, hc_count, hidden, eps);
    } else {
        launch_hc_inject_add(H, block_out, inject_w, T, hc_count, hidden, s);
        launch_grouped_gemma_rmsnorm(H, hc_norm_bf16, H_norm_out, T, hc_count, hidden, eps, s);
    }
}

__device__ __forceinline__ uint32_t float_to_ordered_u32(float v);

// Normalize just the selected logits in both single-token and batched
// verification paths. A full softmax followed by renormalization rounds twice.
__device__ __forceinline__ void decode_topk_256(
    const float* router_logits, int* router_topk_ids, float* router_topk_weights, int router_top_k) {
    const int lane = threadIdx.x & 31;
    float v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = router_logits[i * 32 + lane];
    float max_top = -FLT_MAX, w_sum = 0.0f;
    int id = 256;
    float weight = 0.0f;
    for (int k = 0; k < router_top_k; ++k) {
        // A reverse scan replaces ties with the lower ID. NaN and -inf
        // cannot beat the (-FLT_MAX, 256) sentinel. -FLT_MAX itself can.
        float best_l = -FLT_MAX;
        int best_e = 256;
#pragma unroll
        for (int i = 7; i >= 0; --i) {
            if (v[i] >= best_l) {
                best_l = v[i];
                best_e = i * 32 + lane;
            }
        }
        // The ordered key merges signed zeros. Recover the winning lane's
        // original float, including its sign. All-invalid rows read lane 0.
        unsigned key = float_to_ordered_u32(best_l);
        unsigned max_key = __reduce_max_sync(0xffffffffu, key);
        best_e = __reduce_min_sync(0xffffffffu, key == max_key ? best_e : 256);
        best_l = __shfl_sync(0xffffffffu, best_l, best_e & 31);

        // Same ordered FP32 accumulation in every lane. Lane k owns the
        // kth result until normalization, avoiding a global read after write.
        if (k == 0) max_top = best_l;
        float w = __expf(best_l - max_top);
        w_sum += w;
        if (k == lane) {
            id = best_e;
            weight = w;
        }
        if (k >= 32 && lane == 0) {
            router_topk_ids[k] = best_e;
            router_topk_weights[k] = w;
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (i * 32 + lane == best_e) v[i] = -FLT_MAX;
        }
    }
    if (lane < router_top_k) {
        router_topk_ids[lane] = id;
        if (w_sum > 0.0f) {
            float inv_w = 1.0f / w_sum;
            weight *= inv_w;
            // Only nonstandard k > 32 needs the original in-place tail.
            if (lane == 0) {
                for (int k = 32; k < router_top_k; ++k) router_topk_weights[k] *= inv_w;
            }
        }
        router_topk_weights[lane] = weight;
    }
}

__global__ void moe_router_verify_topk_kernel(const float* logits, int* ids, float* weights, int k) {
    decode_topk_256(logits + blockIdx.x * 256, ids + blockIdx.x * k, weights + blockIdx.x * k, k);
}

__global__ void __launch_bounds__(256, 4) hc_full_m1_coop_kernel(
    __nv_bfloat16* __restrict__ H,
    const __nv_bfloat16* __restrict__ block_out,
    const float* prev_inject_w,          // may alias inject_out
    const uint16_t* __restrict__ hc_norm_bf16,
    __nv_bfloat16* __restrict__ H_norm,
    const uint32_t* __restrict__ W_down_packed,
    const uint16_t* __restrict__ W_down_scale,
    const uint32_t* __restrict__ W_up_packed,
    const uint16_t* __restrict__ W_up_scale,
    const uint16_t* __restrict__ W_inject_bf16,
    __nv_bfloat16* __restrict__ d_mid,
    __nv_bfloat16* __restrict__ mixed_out,
    float* inject_out,                   // may alias prev_inject_w
    float eps,
    const uint16_t* __restrict__ W_router_bf16,
    float* __restrict__ router_logits,
    int32_t* __restrict__ router_topk_ids,
    float* __restrict__ router_topk_weights,
    int router_num_experts, int router_top_k) {
    constexpr int hc_count = ModelConfig::HC_COUNT, hidden = ModelConfig::HIDDEN_SIZE;
    constexpr int lowrank = ModelConfig::HC_LOWRANK;
    static_assert(hc_count == 4 && hidden == 2048 && lowrank == 256);
    namespace cg = cooperative_groups;
    cg::grid_group grid = cg::this_grid();

    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    constexpr int nwarps = 8;
    constexpr int hc_hidden = hc_count * hidden;
    float inv_hc = 1.0f / static_cast<float>(hc_count);
    __shared__ float smem[32];

    // Phase 1: optional inject_add + grouped Gemma RMSNorm -> H_norm
    if (blockIdx.x < static_cast<unsigned>(hc_count)) {
        int s = blockIdx.x;
        int64_t row_off = static_cast<int64_t>(s) * hidden;
        uint4* h4 = reinterpret_cast<uint4*>(H + row_off);
        const uint4* w4 = reinterpret_cast<const uint4*>(hc_norm_bf16 + row_off);
        uint4* n4 = reinterpret_cast<uint4*>(H_norm + row_off);
        uint4 hv = h4[tid];
        auto* hp = reinterpret_cast<__nv_bfloat162*>(&hv);
        if (block_out && prev_inject_w) {
            const uint4 yv = reinterpret_cast<const uint4*>(block_out)[tid];
            const auto* yp = reinterpret_cast<const __nv_bfloat162*>(&yv);
            const float iw = prev_inject_w[s];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 hf = __bfloat1622float2(hp[j]);
                float2 yf = __bfloat1622float2(yp[j]);
                hp[j] = __floats2bfloat162_rn(fmaf(iw, yf.x, hf.x), fmaf(iw, yf.y, hf.y));
            }
            h4[tid] = hv;
        }
        float sum_sq = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 bf = __bfloat1622float2(hp[j]);
            sum_sq = fmaf(bf.x, bf.x, sum_sq);
            sum_sq = fmaf(bf.y, bf.y, sum_sq);
        }

        sum_sq = warp_reduce_sum(sum_sq);
        if (lane == 0) smem[warp] = sum_sq;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < nwarps) ? smem[lane] : 0.0f;
            tot = warp_reduce_sum(tot);
            if (lane == 0) smem[0] = rsqrtf(tot / static_cast<float>(hidden) + eps);
        }
        __syncthreads();
        float inv_rms = smem[0];

        uint4 wv = w4[tid];
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        uint4 out4;
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out4);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 hf = __bfloat1622float2(hp[j]);
            float2 wf = __bfloat1622float2(wp[j]);
            op[j] = __floats2bfloat162_rn(hf.x * inv_rms * (1.0f + wf.x),
                                          hf.y * inv_rms * (1.0f + wf.y));
        }
        n4[tid] = out4;
    }

    grid.sync();

    // Phase 2: H_norm @ W_down (W8) + SiLU -> d_mid, H_norm @ W_inject -> inject_out
    int total_down = lowrank + ((W_inject_bf16 != nullptr && inject_out != nullptr) ? hc_count : 0);
    const uint4* xr4 = reinterpret_cast<const uint4*>(H_norm);
    for (int row = blockIdx.x; row < total_down; row += gridDim.x) {
        if (row < lowrank) {
            const uint4* w = reinterpret_cast<const uint4*>(
                W_down_packed + static_cast<int64_t>(row) * (hc_hidden >> 2));
            const uint16_t* sc = W_down_scale + static_cast<int64_t>(row) * (hc_hidden >> 7);
            float acc = 0.0f;
            for (int idx = tid; idx < (hc_hidden >> 4); idx += 256) {
                uint4 pw = __ldg(&w[idx]);
                float s_val = f16_to_f32(__ldg(&sc[idx >> 3]));
                uint4 x0 = xr4[2 * idx], x1 = xr4[2 * idx + 1];
                float v = dot4_bf16_u2_q8(make_uint2(x0.x, x0.y), pw.x) + dot4_bf16_u2_q8(make_uint2(x0.z, x0.w), pw.y)
                        + dot4_bf16_u2_q8(make_uint2(x1.x, x1.y), pw.z) + dot4_bf16_u2_q8(make_uint2(x1.z, x1.w), pw.w);
                acc += v * s_val;
            }
            float v = warp_reduce_sum(acc);
            if (lane == 0) smem[warp] = v;
            __syncthreads();
            if (warp == 0) {
                float tot = warp_reduce_sum(lane < nwarps ? smem[lane] : 0.0f);
                if (lane == 0) d_mid[row] = __float2bfloat16(siluf_fast(tot * inv_hc));
            }
        } else {
            int s = row - lowrank;
            const uint4* ws4 = reinterpret_cast<const uint4*>(
                W_inject_bf16 + static_cast<int64_t>(s) * hc_hidden);
            float acc = 0.0f;
            for (int i = tid; i < (hc_hidden >> 3); i += 256) {
                uint4 wv = __ldg(&ws4[i]);
                uint4 xv = xr4[i];
                const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
                const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
                float2 w0 = __bfloat1622float2(wp[0]), w1 = __bfloat1622float2(wp[1]);
                float2 w2 = __bfloat1622float2(wp[2]), w3 = __bfloat1622float2(wp[3]);
                float2 x0 = __bfloat1622float2(xp[0]), x1 = __bfloat1622float2(xp[1]);
                float2 x2 = __bfloat1622float2(xp[2]), x3 = __bfloat1622float2(xp[3]);
                acc = fmaf(x0.x, w0.x, acc); acc = fmaf(x0.y, w0.y, acc);
                acc = fmaf(x1.x, w1.x, acc); acc = fmaf(x1.y, w1.y, acc);
                acc = fmaf(x2.x, w2.x, acc); acc = fmaf(x2.y, w2.y, acc);
                acc = fmaf(x3.x, w3.x, acc); acc = fmaf(x3.y, w3.y, acc);
            }
            float v = warp_reduce_sum(acc);
            if (lane == 0) smem[warp] = v;
            __syncthreads();
            if (warp == 0) {
                float tot = warp_reduce_sum(lane < nwarps ? smem[lane] : 0.0f);
                if (lane == 0) inject_out[s] = 2.0f * sigmoidf_fast(tot * inv_hc);
            }
        }
        if (row + gridDim.x < total_down) __syncthreads();
    }

    grid.sync();

    // Phase 3: d_mid @ W_up (W8) + sigmoid-weighted mix over H_norm -> mixed_out
    // Exact s=0..3 accumulation order for bit-exactness.
    int half = (tid >> 4) & 1;
    int hlane = tid & 15;
    int words_per_row = lowrank >> 2;
    int scales_per_row = lowrank >> 7;

    const uint4* mid4 = reinterpret_cast<const uint4*>(d_mid);
    uint4 x0 = mid4[2 * hlane], x1 = mid4[2 * hlane + 1];
    uint2 m0 = make_uint2(x0.x, x0.y), m1 = make_uint2(x0.z, x0.w);
    uint2 m2 = make_uint2(x1.x, x1.y), m3 = make_uint2(x1.z, x1.w);

    int n_groups = hidden >> 3;
    for (int grp = blockIdx.x; grp < n_groups; grp += gridDim.x) {
        int d = grp * 8 + warp;
        int s_begin = half * 2;
        float sig0 = 0.0f, h0 = 0.0f, sig1 = 0.0f, h1 = 0.0f;
#pragma unroll
        for (int ds = 0; ds < 2; ++ds) {
            int s = s_begin + ds;
            int row = s * hidden + d;
            const uint4* wn4 = reinterpret_cast<const uint4*>(
                W_up_packed + static_cast<int64_t>(row) * words_per_row);
            const uint16_t* sn = W_up_scale + static_cast<int64_t>(row) * scales_per_row;
            uint4 pw4 = __ldg(&wn4[hlane]);
            float sc = f16_to_f32(__ldg(&sn[hlane >> 3]));
            float acc = (dot4_bf16_u2_q8(m0, pw4.x) + dot4_bf16_u2_q8(m1, pw4.y)
                 + dot4_bf16_u2_q8(m2, pw4.z) + dot4_bf16_u2_q8(m3, pw4.w)) * sc;
            acc = half_warp_reduce_sum(acc);
            if (hlane == 0) {
                float sv = sigmoidf_fast(acc);
                float hv = __bfloat162float(H_norm[row]);
                if (ds == 0) { sig0 = sv; h0 = hv; } else { sig1 = sv; h1 = hv; }
            }
        }
        float sig2 = __shfl_xor_sync(0xffffffff, sig0, 16);
        float h2   = __shfl_xor_sync(0xffffffff, h0, 16);
        float sig3 = __shfl_xor_sync(0xffffffff, sig1, 16);
        float h3   = __shfl_xor_sync(0xffffffff, h1, 16);
        if (lane == 0) {
            float sum = fmaf(sig0, h0, 0.0f);
            sum = fmaf(sig1, h1, sum);
            sum = fmaf(sig2, h2, sum);
            sum = fmaf(sig3, h3, sum);
            mixed_out[d] = __float2bfloat16(sum * inv_hc);
        }
    }

    // Optional Phase 4: Fused MoE Router GEMV + Top-K (for mlp_hc, 256 experts)
    if (W_router_bf16 != nullptr && router_logits != nullptr && router_num_experts == 256) {
        grid.sync();
        const uint4* xt4 = reinterpret_cast<const uint4*>(mixed_out);
        int n_u4_r = hidden >> 3;
        for (int e = blockIdx.x; e < 256; e += gridDim.x) {
            const uint4* we = reinterpret_cast<const uint4*>(W_router_bf16 + static_cast<int64_t>(e) * hidden);
            float acc = 0.0f;
            for (int idx = tid; idx < n_u4_r; idx += 256) {
                uint4 xv = xt4[idx];
                uint4 wv = __ldg(&we[idx]);
                const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
                const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
                float2 x0 = __bfloat1622float2(xp[0]), f0 = __bfloat1622float2(wp[0]);
                float2 x1 = __bfloat1622float2(xp[1]), f1 = __bfloat1622float2(wp[1]);
                float2 x2 = __bfloat1622float2(xp[2]), f2 = __bfloat1622float2(wp[2]);
                float2 x3 = __bfloat1622float2(xp[3]), f3 = __bfloat1622float2(wp[3]);
                acc = fmaf(x0.x, f0.x, acc); acc = fmaf(x0.y, f0.y, acc);
                acc = fmaf(x1.x, f1.x, acc); acc = fmaf(x1.y, f1.y, acc);
                acc = fmaf(x2.x, f2.x, acc); acc = fmaf(x2.y, f2.y, acc);
                acc = fmaf(x3.x, f3.x, acc); acc = fmaf(x3.y, f3.y, acc);
            }
            float v = warp_reduce_sum(acc);
            if (lane == 0) smem[warp] = v;
            __syncthreads();
            if (warp == 0) {
                float tot = warp_reduce_sum(lane < nwarps ? smem[lane] : 0.0f);
                if (lane == 0) router_logits[e] = tot;
            }
            if (e + gridDim.x < 256) __syncthreads();
        }
        grid.sync();
        if (blockIdx.x == 0 && warp == 0) {
            decode_topk_256(router_logits, router_topk_ids, router_topk_weights, router_top_k);
        }
    }
}

void launch_hc_full_m1_coop(
    __nv_bfloat16* H, const __nv_bfloat16* block_out, const float* prev_inject_w,
    const uint16_t* hc_norm_bf16, __nv_bfloat16* H_norm,
    const uint32_t* W_down_packed, const uint16_t* W_down_scale,
    const uint32_t* W_up_packed, const uint16_t* W_up_scale,
    const uint16_t* W_inject_bf16,
    __nv_bfloat16* d_mid, __nv_bfloat16* d_up_fallback, __nv_bfloat16* mixed_out, float* inject_out,
    int hc_count, int hidden, int lowrank, float eps, cudaStream_t s,
    const uint16_t* W_router_bf16, float* router_logits,
    int32_t* router_topk_ids, float* router_topk_weights,
    int router_num_experts, int router_top_k, int32_t* router_done_counter) {
    static int cached_max_blocks = -1;
    if (cached_max_blocks < 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        int coop = 0, sm_count = 0, bpsm = 0;
        cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, dev);
        cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev);
        if (coop && sm_count > 0 &&
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bpsm, hc_full_m1_coop_kernel, 256, 0) == cudaSuccess) {
            cached_max_blocks = bpsm * sm_count;
        } else {
            cached_max_blocks = 0;
        }
    }
    bool fuse_router = (W_router_bf16 != nullptr && router_logits != nullptr && router_num_experts == 256);
    if (cached_max_blocks > 0 && hc_count == ModelConfig::HC_COUNT &&
        hidden == ModelConfig::HIDDEN_SIZE && lowrank == ModelConfig::HC_LOWRANK) {
        int desired = lowrank + ((W_inject_bf16 && inject_out) ? hc_count : 0);
        if ((hidden >> 3) > desired) desired = (hidden >> 3);
        int grid = std::min(cached_max_blocks, desired);
        const uint16_t* wr = fuse_router ? W_router_bf16 : nullptr;
        void* args[] = {
            &H, &block_out, &prev_inject_w, &hc_norm_bf16, &H_norm,
            &W_down_packed, &W_down_scale, &W_up_packed, &W_up_scale,
            &W_inject_bf16, &d_mid, &mixed_out, &inject_out,
            &eps,
            &wr, &router_logits, &router_topk_ids, &router_topk_weights,
            &router_num_experts, &router_top_k
        };
        if (cudaLaunchCooperativeKernel(reinterpret_cast<void*>(hc_full_m1_coop_kernel),
                                        dim3(grid), dim3(256), args, 0, s) == cudaSuccess) {
            if (!fuse_router && W_router_bf16 != nullptr) {
                launch_moe_router_topk8(mixed_out, W_router_bf16, router_topk_ids, router_topk_weights,
                                        1, hidden, router_num_experts, router_top_k, s, router_logits, router_done_counter);
            }
            return;
        }
    }
    if (block_out != nullptr && prev_inject_w != nullptr) {
        launch_hc_inject_and_gemma_rmsnorm(H, block_out, prev_inject_w, hc_norm_bf16, H_norm,
                                           1, hc_count, hidden, eps, s);
    } else {
        launch_grouped_gemma_rmsnorm(H, hc_norm_bf16, H_norm, 1, hc_count, hidden, eps, s);
    }
    launch_hc_mix_and_inject_w8(H_norm, W_down_packed, W_down_scale, W_up_packed, W_up_scale,
                                W_inject_bf16, d_mid, d_up_fallback, mixed_out, inject_out,
                                1, hc_count, hidden, lowrank, s);
    if (W_router_bf16 != nullptr) {
        // If the cooperative launch was unavailable, keep its eight-warp
        // reduction. The one-warp router can select different experts.
        launch_moe_router_topk8(mixed_out, W_router_bf16, router_topk_ids, router_topk_weights,
                                1, hidden, router_num_experts, router_top_k, s, router_logits, router_done_counter,
                                fuse_router);
    }
}

// One warp per W8 row. Keep the 16-element grouping and reduction order
// of w8a16_linear_kernel<1>, including the BF16 boundary before nonlinearities.
template<int K>
__device__ __forceinline__ __nv_bfloat16 w8_decode_row(
    const __nv_bfloat16* x, const uint32_t* packed, const uint16_t* scales, int row) {
    const int lane = threadIdx.x & 31;
    const uint4* w = reinterpret_cast<const uint4*>(packed) + row * (K / 16);
    const uint2* in = reinterpret_cast<const uint2*>(x);
    float acc = 0;
#pragma unroll
    for (int i = lane; i < K / 16; i += 32) {
        uint4 p = w[i];
        const uint2* a = in + 4 * i;
        float v = dot4_bf16_u2_q8(a[0], p.x) + dot4_bf16_u2_q8(a[1], p.y)
                + dot4_bf16_u2_q8(a[2], p.z) + dot4_bf16_u2_q8(a[3], p.w);
        acc += v * f16_to_f32(scales[row * (K / 128) + i / 8]);
    }
    return __float2bfloat16(warp_reduce_sum(acc));
}

// Exact verification and batched decode share the same input matrices.
// Each warp reuses its W8 rows across all tokens, keeping the four dot4s,
// group scale and XOR reduction in the order of w8a16_linear_kernel.
struct W8InputMatrix {
    const uint32_t* packed;
    const uint16_t* scales;
    __nv_bfloat16* out;
    int width;
};

template<int Rows, int Channels>
__device__ __forceinline__ void project_w8_input(
    const __nv_bfloat16* x, W8InputMatrix matrix, int row) {
    constexpr int K = ModelConfig::HIDDEN_SIZE;
    static_assert(Channels == 1 || Channels == 2);
    if constexpr (Channels == 2) {
        w8a16_multi_channels<Rows, Channels>(
            x, matrix.packed, matrix.scales, matrix.out, Rows, matrix.width, K, row);
        return;
    }
    const int lane = threadIdx.x & 31;
    const auto* w = reinterpret_cast<const uint4*>(matrix.packed) + row * (K / 16);
    const auto* scale = matrix.scales + row * (K / 128);
    const auto* in = reinterpret_cast<const uint4*>(x);
    float acc[Rows] = {};
#pragma unroll 1
    for (int i = lane; i < K / 16; i += 32) {
        const uint4 p = __ldg(w + i);
        const float sc = f16_to_f32(__ldg(scale + i / 8));
        const Deq4 q0 = dequant_q8_u32(p.x), q1 = dequant_q8_u32(p.y);
        const Deq4 q2 = dequant_q8_u32(p.z), q3 = dequant_q8_u32(p.w);
#pragma unroll
        for (int t = 0; t < Rows; ++t) {
            const auto* a = in + t * (K / 8) + 2 * i;
            const uint4 lo = __ldg(a), hi = __ldg(a + 1);
            const float v = dot4_bf16_u2_pre(make_uint2(lo.x, lo.y), q0)
                          + dot4_bf16_u2_pre(make_uint2(lo.z, lo.w), q1)
                          + dot4_bf16_u2_pre(make_uint2(hi.x, hi.y), q2)
                          + dot4_bf16_u2_pre(make_uint2(hi.z, hi.w), q3);
            acc[t] += v * sc;
        }
    }
#pragma unroll
    for (int t = 0; t < Rows; ++t) {
        const float v = warp_reduce_sum(acc[t]);
        if (!lane) matrix.out[t * matrix.width + row] = __float2bfloat16(v);
    }
}

template<int Rows, int Channels>
__global__ void gdn_verify_w8_kernel(
    const __nv_bfloat16* x, W8InputMatrix qkv, W8InputMatrix z,
    const uint16_t* a, const uint16_t* b, __nv_bfloat16* out_a, __nv_bfloat16* out_b) {
    constexpr int V = ModelConfig::LIN_V_HEADS, K = ModelConfig::HIDDEN_SIZE;
    int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    // Schedule the two narrow BF16 projections first so they can overlap
    // the W8 work. Each warp follows one bf16_linear_kernel output exactly.
    if (row < Rows * 2 * V) {
        const int t = row / (2 * V), n = row % V, lane = threadIdx.x & 31;
        const bool first = row % (2 * V) < V;
        const auto* w = reinterpret_cast<const uint4*>(first ? a : b) + n * (K / 8);
        const auto* in = reinterpret_cast<const uint4*>(x) + t * (K / 8);
        float acc = 0.0f;
#pragma unroll 2
        for (int i = lane; i < K / 8; i += 32) {
            const uint4 xv = __ldg(in + i), wv = __ldg(w + i);
            const auto* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
            const auto* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 xf = __bfloat1622float2(xp[p]), wf = __bfloat1622float2(wp[p]);
                acc = fmaf(xf.x, wf.x, acc);
                acc = fmaf(xf.y, wf.y, acc);
            }
        }
        acc = warp_reduce_sum(acc);
        if (!lane) (first ? out_a : out_b)[t * V + n] = __float2bfloat16(acc);
        return;
    }
    row = (row - Rows * 2 * V) * Channels;
    const bool is_z = row >= qkv.width;
    project_w8_input<Rows, Channels>(x, is_z ? z : qkv, is_z ? row - qkv.width : row);
}

template<int Rows, int Channels>
__global__ void qsa_verify_w8_kernel(
    const __nv_bfloat16* x, W8InputMatrix q, W8InputMatrix k, W8InputMatrix v, W8InputMatrix idx) {
    int row = (blockIdx.x * 4 + (threadIdx.x >> 5)) * Channels;
    W8InputMatrix matrix = q;
    if (row >= q.width) {
        row -= q.width;
        matrix = k;
        if (row >= k.width) {
            row -= k.width;
            matrix = v;
            if (row >= v.width) {
                row -= v.width;
                matrix = idx;
            }
        }
    }
    project_w8_input<Rows, Channels>(x, matrix, row);
}

template <int M_TILE, bool W8 = false>
__global__ void gdn_in_proj_fused_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint32_t* __restrict__ qkv_p, const uint16_t* __restrict__ qkv_s, __nv_bfloat16* __restrict__ out_qkv, int n_qkv,
    const uint32_t* __restrict__ z_p, const uint16_t* __restrict__ z_s, __nv_bfloat16* __restrict__ out_z, int n_z,
    const uint16_t* __restrict__ a_w, __nv_bfloat16* __restrict__ out_a, int n_a,
    const uint16_t* __restrict__ b_w, __nv_bfloat16* __restrict__ out_b, int n_b,
    int T, int K,
    __nv_bfloat16* __restrict__ conv_state,
    const uint16_t* __restrict__ conv_w) {
    __shared__ __nv_bfloat16 s_x[M_TILE > 1 ? (M_TILE * 2048) : 1];
    int m0 = blockIdx.y * M_TILE;
    int m_cnt = T - m0;
    if (m_cnt <= 0) return;
    if (m_cnt > M_TILE) m_cnt = M_TILE;

    if constexpr (M_TILE > 1) {
        for (int tm = 0; tm < m_cnt; ++tm) {
            const __nv_bfloat16* xt = x + static_cast<int64_t>(m0 + tm) * K;
            for (int i = threadIdx.x; i < (K >> 3); i += blockDim.x) {
                reinterpret_cast<uint4*>(s_x + tm * 2048)[i] = reinterpret_cast<const uint4*>(xt)[i];
            }
        }
        __syncthreads();
    }

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g_row = blockIdx.x * 4 + warp;

    auto run_projection = [&](const uint32_t* wp, const uint16_t* ws, __nv_bfloat16* dst, int row, int N_out, bool do_conv) {
        int words_per_row = K >> 3;
        int scales_per_row = K >> 7;
        const uint4* w4 = reinterpret_cast<const uint4*>(wp + static_cast<int64_t>(row) * words_per_row);
        const uint16_t* sc = ws + static_cast<int64_t>(row) * scales_per_row;
        float acc[M_TILE];
#pragma unroll
        for (int tm = 0; tm < M_TILE; ++tm) acc[tm] = 0.0f;
        if constexpr (W8) {
            acc[0] = __bfloat162float(w8_decode_row<2048>(x, wp, ws, row));
        }
        for (int idx = lane; !W8 && idx < (K >> 5); idx += 32) {
            uint4 pw = w4[idx];
            float sv = f16_to_f32(sc[idx >> 2]);
            int wb = idx << 2;
            if constexpr (M_TILE == 1) {
                const uint4* x4 = reinterpret_cast<const uint4*>(x);
                float v = dot8_bf16_u4_q4(x4[wb + 0], pw.x) + dot8_bf16_u4_q4(x4[wb + 1], pw.y)
                        + dot8_bf16_u4_q4(x4[wb + 2], pw.z) + dot8_bf16_u4_q4(x4[wb + 3], pw.w);
                acc[0] += v * sv;
            } else {
                uint32_t words[4] = {pw.x, pw.y, pw.z, pw.w};
                float sum_t[M_TILE];
#pragma unroll
                for (int tm = 0; tm < M_TILE; ++tm) sum_t[tm] = 0.0f;
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    Deq8 q = dequant_q4_u32(words[p]);
#pragma unroll
                    for (int tm = 0; tm < M_TILE; ++tm) {
                        if (tm < m_cnt) {
                            const uint4* x4 = reinterpret_cast<const uint4*>(s_x + tm * 2048);
                            sum_t[tm] += dot8_bf16_u4_pre(x4[wb + p], q);
                        }
                    }
                }
#pragma unroll
                for (int tm = 0; tm < M_TILE; ++tm) acc[tm] += sum_t[tm] * sv;
            }
        }
#pragma unroll
        for (int tm = 0; tm < M_TILE; ++tm) {
            if (tm < m_cnt) {
                float s = W8 ? acc[0] : warp_reduce_sum(acc[tm]);
                if (lane == 0) {
                    if constexpr (M_TILE == 1) {
                        if (do_conv && conv_state != nullptr && conv_w != nullptr) {
                            __nv_bfloat16 raw_bf = __float2bfloat16(s);
                            __nv_bfloat16* st = conv_state + static_cast<int64_t>(row) * 3;
                            const uint16_t* cw = conv_w + static_cast<int64_t>(row) * 4;
                            float s0 = __bfloat162float(st[0]);
                            float s1 = __bfloat162float(st[1]);
                            float s2 = __bfloat162float(st[2]);
                            float xv = __bfloat162float(raw_bf);
                            float acc_c = bf16_to_f32(cw[0]) * s0 + bf16_to_f32(cw[1]) * s1
                                        + bf16_to_f32(cw[2]) * s2 + bf16_to_f32(cw[3]) * xv;
                            dst[row] = __float2bfloat16(siluf_fast(acc_c));
                            st[0] = st[1];
                            st[1] = st[2];
                            st[2] = raw_bf;
                            continue;
                        }
                    }
                    dst[static_cast<int64_t>(m0 + tm) * N_out + row] = __float2bfloat16(s);
                }
            }
        }
    };

    auto run_bf16 = [&](const uint16_t* wb, __nv_bfloat16* dst, int row, int N_out) {
        const uint4* w4 = reinterpret_cast<const uint4*>(wb + static_cast<int64_t>(row) * K);
        float acc[M_TILE];
#pragma unroll
        for (int tm = 0; tm < M_TILE; ++tm) acc[tm] = 0.0f;
        for (int idx = lane; idx < (K >> 3); idx += 32) {
            uint4 wv = w4[idx];
            const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
            float2 f0 = __bfloat1622float2(wp[0]), f1 = __bfloat1622float2(wp[1]);
            float2 f2 = __bfloat1622float2(wp[2]), f3 = __bfloat1622float2(wp[3]);
#pragma unroll
            for (int tm = 0; tm < M_TILE; ++tm) {
                if (tm < m_cnt) {
                    uint4 xv = (M_TILE == 1)
                        ? reinterpret_cast<const uint4*>(x)[idx]
                        : reinterpret_cast<const uint4*>(s_x + tm * 2048)[idx];
                    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    float2 x0 = __bfloat1622float2(xp[0]), x1 = __bfloat1622float2(xp[1]);
                    float2 x2 = __bfloat1622float2(xp[2]), x3 = __bfloat1622float2(xp[3]);
                    acc[tm] = fmaf(x0.x, f0.x, acc[tm]); acc[tm] = fmaf(x0.y, f0.y, acc[tm]);
                    acc[tm] = fmaf(x1.x, f1.x, acc[tm]); acc[tm] = fmaf(x1.y, f1.y, acc[tm]);
                    acc[tm] = fmaf(x2.x, f2.x, acc[tm]); acc[tm] = fmaf(x2.y, f2.y, acc[tm]);
                    acc[tm] = fmaf(x3.x, f3.x, acc[tm]); acc[tm] = fmaf(x3.y, f3.y, acc[tm]);
                }
            }
        }
#pragma unroll
        for (int tm = 0; tm < M_TILE; ++tm) {
            if (tm < m_cnt) {
                float s = warp_reduce_sum(acc[tm]);
                if (lane == 0) dst[static_cast<int64_t>(m0 + tm) * N_out + row] = __float2bfloat16(s);
            }
        }
    };

    if (g_row < n_qkv) {
        run_projection(qkv_p, qkv_s, out_qkv, g_row, n_qkv, true);
    } else if (g_row < n_qkv + n_z) {
        run_projection(z_p, z_s, out_z, g_row - n_qkv, n_z, false);
    } else if (g_row < n_qkv + n_z + n_a) {
        run_bf16(a_w, out_a, g_row - n_qkv - n_z, n_a);
    } else if (g_row < n_qkv + n_z + n_a + n_b) {
        run_bf16(b_w, out_b, g_row - n_qkv - n_z - n_a, n_b);
    }
}

void launch_gdn_in_proj_fused(
    const __nv_bfloat16* x,
    const uint32_t* qkv_packed, const uint16_t* qkv_scale, __nv_bfloat16* out_qkv, int n_qkv,
    const uint32_t* z_packed, const uint16_t* z_scale, __nv_bfloat16* out_z, int n_z,
    const uint16_t* a_bf16, __nv_bfloat16* out_a, int n_a,
    const uint16_t* b_bf16, __nv_bfloat16* out_b, int n_b,
    int T, int K, cudaStream_t s,
    __nv_bfloat16* conv_state, const uint16_t* conv_w, bool match_decode, bool w8) {
    if (T <= 0) return;
    using C = ModelConfig;
    if (w8 && match_decode && T >= 2 && T <= 8 && K == C::HIDDEN_SIZE &&
        n_qkv == C::LIN_QKV_DIM && n_z == C::LIN_VAL_DIM && n_a == C::LIN_V_HEADS && n_b == C::LIN_V_HEADS) {
        // Multi-row callers perform convolution separately and may keep raw QKV for rollback.
        return dispatch_verify_w8_rows(T, [&]<int Rows>() {
            // Only QKV and Z are W8. Each BF16 gate still gets its own warp.
            constexpr int channels = Rows >= 5 ? 2 : 1;
            static_assert(C::LIN_QKV_DIM % 8 == 0 && C::LIN_VAL_DIM % 8 == 0 && C::LIN_V_HEADS % 4 == 0);
            const int blocks = ((n_qkv + n_z) / channels + Rows * (n_a + n_b)) / 4;
            gdn_verify_w8_kernel<Rows, channels><<<blocks, 128, 0, s>>>(x,
                W8InputMatrix{qkv_packed, qkv_scale, out_qkv, n_qkv},
                W8InputMatrix{z_packed, z_scale, out_z, n_z}, a_bf16, b_bf16, out_a, out_b);
        });
    }
    if (w8 ? (T == 1 && K == 2048) : (T <= (match_decode ? 8 : 4) && K <= 2048 && (K & 31) == 0)) {
        int total_n = n_qkv + n_z + n_a + n_b;
        int gx = (total_n + 3) / 4;
        if (w8) {
            gdn_in_proj_fused_kernel<1, true><<<dim3(gx, 1), 128, 0, s>>>(
                x, qkv_packed, qkv_scale, out_qkv, n_qkv, z_packed, z_scale, out_z, n_z,
                a_bf16, out_a, n_a, b_bf16, out_b, n_b, T, K, conv_state, conv_w);
        } else if (T == 1) {
            gdn_in_proj_fused_kernel<1><<<dim3(gx, 1), 128, 0, s>>>(
                x, qkv_packed, qkv_scale, out_qkv, n_qkv, z_packed, z_scale, out_z, n_z,
                a_bf16, out_a, n_a, b_bf16, out_b, n_b, T, K, conv_state, conv_w);
        } else if (T <= 5) {
            gdn_in_proj_fused_kernel<5><<<dim3(gx, 1), 128, 0, s>>>(
                x, qkv_packed, qkv_scale, out_qkv, n_qkv, z_packed, z_scale, out_z, n_z,
                a_bf16, out_a, n_a, b_bf16, out_b, n_b, T, K, nullptr, nullptr);
        } else {
            gdn_in_proj_fused_kernel<8><<<dim3(gx, 1), 128, 0, s>>>(
                x, qkv_packed, qkv_scale, out_qkv, n_qkv, z_packed, z_scale, out_z, n_z,
                a_bf16, out_a, n_a, b_bf16, out_b, n_b, T, K, nullptr, nullptr);
        }
        return;
    }
    auto project = w8 ? launch_w8a16_linear : launch_w4a16_linear;
    project(x, qkv_packed, qkv_scale, out_qkv, T, n_qkv, K, s, match_decode);
    project(x, z_packed, z_scale, out_z, T, n_z, K, s, match_decode);
    launch_bf16_linear(x, a_bf16, out_a, T, n_a, K, s);
    launch_bf16_linear(x, b_bf16, out_b, T, n_b, K, s);
}

// Fused QSA inputs. The indexer stays W8 with either projection format.
template <int M_TILE, bool W8 = false>
__global__ void qsa_qkv_idx_fused_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint32_t* __restrict__ q_p, const uint16_t* __restrict__ q_s, __nv_bfloat16* __restrict__ out_q, int n_q,
    const uint32_t* __restrict__ k_p, const uint16_t* __restrict__ k_s, __nv_bfloat16* __restrict__ out_k, int n_k,
    const uint32_t* __restrict__ v_p, const uint16_t* __restrict__ v_s, __nv_bfloat16* __restrict__ out_v, int n_v,
    const uint32_t* __restrict__ idx_p, const uint16_t* __restrict__ idx_s, __nv_bfloat16* __restrict__ out_idx, int n_idx,
    int T, int K) {
    __shared__ __nv_bfloat16 s_x[M_TILE > 1 ? (M_TILE * 2048) : 1];
    int m0 = blockIdx.y * M_TILE;
    int m_cnt = T - m0;
    if (m_cnt <= 0) return;
    if (m_cnt > M_TILE) m_cnt = M_TILE;

    if constexpr (M_TILE > 1) {
        for (int tm = 0; tm < m_cnt; ++tm) {
            const __nv_bfloat16* xt = x + static_cast<int64_t>(m0 + tm) * K;
            for (int i = threadIdx.x; i < (K >> 3); i += blockDim.x) {
                reinterpret_cast<uint4*>(s_x + tm * 2048)[i] = reinterpret_cast<const uint4*>(xt)[i];
            }
        }
        __syncthreads();
    }

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g_row = blockIdx.x * 4 + warp;

    auto run_w4 = [&](const uint32_t* wp, const uint16_t* ws, __nv_bfloat16* dst, int row, int N_out) {
        int words_per_row = K >> 3;
        int scales_per_row = K >> 7;
        const uint4* w4 = reinterpret_cast<const uint4*>(wp + static_cast<int64_t>(row) * words_per_row);
        const uint16_t* sc = ws + static_cast<int64_t>(row) * scales_per_row;
        float acc[M_TILE];
#pragma unroll
        for (int tm = 0; tm < M_TILE; ++tm) acc[tm] = 0.0f;
        for (int idx = lane; idx < (K >> 5); idx += 32) {
            uint4 pw = w4[idx];
            float sv = f16_to_f32(sc[idx >> 2]);
            int wb = idx << 2;
            if constexpr (M_TILE == 1) {
                const uint4* x4 = reinterpret_cast<const uint4*>(x);
                float v = dot8_bf16_u4_q4(x4[wb + 0], pw.x) + dot8_bf16_u4_q4(x4[wb + 1], pw.y)
                        + dot8_bf16_u4_q4(x4[wb + 2], pw.z) + dot8_bf16_u4_q4(x4[wb + 3], pw.w);
                acc[0] += v * sv;
            } else {
                uint32_t words[4] = {pw.x, pw.y, pw.z, pw.w};
                float sum_t[M_TILE];
#pragma unroll
                for (int tm = 0; tm < M_TILE; ++tm) sum_t[tm] = 0.0f;
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    Deq8 q = dequant_q4_u32(words[p]);
#pragma unroll
                    for (int tm = 0; tm < M_TILE; ++tm) {
                        if (tm < m_cnt) {
                            const uint4* x4 = reinterpret_cast<const uint4*>(s_x + tm * 2048);
                            sum_t[tm] += dot8_bf16_u4_pre(x4[wb + p], q);
                        }
                    }
                }
#pragma unroll
                for (int tm = 0; tm < M_TILE; ++tm) acc[tm] += sum_t[tm] * sv;
            }
        }
#pragma unroll
        for (int tm = 0; tm < M_TILE; ++tm) {
            if (tm < m_cnt) {
                float s = warp_reduce_sum(acc[tm]);
                if (lane == 0) dst[static_cast<int64_t>(m0 + tm) * N_out + row] = __float2bfloat16(s);
            }
        }
    };

    if constexpr (W8) {
        auto project = [&](const uint32_t* p, const uint16_t* sc, __nv_bfloat16* dst, int row) {
            auto y = w8_decode_row<2048>(x, p, sc, row);
            if (!lane) dst[row] = y;
        };
        if (g_row < n_q) project(q_p, q_s, out_q, g_row);
        else if (g_row < n_q+n_k) project(k_p, k_s, out_k, g_row-n_q);
        else if (g_row < n_q+n_k+n_v) project(v_p, v_s, out_v, g_row-n_q-n_k);
        else if (g_row < n_q+n_k+n_v+n_idx) project(idx_p, idx_s, out_idx, g_row-n_q-n_k-n_v);
        return;
    }
    if (g_row < n_q) {
        run_w4(q_p, q_s, out_q, g_row, n_q);
    } else if (g_row < n_q + n_k) {
        run_w4(k_p, k_s, out_k, g_row - n_q, n_k);
    } else if (g_row < n_q + n_k + n_v) {
        run_w4(v_p, v_s, out_v, g_row - n_q - n_k, n_v);
    } else if (g_row < n_q + n_k + n_v + n_idx) {
        int row = g_row - n_q - n_k - n_v;
        int words_per_row = K >> 2;
        int scales_per_row = K >> 7;
        const uint4* w4 = reinterpret_cast<const uint4*>(idx_p + static_cast<int64_t>(row) * words_per_row);
        const uint16_t* sc = idx_s + static_cast<int64_t>(row) * scales_per_row;
        float acc[M_TILE];
#pragma unroll
        for (int tm = 0; tm < M_TILE; ++tm) acc[tm] = 0.0f;
        for (int idx = lane; idx < (K >> 4); idx += 32) {
            uint4 pw = w4[idx];
            float sv = f16_to_f32(sc[idx >> 3]);
            int wb = idx << 2;
            if constexpr (M_TILE == 1) {
                const uint2* x2 = reinterpret_cast<const uint2*>(x);
                float v = dot4_bf16_u2_q8(x2[wb + 0], pw.x) + dot4_bf16_u2_q8(x2[wb + 1], pw.y)
                        + dot4_bf16_u2_q8(x2[wb + 2], pw.z) + dot4_bf16_u2_q8(x2[wb + 3], pw.w);
                acc[0] += v * sv;
            } else {
                uint32_t words[4] = {pw.x, pw.y, pw.z, pw.w};
                float sum_t[M_TILE];
#pragma unroll
                for (int tm = 0; tm < M_TILE; ++tm) sum_t[tm] = 0.0f;
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    Deq4 q = dequant_q8_u32(words[p]);
#pragma unroll
                    for (int tm = 0; tm < M_TILE; ++tm) {
                        if (tm < m_cnt) {
                            const uint2* x2 = reinterpret_cast<const uint2*>(s_x + tm * 2048);
                            sum_t[tm] += dot4_bf16_u2_pre(x2[wb + p], q);
                        }
                    }
                }
#pragma unroll
                for (int tm = 0; tm < M_TILE; ++tm) acc[tm] += sum_t[tm] * sv;
            }
        }
#pragma unroll
        for (int tm = 0; tm < M_TILE; ++tm) {
            if (tm < m_cnt) {
                float s = warp_reduce_sum(acc[tm]);
                if (lane == 0) out_idx[static_cast<int64_t>(m0 + tm) * n_idx + row] = __float2bfloat16(s);
            }
        }
    }
}

void launch_qsa_qkv_idx_fused(
    const __nv_bfloat16* x,
    const uint32_t* q_packed, const uint16_t* q_scale, __nv_bfloat16* out_q, int n_q,
    const uint32_t* k_packed, const uint16_t* k_scale, __nv_bfloat16* out_k, int n_k,
    const uint32_t* v_packed, const uint16_t* v_scale, __nv_bfloat16* out_v, int n_v,
    const uint32_t* idx_packed, const uint16_t* idx_scale, __nv_bfloat16* out_idx, int n_idx,
    int T, int K, cudaStream_t s, bool match_decode, bool w8) {
    if (T <= 0) return;
    using C = ModelConfig;
    if (w8 && match_decode && T >= 2 && T <= 8 && K == C::HIDDEN_SIZE &&
        n_q == C::ATTN_Q_GATE_DIM && n_k == C::ATTN_KV_DIM && n_v == C::ATTN_KV_DIM && n_idx == C::IDX_QK_DIM) {
        return dispatch_verify_w8_rows(T, [&]<int Rows>() {
            constexpr int channels = Rows >= 6 ? 2 : 1;
            static_assert(C::ATTN_Q_GATE_DIM % 8 == 0 && C::ATTN_KV_DIM % 8 == 0 && C::IDX_QK_DIM % 8 == 0);
            const int blocks = (n_q + n_k + n_v + n_idx) / (4 * channels);
            qsa_verify_w8_kernel<Rows, channels><<<blocks, 128, 0, s>>>(x,
                W8InputMatrix{q_packed, q_scale, out_q, n_q}, W8InputMatrix{k_packed, k_scale, out_k, n_k},
                W8InputMatrix{v_packed, v_scale, out_v, n_v}, W8InputMatrix{idx_packed, idx_scale, out_idx, n_idx});
        });
    }
    if (w8 ? (T == 1 && K == 2048) : (T <= (match_decode ? 8 : 4) && K <= 2048 && (K & 31) == 0)) {
        int total_n = n_q + n_k + n_v + n_idx;
        int gx = (total_n + 3) / 4;
        if (w8) {
            qsa_qkv_idx_fused_kernel<1, true><<<dim3(gx, 1), 128, 0, s>>>(
                x, q_packed, q_scale, out_q, n_q, k_packed, k_scale, out_k, n_k,
                v_packed, v_scale, out_v, n_v, idx_packed, idx_scale, out_idx, n_idx, T, K);
        } else if (T == 1) {
            qsa_qkv_idx_fused_kernel<1><<<dim3(gx, 1), 128, 0, s>>>(
                x, q_packed, q_scale, out_q, n_q, k_packed, k_scale, out_k, n_k,
                v_packed, v_scale, out_v, n_v, idx_packed, idx_scale, out_idx, n_idx, T, K);
        } else if (T <= 5) {
            qsa_qkv_idx_fused_kernel<5><<<dim3(gx, 1), 128, 0, s>>>(
                x, q_packed, q_scale, out_q, n_q, k_packed, k_scale, out_k, n_k,
                v_packed, v_scale, out_v, n_v, idx_packed, idx_scale, out_idx, n_idx, T, K);
        } else {
            qsa_qkv_idx_fused_kernel<8><<<dim3(gx, 1), 128, 0, s>>>(
                x, q_packed, q_scale, out_q, n_q, k_packed, k_scale, out_k, n_k,
                v_packed, v_scale, out_v, n_v, idx_packed, idx_scale, out_idx, n_idx, T, K);
        }
        return;
    }
    auto project = w8 ? launch_w8a16_linear : launch_w4a16_linear;
    project(x, q_packed, q_scale, out_q, T, n_q, K, s, match_decode);
    project(x, k_packed, k_scale, out_k, T, n_k, K, s, match_decode);
    project(x, v_packed, v_scale, out_v, T, n_v, K, s, match_decode);
    launch_w8a16_linear(x, idx_packed, idx_scale, out_idx, T, n_idx, K, s, match_decode);
}

void launch_hc_inject_add(
    __nv_bfloat16* H, const __nv_bfloat16* block_out, const float* inject_w,
    int T, int hc_count, int hidden, cudaStream_t s) {
    int total = T * hc_count * hidden;
    if (total <= 0) return;
    if ((hidden & 7) == 0) {
        int total4 = total >> 3;
        hc_inject_add_vec8_kernel<<<(total4 + 255) / 256, 256, 0, s>>>(H, block_out, inject_w, T, hc_count, hidden);
    } else {
        hc_inject_add_kernel<<<(total + 255) / 256, 256, 0, s>>>(H, block_out, inject_w, T, hc_count, hidden);
    }
}

// ============================================================================
// PLE / N-gram Embeddings
// ============================================================================

__global__ void ple_hash_ngrams_kernel(
    const int32_t* __restrict__ input_ids,
    int32_t* __restrict__ ctx_ids,
    const int64_t* __restrict__ layer_multipliers,
    const int64_t* __restrict__ head_vocab_sizes,
    const int64_t* __restrict__ head_offsets,
    int64_t* __restrict__ out_row_ids,
    int T, int eos_token_id, bool commit_ctx) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < T) {
        // History sequence: [ctx_ids[0], ctx_ids[1], input_ids[0], ..., input_ids[T-1]]
        // Current token is at hist_pos = t + 2.
        int32_t c0 = ctx_ids[0];
        int32_t c1 = ctx_ids[1];
        auto get_hist = [&](int p) -> int32_t {
            if (p == 0) return c0;
            if (p == 1) return c1;
            return input_ids[p - 2];
        };
        int hist_pos = t + 2;
        int32_t tok0 = get_hist(hist_pos);
        int32_t prev1 = get_hist(hist_pos - 1);
        int32_t prev2 = get_hist(hist_pos - 2);

        // EOS boundary reset: if an EOS occurred strictly before hist_pos within the
        // lookback window, positions at or before that EOS are replaced with eos_token_id.
        // Specifically:
        //   shift=1 is invalid if prev1 == eos_token_id -> stays eos_token_id anyway!
        //   shift=2 is invalid if prev1 == eos_token_id OR prev2 == eos_token_id!
        int32_t s0 = tok0;
        int32_t s1 = (prev1 == eos_token_id) ? eos_token_id : prev1;
        int32_t s2 = (prev1 == eos_token_id || prev2 == eos_token_id) ? eos_token_id : prev2;

        int64_t m0 = layer_multipliers[0];
        int64_t m1 = layer_multipliers[1];
        int64_t m2 = layer_multipliers[2];

        // Bigram mixed id (ngram = 2) and trigram mixed id (ngram = 3)
        int64_t mix2 = (static_cast<int64_t>(s0) * m0) ^ (static_cast<int64_t>(s1) * m1);
        int64_t mix3 = mix2 ^ (static_cast<int64_t>(s2) * m2);

        int64_t* dst = out_row_ids + static_cast<int64_t>(t) * ModelConfig::NGRAM_HEADS;
#pragma unroll
        for (int h = 0; h < ModelConfig::HEADS_PER_NGRAM; ++h) {
            int64_t vs = head_vocab_sizes[h];
            int64_t r = mix2 % vs;
            if (r < 0) r += vs;
            dst[h] = r + head_offsets[h];
        }
#pragma unroll
        for (int h = 0; h < ModelConfig::HEADS_PER_NGRAM; ++h) {
            int idx = ModelConfig::HEADS_PER_NGRAM + h;
            int64_t vs = head_vocab_sizes[idx];
            int64_t r = mix3 % vs;
            if (r < 0) r += vs;
            dst[idx] = r + head_offsets[idx];
        }
    }
    // Commit last 2 tokens after reading (only safe when single block, so we use a separate tiny kernel below).
    (void)commit_ctx;
}

__global__ void ple_commit_ctx_kernel(
    const int32_t* __restrict__ input_ids, int32_t* __restrict__ ctx_ids, int T) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        if (T >= 2) {
            ctx_ids[0] = input_ids[T - 2];
            ctx_ids[1] = input_ids[T - 1];
        } else if (T == 1) {
            ctx_ids[0] = ctx_ids[1];
            ctx_ids[1] = input_ids[0];
        }
    }
}

void launch_ple_hash_ngrams(
    const int32_t* input_ids, int32_t* ctx_ids,
    const int64_t* layer_multipliers, const int64_t* head_vocab_sizes, const int64_t* head_offsets,
    int64_t* out_row_ids, int T, int eos_token_id, bool commit_ctx, cudaStream_t s) {
    if (T <= 0) return;
    ple_hash_ngrams_kernel<<<(T + 127) / 128, 128, 0, s>>>(
        input_ids, ctx_ids, layer_multipliers, head_vocab_sizes, head_offsets,
        out_row_ids, T, eos_token_id, commit_ctx);
    if (commit_ctx) {
        ple_commit_ctx_kernel<<<1, 1, 0, s>>>(input_ids, ctx_ids, T);
    }
}

__global__ void ple_gather_w8_kernel(
    const int64_t* __restrict__ row_ids,
    const uint32_t* __restrict__ table_packed,
    const uint16_t* __restrict__ table_scale_f16,
    __nv_bfloat16* __restrict__ out_embed,
    int T, int ngram_heads, int head_dim) {
    // 1 warp per (t, h) row of head_dim=128 (32 u32 words -> 1 word/lane!)
    int idx = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (idx >= T * ngram_heads) return;

    int64_t row = row_ids[idx];
    float sc = f16_to_f32(table_scale_f16[row]);
    int words = head_dim >> 2;
    const uint32_t* src = table_packed + row * words;
    __nv_bfloat16* dst = out_embed + static_cast<int64_t>(idx) * head_dim;

    for (int w = lane; w < words; w += 32) {
        uint32_t pw = src[w];
        int c = w << 2;
        dst[c + 0] = __float2bfloat16(static_cast<float>(static_cast<int>((pw >> 0) & 0xFFu) - 128) * sc);
        dst[c + 1] = __float2bfloat16(static_cast<float>(static_cast<int>((pw >> 8) & 0xFFu) - 128) * sc);
        dst[c + 2] = __float2bfloat16(static_cast<float>(static_cast<int>((pw >> 16) & 0xFFu) - 128) * sc);
        dst[c + 3] = __float2bfloat16(static_cast<float>(static_cast<int>((pw >> 24) & 0xFFu) - 128) * sc);
    }
}

void launch_ple_gather_w8(
    const int64_t* row_ids, const uint32_t* table_packed, const uint16_t* table_scale_f16,
    __nv_bfloat16* out_embed, int T, int ngram_heads, int head_dim, cudaStream_t s) {
    int total_rows = T * ngram_heads;
    if (total_rows <= 0) return;
    int warps_per_blk = 4;
    ple_gather_w8_kernel<<<(total_rows + warps_per_blk - 1) / warps_per_blk, warps_per_blk * 32, 0, s>>>(
        row_ids, table_packed, table_scale_f16, out_embed, T, ngram_heads, head_dim);
}

__global__ void ple_gather_w4_kernel(
    const int64_t* __restrict__ row_ids,
    const uint32_t* __restrict__ table_packed,
    const uint16_t* __restrict__ table_scale_f16,
    __nv_bfloat16* __restrict__ out_embed,
    int T, int ngram_heads, int head_dim) {
    int idx = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (idx >= T * ngram_heads) return;

    int64_t row = row_ids[idx];
    float sc = f16_to_f32(table_scale_f16[row]);
    int words = head_dim >> 3;
    const uint32_t* src = table_packed + row * words;
    __nv_bfloat16* dst = out_embed + static_cast<int64_t>(idx) * head_dim;

    for (int w = lane; w < words; w += 32) {
        uint32_t pw = src[w];
        int c = w << 3;
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            int q = static_cast<int>((pw >> (b * 4)) & 0xFu) - 8;
            dst[c + b] = __float2bfloat16(static_cast<float>(q) * sc);
        }
    }
}

void launch_ple_gather_w4(
    const int64_t* row_ids, const uint32_t* table_packed, const uint16_t* table_scale_f16,
    __nv_bfloat16* out_embed, int T, int ngram_heads, int head_dim, cudaStream_t s) {
    int total_rows = T * ngram_heads;
    if (total_rows <= 0) return;
    int warps_per_blk = 4;
    ple_gather_w4_kernel<<<(total_rows + warps_per_blk - 1) / warps_per_blk, warps_per_blk * 32, 0, s>>>(
        row_ids, table_packed, table_scale_f16, out_embed, T, ngram_heads, head_dim);
}

__global__ void ple_gather_bf16_kernel(
    const int64_t* __restrict__ row_ids,
    const uint16_t* __restrict__ table_bf16,
    __nv_bfloat16* __restrict__ out_embed,
    int T, int ngram_heads, int head_dim) {
    int idx = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (idx >= T * ngram_heads) return;

    int64_t row = row_ids[idx];
    const uint16_t* src = table_bf16 + row * head_dim;
    __nv_bfloat16* dst = out_embed + static_cast<int64_t>(idx) * head_dim;
    for (int d = lane; d < head_dim; d += 32) {
        dst[d] = *reinterpret_cast<const __nv_bfloat16*>(&src[d]);
    }
}

void launch_ple_gather_bf16(
    const int64_t* row_ids, const uint16_t* table_bf16,
    __nv_bfloat16* out_embed, int T, int ngram_heads, int head_dim, cudaStream_t s) {
    int total_rows = T * ngram_heads;
    if (total_rows <= 0) return;
    int warps_per_blk = 4;
    ple_gather_bf16_kernel<<<(total_rows + warps_per_blk - 1) / warps_per_blk, warps_per_blk * 32, 0, s>>>(
        row_ids, table_bf16, out_embed, T, ngram_heads, head_dim);
}

__global__ void ple_gate_and_norm_kernel(
    const __nv_bfloat16* __restrict__ H,
    const __nv_bfloat16* __restrict__ key_proj_out,
    const __nv_bfloat16* __restrict__ value_proj_out,
    const uint16_t* __restrict__ norm_key_w,
    const uint16_t* __restrict__ norm_query_w,
    const uint16_t* __restrict__ norm_conv_w,
    __nv_bfloat16* __restrict__ out_gated,
    __nv_bfloat16* __restrict__ out_gated_norm,
    int T, int hc_count, int hidden, float eps) {
    // 1 block per (t, stream s)
    int t = blockIdx.y;
    int s = blockIdx.x;
    if (t >= T || s >= hc_count) return;

    int64_t stream_off = (static_cast<int64_t>(t) * hc_count + s) * hidden;
    const __nv_bfloat16* hr = H + stream_off;
    const __nv_bfloat16* kr = key_proj_out + stream_off;
    const __nv_bfloat16* vr = value_proj_out + static_cast<int64_t>(t) * hidden;
    const uint16_t* wk = norm_key_w + static_cast<int64_t>(s) * hidden;
    const uint16_t* wq = norm_query_w + static_cast<int64_t>(s) * hidden;
    const uint16_t* wc = norm_conv_w + static_cast<int64_t>(s) * hidden;

    float k_sq = 0.0f, q_sq = 0.0f;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        float kv = __bfloat162float(kr[i]);
        float qv = __bfloat162float(hr[i]);
        k_sq += kv * kv;
        q_sq += qv * qv;
    }

    // Warp zero can publish its next partial before another warp has read
    // the previous result. Keep broadcasts separate from the partials.
    __shared__ float sk[32], sq[32], key_inv, query_inv, gate, gated_inv;
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int nwarps = (blockDim.x + 31) >> 5;
    k_sq = warp_reduce_sum(k_sq);
    q_sq = warp_reduce_sum(q_sq);
    if (lane == 0) { sk[warp] = k_sq; sq[warp] = q_sq; }
    __syncthreads();
    if (warp == 0) {
        float tk = warp_reduce_sum((lane < nwarps) ? sk[lane] : 0.0f);
        float tq = warp_reduce_sum((lane < nwarps) ? sq[lane] : 0.0f);
        if (lane == 0) {
            key_inv = rsqrtf(tk / static_cast<float>(hidden) + eps);
            query_inv = rsqrtf(tq / static_cast<float>(hidden) + eps);
        }
    }
    __syncthreads();
    float inv_k = key_inv, inv_q = query_inv;

    float dot = 0.0f;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        float kn = __bfloat162float(__float2bfloat16(__bfloat162float(kr[i]) * inv_k * (1.0f + bf16_to_f32(wk[i]))));
        float qn = __bfloat162float(__float2bfloat16(__bfloat162float(hr[i]) * inv_q * (1.0f + bf16_to_f32(wq[i]))));
        dot += kn * qn;
    }
    dot = warp_reduce_sum(dot);
    if (lane == 0) sk[warp] = dot;
    __syncthreads();
    if (warp == 0) {
        float td = warp_reduce_sum((lane < nwarps) ? sk[lane] : 0.0f);
        if (lane == 0) {
            float g = td / sqrtf(static_cast<float>(hidden));
            float sg = copysignf(sqrtf(fmaxf(fabsf(g), 1e-6f)), g);
            gate = sigmoidf_fast(sg);
        }
    }
    __syncthreads();
    float gate_val = gate;

    // Write gated = gate_val * V and compute its RMS for norm_conv
    float g_sq = 0.0f;
    __nv_bfloat16* og = out_gated + stream_off;
    __nv_bfloat16* ogn = out_gated_norm + stream_off;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        float gv = gate_val * __bfloat162float(vr[i]);
        __nv_bfloat16 gbf = __float2bfloat16(gv);
        og[i] = gbf;
        float gvf = __bfloat162float(gbf);
        g_sq += gvf * gvf;
    }
    g_sq = warp_reduce_sum(g_sq);
    if (lane == 0) sk[warp] = g_sq;
    __syncthreads();
    if (warp == 0) {
        float tg = warp_reduce_sum((lane < nwarps) ? sk[lane] : 0.0f);
        if (lane == 0) gated_inv = rsqrtf(tg / static_cast<float>(hidden) + eps);
    }
    __syncthreads();
    float inv_g = gated_inv;

    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        float gv = __bfloat162float(og[i]);
        ogn[i] = __float2bfloat16(gv * inv_g * (1.0f + bf16_to_f32(wc[i])));
    }
}

void launch_ple_gate_and_norm(
    const __nv_bfloat16* H, const __nv_bfloat16* key_proj_out, const __nv_bfloat16* value_proj_out,
    const uint16_t* norm_key_w, const uint16_t* norm_query_w, const uint16_t* norm_conv_w,
    __nv_bfloat16* out_gated, __nv_bfloat16* out_gated_norm,
    int T, int hc_count, int hidden, float eps, cudaStream_t s) {
    if (T <= 0) return;
    dim3 grid(hc_count, T);
    ple_gate_and_norm_kernel<<<grid, 256, 0, s>>>(
        H, key_proj_out, value_proj_out, norm_key_w, norm_query_w, norm_conv_w,
        out_gated, out_gated_norm, T, hc_count, hidden, eps);
}

__global__ void ple_dilated_conv_silu_add_kernel(
    __nv_bfloat16* __restrict__ H,
    const __nv_bfloat16* __restrict__ gated,
    const __nv_bfloat16* __restrict__ gated_norm,
    __nv_bfloat16* __restrict__ conv_state,  // [channels, state_len]
    const uint16_t* __restrict__ conv_w,     // [channels, kernel_size]
    int T, int channels, int kernel_size, int dilation, bool commit_state) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;

    int state_len = (kernel_size - 1) * dilation;  // 9
    __nv_bfloat16* st = conv_state + static_cast<int64_t>(c) * state_len;
    const uint16_t* cw = conv_w + static_cast<int64_t>(c) * kernel_size;

    float w0 = bf16_to_f32(cw[0]);
    float w1 = bf16_to_f32(cw[1]);
    float w2 = bf16_to_f32(cw[2]);
    float w3 = bf16_to_f32(cw[3]);

    // Load state into local array (state_len <= 16)
    float hist[16];
    for (int i = 0; i < state_len; ++i) hist[i] = __bfloat162float(st[i]);

    auto get_val = [&](int idx) -> float {
        if (idx < state_len) return hist[idx];
        return __bfloat162float(gated_norm[static_cast<int64_t>(idx - state_len) * channels + c]);
    };

    for (int t = 0; t < T; ++t) {
        int cur = state_len + t;
        float acc = w0 * get_val(cur - 3 * dilation)
                  + w1 * get_val(cur - 2 * dilation)
                  + w2 * get_val(cur - 1 * dilation)
                  + w3 * get_val(cur);
        float conv_out = siluf_fast(acc);
        int64_t off = static_cast<int64_t>(t) * channels + c;
        float h = __bfloat162float(H[off]);
        float g = __bfloat162float(gated[off]);
        H[off] = __float2bfloat16(h + g + conv_out);
    }

    if (commit_state) {
        // New state = last `state_len` values of [hist(0..state_len-1), gated_norm(0..T-1)]
        for (int i = 0; i < state_len; ++i) {
            int src_idx = T + i;
            st[i] = __float2bfloat16(get_val(src_idx));
        }
    }
}

void launch_ple_dilated_conv_silu_add(
    __nv_bfloat16* H, const __nv_bfloat16* gated, const __nv_bfloat16* gated_norm,
    __nv_bfloat16* conv_state, const uint16_t* conv_w,
    int T, int channels, int kernel_size, int dilation, bool commit_state, cudaStream_t s) {
    if (T <= 0) return;
    ple_dilated_conv_silu_add_kernel<<<(channels + 255) / 256, 256, 0, s>>>(
        H, gated, gated_norm, conv_state, conv_w, T, channels, kernel_size, dilation, commit_state);
}

// ============================================================================
// Gated DeltaNet (16 K / 32 V heads, head_dim=128, SIGMOID output gate)
// ============================================================================

__global__ void causal_conv1d_silu_kernel(
    __nv_bfloat16* __restrict__ qkv,
    __nv_bfloat16* __restrict__ conv_state,
    const uint16_t* __restrict__ conv_w,
    int T, int channels, __nv_bfloat16* __restrict__ conv_raw_in, int qkv_stride) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;

    __nv_bfloat16* st = conv_state + static_cast<int64_t>(c) * 3;
    const uint16_t* cw = conv_w + static_cast<int64_t>(c) * 4;
    float w0 = bf16_to_f32(cw[0]), w1 = bf16_to_f32(cw[1]);
    float w2 = bf16_to_f32(cw[2]), w3 = bf16_to_f32(cw[3]);

    float s0 = __bfloat162float(st[0]);
    float s1 = __bfloat162float(st[1]);
    float s2 = __bfloat162float(st[2]);

    for (int t = 0; t < T; ++t) {
        __nv_bfloat16 raw_bf = qkv[static_cast<int64_t>(t) * qkv_stride + c];
        if (conv_raw_in != nullptr) {
            conv_raw_in[static_cast<int64_t>(t) * channels + c] = raw_bf;
        }
        float x = __bfloat162float(raw_bf);
        float acc = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
        qkv[static_cast<int64_t>(t) * qkv_stride + c] = __float2bfloat16(siluf_fast(acc));
        s0 = s1; s1 = s2; s2 = x;
    }

    if (conv_raw_in == nullptr) {
        st[0] = __float2bfloat16(s0);
        st[1] = __float2bfloat16(s1);
        st[2] = __float2bfloat16(s2);
    }
}

void launch_causal_conv1d_silu(
    __nv_bfloat16* qkv, __nv_bfloat16* conv_state, const uint16_t* conv_w,
    int T, int channels, __nv_bfloat16* conv_raw_in, cudaStream_t s, int qkv_stride) {
    if (T <= 0) return;
    causal_conv1d_silu_kernel<<<(channels + 255) / 256, 256, 0, s>>>(
        qkv, conv_state, conv_w, T, channels, conv_raw_in, qkv_stride);
}

__global__ void gated_deltanet_recurrent_kernel(
    const __nv_bfloat16* __restrict__ qkv_conv,
    const __nv_bfloat16* __restrict__ a_in,
    const __nv_bfloat16* __restrict__ b_in,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ ssm_state,      // [n_v_heads, head_dim, head_dim]
    __nv_bfloat16* __restrict__ core_out,
    int T, int n_k_heads, int n_v_heads, int head_dim,
    float* __restrict__ compact_decay,
    float* __restrict__ compact_knorm,
    float* __restrict__ compact_delta,
    int qkv_stride) {
    int hv = blockIdx.x;
    if (hv >= n_v_heads) return;
    int group = n_v_heads / n_k_heads;
    int hk = hv / group;
    int key_dim = n_k_heads * head_dim;
    int tid = threadIdx.x;  // 0..127 (head_dim == 128)

    // Fully unroll so the 128 state cells stay in registers. The warp
    // barriers halfway through each dot bound shared-load hoisting to
    // avoid register spills on SM86 without changing the FMA order.
    float s_reg[128];
#pragma unroll
    for (int k = 0; k < 128; ++k) {
        s_reg[k] = ssm_state[(static_cast<int64_t>(hv) * 128 + k) * 128 + tid];
    }

    __shared__ float q_sh[128], k_sh[128], red_q[4], red_k[4];
    float A_val = expf(A_log[hv]);
    float dt_b = dt_bias[hv];
    float q_scale = rsqrtf(static_cast<float>(head_dim));
    bool save_compact = (compact_decay != nullptr);

    for (int t = 0; t < T; ++t) {
        const __nv_bfloat16* row = qkv_conv + static_cast<int64_t>(t) * qkv_stride;
        float qv = __bfloat162float(row[hk * 128 + tid]);
        float kv = __bfloat162float(row[key_dim + hk * 128 + tid]);
        float vv = __bfloat162float(row[2 * key_dim + hv * 128 + tid]);

        // L2 norm Q and K across 128 dims
        int lane = tid & 31, warp = tid >> 5;
        float qsq = warp_reduce_sum(qv * qv);
        float ksq = warp_reduce_sum(kv * kv);
        if (lane == 0) { red_q[warp] = qsq; red_k[warp] = ksq; }
        __syncthreads();
        float q_tot = red_q[0] + red_q[1] + red_q[2] + red_q[3];
        float k_tot = red_k[0] + red_k[1] + red_k[2] + red_k[3];

        float qn = qv * rsqrtf(q_tot + 1e-6f) * q_scale;
        float kn = kv * rsqrtf(k_tot + 1e-6f);
        q_sh[tid] = qn;
        k_sh[tid] = kn;
        __syncthreads();

        float a_val = __bfloat162float(a_in[t * n_v_heads + hv]);
        float b_val = __bfloat162float(b_in[t * n_v_heads + hv]);
        float x_sp = a_val + dt_b;
        float sp = (x_sp > 20.0f) ? x_sp : log1pf(expf(x_sp));
        float decay = expf(-A_val * sp);
        float beta = sigmoidf_fast(b_val);

        float kv_mem = 0.0f;
#pragma unroll
        for (int k = 0; k < 128; ++k) {
            if (k % 64 == 0) __syncwarp();
            s_reg[k] *= decay;
            kv_mem += s_reg[k] * k_sh[k];
        }
        float delta = (vv - kv_mem) * beta;

        float out_v = 0.0f;
#pragma unroll
        for (int k = 0; k < 128; ++k) {
            if (k % 64 == 0) __syncwarp();
            s_reg[k] += k_sh[k] * delta;
            out_v += s_reg[k] * q_sh[k];
        }
        core_out[(static_cast<int64_t>(t) * n_v_heads + hv) * 128 + tid] = __float2bfloat16(out_v);

        if (save_compact) {
            if (tid == 0) compact_decay[t * n_v_heads + hv] = decay;
            if ((hv % group) == 0) compact_knorm[(t * n_k_heads + hk) * 128 + tid] = kn;
            compact_delta[(t * n_v_heads + hv) * 128 + tid] = delta;
        }
        __syncthreads();
    }

    if (!save_compact) {
#pragma unroll
        for (int k = 0; k < 128; ++k) {
            ssm_state[(static_cast<int64_t>(hv) * 128 + k) * 128 + tid] = s_reg[k];
        }
    }
}

// Exact verification. One warp prepares a whole step, preserving the
// four warp sums and the left-to-right fold used by single-token decode.
__global__ void __launch_bounds__(128) gdn_verify_recurrent_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b,
    const float* __restrict__ A_log, const float* __restrict__ dt_bias,
    const float* __restrict__ state, __nv_bfloat16* __restrict__ core,
    int steps, int stride, float* __restrict__ compact_decay,
    float* __restrict__ compact_knorm, float* __restrict__ compact_delta) {
    constexpr int D = ModelConfig::LIN_HEAD_DIM, H = ModelConfig::LIN_V_HEADS;
    constexpr int KD = ModelConfig::LIN_KEY_DIM, VD = ModelConfig::LIN_VAL_DIM;
    static_assert(D == 128 && H == 2 * ModelConfig::LIN_K_HEADS);
    const int hv = blockIdx.x, hk = hv / 2, v = threadIdx.x;
    const int lane = v % 32, warp = v / 32;
    __shared__ float q[8][D], k[8][D], value[8][D], decay[8], beta[8];
    const int offset = hv * D + v;
    float column[D];
#pragma unroll
    for (int i = 0; i < D; ++i) column[i] = state[(hv * D + i) * D + v];
#pragma unroll
    for (int t = 0; t < 8; ++t)
        if (t < steps) value[t][v] = __bfloat162float(qkv[int64_t(t) * stride + 2 * KD + offset]);

    // Give the gates to the last warp, which has the fewest Q/K rows.
    if (warp == 3 && lane < steps) {
        const int index = lane * H + hv;
        const float x = __bfloat162float(a[index]) + dt_bias[hv];
        const float d = expf(-expf(A_log[hv]) * (x > 20.f ? x : log1pf(expf(x))));
        decay[lane] = d;
        compact_decay[index] = d;
        beta[lane] = sigmoidf_fast(__bfloat162float(b[index]));
    }
    for (int t = warp; t < steps; t += 4) {
        const auto* row = qkv + int64_t(t) * stride + hk * D + lane;
        float qv[4], kv[4], qs[4], ks[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            qv[j] = __bfloat162float(row[32 * j]);
            kv[j] = __bfloat162float(row[KD + 32 * j]);
            qs[j] = warp_reduce_sum(qv[j] * qv[j]);
            ks[j] = warp_reduce_sum(kv[j] * kv[j]);
        }
        const float q_inv = rsqrtf(qs[0] + qs[1] + qs[2] + qs[3] + 1e-6f);
        const float k_inv = rsqrtf(ks[0] + ks[1] + ks[2] + ks[3] + 1e-6f);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = 32 * j + lane;
            // Keep decode's runtime rsqrt, which differs by one ULP from
            // the constant-folded multiplier on SM86.
            q[t][i] = qv[j] * q_inv * rsqrtf(float(blockDim.x));
            const float kn = kv[j] * k_inv;
            k[t][i] = kn;
            if (hv % 2 == 0) compact_knorm[t * KD + hk * D + i] = kn;
        }
    }
    __syncthreads();

    float memory = 0.f;
#pragma unroll
    for (int i = 0; i < D; ++i) {
        column[i] = __fmul_rn(column[i], decay[0]);
        memory = fmaf(column[i], k[0][i], memory);
        if (i % 32 == 31) __syncwarp();
    }
    auto step = [&]<bool Last>(int t) {
        const float delta = (value[t][v] - memory) * beta[t];
        compact_delta[t * VD + offset] = delta;
        // The next memory dot depends on the update, not this output dot.
        // Interleave the two serial FMA chains, retaining both K orders.
        float out = 0.f;
        memory = 0.f;
        const float d = Last ? 0.f : decay[t + 1];
#pragma unroll
        for (int i = 0; i < D; ++i) {
            const float updated = fmaf(k[t][i], delta, column[i]);
            out = fmaf(updated, q[t][i], out);
            if constexpr (!Last) {
                column[i] = __fmul_rn(updated, d);
                memory = fmaf(column[i], k[t + 1][i], memory);
            }
            // Limit shared-load hoisting to avoid SM86 register spills.
            if (i % 32 == 31) __syncwarp();
        }
        core[t * VD + offset] = __float2bfloat16(out);
    };
    for (int t = 0; t < steps - 1; ++t) step.template operator()<false>(t);
    step.template operator()<true>(steps - 1);
}

// 2-way K-split x 4-way V-split GDN recurrence:
// 128 blocks (saturating all 82 SMs on RTX 3090), 64 threads/block (2 warps = 2 K-halves x 32 V-dims).
// Each thread holds ONLY s_reg[64] -> ZERO local-memory spilling!
__global__ void gated_deltanet_recurrent_k2_v4_kernel(
    const __nv_bfloat16* __restrict__ qkv_conv,
    const __nv_bfloat16* __restrict__ a_in,
    const __nv_bfloat16* __restrict__ b_in,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ ssm_state,      // [n_v_heads, 128, 128]
    __nv_bfloat16* __restrict__ core_out,
    int T, int n_k_heads, int n_v_heads,
    float* __restrict__ compact_decay,
    float* __restrict__ compact_knorm,
    float* __restrict__ compact_delta,
    int qkv_stride) {
    int hv = blockIdx.x;
    int vq = blockIdx.y;  // 0..3 (32 V-dims per block)
    if (hv >= n_v_heads) return;
    int group = n_v_heads / n_k_heads;
    int hk = hv / group;
    int key_dim = n_k_heads * 128;

    int tid = threadIdx.x;  // 0..63
    int lane = tid & 31;    // 0..31 -> v_dim = vq * 32 + lane
    int khalf = tid >> 5;   // 0 or 1 -> k_base = khalf * 64
    int v_dim = vq * 32 + lane;
    int k_base = khalf * 64;

    float s_reg[64];
    float* state_base = ssm_state + static_cast<int64_t>(hv) * 16384 + v_dim;
#pragma unroll 4
    for (int k = 0; k < 64; ++k) {
        s_reg[k] = state_base[(k_base + k) * 128];
    }

    __shared__ float q_sh[128], k_sh[128];
    __shared__ float red_q[2], red_k[2];
    __shared__ float kv_parts[2][32], out_hi[32];

    float A_val = expf(A_log[hv]);
    float dt_b = dt_bias[hv];
    constexpr float q_scale = 0.08838834764831845f;  // 1 / sqrt(128)
    bool save_compact = (compact_decay != nullptr);

    for (int t = 0; t < T; ++t) {
        const __nv_bfloat16* row = qkv_conv + static_cast<int64_t>(t) * qkv_stride;
        float q0 = __bfloat162float(row[hk * 128 + tid]);
        float q1 = __bfloat162float(row[hk * 128 + tid + 64]);
        float k0 = __bfloat162float(row[key_dim + hk * 128 + tid]);
        float k1 = __bfloat162float(row[key_dim + hk * 128 + tid + 64]);
        float vv = __bfloat162float(row[2 * key_dim + hv * 128 + v_dim]);

        float qsq = warp_reduce_sum(q0 * q0 + q1 * q1);
        float ksq = warp_reduce_sum(k0 * k0 + k1 * k1);
        if (lane == 0) { red_q[khalf] = qsq; red_k[khalf] = ksq; }
        __syncthreads();
        float q_inv = rsqrtf(red_q[0] + red_q[1] + 1e-6f) * q_scale;
        float k_inv = rsqrtf(red_k[0] + red_k[1] + 1e-6f);
        q_sh[tid]      = q0 * q_inv;
        q_sh[tid + 64] = q1 * q_inv;
        k_sh[tid]      = k0 * k_inv;
        k_sh[tid + 64] = k1 * k_inv;
        __syncthreads();

        float a_val = __bfloat162float(a_in[t * n_v_heads + hv]);
        float b_val = __bfloat162float(b_in[t * n_v_heads + hv]);
        float x_sp = a_val + dt_b;
        float sp = (x_sp > 20.0f) ? x_sp : log1pf(expf(x_sp));
        float decay = expf(-A_val * sp);
        float beta = sigmoidf_fast(b_val);

        float kv_half = 0.0f;
#pragma unroll 4
        for (int k = 0; k < 64; ++k) {
            s_reg[k] *= decay;
            kv_half = fmaf(s_reg[k], k_sh[k_base + k], kv_half);
        }
        kv_parts[khalf][lane] = kv_half;
        __syncthreads();
        float kv_mem = kv_parts[0][lane] + kv_parts[1][lane];
        float delta = (vv - kv_mem) * beta;

        float out_half = 0.0f;
#pragma unroll 4
        for (int k = 0; k < 64; ++k) {
            s_reg[k] = fmaf(k_sh[k_base + k], delta, s_reg[k]);
            out_half = fmaf(s_reg[k], q_sh[k_base + k], out_half);
        }
        // Either warp may still be reading kv_parts. Only warp 0 needs
        // the other output half, and its own half stays in a register.
        if (khalf == 1) out_hi[lane] = out_half;
        __syncthreads();
        if (khalf == 0) {
            core_out[(static_cast<int64_t>(t) * n_v_heads + hv) * 128 + v_dim] =
                __float2bfloat16(out_half + out_hi[lane]);
        }
        if (save_compact) {
            if (vq == 0 && tid == 0) compact_decay[t * n_v_heads + hv] = decay;
            if (vq == 0 && (hv % group) == 0) {
                float* dst_k = compact_knorm + (t * n_k_heads + hk) * 128;
                dst_k[tid]      = k_sh[tid];
                dst_k[tid + 64] = k_sh[tid + 64];
            }
            if (khalf == 0) compact_delta[(t * n_v_heads + hv) * 128 + v_dim] = delta;
        }
    }

    if (!save_compact) {
#pragma unroll 4
        for (int k = 0; k < 64; ++k) {
            state_base[(k_base + k) * 128] = s_reg[k];
        }
    }
}

void launch_gated_deltanet_recurrent(
    const __nv_bfloat16* qkv_conv, const __nv_bfloat16* a, const __nv_bfloat16* b,
    const float* A_log, const float* dt_bias, float* ssm_state, __nv_bfloat16* core_out,
    int T, int n_k_heads, int n_v_heads, int head_dim,
    float* compact_decay, float* compact_knorm, float* compact_delta,
    cudaStream_t s, int qkv_stride) {
    if (T <= 0) return;
    if (compact_decay && T >= 2 && T <= 8 && head_dim == ModelConfig::LIN_HEAD_DIM &&
        n_k_heads == ModelConfig::LIN_K_HEADS && n_v_heads == ModelConfig::LIN_V_HEADS) {
        gdn_verify_recurrent_kernel<<<n_v_heads, head_dim, 0, s>>>(
            qkv_conv, a, b, A_log, dt_bias, ssm_state, core_out, T, qkv_stride,
            compact_decay, compact_knorm, compact_delta);
        return;
    }
    if (head_dim == 128 && T >= 16) {
        gated_deltanet_recurrent_k2_v4_kernel<<<dim3(n_v_heads, 4), 64, 0, s>>>(
            qkv_conv, a, b, A_log, dt_bias, ssm_state, core_out,
            T, n_k_heads, n_v_heads, compact_decay, compact_knorm, compact_delta, qkv_stride);
        return;
    }
    gated_deltanet_recurrent_kernel<<<n_v_heads, head_dim, 0, s>>>(
        qkv_conv, a, b, A_log, dt_bias, ssm_state, core_out,
        T, n_k_heads, n_v_heads, head_dim, compact_decay, compact_knorm, compact_delta, qkv_stride);
}

// Chunkwise parallel WY Tensor Core Gated DeltaNet prefill (chunk size = 64, 16K/32V, head_dim = 128).
// Ported from qwen/ and adapted for Qwen4's 32 V-heads (group=2) and [K, V] ssm_state layout.
__global__ void gdn_chunk_prep_wy_kernel(
    const __nv_bfloat16* __restrict__ qkv_conv,
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    __nv_bfloat16* __restrict__ out_Q_dec,
    __nv_bfloat16* __restrict__ out_K_hat,
    __nv_bfloat16* __restrict__ out_W,
    __nv_bfloat16* __restrict__ out_U_tilde,
    __nv_bfloat16* __restrict__ out_A_causal,
    float* __restrict__ out_g_last,
    int T, int qkv_stride, int n_chunks) {
    int c = blockIdx.x;
    int i_hv = blockIdx.y;          // 0..31
    int i_h = i_hv >> 1;            // 0..15 (32 / 16 = 2)
    int t0 = c * 64;
    int B = min(64, T - t0);

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int gid = lane >> 2;
    int tp = lane & 3;

    alignas(16) __shared__ __nv_bfloat16 s_K[64][136];
    alignas(16) __shared__ float s_g[64];
    alignas(16) __shared__ float s_G[64];
    alignas(16) __shared__ float s_beta[64];
    alignas(16) __shared__ union {
        __nv_bfloat16 Q[64][136];
        float F32[64][64];
        struct {
            __nv_bfloat16 T[64][72];
            __nv_bfloat16 BT[64][72];
        } wy;
    } u;
    __shared__ float s_Glast;

    float A_exp = expf(A_log[i_hv]);
    float dtb = dt_bias[i_hv];
    const float q_scale = 0.08838834764831845f;  // 1 / sqrt(128)

    // 1. Load & L2-normalize q, k and compute gates g, beta
    for (int r = warp; r < 64; r += 4) {
        if (r < B) {
            int tok = t0 + r;
            if (lane == 0) {
                float x_dt = __bfloat162float(a[static_cast<int64_t>(tok) * 32 + i_hv]) + dtb;
                float sp = (x_dt <= 20.0f) ? log1pf(expf(x_dt)) : x_dt;
                s_g[r] = -A_exp * sp;
                float b_val = __bfloat162float(b[static_cast<int64_t>(tok) * 32 + i_hv]);
                s_beta[r] = 1.0f / (1.0f + expf(-b_val));
            }
            const __nv_bfloat16* qkv_t = qkv_conv + static_cast<int64_t>(tok) * qkv_stride;
            uint2 qu = reinterpret_cast<const uint2*>(qkv_t + i_h * 128)[lane];
            uint2 ku = reinterpret_cast<const uint2*>(qkv_t + 2048 + i_h * 128)[lane];
            const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&qu);
            const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&ku);
            float2 qf0 = __bfloat1622float2(q2[0]);
            float2 qf1 = __bfloat1622float2(q2[1]);
            float2 kf0 = __bfloat1622float2(k2[0]);
            float2 kf1 = __bfloat1622float2(k2[1]);

            float nq = warp_reduce_sum(qf0.x * qf0.x + qf0.y * qf0.y + qf1.x * qf1.x + qf1.y * qf1.y);
            float nk = warp_reduce_sum(kf0.x * kf0.x + kf0.y * kf0.y + kf1.x * kf1.x + kf1.y * kf1.y);
            float inv_nq = rsqrtf(nq + 1e-6f) * q_scale;
            float inv_nk = rsqrtf(nk + 1e-6f);

            __nv_bfloat162 nq0 = __floats2bfloat162_rn(qf0.x * inv_nq, qf0.y * inv_nq);
            __nv_bfloat162 nq1 = __floats2bfloat162_rn(qf1.x * inv_nq, qf1.y * inv_nq);
            __nv_bfloat162 nk0 = __floats2bfloat162_rn(kf0.x * inv_nk, kf0.y * inv_nk);
            __nv_bfloat162 nk1 = __floats2bfloat162_rn(kf1.x * inv_nk, kf1.y * inv_nk);
            reinterpret_cast<uint2*>(&u.Q[r][lane * 4])[0] =
                make_uint2(*reinterpret_cast<const uint32_t*>(&nq0), *reinterpret_cast<const uint32_t*>(&nq1));
            reinterpret_cast<uint2*>(&s_K[r][lane * 4])[0] =
                make_uint2(*reinterpret_cast<const uint32_t*>(&nk0), *reinterpret_cast<const uint32_t*>(&nk1));
        } else {
            if (lane == 0) {
                s_g[r] = 0.0f;
                s_beta[r] = 0.0f;
            }
            reinterpret_cast<uint2*>(&u.Q[r][lane * 4])[0] = make_uint2(0u, 0u);
            reinterpret_cast<uint2*>(&s_K[r][lane * 4])[0] = make_uint2(0u, 0u);
        }
    }
    __syncthreads();

    // 2. Inclusive scan G[0..63]
    if (warp == 0) {
        auto scan32 = [](float x, int l) -> float {
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                float y = __shfl_up_sync(0xFFFFFFFFu, x, off);
                if (l >= off) x += y;
            }
            return x;
        };
        float p0 = scan32(s_g[lane], lane);
        float off31 = __shfl_sync(0xFFFFFFFFu, p0, 31);
        float p1 = scan32(s_g[32 + lane], lane) + off31;
        s_G[lane] = p0;
        s_G[32 + lane] = p1;
        __syncwarp();
        if (lane == 0) {
            float gl = s_G[B - 1];
            s_Glast = gl;
            out_g_last[i_hv * n_chunks + c] = gl;
        }
    }
    __syncthreads();

    float glast = s_Glast;
    int64_t head_c_off = (static_cast<int64_t>(i_hv) * n_chunks * 64 + c * 64) * 128;

    // 3. Emit Q_dec & K_hat to global workspace
    for (int r = warp; r < 64; r += 4) {
        float eq = (r < B) ? expf(s_G[r]) : 0.0f;
        float ek = (r < B) ? expf(glast - s_G[r]) : 0.0f;
        uint2 qu = reinterpret_cast<const uint2*>(&u.Q[r][lane * 4])[0];
        uint2 ku = reinterpret_cast<const uint2*>(&s_K[r][lane * 4])[0];
        const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&qu);
        const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&ku);
        float2 qf0 = __bfloat1622float2(q2[0]);
        float2 qf1 = __bfloat1622float2(q2[1]);
        float2 kf0 = __bfloat1622float2(k2[0]);
        float2 kf1 = __bfloat1622float2(k2[1]);
        __nv_bfloat162 oq0 = __floats2bfloat162_rn(qf0.x * eq, qf0.y * eq);
        __nv_bfloat162 oq1 = __floats2bfloat162_rn(qf1.x * eq, qf1.y * eq);
        __nv_bfloat162 ok0 = __floats2bfloat162_rn(kf0.x * ek, kf0.y * ek);
        __nv_bfloat162 ok1 = __floats2bfloat162_rn(kf1.x * ek, kf1.y * ek);
        int64_t goff = head_c_off + static_cast<int64_t>(r) * 128 + lane * 4;
        reinterpret_cast<uint2*>(out_Q_dec + goff)[0] =
            make_uint2(*reinterpret_cast<const uint32_t*>(&oq0), *reinterpret_cast<const uint32_t*>(&oq1));
        reinterpret_cast<uint2*>(out_K_hat + goff)[0] =
            make_uint2(*reinterpret_cast<const uint32_t*>(&ok0), *reinterpret_cast<const uint32_t*>(&ok1));
    }

    // 4. QK^T -> A_causal [64, 64]
    {
        float acc[8][4] = {};
        int m0 = warp * 16;
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            int k0 = kt * 16;
            uint32_t qa[4];
            qa[0] = *reinterpret_cast<const uint32_t*>(&u.Q[m0 + gid][k0 + tp * 2]);
            qa[1] = *reinterpret_cast<const uint32_t*>(&u.Q[m0 + gid + 8][k0 + tp * 2]);
            qa[2] = *reinterpret_cast<const uint32_t*>(&u.Q[m0 + gid][k0 + 8 + tp * 2]);
            qa[3] = *reinterpret_cast<const uint32_t*>(&u.Q[m0 + gid + 8][k0 + 8 + tp * 2]);
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                uint32_t kb[2];
                kb[0] = *reinterpret_cast<const uint32_t*>(&s_K[nt * 8 + gid][k0 + tp * 2]);
                kb[1] = *reinterpret_cast<const uint32_t*>(&s_K[nt * 8 + gid][k0 + 8 + tp * 2]);
                mma_m16n8k16_bf16_f32(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                                      qa[0], qa[1], qa[2], qa[3], kb[0], kb[1]);
            }
        }
        __nv_bfloat16* a_dst = out_A_causal + (static_cast<int64_t>(i_hv) * n_chunks + c) * 4096;
        int r0 = m0 + gid;
        int r1 = r0 + 8;
        float g_r0 = s_G[r0];
        float g_r1 = s_G[r1];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int c0 = nt * 8 + tp * 2;
            int c1 = c0 + 1;
            float gc0 = s_G[c0];
            float gc1 = s_G[c1];
            float v00 = (r0 >= c0 && r0 < B) ? (acc[nt][0] * expf(g_r0 - gc0)) : 0.0f;
            float v01 = (r0 >= c1 && r0 < B) ? (acc[nt][1] * expf(g_r0 - gc1)) : 0.0f;
            float v10 = (r1 >= c0 && r1 < B) ? (acc[nt][2] * expf(g_r1 - gc0)) : 0.0f;
            float v11 = (r1 >= c1 && r1 < B) ? (acc[nt][3] * expf(g_r1 - gc1)) : 0.0f;
            __nv_bfloat162 p0 = __floats2bfloat162_rn(v00, v01);
            __nv_bfloat162 p1 = __floats2bfloat162_rn(v10, v11);
            *reinterpret_cast<uint32_t*>(&a_dst[r0 * 64 + c0]) = *reinterpret_cast<const uint32_t*>(&p0);
            *reinterpret_cast<uint32_t*>(&a_dst[r1 * 64 + c0]) = *reinterpret_cast<const uint32_t*>(&p1);
        }
    }
    __syncthreads();

    // 5. KK^T -> build (I + M) inside u.F32[64][64]
    {
        float acc[8][4] = {};
        int m0 = warp * 16;
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            int k0 = kt * 16;
            uint32_t ka[4];
            ka[0] = *reinterpret_cast<const uint32_t*>(&s_K[m0 + gid][k0 + tp * 2]);
            ka[1] = *reinterpret_cast<const uint32_t*>(&s_K[m0 + gid + 8][k0 + tp * 2]);
            ka[2] = *reinterpret_cast<const uint32_t*>(&s_K[m0 + gid][k0 + 8 + tp * 2]);
            ka[3] = *reinterpret_cast<const uint32_t*>(&s_K[m0 + gid + 8][k0 + 8 + tp * 2]);
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                uint32_t kb[2];
                kb[0] = *reinterpret_cast<const uint32_t*>(&s_K[nt * 8 + gid][k0 + tp * 2]);
                kb[1] = *reinterpret_cast<const uint32_t*>(&s_K[nt * 8 + gid][k0 + 8 + tp * 2]);
                mma_m16n8k16_bf16_f32(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                                      ka[0], ka[1], ka[2], ka[3], kb[0], kb[1]);
            }
        }
        int r0 = m0 + gid;
        int r1 = r0 + 8;
        float g_r0 = s_G[r0], b_r0 = s_beta[r0];
        float g_r1 = s_G[r1], b_r1 = s_beta[r1];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int c0 = nt * 8 + tp * 2;
            int c1 = c0 + 1;
            float gc0 = s_G[c0];
            float gc1 = s_G[c1];
            u.F32[r0][c0] = (r0 > c0 && r0 < B) ? (b_r0 * expf(g_r0 - gc0) * acc[nt][0]) : (r0 == c0 ? 1.0f : 0.0f);
            u.F32[r0][c1] = (r0 > c1 && r0 < B) ? (b_r0 * expf(g_r0 - gc1) * acc[nt][1]) : (r0 == c1 ? 1.0f : 0.0f);
            u.F32[r1][c0] = (r1 > c0 && r1 < B) ? (b_r1 * expf(g_r1 - gc0) * acc[nt][2]) : (r1 == c0 ? 1.0f : 0.0f);
            u.F32[r1][c1] = (r1 > c1 && r1 < B) ? (b_r1 * expf(g_r1 - gc1) * acc[nt][3]) : (r1 == c1 ? 1.0f : 0.0f);
        }
    }
    __syncthreads();

    // 6. Invert unit lower-triangular (I + M) in-place in FP32
    if (warp == 0) {
        for (int i = 1; i < B; ++i) {
            float a0 = 0.0f, a1 = 0.0f;
            if (lane < i) {
                for (int r = lane; r < i; ++r) a0 -= u.F32[i][r] * u.F32[r][lane];
            }
            if (lane + 32 < i) {
                for (int r = lane + 32; r < i; ++r) a1 -= u.F32[i][r] * u.F32[r][lane + 32];
            }
            __syncwarp();
            if (lane < i) u.F32[i][lane] = a0;
            if (lane + 32 < i) u.F32[i][lane + 32] = a1;
            __syncwarp();
        }
    }
    __syncthreads();

    // 7. Convert u.F32[64][64] -> u.wy.T[64][72] in-place via registers
    {
        uint32_t reg_t[16];
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            int pair = tid + k * 128;
            int r = pair >> 5;
            int c2 = (pair & 31) * 2;
            __nv_bfloat162 p = __floats2bfloat162_rn(u.F32[r][c2], u.F32[r][c2 + 1]);
            reg_t[k] = *reinterpret_cast<const uint32_t*>(&p);
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            int pair = tid + k * 128;
            int r = pair >> 5;
            int c2 = (pair & 31) * 2;
            *reinterpret_cast<uint32_t*>(&u.wy.T[r][c2]) = reg_t[k];
        }
    }
    __syncthreads();

    // 8. Compute W = T @ K_dec and U_tilde = T @ B_v in two 64-col D halves
    for (int tgt = 0; tgt < 2; ++tgt) {
        __nv_bfloat16* out_ptr = (tgt == 0) ? out_W : out_U_tilde;
        for (int dh = 0; dh < 2; ++dh) {
            int d0 = dh * 64;
#pragma unroll
            for (int k = 0; k < 32; ++k) {
                int idx = tid + k * 128;
                int r = idx >> 6;
                int dl = idx & 63;
                float val = 0.0f;
                if (r < B) {
                    if (tgt == 0) {
                        val = s_beta[r] * expf(s_G[r]) * __bfloat162float(s_K[r][d0 + dl]);
                    } else {
                        const __nv_bfloat16* qkv_t = qkv_conv + static_cast<int64_t>(t0 + r) * qkv_stride;
                        val = s_beta[r] * __bfloat162float(qkv_t[4096 + i_hv * 128 + d0 + dl]);
                    }
                }
                u.wy.BT[dl][r] = __float2bfloat16(val);
            }
            __syncthreads();

            float acc[8][4] = {};
            int m0 = warp * 16;
#pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                int k0 = kt * 16;
                uint32_t ta[4];
                ta[0] = *reinterpret_cast<const uint32_t*>(&u.wy.T[m0 + gid][k0 + tp * 2]);
                ta[1] = *reinterpret_cast<const uint32_t*>(&u.wy.T[m0 + gid + 8][k0 + tp * 2]);
                ta[2] = *reinterpret_cast<const uint32_t*>(&u.wy.T[m0 + gid][k0 + 8 + tp * 2]);
                ta[3] = *reinterpret_cast<const uint32_t*>(&u.wy.T[m0 + gid + 8][k0 + 8 + tp * 2]);
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    uint32_t bb[2];
                    bb[0] = *reinterpret_cast<const uint32_t*>(&u.wy.BT[nt * 8 + gid][k0 + tp * 2]);
                    bb[1] = *reinterpret_cast<const uint32_t*>(&u.wy.BT[nt * 8 + gid][k0 + 8 + tp * 2]);
                    mma_m16n8k16_bf16_f32(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                                          ta[0], ta[1], ta[2], ta[3], bb[0], bb[1]);
                }
            }
            int r0 = m0 + gid;
            int r1 = r0 + 8;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                int c0 = d0 + nt * 8 + tp * 2;
                __nv_bfloat162 p0 = (r0 < B)
                    ? __floats2bfloat162_rn(acc[nt][0], acc[nt][1])
                    : __floats2bfloat162_rn(0.0f, 0.0f);
                __nv_bfloat162 p1 = (r1 < B)
                    ? __floats2bfloat162_rn(acc[nt][2], acc[nt][3])
                    : __floats2bfloat162_rn(0.0f, 0.0f);
                *reinterpret_cast<uint32_t*>(&out_ptr[head_c_off + static_cast<int64_t>(r0) * 128 + c0]) =
                    *reinterpret_cast<const uint32_t*>(&p0);
                *reinterpret_cast<uint32_t*>(&out_ptr[head_c_off + static_cast<int64_t>(r1) * 128 + c0]) =
                    *reinterpret_cast<const uint32_t*>(&p1);
            }
            __syncthreads();
        }
    }
}

__global__ void gdn_chunk_recurrence_out_kernel(
    const __nv_bfloat16* __restrict__ Q_dec,
    const __nv_bfloat16* __restrict__ K_hat,
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ U_tilde,
    const __nv_bfloat16* __restrict__ A_causal,
    const float* __restrict__ g_last,
    float* __restrict__ ssm_state,
    __nv_bfloat16* __restrict__ core_out,
    int T, int n_chunks) {
    int v_base = blockIdx.x * 32;  // 0, 32, 64, 96
    int i_hv = blockIdx.y;         // 0..31
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int gid = lane >> 2;
    int tp = lane & 3;
    int wv = warp >> 1;            // 0..1 -> 16 V-rows
    int wk = warp & 1;             // 0..1 -> 64 K-cols

    alignas(16) __shared__ __nv_bfloat16 s_S[32][136];
    alignas(16) __shared__ __nv_bfloat16 s_UT[32][68];
    alignas(16) __shared__ union {
        __nv_bfloat16 X[64][136];
        __nv_bfloat16 A[64][72];
        __nv_bfloat16 KhatT[128][68];
    } u;

    // Load initial state tile [32_V, 128_K] from Qwen4's [128_K, 128_V] ssm_state
    float* s_head = ssm_state + static_cast<int64_t>(i_hv) * 128 * 128;
    float S_acc[8][4];
    int v0 = wv * 16;
    int k0 = wk * 64;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        int r0 = v_base + v0 + gid;
        int r1 = r0 + 8;
        int c0 = k0 + nt * 8 + tp * 2;
        S_acc[nt][0] = s_head[c0 * 128 + r0];
        S_acc[nt][1] = s_head[(c0 + 1) * 128 + r0];
        S_acc[nt][2] = s_head[c0 * 128 + r1];
        S_acc[nt][3] = s_head[(c0 + 1) * 128 + r1];
    }

    for (int c = 0; c < n_chunks; ++c) {
        int t0 = c * 64;
        int B = min(64, T - t0);
        int64_t head_c_off = (static_cast<int64_t>(i_hv) * n_chunks * 64 + c * 64) * 128;

        // 1. Store S_acc as BF16 into s_S[32][136]
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int r0 = v0 + gid;
            int r1 = r0 + 8;
            int c0 = k0 + nt * 8 + tp * 2;
            __nv_bfloat162 p0 = __floats2bfloat162_rn(S_acc[nt][0], S_acc[nt][1]);
            __nv_bfloat162 p1 = __floats2bfloat162_rn(S_acc[nt][2], S_acc[nt][3]);
            *reinterpret_cast<uint32_t*>(&s_S[r0][c0]) = *reinterpret_cast<const uint32_t*>(&p0);
            *reinterpret_cast<uint32_t*>(&s_S[r1][c0]) = *reinterpret_cast<const uint32_t*>(&p1);
        }

        // Load W[c] into u.X[64][136]
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            int idx = tid + k * 128;
            int r = idx >> 4;
            int c8 = (idx & 15) * 8;
            *reinterpret_cast<uint4*>(&u.X[r][c8]) =
                *reinterpret_cast<const uint4*>(W + head_c_off + static_cast<int64_t>(r) * 128 + c8);
        }
        __syncthreads();

        // 2. U = U_tilde - W @ s_S^T -> write transposed to s_UT[32][68]
        {
            float u_acc[4][4] = {};
            int m0 = warp * 16;
#pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                int kk = kt * 16;
                uint32_t wa[4];
                wa[0] = *reinterpret_cast<const uint32_t*>(&u.X[m0 + gid][kk + tp * 2]);
                wa[1] = *reinterpret_cast<const uint32_t*>(&u.X[m0 + gid + 8][kk + tp * 2]);
                wa[2] = *reinterpret_cast<const uint32_t*>(&u.X[m0 + gid][kk + 8 + tp * 2]);
                wa[3] = *reinterpret_cast<const uint32_t*>(&u.X[m0 + gid + 8][kk + 8 + tp * 2]);
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    uint32_t sb[2];
                    sb[0] = *reinterpret_cast<const uint32_t*>(&s_S[nt * 8 + gid][kk + tp * 2]);
                    sb[1] = *reinterpret_cast<const uint32_t*>(&s_S[nt * 8 + gid][kk + 8 + tp * 2]);
                    mma_m16n8k16_bf16_f32(u_acc[nt][0], u_acc[nt][1], u_acc[nt][2], u_acc[nt][3],
                                          wa[0], wa[1], wa[2], wa[3], sb[0], sb[1]);
                }
            }
            int r0 = m0 + gid;
            int r1 = r0 + 8;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int vc = nt * 8 + tp * 2;
                float u00 = 0.0f, u01 = 0.0f, u10 = 0.0f, u11 = 0.0f;
                if (r0 < B) {
                    uint32_t ut0 = *reinterpret_cast<const uint32_t*>(
                        U_tilde + head_c_off + static_cast<int64_t>(r0) * 128 + v_base + vc);
                    float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ut0));
                    u00 = f0.x - u_acc[nt][0];
                    u01 = f0.y - u_acc[nt][1];
                }
                if (r1 < B) {
                    uint32_t ut1 = *reinterpret_cast<const uint32_t*>(
                        U_tilde + head_c_off + static_cast<int64_t>(r1) * 128 + v_base + vc);
                    float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ut1));
                    u10 = f1.x - u_acc[nt][2];
                    u11 = f1.y - u_acc[nt][3];
                }
                s_UT[vc + 0][r0] = __float2bfloat16(u00);
                s_UT[vc + 1][r0] = __float2bfloat16(u01);
                s_UT[vc + 0][r1] = __float2bfloat16(u10);
                s_UT[vc + 1][r1] = __float2bfloat16(u11);
            }
        }
        __syncthreads();

        // 3a. O = Q_dec @ s_S^T
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            int idx = tid + k * 128;
            int r = idx >> 4;
            int c8 = (idx & 15) * 8;
            *reinterpret_cast<uint4*>(&u.X[r][c8]) =
                *reinterpret_cast<const uint4*>(Q_dec + head_c_off + static_cast<int64_t>(r) * 128 + c8);
        }
        __syncthreads();

        float o_acc[4][4] = {};
        {
            int m0 = warp * 16;
#pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                int kk = kt * 16;
                uint32_t qa[4];
                qa[0] = *reinterpret_cast<const uint32_t*>(&u.X[m0 + gid][kk + tp * 2]);
                qa[1] = *reinterpret_cast<const uint32_t*>(&u.X[m0 + gid + 8][kk + tp * 2]);
                qa[2] = *reinterpret_cast<const uint32_t*>(&u.X[m0 + gid][kk + 8 + tp * 2]);
                qa[3] = *reinterpret_cast<const uint32_t*>(&u.X[m0 + gid + 8][kk + 8 + tp * 2]);
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    uint32_t sb[2];
                    sb[0] = *reinterpret_cast<const uint32_t*>(&s_S[nt * 8 + gid][kk + tp * 2]);
                    sb[1] = *reinterpret_cast<const uint32_t*>(&s_S[nt * 8 + gid][kk + 8 + tp * 2]);
                    mma_m16n8k16_bf16_f32(o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3],
                                          qa[0], qa[1], qa[2], qa[3], sb[0], sb[1]);
                }
            }
        }
        __syncthreads();

        // 3b. O += A_causal @ U -> emit core_out (stride 4096 = 32 * 128)
        {
            const __nv_bfloat16* a_src = A_causal + (static_cast<int64_t>(i_hv) * n_chunks + c) * 4096;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                int idx = tid + k * 128;
                int r = idx >> 3;
                int c8 = (idx & 7) * 8;
                *reinterpret_cast<uint4*>(&u.A[r][c8]) =
                    *reinterpret_cast<const uint4*>(a_src + static_cast<int64_t>(r) * 64 + c8);
            }
        }
        __syncthreads();

        {
            int m0 = warp * 16;
#pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                int kk = kt * 16;
                uint32_t aa[4];
                aa[0] = *reinterpret_cast<const uint32_t*>(&u.A[m0 + gid][kk + tp * 2]);
                aa[1] = *reinterpret_cast<const uint32_t*>(&u.A[m0 + gid + 8][kk + tp * 2]);
                aa[2] = *reinterpret_cast<const uint32_t*>(&u.A[m0 + gid][kk + 8 + tp * 2]);
                aa[3] = *reinterpret_cast<const uint32_t*>(&u.A[m0 + gid + 8][kk + 8 + tp * 2]);
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    uint32_t ub[2];
                    ub[0] = *reinterpret_cast<const uint32_t*>(&s_UT[nt * 8 + gid][kk + tp * 2]);
                    ub[1] = *reinterpret_cast<const uint32_t*>(&s_UT[nt * 8 + gid][kk + 8 + tp * 2]);
                    mma_m16n8k16_bf16_f32(o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3],
                                          aa[0], aa[1], aa[2], aa[3], ub[0], ub[1]);
                }
            }
            int r0 = m0 + gid;
            int r1 = r0 + 8;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int vc = v_base + nt * 8 + tp * 2;
                if (r0 < B) {
                    __nv_bfloat162 p0 = __floats2bfloat162_rn(o_acc[nt][0], o_acc[nt][1]);
                    *reinterpret_cast<uint32_t*>(
                        core_out + static_cast<int64_t>(t0 + r0) * 4096 + i_hv * 128 + vc) =
                        *reinterpret_cast<const uint32_t*>(&p0);
                }
                if (r1 < B) {
                    __nv_bfloat162 p1 = __floats2bfloat162_rn(o_acc[nt][2], o_acc[nt][3]);
                    *reinterpret_cast<uint32_t*>(
                        core_out + static_cast<int64_t>(t0 + r1) * 4096 + i_hv * 128 + vc) =
                        *reinterpret_cast<const uint32_t*>(&p1);
                }
            }
        }
        __syncthreads();

        // 4. Update state: S_acc = exp(g_last) * S_acc + U^T @ K_hat
        float decay = expf(g_last[i_hv * n_chunks + c]);
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
            for (int j = 0; j < 4; ++j) S_acc[nt][j] *= decay;
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            int idx = tid + k * 128;
            int r = idx >> 4;
            int c8 = (idx & 15) * 8;
            uint4 kv = *reinterpret_cast<const uint4*>(
                K_hat + head_c_off + static_cast<int64_t>(r) * 128 + c8);
            const __nv_bfloat16* kb = reinterpret_cast<const __nv_bfloat16*>(&kv);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                u.KhatT[c8 + j][r] = kb[j];
            }
        }
        __syncthreads();

#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            int kk = kt * 16;
            uint32_t ua[4];
            ua[0] = *reinterpret_cast<const uint32_t*>(&s_UT[v0 + gid][kk + tp * 2]);
            ua[1] = *reinterpret_cast<const uint32_t*>(&s_UT[v0 + gid + 8][kk + tp * 2]);
            ua[2] = *reinterpret_cast<const uint32_t*>(&s_UT[v0 + gid][kk + 8 + tp * 2]);
            ua[3] = *reinterpret_cast<const uint32_t*>(&s_UT[v0 + gid + 8][kk + 8 + tp * 2]);
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                uint32_t kb[2];
                kb[0] = *reinterpret_cast<const uint32_t*>(&u.KhatT[k0 + nt * 8 + gid][kk + tp * 2]);
                kb[1] = *reinterpret_cast<const uint32_t*>(&u.KhatT[k0 + nt * 8 + gid][kk + 8 + tp * 2]);
                mma_m16n8k16_bf16_f32(S_acc[nt][0], S_acc[nt][1], S_acc[nt][2], S_acc[nt][3],
                                      ua[0], ua[1], ua[2], ua[3], kb[0], kb[1]);
            }
        }
        __syncthreads();
    }

    // Store updated state back to Qwen4's [128_K, 128_V] ssm_state
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        int r0 = v_base + v0 + gid;
        int r1 = r0 + 8;
        int c0 = k0 + nt * 8 + tp * 2;
        s_head[c0 * 128 + r0] = S_acc[nt][0];
        s_head[(c0 + 1) * 128 + r0] = S_acc[nt][1];
        s_head[c0 * 128 + r1] = S_acc[nt][2];
        s_head[(c0 + 1) * 128 + r1] = S_acc[nt][3];
    }
}

void launch_gated_deltanet_chunkwise(
    const __nv_bfloat16* qkv_conv, const __nv_bfloat16* a, const __nv_bfloat16* b,
    const float* A_log, const float* dt_bias, float* ssm_state,
    __nv_bfloat16* core_out, int T, int qkv_stride,
    void* workspace, size_t workspace_bytes, cudaStream_t s) {
    if (T <= 0) return;
    constexpr size_t bytes_per_chunk =
        32ULL * (4ULL * 64ULL * 128ULL + 64ULL * 64ULL) * sizeof(__nv_bfloat16) +
        32ULL * sizeof(float) + 32ULL;  // ~2.25 MiB per 64-token chunk
    int max_sub_chunks = (workspace != nullptr) ? static_cast<int>(workspace_bytes / bytes_per_chunk) : 0;
    if (max_sub_chunks < 1 || T < 32) {
        launch_gated_deltanet_recurrent(
            qkv_conv, a, b, A_log, dt_bias, ssm_state, core_out,
            T, 16, 32, 128, nullptr, nullptr, nullptr, s, qkv_stride);
        return;
    }
    int step_tokens = max_sub_chunks * 64;
    for (int offset = 0; offset < T; offset += step_tokens) {
        int t_sub = min(step_tokens, T - offset);
        int n_chunks = (t_sub + 63) / 64;
        size_t slab_elems = 32ULL * static_cast<size_t>(n_chunks) * 64ULL * 128ULL;
        __nv_bfloat16* ws_bf16 = static_cast<__nv_bfloat16*>(workspace);
        __nv_bfloat16* Q_dec   = ws_bf16;
        __nv_bfloat16* K_hat   = Q_dec + slab_elems;
        __nv_bfloat16* W       = K_hat + slab_elems;
        __nv_bfloat16* U_tilde = W + slab_elems;
        __nv_bfloat16* A_caus  = U_tilde + slab_elems;
        size_t a_elems = 32ULL * static_cast<size_t>(n_chunks) * 64ULL * 64ULL;
        uintptr_t raw_g = reinterpret_cast<uintptr_t>(A_caus + a_elems);
        raw_g = (raw_g + 15) & ~uintptr_t(15);
        float* g_last = reinterpret_cast<float*>(raw_g);

        dim3 g_prep(n_chunks, 32);
        gdn_chunk_prep_wy_kernel<<<g_prep, 128, 0, s>>>(
            qkv_conv + static_cast<int64_t>(offset) * qkv_stride,
            a + static_cast<int64_t>(offset) * 32,
            b + static_cast<int64_t>(offset) * 32,
            A_log, dt_bias, Q_dec, K_hat, W, U_tilde, A_caus, g_last,
            t_sub, qkv_stride, n_chunks);

        dim3 g_rec(4, 32);
        gdn_chunk_recurrence_out_kernel<<<g_rec, 128, 0, s>>>(
            Q_dec, K_hat, W, U_tilde, A_caus, g_last, ssm_state,
            core_out + static_cast<int64_t>(offset) * 4096, t_sub, n_chunks);
    }
}

__global__ void gated_deltanet_recurrent_m1_norm_kernel(
    const __nv_bfloat16* __restrict__ qkv_conv,
    const __nv_bfloat16* __restrict__ z_in,
    const __nv_bfloat16* __restrict__ a_in,
    const __nv_bfloat16* __restrict__ b_in,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const uint16_t* __restrict__ norm_w,
    float* __restrict__ ssm_state,
    __nv_bfloat16* __restrict__ norm_out,
    int n_k_heads, int n_v_heads, int head_dim, float rms_eps, int qkv_stride) {
    int hv = blockIdx.x;
    if (hv >= n_v_heads) return;
    int group = n_v_heads / n_k_heads;
    int hk = hv / group;
    int key_dim = n_k_heads * head_dim;
    int tid = threadIdx.x;  // 0..127
    int lane = tid & 31, warp = tid >> 5;

    __shared__ float q_sh[128], k_sh[128], red_q[4], red_k[4];

    float qv = __bfloat162float(qkv_conv[hk * 128 + tid]);
    float kv = __bfloat162float(qkv_conv[key_dim + hk * 128 + tid]);
    float vv = __bfloat162float(qkv_conv[2 * key_dim + hv * 128 + tid]);

    float qsq = warp_reduce_sum(qv * qv);
    float ksq = warp_reduce_sum(kv * kv);
    if (lane == 0) { red_q[warp] = qsq; red_k[warp] = ksq; }
    __syncthreads();
    float q_tot = red_q[0] + red_q[1] + red_q[2] + red_q[3];
    float k_tot = red_k[0] + red_k[1] + red_k[2] + red_k[3];

    float q_scale = rsqrtf(static_cast<float>(head_dim));
    q_sh[tid] = qv * rsqrtf(q_tot + 1e-6f) * q_scale;
    k_sh[tid] = kv * rsqrtf(k_tot + 1e-6f);
    __syncthreads();

    float A_val = expf(A_log[hv]);
    float x_sp = __bfloat162float(a_in[hv]) + dt_bias[hv];
    float sp = (x_sp > 20.0f) ? x_sp : log1pf(expf(x_sp));
    float decay = expf(-A_val * sp);
    float beta = sigmoidf_fast(__bfloat162float(b_in[hv]));

    float* st = ssm_state + static_cast<int64_t>(hv) * 128 * 128 + tid;
    float kv_mem = 0.0f;
#pragma unroll 4
    for (int k = 0; k < 128; ++k) {
        float s = __fmul_rn(st[k * 128], decay);
        kv_mem += s * k_sh[k];
    }
    float delta = (vv - kv_mem) * beta;

    float out_v = 0.0f;
#pragma unroll 4
    for (int k = 0; k < 128; ++k) {
        float s = __fmul_rn(st[k * 128], decay);
        s += k_sh[k] * delta;
        st[k * 128] = s;
        out_v += s * q_sh[k];
    }

    float x_bf = __bfloat162float(__float2bfloat16(out_v));
    __syncthreads();
    q_sh[tid] = x_bf;
    __syncthreads();
    if (warp == 0) {
        float sq = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float v = q_sh[j * 32 + lane];
            sq += v * v;
        }
        sq = warp_reduce_sum(sq);
        if (lane == 0) red_q[0] = rsqrtf(sq / static_cast<float>(head_dim) + rms_eps);
    }
    __syncthreads();
    float inv_rms = red_q[0];
    float wv = bf16_to_f32(norm_w[tid]) * __bfloat162float(__float2bfloat16(x_bf * inv_rms));
    float gv = sigmoidf_fast(__bfloat162float(z_in[hv * 128 + tid]));
    norm_out[hv * 128 + tid] = __float2bfloat16(wv * gv);
}

// One CTA owns a complete value head. One thread keeps one column
// of 128 FP32 state values in registers through both ordered dots.
__global__ void __launch_bounds__(128) gated_deltanet_recurrent_m1_norm_fast_kernel(
    const __nv_bfloat16* __restrict__ qkv_conv,
    const __nv_bfloat16* __restrict__ z_in,
    const __nv_bfloat16* __restrict__ a_in,
    const __nv_bfloat16* __restrict__ b_in,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const uint16_t* __restrict__ norm_w,
    float* __restrict__ ssm_state,
    __nv_bfloat16* __restrict__ norm_out,
    int key_dim, int heads_per_key, int head_dim, float rms_eps) {
    const int hv = blockIdx.x;
    const int hk = hv / heads_per_key;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    float* st = ssm_state + static_cast<int64_t>(hv) * 16384 + tid;
    // Overlap half the state loads with the gate and Q/K reductions.
    constexpr int half_rows = 64;
    float column[128];
#pragma unroll
    for (int k = 0; k < half_rows; ++k) column[k] = st[k * 128];

    float A_val = expf(A_log[hv]);
    float x_sp = __bfloat162float(a_in[hv]) + dt_bias[hv];
    float sp = (x_sp > 20.0f) ? x_sp : log1pf(expf(x_sp));
    float decay = expf(-A_val * sp);
    float beta = sigmoidf_fast(__bfloat162float(b_in[hv]));

    __shared__ float q_sh[128], k_sh[128], red_q[4], red_k[4];
    float qv = __bfloat162float(qkv_conv[hk * 128 + tid]);
    float kv = __bfloat162float(qkv_conv[key_dim + hk * 128 + tid]);
    float vv = __bfloat162float(qkv_conv[2 * key_dim + hv * 128 + tid]);
    float qsq = warp_reduce_sum(qv * qv);
    float ksq = warp_reduce_sum(kv * kv);
    if (lane == 0) { red_q[warp] = qsq; red_k[warp] = ksq; }
    __syncthreads();
    float q_tot = red_q[0] + red_q[1] + red_q[2] + red_q[3];
    float k_tot = red_k[0] + red_k[1] + red_k[2] + red_k[3];
    q_sh[tid] = qv * rsqrtf(q_tot + 1e-6f) * rsqrtf(static_cast<float>(head_dim));
    k_sh[tid] = kv * rsqrtf(k_tot + 1e-6f);
    __syncthreads();

    // Keep the separate decay rounding and both k=0..127 FMA chains.
    // Warp syncs limit load hoisting and avoid SM86 register spills.
    float kv_mem = 0.f;
#pragma unroll
    for (int k = 0; k < 128; ++k) {
        if (k >= half_rows) column[k] = st[k * 128];
        column[k] = __fmul_rn(column[k], decay);
        kv_mem += column[k] * k_sh[k];
        if (k % 32 == 31) __syncwarp();
    }
    float delta = (vv - kv_mem) * beta;
    float out_v = 0.f;
#pragma unroll
    for (int k = 0; k < 128; ++k) {
        float s = column[k] + k_sh[k] * delta;
        if (k < half_rows) st[k * 128] = s;
        else column[k] = s;
        out_v += s * q_sh[k];
        if (k % 32 == 31) __syncwarp();
    }

    // Preserve the BF16 round-trip and the four-term RMS sum per lane.
    __shared__ float values[128], inv_rms;
    float x_bf = __bfloat162float(__float2bfloat16(out_v));
    values[tid] = x_bf;
    __syncthreads();
    if (warp == 0) {
        float sq = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float v = values[j * 32 + lane];
            sq += v * v;
        }
        sq = warp_reduce_sum(sq);
        if (lane == 0) inv_rms = rsqrtf(sq / 128.f + rms_eps);
    }
    __syncthreads();
    float wv = bf16_to_f32(norm_w[tid]) * __bfloat162float(__float2bfloat16(x_bf * inv_rms));
    float gv = sigmoidf_fast(__bfloat162float(z_in[hv * 128 + tid]));
    norm_out[hv * 128 + tid] = __float2bfloat16(wv * gv);
    // State is private to this column until the next launch. Issue the
    // remaining stores after the RMS barriers to shorten their wait.
#pragma unroll
    for (int k = half_rows; k < 128; ++k) st[k * 128] = column[k];
}

void launch_gated_deltanet_recurrent_m1_norm(
    const __nv_bfloat16* qkv_conv, const __nv_bfloat16* z_in,
    const __nv_bfloat16* a, const __nv_bfloat16* b,
    const float* A_log, const float* dt_bias, const uint16_t* norm_w,
    float* ssm_state, __nv_bfloat16* norm_out,
    int32_t* /*completion*/,
    int n_k_heads, int n_v_heads, int head_dim, float rms_eps,
    cudaStream_t s, int qkv_stride) {
    if (head_dim != 128) return;
    if (n_v_heads <= 32 && (n_v_heads % n_k_heads) == 0 && qkv_stride == (2 * n_k_heads + n_v_heads) * 128) {
        gated_deltanet_recurrent_m1_norm_fast_kernel<<<n_v_heads, 128, 0, s>>>(
            qkv_conv, z_in, a, b, A_log, dt_bias, norm_w, ssm_state, norm_out,
            n_k_heads * 128, n_v_heads / n_k_heads, head_dim, rms_eps);
        return;
    }
    gated_deltanet_recurrent_m1_norm_kernel<<<n_v_heads, 128, 0, s>>>(
        qkv_conv, z_in, a, b, A_log, dt_bias, norm_w, ssm_state, norm_out,
        n_k_heads, n_v_heads, head_dim, rms_eps, qkv_stride);
}
__global__ void rmsnorm_gated_sigmoid_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ z,
    const uint16_t* __restrict__ weight_bf16,
    __nv_bfloat16* __restrict__ out,
    int T, int n_heads, int head_dim, float eps, int z_stride) {
    // 1 warp per (t, h) for head_dim == 128
    int idx = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (idx >= T * n_heads) return;
    int t = idx / n_heads;
    int h = idx % n_heads;

    const __nv_bfloat16* xr = x + static_cast<int64_t>(idx) * head_dim;
    const __nv_bfloat16* zr = z + static_cast<int64_t>(t) * z_stride + h * head_dim;
    __nv_bfloat16* yr = out + static_cast<int64_t>(idx) * head_dim;

    float sq = 0.0f;
    for (int d = lane; d < head_dim; d += 32) {
        float v = __bfloat162float(xr[d]);
        sq += v * v;
    }
    sq = warp_reduce_sum(sq);
    float inv_rms = rsqrtf(sq / static_cast<float>(head_dim) + eps);

    for (int d = lane; d < head_dim; d += 32) {
        float v = __bfloat162float(xr[d]) * inv_rms;
        // Match Qwen4MoeTextRMSNormGated: weight * hidden.to(bf16) * sigmoid(gate.float())
        float wv = bf16_to_f32(weight_bf16[d]) * __bfloat162float(__float2bfloat16(v));
        float gv = sigmoidf_fast(__bfloat162float(zr[d]));
        yr[d] = __float2bfloat16(wv * gv);
    }
}

void launch_rmsnorm_gated_sigmoid(
    const __nv_bfloat16* x, const __nv_bfloat16* z, const uint16_t* weight_bf16,
    __nv_bfloat16* out, int T, int n_heads, int head_dim, float eps, cudaStream_t s, int z_stride) {
    int total = T * n_heads;
    if (total <= 0) return;
    int warps_per_blk = 4;
    rmsnorm_gated_sigmoid_kernel<<<(total + warps_per_blk - 1) / warps_per_blk, warps_per_blk * 32, 0, s>>>(
        x, z, weight_bf16, out, T, n_heads, head_dim, eps, z_stride);
}

// ============================================================================
// QSA QK-Norm + M-RoPE + Split Gate (BF16, INT8, WHT-KV4)
// ============================================================================

// K8V4 and K8V5 keep keys and queries in their original basis. Only
// values are rotated, so the inverse transform follows the weighted sum.
// K8V5 stores 32 low-nibble words then one high-bit byte per lane.
template<int M>
__device__ __forceinline__ void store_mixed_kv(
    float k[8], float v[8], int lane, int64_t slot, void* keys, void* values,
    uint16_t* k_scale, uint16_t* v_scale) {
    cuda_engines::wht256_rademacher_warp(v, lane);
    float peak = 0, stat = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        peak = fmaxf(peak, fabsf(k[i]));
        if constexpr (M == 3) stat += v[i] * v[i];
        else stat = fmaxf(stat, fabsf(v[i]));
    }
    float ks = fmaxf(warp_reduce_max(peak) / 127.f, 1e-8f);
    float vs;
    if constexpr (M == 3) vs = sqrtf(warp_reduce_sum(stat) / 256.f);
    else vs = warp_reduce_max(stat) / 15.f;
    vs = fmaxf(vs, 1e-8f);
    if (!lane) {
        k_scale[slot] = __half_as_ushort(__float2half(ks));
        v_scale[slot] = __half_as_ushort(__float2half(vs));
    }
    auto* kc = static_cast<int8_t*>(keys) + slot * 256;
    auto* vc = static_cast<uint8_t*>(values) + slot * (M == 3 ? 128 : 160);
    uint32_t lo = 0, hi = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        kc[lane*8+i] = max(-127, min(127, __float2int_rn(k[i] * (1.f / ks))));
        if constexpr (M == 4) {
            unsigned q = 16 + max(-15, min(15, __float2int_rn(v[i] * (1.f / vs))));
            lo |= (q & 15u) << (4*i);
            hi |= (q >> 4) << i;
        }
    }
    if constexpr (M == 3) lo = cuda_engines::pack_wht4_8(v, 1.f / vs);
    else vc[128 + lane] = hi;
    reinterpret_cast<uint32_t*>(vc)[lane] = lo;
}

template<int M, bool VectorKeys = false>
__device__ __forceinline__ void load_mixed_kv(
    const void* keys, const void* values, int64_t slot, int lane, float ks,
    float vs, float lut, float* k, float* v) {
    auto* kc = static_cast<const int8_t*>(keys) + slot * 256;
    auto* vc = static_cast<const uint8_t*>(values) + slot * (M == 3 ? 128 : 160);
    uint2 key;
    if constexpr (VectorKeys) key = reinterpret_cast<const uint2*>(kc)[lane];
    unsigned lo = reinterpret_cast<const uint32_t*>(vc)[lane];
    unsigned hi = M == 4 ? vc[128 + lane] : 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        if constexpr (VectorKeys) k[i] = reinterpret_cast<const int8_t*>(&key)[i] * ks;
        else k[i] = kc[lane*8+i] * ks;
        unsigned code = (lo >> (4*i)) & 15u;
        if constexpr (M == 3) v[i] = cuda_engines::wht4_dequant_nibble(lut, code) * vs;
        else v[i] = (int(code | (((hi >> i) & 1u) << 4)) - 16) * vs;
    }
}

template <int KV_MODE>
__global__ void qk_norm_rope_split_gate_kernel(
    const __nv_bfloat16* __restrict__ q_gate_in,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const uint16_t* __restrict__ q_norm_w,
    const uint16_t* __restrict__ k_norm_w,
    const int32_t* __restrict__ d_pos_arr,
    int host_pos_start, int T,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ gate_out,
    void* __restrict__ k_cache_void,
    void* __restrict__ v_cache_void,
    uint16_t* __restrict__ k_scale,
    uint16_t* __restrict__ v_scale,
    float rope_theta, float eps,
    const int32_t* __restrict__ block_table,
    const int3* __restrict__ positions,
    const int32_t* __restrict__ d_rope_delta) {
    // 1 warp per head; grid.x = ATTN_Q_HEADS (16) + ATTN_KV_HEADS (2) = 18, grid.y = T
    int h_idx = blockIdx.x;
    int t = blockIdx.y;
    int lane = threadIdx.x;  // 0..31, each lane holds 8 elements of head_dim=256
    if (t >= T) return;

    int3 pos3 = resolve_token_pos(t, d_pos_arr, host_pos_start, positions, d_rope_delta);
    int base_pos = (d_pos_arr != nullptr) ? d_pos_arr[0] : host_pos_start;
    int logical_pos = base_pos + t;

    if (h_idx < ModelConfig::ATTN_Q_HEADS) {
        int hq = h_idx;
        const __nv_bfloat16* qg = q_gate_in + static_cast<int64_t>(t) * ModelConfig::ATTN_Q_GATE_DIM + hq * 512;
        __nv_bfloat16* qo = q_out + (static_cast<int64_t>(t) * ModelConfig::ATTN_Q_HEADS + hq) * 256;
        __nv_bfloat16* go = gate_out + (static_cast<int64_t>(t) * ModelConfig::ATTN_Q_HEADS + hq) * 256;

        float x[8];
        float sq = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int d = lane * 8 + i;
            x[i] = __bfloat162float(qg[d]);
            sq += x[i] * x[i];
            go[d] = qg[256 + d];
        }
        float inv_rms = rsqrtf(warp_reduce_sum(sq) / 256.0f + eps);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int d = lane * 8 + i;
            x[i] = x[i] * inv_rms * (1.0f + bf16_to_f32(q_norm_w[d]));
        }

        // Interleaved 3D M-RoPE on first 64 dims (lanes 0..3 hold 0..31, lanes 4..7 hold 32..63)
        // Lane l in [0..3] pairs with lane l+4 for rotate_half!
        float x_pair[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            x_pair[i] = __shfl_xor_sync(0xffffffffu, x[i], 4);
        }
        if (lane < 8) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int d = lane * 8 + i;
                int freq_i = d & 31;
                int p = mrope_select_pos(freq_i, pos3);
                float inv_freq = powf(rope_theta, -2.0f * static_cast<float>(freq_i) / static_cast<float>(ModelConfig::ROPE_DIM));
                float ang = static_cast<float>(p) * inv_freq;
                float cs = cosf(ang), sn = sinf(ang);
                if (lane < 4) {
                    x[i] = x[i] * cs - x_pair[i] * sn;
                } else {
                    x[i] = x[i] * cs + x_pair[i] * sn;
                }
            }
        }

        if constexpr (KV_MODE == 2) {
            cuda_engines::wht256_rademacher_warp(x, lane);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            qo[lane * 8 + i] = __float2bfloat16(x[i]);
        }
    } else {
        int hkv = h_idx - ModelConfig::ATTN_Q_HEADS;
        int slot = resolve_kv_slot(logical_pos, block_table);
        const __nv_bfloat16* ki = k_in + static_cast<int64_t>(t) * ModelConfig::ATTN_KV_DIM + hkv * 256;
        const __nv_bfloat16* vi = v_in + static_cast<int64_t>(t) * ModelConfig::ATTN_KV_DIM + hkv * 256;

        float kx[8], vx[8];
        float sq = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int d = lane * 8 + i;
            kx[i] = __bfloat162float(ki[d]);
            vx[i] = __bfloat162float(vi[d]);
            sq += kx[i] * kx[i];
        }
        float inv_rms = rsqrtf(warp_reduce_sum(sq) / 256.0f + eps);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int d = lane * 8 + i;
            kx[i] = kx[i] * inv_rms * (1.0f + bf16_to_f32(k_norm_w[d]));
        }

        float k_pair[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            k_pair[i] = __shfl_xor_sync(0xffffffffu, kx[i], 4);
        }
        if (lane < 8) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int d = lane * 8 + i;
                int freq_i = d & 31;
                int p = mrope_select_pos(freq_i, pos3);
                float inv_freq = powf(rope_theta, -2.0f * static_cast<float>(freq_i) / static_cast<float>(ModelConfig::ROPE_DIM));
                float ang = static_cast<float>(p) * inv_freq;
                float cs = cosf(ang), sn = sinf(ang);
                if (lane < 4) {
                    kx[i] = kx[i] * cs - k_pair[i] * sn;
                } else {
                    kx[i] = kx[i] * cs + k_pair[i] * sn;
                }
            }
        }

        int64_t head_slot = static_cast<int64_t>(slot) * ModelConfig::ATTN_KV_HEADS + hkv;
        if constexpr (KV_MODE == 0) {
            __nv_bfloat16* kc = reinterpret_cast<__nv_bfloat16*>(k_cache_void) + head_slot * 256;
            __nv_bfloat16* vc = reinterpret_cast<__nv_bfloat16*>(v_cache_void) + head_slot * 256;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                kc[lane * 8 + i] = __float2bfloat16(kx[i]);
                vc[lane * 8 + i] = __float2bfloat16(vx[i]);
            }
        } else if constexpr (KV_MODE == 1) {
            float kmax = 0.0f, vmax = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                kmax = fmaxf(kmax, fabsf(kx[i]));
                vmax = fmaxf(vmax, fabsf(vx[i]));
            }
            kmax = warp_reduce_max(kmax);
            vmax = warp_reduce_max(vmax);
            float ks = fmaxf(kmax / 127.0f, 1e-8f);
            float vs = fmaxf(vmax / 127.0f, 1e-8f);
            if (lane == 0) {
                __half kh = __float2half(ks), vh = __float2half(vs);
                k_scale[head_slot] = *reinterpret_cast<uint16_t*>(&kh);
                v_scale[head_slot] = *reinterpret_cast<uint16_t*>(&vh);
            }
            float inv_ks = 1.0f / ks, inv_vs = 1.0f / vs;
            int8_t* kc = reinterpret_cast<int8_t*>(k_cache_void) + head_slot * 256;
            int8_t* vc = reinterpret_cast<int8_t*>(v_cache_void) + head_slot * 256;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int qi = __float2int_rn(kx[i] * inv_ks);
                int vi8 = __float2int_rn(vx[i] * inv_vs);
                kc[lane * 8 + i] = static_cast<int8_t>(max(-127, min(127, qi)));
                vc[lane * 8 + i] = static_cast<int8_t>(max(-127, min(127, vi8)));
            }
        } else if constexpr (KV_MODE >= 3) {
            store_mixed_kv<KV_MODE>(kx, vx, lane, head_slot, k_cache_void, v_cache_void, k_scale, v_scale);
        } else {
            // WHT-KV4 via common/wht4.cuh
            cuda_engines::wht256_rademacher_warp(kx, lane);
            cuda_engines::wht256_rademacher_warp(vx, lane);
            float ksq = 0.0f, vsq = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                ksq += kx[i] * kx[i];
                vsq += vx[i] * vx[i];
            }
            float ks = fmaxf(sqrtf(warp_reduce_sum(ksq) / 256.0f), 1e-8f);
            float vs = fmaxf(sqrtf(warp_reduce_sum(vsq) / 256.0f), 1e-8f);
            if (lane == 0) {
                __half kh = __float2half(ks), vh = __float2half(vs);
                k_scale[head_slot] = *reinterpret_cast<uint16_t*>(&kh);
                v_scale[head_slot] = *reinterpret_cast<uint16_t*>(&vh);
            }
            uint32_t kp = cuda_engines::pack_wht4_8(kx, 1.0f / ks);
            uint32_t vp = cuda_engines::pack_wht4_8(vx, 1.0f / vs);
            uint32_t* kc = reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(k_cache_void) + head_slot * 128);
            uint32_t* vc = reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(v_cache_void) + head_slot * 128);
            kc[lane] = kp;
            vc[lane] = vp;
        }
    }
}

void launch_qk_norm_rope_split_gate_bf16(
    const __nv_bfloat16* q_gate_in, const __nv_bfloat16* k_in, const __nv_bfloat16* v_in,
    const uint16_t* q_norm_w, const uint16_t* k_norm_w,
    const int32_t* d_pos_arr, int host_pos_start, int T,
    __nv_bfloat16* q_out, __nv_bfloat16* gate_out,
    __nv_bfloat16* k_cache, __nv_bfloat16* v_cache,
    float rope_theta, float eps, cudaStream_t s,
    const int32_t* block_table, const int3* positions, const int32_t* d_rope_delta) {
    if (T <= 0) return;
    dim3 grid(ModelConfig::ATTN_Q_HEADS + ModelConfig::ATTN_KV_HEADS, T);
    qk_norm_rope_split_gate_kernel<0><<<grid, 32, 0, s>>>(
        q_gate_in, k_in, v_in, q_norm_w, k_norm_w, d_pos_arr, host_pos_start, T,
        q_out, gate_out, k_cache, v_cache, nullptr, nullptr, rope_theta, eps,
        block_table, positions, d_rope_delta);
}

void launch_qk_norm_rope_split_gate_kv8(
    const __nv_bfloat16* q_gate_in, const __nv_bfloat16* k_in, const __nv_bfloat16* v_in,
    const uint16_t* q_norm_w, const uint16_t* k_norm_w,
    const int32_t* d_pos_arr, int host_pos_start, int T,
    __nv_bfloat16* q_out, __nv_bfloat16* gate_out,
    int8_t* k_cache_i8, int8_t* v_cache_i8, uint16_t* k_scale, uint16_t* v_scale,
    float rope_theta, float eps, cudaStream_t s,
    const int32_t* block_table, const int3* positions, const int32_t* d_rope_delta) {
    if (T <= 0) return;
    dim3 grid(ModelConfig::ATTN_Q_HEADS + ModelConfig::ATTN_KV_HEADS, T);
    qk_norm_rope_split_gate_kernel<1><<<grid, 32, 0, s>>>(
        q_gate_in, k_in, v_in, q_norm_w, k_norm_w, d_pos_arr, host_pos_start, T,
        q_out, gate_out, k_cache_i8, v_cache_i8, k_scale, v_scale, rope_theta, eps,
        block_table, positions, d_rope_delta);
}

void launch_qk_norm_rope_split_gate_wht4(
    const __nv_bfloat16* q_gate_in, const __nv_bfloat16* k_in, const __nv_bfloat16* v_in,
    const uint16_t* q_norm_w, const uint16_t* k_norm_w,
    const int32_t* d_pos_arr, int host_pos_start, int T,
    __nv_bfloat16* q_out, __nv_bfloat16* gate_out,
    uint8_t* k_cache, uint8_t* v_cache, uint16_t* k_scale, uint16_t* v_scale,
    float rope_theta, float eps, cudaStream_t s,
    const int32_t* block_table, const int3* positions, const int32_t* d_rope_delta, KvCacheMode mode) {
    auto launch = [&]<int M>() {
        if (T <= 0) return;
        dim3 grid(ModelConfig::ATTN_Q_HEADS + ModelConfig::ATTN_KV_HEADS, T);
        qk_norm_rope_split_gate_kernel<M><<<grid, 32, 0, s>>>(
            q_gate_in, k_in, v_in, q_norm_w, k_norm_w, d_pos_arr, host_pos_start, T,
            q_out, gate_out, k_cache, v_cache, k_scale, v_scale, rope_theta, eps,
            block_table, positions, d_rope_delta);
    };
    if (mode == KvCacheMode::K8V4) launch.template operator()<3>();
    else if (mode == KvCacheMode::K8V5) launch.template operator()<4>();
    else launch.template operator()<2>();
}

// ============================================================================
// QSA Sparse Indexer
// ============================================================================

__global__ void qsa_indexer_q_kernel(
    const __nv_bfloat16* __restrict__ qk_in,
    const uint16_t* __restrict__ q_ln_w,
    const int32_t* __restrict__ d_pos_arr, int host_pos_start, int T,
    __nv_bfloat16* __restrict__ q_idx_out,
    float rope_theta, float eps,
    const int3* __restrict__ positions, const int32_t* __restrict__ d_rope_delta) {
    // 1 warp per (t, h) with head_dim=128 (4 elems/lane)
    int h = blockIdx.x;
    int t = blockIdx.y;
    int lane = threadIdx.x;
    if (t >= T || h >= ModelConfig::IDX_Q_HEADS) return;

    int3 pos3 = resolve_token_pos(t, d_pos_arr, host_pos_start, positions, d_rope_delta);
    const __nv_bfloat16* qi = qk_in + static_cast<int64_t>(t) * ModelConfig::IDX_QK_DIM + h * 128;
    __nv_bfloat16* qo = q_idx_out + (static_cast<int64_t>(t) * ModelConfig::IDX_Q_HEADS + h) * 128;

    float x[4];
    float sq = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int d = lane * 4 + i;
        x[i] = __bfloat162float(qi[d]);
        sq += x[i] * x[i];
    }
    float inv_rms = rsqrtf(warp_reduce_sum(sq) / 128.0f + eps);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int d = lane * 4 + i;
        x[i] = x[i] * inv_rms * (1.0f + bf16_to_f32(q_ln_w[d]));
    }

    // RoPE on first 64 dims: lanes 0..7 hold 0..31, lanes 8..15 hold 32..63 (pair with xor 8)
    float xp[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) xp[i] = __shfl_xor_sync(0xffffffffu, x[i], 8);
    if (lane < 16) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int d = lane * 4 + i;
            int freq_i = d & 31;
            int p = mrope_select_pos(freq_i, pos3);
            float inv_freq = powf(rope_theta, -2.0f * static_cast<float>(freq_i) / static_cast<float>(ModelConfig::ROPE_DIM));
            float ang = static_cast<float>(p) * inv_freq;
            float cs = cosf(ang), sn = sinf(ang);
            x[i] = (lane < 8) ? (x[i] * cs - xp[i] * sn) : (x[i] * cs + xp[i] * sn);
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) qo[lane * 4 + i] = __float2bfloat16(x[i]);
}

__global__ void qsa_indexer_k_compress_kernel(
    const __nv_bfloat16* __restrict__ qk_in,
    const uint16_t* __restrict__ k_ln_w,
    const int32_t* __restrict__ d_pos_arr, int host_pos_start, int T,
    __nv_bfloat16* __restrict__ compressed_k_cache,
    __nv_bfloat16* __restrict__ tail_k_buf,
    int3* __restrict__ tail_pos_buf,
    float rope_theta, float eps, bool commit_tail,
    const int3* __restrict__ positions, const int32_t* __restrict__ d_rope_delta,
    const int32_t* __restrict__ block_table = nullptr) {
    // One warp per compressed key. Only warp zero reads the old tail,
    // so it also owns committing the new tail after consuming the old one.
    int lane = threadIdx.x;
    int pos_start = (d_pos_arr != nullptr) ? d_pos_arr[0] : host_pos_start;
    int total_pos_end = pos_start + T;
    int first_blk = pos_start >> 2;
    int num_blks_out = (total_pos_end >> 2) - first_blk;

    auto load_k = [&](int global_pos, float out4[4]) {
        if (global_pos < pos_start) {
            int slot = global_pos & 3;
            const __nv_bfloat16* src = tail_k_buf + slot * 128;
#pragma unroll
            for (int i = 0; i < 4; ++i) out4[i] = __bfloat162float(src[lane * 4 + i]);
        } else {
            int t = global_pos - pos_start;
            const __nv_bfloat16* src = qk_in + static_cast<int64_t>(t) * ModelConfig::IDX_QK_DIM + ModelConfig::IDX_Q_HEADS * 128;
#pragma unroll
            for (int i = 0; i < 4; ++i) out4[i] = __bfloat162float(src[lane * 4 + i]);
        }
    };

    auto get_pos3 = [&](int global_pos) -> int3 {
        if (global_pos < pos_start) {
            return tail_pos_buf[global_pos & 3];
        }
        int t = global_pos - pos_start;
        return resolve_token_pos(t, d_pos_arr, host_pos_start, positions, d_rope_delta);
    };

    for (int bi = blockIdx.x; bi < num_blks_out; bi += gridDim.x) {
        int b = first_blk + bi;
        int p0 = b * 4;
        float m[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int j = 0; j < 4; ++j) {
            float kv[4];
            load_k(p0 + j, kv);
#pragma unroll
            for (int i = 0; i < 4; ++i) m[i] += kv[i];
        }
        float sq = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            // Mean in FP32, cast to BF16, then k_layernorm (matches reference: keys.float().mean(dim=2).to(k.dtype))
            m[i] = __bfloat162float(__float2bfloat16(m[i] * 0.25f));
            sq += m[i] * m[i];
        }
        float inv_rms = rsqrtf(warp_reduce_sum(sq) / 128.0f + eps);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int d = lane * 4 + i;
            m[i] = m[i] * inv_rms * (1.0f + bf16_to_f32(k_ln_w[d]));
        }

        // Apply M-RoPE using block-start position p0!
        int3 pos0 = get_pos3(p0);
        float mp[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) mp[i] = __shfl_xor_sync(0xffffffffu, m[i], 8);
        if (lane < 16) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                int d = lane * 4 + i;
                int freq_i = d & 31;
                int p = mrope_select_pos(freq_i, pos0);
                float inv_freq = powf(rope_theta, -2.0f * static_cast<float>(freq_i) / static_cast<float>(ModelConfig::ROPE_DIM));
                float ang = static_cast<float>(p) * inv_freq;
                float cs = cosf(ang), sn = sinf(ang);
                m[i] = (lane < 8) ? (m[i] * cs - mp[i] * sn) : (m[i] * cs + mp[i] * sn);
            }
        }
        static_assert(ModelConfig::KV_BLOCK_SIZE == 4 * ModelConfig::IDX_COMPRESS_RATIO);
        int phys_b = block_table ? (block_table[b >> 2] * 4 + (b & 3)) : b;
        __nv_bfloat16* dst = compressed_k_cache + static_cast<int64_t>(phys_b) * 128;
#pragma unroll
        for (int i = 0; i < 4; ++i) dst[lane * 4 + i] = __float2bfloat16(m[i]);
    }

    if (commit_tail && blockIdx.x == 0) {
        int new_tail_start = (total_pos_end >> 2) * 4;
        int new_tail_len = total_pos_end & 3;
        for (int j = 0; j < new_tail_len; ++j) {
            int gp = new_tail_start + j;
            if (gp >= pos_start) {
                int t = gp - pos_start;
                const __nv_bfloat16* src = qk_in + static_cast<int64_t>(t) * ModelConfig::IDX_QK_DIM + ModelConfig::IDX_Q_HEADS * 128;
                __nv_bfloat16* dst = tail_k_buf + j * 128;
#pragma unroll
                for (int i = 0; i < 4; ++i) dst[lane * 4 + i] = src[lane * 4 + i];
                if (lane == 0) {
                    tail_pos_buf[j] = resolve_token_pos(t, d_pos_arr, host_pos_start, positions, d_rope_delta);
                }
            }
        }
    }
}

void launch_qsa_indexer_qk_and_compress(
    const __nv_bfloat16* qk_in, const uint16_t* q_ln_w, const uint16_t* k_ln_w,
    const int32_t* d_pos_arr, int host_pos_start, int T,
    __nv_bfloat16* q_idx_out, __nv_bfloat16* compressed_k_cache,
    __nv_bfloat16* tail_k_buf, int3* tail_pos_buf,
    float rope_theta, float eps, bool commit_tail, cudaStream_t s,
    const int3* positions, const int32_t* d_rope_delta, const int32_t* block_table) {
    if (T <= 0) return;
    if (q_idx_out) {
        dim3 qgrid(ModelConfig::IDX_Q_HEADS, T);
        qsa_indexer_q_kernel<<<qgrid, 32, 0, s>>>(
            qk_in, q_ln_w, d_pos_arr, host_pos_start, T, q_idx_out, rope_theta, eps, positions, d_rope_delta);
    }
    qsa_indexer_k_compress_kernel<<<(T + 3) / 4, 32, 0, s>>>(
        qk_in, k_ln_w, d_pos_arr, host_pos_start, T, compressed_k_cache, tail_k_buf, tail_pos_buf,
        rope_theta, eps, commit_tail, positions, d_rope_delta, block_table);
}

// One warp copies one new tail slot of one full-attention layer. The old
// slots can carry arbitrary 3D image coordinates and must stay untouched.
__global__ void commit_qsa_indexer_tail_kernel(
    const __nv_bfloat16* __restrict__ qk, __nv_bfloat16* __restrict__ tail_k,
    int3* __restrict__ tail_pos, int row_stride, int pos_start,
    int first_row, int first_slot, const int32_t* d_rope_delta) {
    using C = ModelConfig;
    static_assert(C::IDX_HEAD_DIM == 32 * 4 && C::IDX_KV_HEADS == 1);
    const int t = first_row + blockIdx.y;
    const int slot = blockIdx.x * C::IDX_COMPRESS_RATIO + first_slot + blockIdx.y;
    const auto* src = qk + (blockIdx.x * row_stride + t) * C::IDX_QK_DIM
                         + C::IDX_Q_HEADS * C::IDX_HEAD_DIM;
    auto* dst = tail_k + slot * C::IDX_HEAD_DIM;
    reinterpret_cast<uint2*>(dst)[threadIdx.x] = reinterpret_cast<const uint2*>(src)[threadIdx.x];
    if (threadIdx.x == 0)
        tail_pos[slot] = resolve_token_pos(t, nullptr, pos_start, nullptr, d_rope_delta);
}

void launch_commit_qsa_indexer_tail(
    const __nv_bfloat16* qk, __nv_bfloat16* tail_k, int3* tail_pos,
    int layers, int row_stride, int pos_start, int accepted,
    const int32_t* d_rope_delta, cudaStream_t s) {
    const int tail = (pos_start + accepted) % ModelConfig::IDX_COMPRESS_RATIO;
    const int count = std::min(tail, accepted);
    if (layers <= 0 || !count) return;
    commit_qsa_indexer_tail_kernel<<<dim3(layers, count), 32, 0, s>>>(
        qk, tail_k, tail_pos, row_stride, pos_start, accepted - count, tail - count, d_rope_delta);
}

// Each lane owns four consecutive BF16 elements from an aligned 128-wide
// head. Keep the original FP32 dot order and XOR warp reduction exactly.
__device__ __forceinline__ float4 indexer_load4(const __nv_bfloat16* row, int lane) {
    uint2 bits = reinterpret_cast<const uint2*>(row)[lane];
    const auto* p = reinterpret_cast<const __nv_bfloat162*>(&bits);
    float2 a = __bfloat1622float2(p[0]), b = __bfloat1622float2(p[1]);
    return {a.x, a.y, b.x, b.y};
}

template<int Rows>
__global__ void qsa_indexer_score_kernel(
    const __nv_bfloat16* __restrict__ q_idx,
    const __nv_bfloat16* __restrict__ compressed_k_cache,
    const int32_t* __restrict__ d_pos_arr, int host_pos_start, int T,
    float* __restrict__ score_scratch, int max_blocks_stride, int budget_blocks,
    const int32_t* __restrict__ block_table = nullptr) {
    using C = ModelConfig;
    static_assert(C::IDX_HEAD_DIM == 128 && C::IDX_Q_HEADS == 4);
    const int t0 = blockIdx.y * Rows, lane = threadIdx.x & 31;
    const int pos = (d_pos_arr ? d_pos_arr[0] : host_pos_start) + t0;
    const int limit = (pos + min(Rows, T - t0)) / 4;
    int b = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (limit <= budget_blocks || b >= limit) return;

    // A captured decode can visit many keys per warp. Load Q once.
    float4 query[4];
    if constexpr (Rows == 1) {
#pragma unroll
        for (int h = 0; h < 4; ++h) query[h] = indexer_load4(q_idx + (t0 * 4 + h) * 128, lane);
    }
    for (; b < limit; b += gridDim.x * (blockDim.x >> 5)) {
        int phys_b = block_table ? (block_table[b >> 2] * 4 + (b & 3)) : b;
        float4 key = indexer_load4(compressed_k_cache + static_cast<int64_t>(phys_b) * 128, lane);
        // During prefill, reuse the same key across adjacent queries. Test
        // each causal boundary, including the tail of a partial row tile.
#pragma unroll
        for (int j = 0; j < Rows; ++j) {
            const int t = t0 + j;
            if constexpr (Rows > 1) {
                int blocks = (pos + j + 1) / 4;
                if (t >= T || blocks <= budget_blocks || b >= blocks) continue;
            }
            float total = 0.0f;
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                float4 q = Rows == 1 ? query[h] : indexer_load4(q_idx + (t * 4 + h) * 128, lane);
                float dot = q.x * key.x;
                dot += q.y * key.y;
                dot += q.z * key.z;
                dot += q.w * key.w;
                dot = warp_reduce_sum(dot);
                if (dot > 0.0f) total += dot;
            }
            if (!lane) score_scratch[static_cast<int64_t>(t) * max_blocks_stride + b] =
                total * 0.08838834764831845f; // 1/sqrt(128)
        }
    }
}

template<int Rows>
__global__ void qsa_indexer_score_batched_kernel(
    const __nv_bfloat16* __restrict__ q_idx,
    const __nv_bfloat16* __restrict__ compressed_k_cache,
    const int32_t* __restrict__ d_pos_arr, int T,
    float* __restrict__ score_scratch, int max_blocks_stride, int budget_blocks,
    const int32_t* __restrict__ block_table = nullptr) {
    using C = ModelConfig;
    static_assert(C::IDX_HEAD_DIM == 128 && C::IDX_Q_HEADS == 4);
    const int pos = d_pos_arr[0];
    const int limit = (pos + T) / 4;
    if (limit <= budget_blocks) return;

    // Load all T queries [T, 4, 128] once into shared memory (<= 8 KiB) so each
    // compressed_k_cache block is read from HBM ONCE across all T speculative tokens!
    __shared__ __nv_bfloat16 s_q[Rows][4][128];
    const int total_u4 = T * 4 * 16;  // 16 uint4s per 128-BF16 head
    const uint4* q_u4 = reinterpret_cast<const uint4*>(q_idx);
    uint4* sq_u4 = reinterpret_cast<uint4*>(&s_q[0][0][0]);
    for (int i = threadIdx.x; i < total_u4; i += blockDim.x) {
        sq_u4[i] = __ldg(&q_u4[i]);
    }
    __syncthreads();

    int b = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (b >= limit) return;

    const int lane = threadIdx.x & 31;
    for (; b < limit; b += gridDim.x * (blockDim.x >> 5)) {
        int phys_b = block_table ? (block_table[b >> 2] * 4 + (b & 3)) : b;
        float4 key = indexer_load4(compressed_k_cache + static_cast<int64_t>(phys_b) * 128, lane);
#pragma unroll
        for (int j = 0; j < Rows; ++j) {
            if (j < T) {
                int blocks_j = (pos + j + 1) / 4;
                if (blocks_j > budget_blocks && b < blocks_j) {
                    float total = 0.0f;
#pragma unroll
                    for (int h = 0; h < 4; ++h) {
                        float4 q = indexer_load4(&s_q[j][h][0], lane);
                        float dot = q.x * key.x;
                        dot += q.y * key.y;
                        dot += q.z * key.z;
                        dot += q.w * key.w;
                        dot = warp_reduce_sum(dot);
                        if (dot > 0.0f) total += dot;
                    }
                    if (!lane) score_scratch[static_cast<int64_t>(j) * max_blocks_stride + b] =
                        total * 0.08838834764831845f;
                }
            }
        }
    }
}

// SM86 BF16 Tensor Core QSA indexer scoring for prefill (T >= 16, host_pos_start known).
// Each CTA computes a [32_Q, 64_K] tile across all 4 Q heads with fused ReLU + head sum.
__global__ void qsa_indexer_score_mma_kernel(
    const __nv_bfloat16* __restrict__ q_idx,
    const __nv_bfloat16* __restrict__ compressed_k_cache,
    int host_pos_start, int T,
    float* __restrict__ score_scratch, int max_blocks_stride, int budget_blocks,
    const int32_t* __restrict__ block_table = nullptr) {
    using C = ModelConfig;
    static_assert(C::IDX_HEAD_DIM == 128 && C::IDX_Q_HEADS == 4);
    const int b0 = blockIdx.x * 64;
    const int t0 = blockIdx.y * 32;
    const int limit = (host_pos_start + t0 + min(32, T - t0)) / 4;
    if (limit <= budget_blocks || b0 >= limit) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tp = lane & 3;
    const int m0 = (warp >> 1) * 16;  // 0 or 16
    const int n0 = (warp & 1) * 32;   // 0 or 32

    alignas(16) __shared__ __nv_bfloat16 s_K[64][136];
    alignas(16) __shared__ __nv_bfloat16 s_Q[32][136];

    // Load compressed K tile [64, 128] once and reuse across all 32 queries x 4 heads.
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int idx = tid + i * 128;
        int nb = idx >> 4;
        int c8 = (idx & 15) * 8;
        int b = b0 + nb;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (b < limit) {
            int phys_b = block_table ? (block_table[b >> 2] * 4 + (b & 3)) : b;
            v = *reinterpret_cast<const uint4*>(compressed_k_cache + static_cast<int64_t>(phys_b) * 128 + c8);
        }
        *reinterpret_cast<uint4*>(&s_K[nb][c8]) = v;
    }

    float total[4][4] = {};
    for (int h = 0; h < 4; ++h) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int idx = tid + i * 128;
            int tm = idx >> 4;
            int c8 = (idx & 15) * 8;
            int t = t0 + tm;
            uint4 v = (t < T)
                ? *reinterpret_cast<const uint4*>(q_idx + (static_cast<int64_t>(t) * 4 + h) * 128 + c8)
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&s_Q[tm][c8]) = v;
        }
        __syncthreads();

        float acc[4][4] = {};
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            int k0 = kt * 16;
            uint32_t qa[4];
            qa[0] = *reinterpret_cast<const uint32_t*>(&s_Q[m0 + gid][k0 + tp * 2]);
            qa[1] = *reinterpret_cast<const uint32_t*>(&s_Q[m0 + gid + 8][k0 + tp * 2]);
            qa[2] = *reinterpret_cast<const uint32_t*>(&s_Q[m0 + gid][k0 + 8 + tp * 2]);
            qa[3] = *reinterpret_cast<const uint32_t*>(&s_Q[m0 + gid + 8][k0 + 8 + tp * 2]);
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                uint32_t kb[2];
                kb[0] = *reinterpret_cast<const uint32_t*>(&s_K[n0 + nt * 8 + gid][k0 + tp * 2]);
                kb[1] = *reinterpret_cast<const uint32_t*>(&s_K[n0 + nt * 8 + gid][k0 + 8 + tp * 2]);
                mma_m16n8k16_bf16_f32(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                                      qa[0], qa[1], qa[2], qa[3], kb[0], kb[1]);
            }
        }
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            total[nt][0] += fmaxf(acc[nt][0], 0.0f);
            total[nt][1] += fmaxf(acc[nt][1], 0.0f);
            total[nt][2] += fmaxf(acc[nt][2], 0.0f);
            total[nt][3] += fmaxf(acc[nt][3], 0.0f);
        }
        if (h < 3) __syncthreads();
    }

    constexpr float inv_sqrt128 = 0.08838834764831845f;
    const int tr0 = t0 + m0 + gid;
    const int tr1 = tr0 + 8;
    const int blk0 = (host_pos_start + tr0 + 1) / 4;
    const int blk1 = (host_pos_start + tr1 + 1) / 4;
    const bool ok0 = (tr0 < T && blk0 > budget_blocks);
    const bool ok1 = (tr1 < T && blk1 > budget_blocks);
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        int bc0 = b0 + n0 + nt * 8 + tp * 2;
        int bc1 = bc0 + 1;
        if (ok0) {
            if (bc0 < blk0) score_scratch[static_cast<int64_t>(tr0) * max_blocks_stride + bc0] = total[nt][0] * inv_sqrt128;
            if (bc1 < blk0) score_scratch[static_cast<int64_t>(tr0) * max_blocks_stride + bc1] = total[nt][1] * inv_sqrt128;
        }
        if (ok1) {
            if (bc0 < blk1) score_scratch[static_cast<int64_t>(tr1) * max_blocks_stride + bc0] = total[nt][2] * inv_sqrt128;
            if (bc1 < blk1) score_scratch[static_cast<int64_t>(tr1) * max_blocks_stride + bc1] = total[nt][3] * inv_sqrt128;
        }
    }
}

// ReLU score order, with +/- zero tied. Positive infinity comes first,
// NaNs and invalid negative values follow all valid scores, including zero.
__device__ __forceinline__ unsigned qsa_score_key(float value) {
    unsigned bits = __float_as_uint(value);
    return bits <= 0x7f800000u ? bits + 1 : unsigned(bits == 0x80000000u);
}

template<int threads, bool radix>
__device__ __forceinline__ void qsa_emit_ordered(
    const float* scores, unsigned threshold, int above, int n, int K, int len,
    unsigned* high_counts, unsigned* tie_counts, int* dst, int* counts, int t,
    unsigned skip_bits = 0) {
    constexpr int unroll_factor = threads == 1024 ? 4 : 1;
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    // Two ordered lists. Contiguous warp ranges give lower indices priority
    // on ties and fix the accumulation order within each list.
    const int span = (n + threads - 1) / threads * 32;
    int start = warp * span, end = min(n, start + span);
    int gt = 0, eq = 0;
#pragma unroll unroll_factor
    for (int i = start + lane; i < end; i += 32) {
        unsigned key = qsa_score_key(scores[i]) >> skip_bits;
        gt += key > threshold;
        eq += key == threshold;
    }
    gt = __reduce_add_sync(~0u, gt);
    eq = __reduce_add_sync(~0u, eq);
    if (!lane) { high_counts[warp] = gt; tie_counts[warp] = eq; }
    __syncthreads();
    // One lane per span. Count only earlier warps for both lists.
    // Binary search also needs the total number of strict winners.
    static_assert(threads == 256 || threads == 1024);
    unsigned high_span = lane < threads / 32 ? high_counts[lane] : 0u;
    gt = __reduce_add_sync(~0u, lane < warp ? high_span : 0u);
    eq = above + __reduce_add_sync(~0u, lane < warp ? tie_counts[lane] : 0u);
    if constexpr (!radix) eq += __reduce_add_sync(~0u, high_span);
#pragma unroll unroll_factor
    for (int i = start; i < end; i += 32) {
        int b = i + lane;
        unsigned key = b < end ? (qsa_score_key(scores[b]) >> skip_bits) : 0;
        unsigned high = __ballot_sync(~0u, b < end && key > threshold);
        unsigned ties = __ballot_sync(~0u, b < end && key == threshold);
        unsigned lower = (1u << lane) - 1;
        int slot = key > threshold ? gt + __popc(high & lower) : eq + __popc(ties & lower);
        if (b < end && key >= threshold && slot < K)
            for (int j = 0; j < 4; ++j) dst[4*slot+j] = 4*b+j;
        gt += __popc(high);
        eq += __popc(ties);
    }
    if (!tid) {
        counts[t] = 4*K + len%4;
        for (int j = 0; j < len%4; ++j) dst[4*K+j] = 4*n+j;
    }
}

__global__ void qsa_indexer_topk_select_kernel(
    const float* __restrict__ score_scratch,
    const int32_t* __restrict__ d_pos_arr, int host_pos_start, int T,
    int budget_blocks, int max_blocks_stride,
    int32_t* __restrict__ out_indices, int32_t* __restrict__ out_num_selected) {
    // 1 block (256 threads) per query token t.
    int t = blockIdx.x;
    if (t >= T) return;

    int pos_t = ((d_pos_arr != nullptr) ? d_pos_arr[0] : host_pos_start) + t;
    int num_complete = (pos_t + 1) >> 2;
    int32_t* dst = out_indices + static_cast<int64_t>(t) * ModelConfig::IDX_MAX_SELECTED;

    if (num_complete <= budget_blocks) {
        // Fast path: all tokens 0..pos_t fit within budget!
        int total = pos_t + 1;
        for (int i = threadIdx.x; i < total; i += blockDim.x) {
            dst[i] = i;
        }
        if (threadIdx.x == 0) out_num_selected[t] = total;
        return;
    }

    // The one-based score keys including +Inf fit in 31 bits.
    const float* scores = score_scratch + static_cast<int64_t>(t) * max_blocks_stride;
    __shared__ uint32_t s_lo, s_hi;
    if (threadIdx.x == 0) {
        s_lo = 0u;
        s_hi = 0x7f800001u;
    }
    __syncthreads();

    for (int iter = 0; iter < 31; ++iter) {
        uint32_t mid = s_lo + ((s_hi - s_lo + 1u) >> 1);
        int local_gt = 0;
        for (int b = threadIdx.x; b < num_complete; b += blockDim.x) {
            uint32_t bits = qsa_score_key(scores[b]);
            if (bits >= mid) ++local_gt;
        }
        // Block reduce local_gt
        int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
        local_gt = static_cast<int>(warp_reduce_sum(static_cast<float>(local_gt)));
        __shared__ int s_warp[8];
        if (lane == 0) s_warp[warp] = local_gt;
        __syncthreads();
        if (threadIdx.x == 0) {
            int tot = 0;
            for (int w = 0; w < 8; ++w) tot += s_warp[w];
            if (tot >= budget_blocks) s_lo = mid;
            else s_hi = mid - 1u;
        }
        __syncthreads();
    }

    __shared__ unsigned high_counts[8], tie_counts[8];
    qsa_emit_ordered<256, false>(scores, s_lo, 0, num_complete, budget_blocks, pos_t + 1,
                                  high_counts, tie_counts, dst, out_num_selected, t);
}

// One CTA per row. Nonnegative ReLU sums sort by their IEEE
// bits. Refine the Kth largest key one byte per pass instead of 31 scans.
template<int threads>
__global__ void qsa_indexer_radix_kernel(const float* scores, const int32_t* d_pos,
                                          int pos, int K, int stride,
                                          int32_t* dst, int32_t* counts) {
    constexpr int unroll_factor = threads == 1024 ? 4 : 1;
    const int t = blockIdx.x, tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int len = (d_pos ? d_pos[0] : pos) + t + 1;
    const int n = len / 4;
    dst += static_cast<int64_t>(t) * ModelConfig::IDX_MAX_SELECTED;
    if (n <= K) {
        for (int i = tid; i < len; i += threads) dst[i] = i;
        if (!tid) counts[t] = len;
        return;
    }
    scores += static_cast<int64_t>(t) * stride;
    __shared__ unsigned hist[8][256], prefix, rank, group_counts[8], skip_bits;
    if (!tid) { prefix = 0; rank = K; skip_bits = 0; }
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = tid; i < 8 * 256; i += threads) hist[i / 256][i % 256] = 0;
        __syncthreads();
        unsigned mask = ~(0xffffffffu >> (24 - shift));
#pragma unroll unroll_factor
        for (int i = tid; i < n; i += threads) {
            unsigned key = qsa_score_key(scores[i]);
            if ((key & mask) != prefix) continue;
            unsigned digit = (key >> shift) & 255;
            atomicAdd(&hist[warp % 8][digit], 1u);
        }
        __syncthreads();
        // The first eight warps cover the byte in descending digit order.
        // Read the old rank before the barrier that publishes their totals.
        unsigned old_rank = rank, sum = 0, total = 0;
        if (warp < 8) {
#pragma unroll
            for (int w = 0; w < 8; ++w) sum += hist[w][255 - tid];
            total = __reduce_add_sync(~0u, sum);
            if (!lane) group_counts[warp] = total;
        }
        __syncthreads();
        if (warp < 8) {
            unsigned before = __reduce_add_sync(~0u, lane < warp ? group_counts[lane] : 0u);
            if (before < old_rank && old_rank <= before + total) {
                unsigned left = old_rank - before;
                unsigned inclusive = sum;
                for (int d = 1; d < 32; d *= 2) {
                    unsigned v = __shfl_up_sync(~0u, inclusive, d);
                    if (lane >= d) inclusive += v;
                }
                if (inclusive >= left && inclusive - sum < left) {
                    prefix |= unsigned(255 - tid) << shift;
                    rank = left - (inclusive - sum);
                    // A singleton prefix fixes the exact cutoff. Compare
                    // both sides at that width so it stays in the tie list.
                    if (sum == 1) skip_bits = shift;
                }
            }
        }
        __syncthreads();
        if (skip_bits) break;
    }
    qsa_emit_ordered<threads, true>(scores, prefix >> skip_bits, K - int(rank), n, K, len,
                                    hist[0], hist[1], dst, counts, t, skip_bits);
}

// Large blocks expose more independent loads on long rows. Short
// prefills benefit from running multiple CTAs per SM. A captured graph
// uses the allocation limit because the position changes on replay.
void launch_qsa_indexer_radix(const float* scores, const int32_t* d_pos,
                              int pos, int T, int budget, int stride,
                              int32_t* dst, int32_t* counts, cudaStream_t s) {
    const int length = d_pos ? stride * 4 : pos + T;
    if (length >= (T <= 8 ? 16384 : 65536)) {
        qsa_indexer_radix_kernel<1024><<<T, 1024, 0, s>>>(scores, d_pos, pos, budget, stride, dst, counts);
    } else {
        qsa_indexer_radix_kernel<256><<<T, 256, 0, s>>>(scores, d_pos, pos, budget, stride, dst, counts);
    }
}

static void score_topk_rows(
    const __nv_bfloat16* q_idx, const __nv_bfloat16* compressed_k_cache,
    const int32_t* d_pos_arr, int host_pos_start, int T,
    int budget_blocks, float* score_scratch,
    int32_t* out_indices, int32_t* out_num_selected,
    int max_blocks_stride, cudaStream_t s, bool radix_qsa,
    const int32_t* block_table) {
    if (T <= 0) return;
    // Prefill positions are known on the host. For captured decode graphs
    // the position is dynamic, so use a bounded grid and stride over long KV.
    constexpr int warps = 4;
    int blocks = d_pos_arr ? max_blocks_stride : (host_pos_start + T) / 4;
    if (blocks > budget_blocks) {
        if (!d_pos_arr && T >= 32) {
            dim3 grid((blocks + 63) / 64, (T + 31) / 32);
            qsa_indexer_score_mma_kernel<<<grid, 128, 0, s>>>(
                q_idx, compressed_k_cache, host_pos_start, T, score_scratch,
                max_blocks_stride, budget_blocks, block_table);
        } else {
            int grid = (blocks + warps - 1) / warps;
            if (d_pos_arr && T >= 2 && T <= 8) {
                if (grid > 1024) grid = 1024;
                if (T == 2)      qsa_indexer_score_batched_kernel<2><<<grid, warps * 32, 0, s>>>(q_idx, compressed_k_cache, d_pos_arr, T, score_scratch, max_blocks_stride, budget_blocks, block_table);
                else if (T == 3) qsa_indexer_score_batched_kernel<3><<<grid, warps * 32, 0, s>>>(q_idx, compressed_k_cache, d_pos_arr, T, score_scratch, max_blocks_stride, budget_blocks, block_table);
                else if (T == 4) qsa_indexer_score_batched_kernel<4><<<grid, warps * 32, 0, s>>>(q_idx, compressed_k_cache, d_pos_arr, T, score_scratch, max_blocks_stride, budget_blocks, block_table);
                else if (T == 5) qsa_indexer_score_batched_kernel<5><<<grid, warps * 32, 0, s>>>(q_idx, compressed_k_cache, d_pos_arr, T, score_scratch, max_blocks_stride, budget_blocks, block_table);
                else             qsa_indexer_score_batched_kernel<8><<<grid, warps * 32, 0, s>>>(q_idx, compressed_k_cache, d_pos_arr, T, score_scratch, max_blocks_stride, budget_blocks, block_table);
            } else if (d_pos_arr || T < 4) {
                if (d_pos_arr && grid > 1024) grid = 1024;
                qsa_indexer_score_kernel<1><<<dim3(grid, T), warps * 32, 0, s>>>(
                    q_idx, compressed_k_cache, d_pos_arr, host_pos_start, T, score_scratch,
                    max_blocks_stride, budget_blocks, block_table);
            } else {
                constexpr int rows = 4;
                qsa_indexer_score_kernel<rows><<<dim3(grid, (T + rows - 1) / rows), warps * 32, 0, s>>>(
                    q_idx, compressed_k_cache, nullptr, host_pos_start, T, score_scratch,
                    max_blocks_stride, budget_blocks, block_table);
            }
        }
    }
    if (radix_qsa && blocks > budget_blocks) {
        launch_qsa_indexer_radix(score_scratch, d_pos_arr, host_pos_start, T, budget_blocks,
                                 max_blocks_stride, out_indices, out_num_selected, s);
        return;
    }
    qsa_indexer_topk_select_kernel<<<T, 256, 0, s>>>(
        score_scratch, d_pos_arr, host_pos_start, T, budget_blocks, max_blocks_stride,
        out_indices, out_num_selected);
}

void launch_qsa_indexer_score_topk(
    const __nv_bfloat16* queries, const __nv_bfloat16* keys,
    const int32_t* device_pos, int pos, int rows, int budget, float* scores,
    int32_t* selected, int32_t* counts, int max_blocks, cudaStream_t stream,
    bool radix, size_t workspace_floats, const int32_t* block_table) {
    using M = ModelConfig;
    if (rows <= 0) return;
    // Graph replay reads the position on the GPU. Its entire verification
    // batch must fit in one tile at maximum stride. A host prefill only
    // needs scores for completed blocks, and can tile across query rows.
    if (!workspace_floats || device_pos) {
        assert(!workspace_floats || workspace_floats >= size_t(rows) * max_blocks);
        score_topk_rows(queries, keys, device_pos, pos, rows, budget, scores,
                        selected, counts, max_blocks, stream, radix, block_table);
        return;
    }
    const int stride = std::max(1, (pos + rows) / M::IDX_COMPRESS_RATIO);
    const int tile = static_cast<int>(std::min(workspace_floats / stride, size_t(rows)));
    assert(tile > 0);
    for (int start = 0; start < rows; start += tile) {
        score_topk_rows(queries + start * M::IDX_Q_HEADS * M::IDX_HEAD_DIM, keys,
                        nullptr, pos + start, std::min(tile, rows - start), budget, scores,
                        selected + start * M::IDX_MAX_SELECTED, counts + start, stride, stream, radix, block_table);
    }
}

// ============================================================================
// QSA Sparse GQA Attention (16 Q / 2 KV heads, D=256, BF16 / INT8 / WHT-KV4)
// ============================================================================

// One warp unpacks a complete key/value pair, eight channels per lane.
// Both the striped prefill and tiled decode consume the same cache layout.
template<int KV_MODE, bool VectorKeys>
__device__ __forceinline__ void load_qsa_kv(
    const void* k_cache_void, const void* v_cache_void,
    const uint16_t* k_scale, const uint16_t* v_scale,
    int64_t head_slot, int lane, float lut_reg, float (&kv)[8], float (&vv)[8]) {
    if constexpr (KV_MODE == 0) {
        const uint4* kc4 = reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(k_cache_void) + head_slot * 256);
        const uint4* vc4 = reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(v_cache_void) + head_slot * 256);
        uint4 ku = __ldg(&kc4[lane]);
        uint4 vu = __ldg(&vc4[lane]);
        const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&ku);
        const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vu);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 kf = __bfloat1622float2(k2[i]);
            float2 vf = __bfloat1622float2(v2[i]);
            kv[2 * i + 0] = kf.x; kv[2 * i + 1] = kf.y;
            vv[2 * i + 0] = vf.x; vv[2 * i + 1] = vf.y;
        }
    } else if constexpr (KV_MODE == 1) {
        float ks = f16_to_f32(k_scale[head_slot]);
        float vs = f16_to_f32(v_scale[head_slot]);
        const uint2* kc2 = reinterpret_cast<const uint2*>(reinterpret_cast<const int8_t*>(k_cache_void) + head_slot * 256);
        const uint2* vc2 = reinterpret_cast<const uint2*>(reinterpret_cast<const int8_t*>(v_cache_void) + head_slot * 256);
        uint2 ku = __ldg(&kc2[lane]);
        uint2 vu = __ldg(&vc2[lane]);
        const int8_t* kb = reinterpret_cast<const int8_t*>(&ku);
        const int8_t* vb = reinterpret_cast<const int8_t*>(&vu);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            kv[i] = static_cast<float>(kb[i]) * ks;
            vv[i] = static_cast<float>(vb[i]) * vs;
        }
    } else if constexpr (KV_MODE >= 3) {
        load_mixed_kv<KV_MODE, VectorKeys>(k_cache_void, v_cache_void, head_slot, lane,
            f16_to_f32(k_scale[head_slot]), f16_to_f32(v_scale[head_slot]), lut_reg, kv, vv);
    } else {
        float ks = f16_to_f32(k_scale[head_slot]);
        float vs = f16_to_f32(v_scale[head_slot]);
        const uint32_t* kc = reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(k_cache_void) + head_slot * 128);
        const uint32_t* vc = reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(v_cache_void) + head_slot * 128);
        uint32_t kp = kc[lane];
        uint32_t vp = vc[lane];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            kv[i] = cuda_engines::wht4_dequant_nibble(lut_reg, (kp >> (i * 4)) & 0xFu) * ks;
            vv[i] = cuda_engines::wht4_dequant_nibble(lut_reg, (vp >> (i * 4)) & 0xFu) * vs;
        }
    }
}

template <int KV_MODE, int WARPS = 8, int HEADS = 1>
__global__ void qsa_sparse_gqa_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    const void* __restrict__ k_cache_void,
    const void* __restrict__ v_cache_void,
    const uint16_t* __restrict__ k_scale,
    const uint16_t* __restrict__ v_scale,
    const int32_t* __restrict__ selected_indices,
    const int32_t* __restrict__ num_selected,
    int T, int max_sel_stride,
    __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ block_table) {
    // A group of queries shares the same key and value. Keep each head's
    // original stripe order and FP32 arithmetic when amortizing unpacking.
    static_assert(HEADS <= WARPS && ModelConfig::ATTN_GQA_GROUP % HEADS == 0);
    int hq = blockIdx.x * HEADS;
    int t = blockIdx.y;
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (t >= T || hq >= ModelConfig::ATTN_Q_HEADS) return;

    int hkv = hq / ModelConfig::ATTN_GQA_GROUP;
    int n_sel = num_selected[t];
    const int32_t* sel = selected_indices + static_cast<int64_t>(t) * max_sel_stride;

    const int64_t offset = (static_cast<int64_t>(t) * ModelConfig::ATTN_Q_HEADS + hq) * 256;
    float qv[HEADS][8], sums[HEADS][8] = {};
    float maxima[HEADS], denoms[HEADS] = {};
#pragma unroll
    for (int h = 0; h < HEADS; ++h) {
        maxima[h] = -FLT_MAX;
        const __nv_bfloat16* qr = q + offset + h * 256;
#pragma unroll
        for (int i = 0; i < 8; ++i) qv[h][i] = __bfloat162float(qr[lane * 8 + i]);
    }

    float lut_reg = 0.0f;
    if constexpr (KV_MODE == 2 || KV_MODE == 3) {
        lut_reg = cuda_engines::wht4_load_lut_reg(lane);
    }

    constexpr float inv_sqrt_d = 0.0625f;  // 1 / sqrt(256)

    auto update = [&](int slot) {
        int64_t head_slot = static_cast<int64_t>(slot) * ModelConfig::ATTN_KV_HEADS + hkv;

        float kv[8], vv[8];
        load_qsa_kv<KV_MODE, (HEADS > 1)>(k_cache_void, v_cache_void, k_scale, v_scale,
                                            head_slot, lane, lut_reg, kv, vv);

#pragma unroll
        for (int h = 0; h < HEADS; ++h) {
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) dot += qv[h][i] * kv[i];
            float score = warp_reduce_sum(dot) * inv_sqrt_d;
            float m_new = fmaxf(maxima[h], score);
            float alpha, p;
            if constexpr (HEADS == 1) {
                alpha = maxima[h] == -FLT_MAX ? 0.f : expf(maxima[h] - m_new);
                p = expf(score - m_new);
            } else {
                // One of the two differences is zero for finite scores.
                // Preserve the original differences for NaN and infinity.
                const float da = maxima[h] - m_new, dp = score - m_new;
                const float f = expf(da == 0.f ? dp : da);
                alpha = maxima[h] == -FLT_MAX ? 0.f : da == 0.f ? 1.f : f;
                p = da == 0.f ? f : dp == 0.f ? 1.f : expf(dp);
            }
            denoms[h] = denoms[h] * alpha + p;
#pragma unroll
            for (int i = 0; i < 8; ++i) sums[h][i] = sums[h][i] * alpha + p * vv[i];
            maxima[h] = m_new;
        }
    };
    if constexpr (HEADS == 1) {
        // Single-head reference for the serial and striped reductions.
        for (int i = warp; i < n_sel; i += WARPS)
            if (sel[i] >= 0) update(resolve_kv_slot(sel[i], block_table));
    } else {
        auto resolve = [&](int i) {
            int logical = i < n_sel ? sel[i] : -1;
            return logical < 0 ? -1 : resolve_kv_slot(logical, block_table);
        };
        // Each lane resolves one upcoming token for its stripe. The index
        // is shared across the warp, keeping token order unchanged.
        for (int base = warp; base < n_sel; base += 32 * WARPS) {
            int mine = resolve(base + lane * WARPS);
            unsigned valid = __ballot_sync(~0u, mine >= 0);
            if (valid == ~0u) {
#pragma unroll 4
                for (int j = 0; j < 32; ++j) update(__shfl_sync(~0u, mine, j));
            } else {
#pragma unroll 1
                for (; valid; valid &= valid - 1)
                    update(__shfl_sync(~0u, mine, __ffs(valid) - 1));
            }
        }
    }

    __shared__ float parts[HEADS][WARPS][258];
#pragma unroll
    for (int h = 0; h < HEADS; ++h) {
        if (!lane) { parts[h][warp][256] = maxima[h]; parts[h][warp][257] = denoms[h]; }
#pragma unroll
        for (int i = 0; i < 8; ++i) parts[h][warp][lane * 8 + i] = sums[h][i];
    }
    __syncthreads();
    if (warp >= HEADS) return;
    const auto& partial = parts[warp];
    const __nv_bfloat16* gr = gate + offset + warp * 256;
    __nv_bfloat16* yr = out + offset + warp * 256;
    float m_all = -FLT_MAX;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) m_all = fmaxf(m_all, partial[w][256]);
    float l_run = 0.0f, acc[8] = {};
#pragma unroll
    for (int w = 0; w < WARPS; ++w) {
        float rescale = partial[w][257] > 0.0f ? expf(partial[w][256] - m_all) : 0.0f;
        l_run += partial[w][257] * rescale;
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] += partial[w][lane * 8 + i] * rescale;
    }
    float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] *= inv_l;

    if constexpr (KV_MODE >= 2) {
        // Inverse WHT-256 (self-inverse!) before gating
        cuda_engines::wht256_rademacher_warp(acc, lane);
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float g = sigmoidf_fast(__bfloat162float(gr[lane * 8 + i]));
        yr[lane * 8 + i] = __float2bfloat16(acc[i] * g);
    }
}

// GQA-Grouped Split-K QSA Sparse Attention:
// Each block handles ONE KV head (all 8 Q heads in the GQA group = 8 warps) and 1/NUM_SPLITS
// of the selected tokens, loading K & V into shared memory ONCE per token (8x less DRAM traffic)
// and exposing 2 * NUM_SPLITS blocks per row on SM86.
template <int KV_MODE, int NUM_SPLITS = 32, bool TILED = false>
__global__ void qsa_sparse_gqa_splitk_kernel(
    const __nv_bfloat16* __restrict__ q,
    const void* __restrict__ k_cache_void,
    const void* __restrict__ v_cache_void,
    const uint16_t* __restrict__ k_scale,
    const uint16_t* __restrict__ v_scale,
    const int32_t* __restrict__ selected_indices,
    const int32_t* __restrict__ num_selected,
    int T, int max_sel_stride,
    float* __restrict__ split_scratch,
    const int32_t* __restrict__ block_table) {
    int hkv = blockIdx.x;
    int split_id = blockIdx.y;
    int t = blockIdx.z;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    if (t >= T || hkv >= ModelConfig::ATTN_KV_HEADS) return;

    int hq = hkv * ModelConfig::ATTN_GQA_GROUP + warp;
    int n_sel = num_selected[t];
    const int32_t* sel = selected_indices + static_cast<int64_t>(t) * max_sel_stride;

    const __nv_bfloat16* qr = q + (static_cast<int64_t>(t) * ModelConfig::ATTN_Q_HEADS + hq) * 256;
    float qv[8], acc[8];
    {
        uint4 q4 = reinterpret_cast<const uint4*>(qr)[lane];
        const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&q4);
        float2 f0 = __bfloat1622float2(qp[0]);
        float2 f1 = __bfloat1622float2(qp[1]);
        float2 f2 = __bfloat1622float2(qp[2]);
        float2 f3 = __bfloat1622float2(qp[3]);
        qv[0] = f0.x; qv[1] = f0.y; qv[2] = f1.x; qv[3] = f1.y;
        qv[4] = f2.x; qv[5] = f2.y; qv[6] = f3.x; qv[7] = f3.y;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.0f;

    float lut_reg = 0.0f;
    if constexpr (KV_MODE == 2 || KV_MODE == 3) {
        lut_reg = cuda_engines::wht4_load_lut_reg(lane);
    }

    float m_run = -FLT_MAX;
    float l_run = 0.0f;
    constexpr float inv_sqrt_d = 0.0625f;
    auto update = [&](float4 k0, float4 k1, float4 v0, float4 v1) {
        float dot = fmaf(qv[0], k0.x, fmaf(qv[1], k0.y, fmaf(qv[2], k0.z, qv[3] * k0.w)));
        dot = fmaf(qv[4], k1.x, fmaf(qv[5], k1.y, fmaf(qv[6], k1.z, fmaf(qv[7], k1.w, dot))));
        float score = warp_reduce_sum(dot) * inv_sqrt_d;

        float m_new = fmaxf(m_run, score);
        float alpha = (m_run == -FLT_MAX) ? 0.0f : expf(m_run - m_new);
        float p = expf(score - m_new);
        l_run = l_run * alpha + p;

        acc[0] = fmaf(p, v0.x, acc[0] * alpha);
        acc[1] = fmaf(p, v0.y, acc[1] * alpha);
        acc[2] = fmaf(p, v0.z, acc[2] * alpha);
        acc[3] = fmaf(p, v0.w, acc[3] * alpha);
        acc[4] = fmaf(p, v1.x, acc[4] * alpha);
        acc[5] = fmaf(p, v1.y, acc[5] * alpha);
        acc[6] = fmaf(p, v1.z, acc[6] * alpha);
        acc[7] = fmaf(p, v1.w, acc[7] * alpha);
        m_run = m_new;
    };

    int buf = 0;
    if constexpr (TILED) {
        // Every warp unpacks one token. All eight heads then consume the
        // tile in the original order. Double buffering leaves one barrier
        // per eight tokens, including the last, possibly partial tile.
        constexpr int N = ModelConfig::ATTN_GQA_GROUP;
        static_assert(N == 8);
        struct Token {
            float4 k[2][32], v[2][32];
        };
        __shared__ Token tile[2][N];
        __shared__ int positions[2][N];
        for (int base = split_id; base < n_sel; base += NUM_SPLITS * N) {
            int idx = base + warp * NUM_SPLITS;
            int logical = idx < n_sel ? sel[idx] : -1;
            if (!lane) positions[buf][warp] = logical;
            if (logical >= 0) {
                int slot = resolve_kv_slot(logical, block_table);
                int64_t head = static_cast<int64_t>(slot) * ModelConfig::ATTN_KV_HEADS + hkv;
                float k[8], v[8];
                load_qsa_kv<KV_MODE, true>(k_cache_void, v_cache_void, k_scale, v_scale,
                                           head, lane, lut_reg, k, v);
                Token& dst = tile[buf][warp];
                dst.k[0][lane] = {k[0], k[1], k[2], k[3]};
                dst.k[1][lane] = {k[4], k[5], k[6], k[7]};
                dst.v[0][lane] = {v[0], v[1], v[2], v[3]};
                dst.v[1][lane] = {v[4], v[5], v[6], v[7]};
            }
            __syncthreads();
#pragma unroll 1
            for (int i = 0; i < N && base + i * NUM_SPLITS < n_sel; ++i) {
                if (positions[buf][i] < 0) continue;
                const Token& src = tile[buf][i];
                update(src.k[0][lane], src.k[1][lane], src.v[0][lane], src.v[1][lane]);
            }
            buf ^= 1;
        }
    } else {
        __shared__ float s_k[2][256];
        __shared__ float s_v[2][256];
        for (int idx = split_id; idx < n_sel; idx += NUM_SPLITS) {
            int logical_pos = sel[idx];
            if (logical_pos < 0) continue;
            int slot = resolve_kv_slot(logical_pos, block_table);
            int64_t head_slot = static_cast<int64_t>(slot) * ModelConfig::ATTN_KV_HEADS + hkv;

            float* cur_k = s_k[buf];
            float* cur_v = s_v[buf];
            if constexpr (KV_MODE == 0) {
                const __nv_bfloat16* kc = reinterpret_cast<const __nv_bfloat16*>(k_cache_void) + head_slot * 256;
                const __nv_bfloat16* vc = reinterpret_cast<const __nv_bfloat16*>(v_cache_void) + head_slot * 256;
                cur_k[tid] = __bfloat162float(kc[tid]);
                cur_v[tid] = __bfloat162float(vc[tid]);
            } else if constexpr (KV_MODE == 1) {
                float ks = f16_to_f32(k_scale[head_slot]);
                float vs = f16_to_f32(v_scale[head_slot]);
                const int8_t* kc = reinterpret_cast<const int8_t*>(k_cache_void) + head_slot * 256;
                const int8_t* vc = reinterpret_cast<const int8_t*>(v_cache_void) + head_slot * 256;
                cur_k[tid] = static_cast<float>(kc[tid]) * ks;
                cur_v[tid] = static_cast<float>(vc[tid]) * vs;
            } else if constexpr (KV_MODE >= 3) {
                if (warp == 0) load_mixed_kv<KV_MODE>(k_cache_void, v_cache_void, head_slot, lane,
                    f16_to_f32(k_scale[head_slot]), f16_to_f32(v_scale[head_slot]), lut_reg,
                    cur_k + lane * 8, cur_v + lane * 8);
            } else {
                if (warp == 0) {
                    float ks = f16_to_f32(k_scale[head_slot]);
                    float vs = f16_to_f32(v_scale[head_slot]);
                    const uint32_t* kc = reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(k_cache_void) + head_slot * 128);
                    const uint32_t* vc = reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(v_cache_void) + head_slot * 128);
                    uint32_t kp = kc[lane];
                    uint32_t vp = vc[lane];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        cur_k[lane * 8 + i] = cuda_engines::wht4_dequant_nibble(lut_reg, (kp >> (i * 4)) & 0xFu) * ks;
                        cur_v[lane * 8 + i] = cuda_engines::wht4_dequant_nibble(lut_reg, (vp >> (i * 4)) & 0xFu) * vs;
                    }
                }
            }
            __syncthreads();

            const auto* k = reinterpret_cast<const float4*>(cur_k + lane * 8);
            const auto* v = reinterpret_cast<const float4*>(cur_v + lane * 8);
            update(k[0], k[1], v[0], v[1]);
            buf ^= 1;
        }
    }

    float* dst = split_scratch + (static_cast<int64_t>(t * ModelConfig::ATTN_Q_HEADS + hq) * NUM_SPLITS + split_id) * 260;
    // The 260-float stride keeps both stores naturally aligned.
    reinterpret_cast<float4*>(dst)[lane * 2] = {acc[0], acc[1], acc[2], acc[3]};
    reinterpret_cast<float4*>(dst)[lane * 2 + 1] = {acc[4], acc[5], acc[6], acc[7]};
    if (!lane) {
        dst[256] = m_run;
        dst[257] = l_run;
    }
}

template <int KV_MODE, int NUM_SPLITS = 32, bool PARALLEL = false>
__global__ void qsa_sparse_gqa_splitk_merge_kernel(
    const float* __restrict__ split_scratch,
    const __nv_bfloat16* __restrict__ gate,
    int T,
    __nv_bfloat16* __restrict__ out) {
    int hq = blockIdx.x;
    int t = blockIdx.y;
    int lane = threadIdx.x;
    if (t >= T || hq >= ModelConfig::ATTN_Q_HEADS) return;

    const float* base = split_scratch + static_cast<int64_t>(t * ModelConfig::ATTN_Q_HEADS + hq) * NUM_SPLITS * 260;
    float acc[8];
    if constexpr (PARALLEL) {
        // One warp computes the split factors in parallel. Keep both
        // the denominator and each output channel in ascending split
        // order so the FP32 sums match the one-warp reference exactly.
        static_assert(NUM_SPLITS >= 32 && NUM_SPLITS <= 64);
        __shared__ float output[256], factor[NUM_SPLITS], inv_sum;
        const int tid = threadIdx.x;
        if (tid < 32) {
            const float* a = base + tid * 260;
            const float* b = base + (tid + 32 < NUM_SPLITS ? tid + 32 : tid) * 260;
            float hi = warp_reduce_max(fmaxf(a[256], b[256]));
            // The scalar merge skips a split unless ls > 0. Multiplying
            // a NaN denominator or a stale partial by zero still gives NaN.
            // A negative factor marks a skipped split, distinct from a
            // valid exponential that underflowed to zero.
            float ls0 = fmaxf(0.0f, a[257]);
            float weight0 = ls0 > 0.0f ? expf(a[256] - hi) : -1.0f;
            float ls1 = 0.0f, weight1 = 0.0f;
            if (tid + 32 < NUM_SPLITS) {
                ls1 = fmaxf(0.0f, b[257]);
                weight1 = ls1 > 0.0f ? expf(b[256] - hi) : -1.0f;
                factor[tid + 32] = weight1;
            }
            factor[tid] = weight0;
            float sum = 0.0f;
#pragma unroll
            for (int s = 0; s < 32; ++s)
                sum += __shfl_sync(~0u, ls0, s) * __shfl_sync(~0u, weight0, s);
#pragma unroll
            for (int s = 0; s < NUM_SPLITS - 32; ++s)
                sum += __shfl_sync(~0u, ls1, s) * __shfl_sync(~0u, weight1, s);
            if (!tid) inv_sum = sum > 0.0f ? 1.0f / sum : 0.0f;
        }
        __syncthreads();
        float value = 0.0f;
#pragma unroll
        for (int s = 0; s < NUM_SPLITS; ++s)
            if (factor[s] != -1.0f) value = fmaf(base[s * 260 + tid], factor[s], value);
        output[tid] = value * inv_sum;
        __syncthreads();
        if (tid >= 32) return;
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = output[lane * 8 + i];
    } else {
        float m_all = -FLT_MAX;
        for (int s = 0; s < NUM_SPLITS; ++s) {
            m_all = fmaxf(m_all, base[s * 260 + 256]);
        }
        float l_run = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = 0.0f;

        for (int s = 0; s < NUM_SPLITS; ++s) {
            const float* sp = base + s * 260;
            float ls = sp[257];
            if (ls > 0.0f) {
                float rescale = expf(sp[256] - m_all);
                l_run += ls * rescale;
                float4 a0 = *reinterpret_cast<const float4*>(&sp[lane * 8 + 0]);
                float4 a1 = *reinterpret_cast<const float4*>(&sp[lane * 8 + 4]);
                acc[0] = fmaf(a0.x, rescale, acc[0]);
                acc[1] = fmaf(a0.y, rescale, acc[1]);
                acc[2] = fmaf(a0.z, rescale, acc[2]);
                acc[3] = fmaf(a0.w, rescale, acc[3]);
                acc[4] = fmaf(a1.x, rescale, acc[4]);
                acc[5] = fmaf(a1.y, rescale, acc[5]);
                acc[6] = fmaf(a1.z, rescale, acc[6]);
                acc[7] = fmaf(a1.w, rescale, acc[7]);
            }
        }

        float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] *= inv_l;
    }

    if constexpr (KV_MODE >= 2) {
        cuda_engines::wht256_rademacher_warp(acc, lane);
    }

    const __nv_bfloat16* gr = gate + (static_cast<int64_t>(t) * ModelConfig::ATTN_Q_HEADS + hq) * 256;
    __nv_bfloat16* yr = out + (static_cast<int64_t>(t) * ModelConfig::ATTN_Q_HEADS + hq) * 256;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float g = sigmoidf_fast(__bfloat162float(gr[lane * 8 + i]));
        yr[lane * 8 + i] = __float2bfloat16(acc[i] * g);
    }
}

// Separate K-only and V-only loaders so MMA attention overlays s_K and s_V in shared memory
// (~23.3 KB total -> 4 CTAs/SM occupancy on SM86 instead of 2 CTAs/SM).
template<int KV_MODE>
__device__ __forceinline__ void load_qsa_k_only(
    const void* k_cache_void, const uint16_t* k_scale,
    int64_t head_slot, int lane, float lut_reg, float (&kv)[8]) {
    if constexpr (KV_MODE == 0) {
        const uint4* kc4 = reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(k_cache_void) + head_slot * 256);
        uint4 ku = __ldg(&kc4[lane]);
        const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&ku);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 kf = __bfloat1622float2(k2[i]);
            kv[2 * i + 0] = kf.x; kv[2 * i + 1] = kf.y;
        }
    } else if constexpr (KV_MODE == 1 || KV_MODE >= 3) {
        float ks = f16_to_f32(k_scale[head_slot]);
        const uint2* kc2 = reinterpret_cast<const uint2*>(reinterpret_cast<const int8_t*>(k_cache_void) + head_slot * 256);
        uint2 ku = __ldg(&kc2[lane]);
        const int8_t* kb = reinterpret_cast<const int8_t*>(&ku);
#pragma unroll
        for (int i = 0; i < 8; ++i) kv[i] = static_cast<float>(kb[i]) * ks;
    } else {
        float ks = f16_to_f32(k_scale[head_slot]);
        const uint32_t* kc = reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(k_cache_void) + head_slot * 128);
        uint32_t kp = __ldg(&kc[lane]);
#pragma unroll
        for (int i = 0; i < 8; ++i)
            kv[i] = cuda_engines::wht4_dequant_nibble(lut_reg, (kp >> (i * 4)) & 0xFu) * ks;
    }
}

template<int KV_MODE>
__device__ __forceinline__ void load_qsa_v_only(
    const void* v_cache_void, const uint16_t* v_scale,
    int64_t head_slot, int lane, float lut_reg, float (&vv)[8]) {
    if constexpr (KV_MODE == 0) {
        const uint4* vc4 = reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(v_cache_void) + head_slot * 256);
        uint4 vu = __ldg(&vc4[lane]);
        const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vu);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 vf = __bfloat1622float2(v2[i]);
            vv[2 * i + 0] = vf.x; vv[2 * i + 1] = vf.y;
        }
    } else if constexpr (KV_MODE == 1) {
        float vs = f16_to_f32(v_scale[head_slot]);
        const uint2* vc2 = reinterpret_cast<const uint2*>(reinterpret_cast<const int8_t*>(v_cache_void) + head_slot * 256);
        uint2 vu = __ldg(&vc2[lane]);
        const int8_t* vb = reinterpret_cast<const int8_t*>(&vu);
#pragma unroll
        for (int i = 0; i < 8; ++i) vv[i] = static_cast<float>(vb[i]) * vs;
    } else if constexpr (KV_MODE == 4) {
        float vs = f16_to_f32(v_scale[head_slot]);
        const uint8_t* vc = static_cast<const uint8_t*>(v_cache_void) + head_slot * 160;
        unsigned lo = __ldg(&reinterpret_cast<const uint32_t*>(vc)[lane]);
        unsigned hi = __ldg(&vc[128 + lane]);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            unsigned code = (lo >> (4 * i)) & 15u;
            vv[i] = (int(code | (((hi >> i) & 1u) << 4)) - 16) * vs;
        }
    } else {
        float vs = f16_to_f32(v_scale[head_slot]);
        const uint32_t* vc = reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(v_cache_void) + head_slot * 128);
        uint32_t vp = __ldg(&vc[lane]);
#pragma unroll
        for (int i = 0; i < 8; ++i)
            vv[i] = cuda_engines::wht4_dequant_nibble(lut_reg, (vp >> (i * 4)) & 0xFu) * vs;
    }
}

// SM86 Tensor Core (mma.sync.m16n8k16) GQA-Grouped QSA Sparse/Dense Prefill Attention (T >= 32).
// One CTA handles 1 KV head (all 8 Q heads in the GQA group) x 1 query token across tiles of 32
// selected KV entries. Overlays s_K and s_V in shared memory (~23.3 KB total -> 4 CTAs/SM occupancy),
// executes both QK^T and PV on Tensor Cores, and computes online softmax per 32-token tile.
template <int KV_MODE>
__global__ void qsa_sparse_gqa_mma_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    const void* __restrict__ k_cache_void,
    const void* __restrict__ v_cache_void,
    const uint16_t* __restrict__ k_scale,
    const uint16_t* __restrict__ v_scale,
    const int32_t* __restrict__ selected_indices,
    const int32_t* __restrict__ num_selected,
    int T, int max_sel_stride,
    __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ block_table) {
    using C = ModelConfig;
    static_assert(C::ATTN_GQA_GROUP == 8 && C::ATTN_HEAD_DIM == 256);
    constexpr int BKV = 32;
    constexpr float inv_sqrt_d = 0.0625f;

    const int hkv = blockIdx.x;
    const int t = blockIdx.y;
    if (t >= T || hkv >= C::ATTN_KV_HEADS) return;

    const int tid = threadIdx.x;  // 0..127 (4 warps)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tp = lane & 3;

    const int n_sel = num_selected[t];
    const int32_t* sel = selected_indices + static_cast<int64_t>(t) * max_sel_stride;
    const int64_t q_base = (static_cast<int64_t>(t) * C::ATTN_Q_HEADS + hkv * 8) * 256;

    alignas(16) __shared__ __nv_bfloat16 s_Q[8][264];   // 4,224 B
    alignas(16) __shared__ union {
        __nv_bfloat16 k[BKV][264];                      // 16,896 B
        __nv_bfloat16 v[256][34];                       // 17,408 B (stride 68 B = 17 banks, bank-conflict-free)
        float o[8][256];                                // 8,192 B
    } s_kv;
    alignas(16) __shared__ float s_S[8][32];            // 1,024 B
    alignas(16) __shared__ union {
        float s_hi[8][32];                              // 1,024 B
        __nv_bfloat16 p[8][34];                         // 544 B
    } s_sp;
    __shared__ int32_t s_slot[BKV];                     // 128 B
    __shared__ float s_rescale[8];                      // 32 B
    __shared__ float s_inv_l[8];                        // 32 B

    // Load Q [8, 256] once (256 uint4s = 2 per thread).
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        int idx = tid + i * 128;
        int h = idx >> 5;
        int c8 = (idx & 31) * 8;
        *reinterpret_cast<uint4*>(&s_Q[h][c8]) =
            *reinterpret_cast<const uint4*>(q + q_base + static_cast<int64_t>(h) * 256 + c8);
    }

    float lut_reg = 0.0f;
    if constexpr (KV_MODE == 2 || KV_MODE == 3) {
        lut_reg = cuda_engines::wht4_load_lut_reg(lane);
    }

    float m_run[2] = {-FLT_MAX, -FLT_MAX};
    float l_run[2] = {0.0f, 0.0f};
    float acc[4][4] = {};

    const int qk_m_tile = (warp >> 1) * 16;  // 0 or 16
    const int qk_half = warp & 1;            // 0 (k=0..127) or 1 (k=128..255)
    const int pv_d0 = warp * 64;             // 0, 64, 128, 192
    const int h0 = tp * 2;
    const int h1 = h0 + 1;

    for (int tile_base = 0; tile_base < n_sel; tile_base += BKV) {
        // 1. Cooperatively resolve slots and load/unpack 32 K vectors (8 per warp).
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            int i_loc = warp * 8 + j;
            int idx = tile_base + i_loc;
            int logical = (idx < n_sel) ? sel[idx] : -1;
            int slot = (logical >= 0) ? resolve_kv_slot(logical, block_table) : -1;
            if (!lane) s_slot[i_loc] = slot;
            if (slot >= 0) {
                int64_t head_slot = static_cast<int64_t>(slot) * C::ATTN_KV_HEADS + hkv;
                float kv[8];
                load_qsa_k_only<KV_MODE>(k_cache_void, k_scale, head_slot, lane, lut_reg, kv);
                __nv_bfloat162 k01 = __floats2bfloat162_rn(kv[0], kv[1]);
                __nv_bfloat162 k23 = __floats2bfloat162_rn(kv[2], kv[3]);
                __nv_bfloat162 k45 = __floats2bfloat162_rn(kv[4], kv[5]);
                __nv_bfloat162 k67 = __floats2bfloat162_rn(kv[6], kv[7]);
                *reinterpret_cast<uint4*>(&s_kv.k[i_loc][lane * 8]) = make_uint4(
                    *reinterpret_cast<const uint32_t*>(&k01),
                    *reinterpret_cast<const uint32_t*>(&k23),
                    *reinterpret_cast<const uint32_t*>(&k45),
                    *reinterpret_cast<const uint32_t*>(&k67));
            } else {
                *reinterpret_cast<uint4*>(&s_kv.k[i_loc][lane * 8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        // 2. QK^T on Tensor Cores: S[32_kv, 8_Qhead] = K[32, 256] @ Q[8, 256]^T.
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        const int k_begin = qk_half * 128;
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            int k0 = k_begin + kt * 16;
            uint32_t ka[4];
            ka[0] = *reinterpret_cast<const uint32_t*>(&s_kv.k[qk_m_tile + gid][k0 + tp * 2]);
            ka[1] = *reinterpret_cast<const uint32_t*>(&s_kv.k[qk_m_tile + gid + 8][k0 + tp * 2]);
            ka[2] = *reinterpret_cast<const uint32_t*>(&s_kv.k[qk_m_tile + gid][k0 + 8 + tp * 2]);
            ka[3] = *reinterpret_cast<const uint32_t*>(&s_kv.k[qk_m_tile + gid + 8][k0 + 8 + tp * 2]);
            uint32_t qb[2];
            qb[0] = *reinterpret_cast<const uint32_t*>(&s_Q[gid][k0 + tp * 2]);
            qb[1] = *reinterpret_cast<const uint32_t*>(&s_Q[gid][k0 + 8 + tp * 2]);
            mma_m16n8k16_bf16_f32(s0, s1, s2, s3, ka[0], ka[1], ka[2], ka[3], qb[0], qb[1]);
        }
        const int kv0 = qk_m_tile + gid;
        const int kv1 = kv0 + 8;
        if (qk_half == 1) {
            s_sp.s_hi[h0][kv0] = s0;
            s_sp.s_hi[h1][kv0] = s1;
            s_sp.s_hi[h0][kv1] = s2;
            s_sp.s_hi[h1][kv1] = s3;
        }
        __syncthreads();
        if (qk_half == 0) {
            s_S[h0][kv0] = (s0 + s_sp.s_hi[h0][kv0]) * inv_sqrt_d;
            s_S[h1][kv0] = (s1 + s_sp.s_hi[h1][kv0]) * inv_sqrt_d;
            s_S[h0][kv1] = (s2 + s_sp.s_hi[h0][kv1]) * inv_sqrt_d;
            s_S[h1][kv1] = (s3 + s_sp.s_hi[h1][kv1]) * inv_sqrt_d;
        }
        __syncthreads();

        // 3. Online softmax (writes s_sp.p) + cooperatively load/unpack 32 V vectors into s_kv.v.
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            int h = warp * 2 + u;
            bool valid = s_slot[lane] >= 0;
            float sc = valid ? s_S[h][lane] : -FLT_MAX;
            float m_tile = warp_reduce_max(sc);
            float m_new = fmaxf(m_run[u], m_tile);
            float alpha = (m_run[u] == -FLT_MAX) ? 0.0f : (m_new == m_run[u] ? 1.0f : expf(m_run[u] - m_new));
            float p = (valid && m_new > -FLT_MAX) ? expf(sc - m_new) : 0.0f;
            float l_tile = warp_reduce_sum(p);
            l_run[u] = l_run[u] * alpha + l_tile;
            m_run[u] = m_new;
            s_sp.p[h][lane] = __float2bfloat16(p);
            if (!lane) s_rescale[h] = alpha;
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            int i_loc = warp * 8 + j;
            int slot = s_slot[i_loc];
            if (slot >= 0) {
                int64_t head_slot = static_cast<int64_t>(slot) * C::ATTN_KV_HEADS + hkv;
                float vv[8];
                load_qsa_v_only<KV_MODE>(v_cache_void, v_scale, head_slot, lane, lut_reg, vv);
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    s_kv.v[lane * 8 + c][i_loc] = __float2bfloat16(vv[c]);
                }
            } else {
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    s_kv.v[lane * 8 + c][i_loc] = __float2bfloat16(0.0f);
                }
            }
        }
        __syncthreads();

        // 4. Rescale running O and accumulate PV on Tensor Cores: O[256, 8] += V^T[256, 32] @ P^T[32, 8].
        float r0 = s_rescale[h0];
        float r1 = s_rescale[h1];
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            acc[mt][0] *= r0;
            acc[mt][2] *= r0;
            acc[mt][1] *= r1;
            acc[mt][3] *= r1;
        }
#pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            int k0 = kt * 16;
            uint32_t pb0 = *reinterpret_cast<const uint32_t*>(&s_sp.p[gid][k0 + tp * 2]);
            uint32_t pb1 = *reinterpret_cast<const uint32_t*>(&s_sp.p[gid][k0 + 8 + tp * 2]);
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                int dm = pv_d0 + mt * 16;
                uint32_t va0 = *reinterpret_cast<const uint32_t*>(&s_kv.v[dm + gid][k0 + tp * 2]);
                uint32_t va1 = *reinterpret_cast<const uint32_t*>(&s_kv.v[dm + gid + 8][k0 + tp * 2]);
                uint32_t va2 = *reinterpret_cast<const uint32_t*>(&s_kv.v[dm + gid][k0 + 8 + tp * 2]);
                uint32_t va3 = *reinterpret_cast<const uint32_t*>(&s_kv.v[dm + gid + 8][k0 + 8 + tp * 2]);
                mma_m16n8k16_bf16_f32(acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3],
                                      va0, va1, va2, va3, pb0, pb1);
            }
        }
        __syncthreads();
    }

    // 5. Epilogue: reuse s_kv.o as float [8][256], normalize, inverse WHT-256, apply sigmoid gate.
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        int dm = pv_d0 + mt * 16;
        s_kv.o[h0][dm + gid]     = acc[mt][0];
        s_kv.o[h1][dm + gid]     = acc[mt][1];
        s_kv.o[h0][dm + gid + 8] = acc[mt][2];
        s_kv.o[h1][dm + gid + 8] = acc[mt][3];
    }
    if (!lane) {
        s_inv_l[warp * 2 + 0] = (l_run[0] > 0.0f) ? (1.0f / l_run[0]) : 0.0f;
        s_inv_l[warp * 2 + 1] = (l_run[1] > 0.0f) ? (1.0f / l_run[1]) : 0.0f;
    }
    __syncthreads();

#pragma unroll
    for (int u = 0; u < 2; ++u) {
        int h = warp * 2 + u;
        float inv_l = s_inv_l[h];
        float o[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) o[i] = s_kv.o[h][lane * 8 + i] * inv_l;
        if constexpr (KV_MODE >= 2) {
            cuda_engines::wht256_rademacher_warp(o, lane);
        }
        const __nv_bfloat16* gr = gate + q_base + static_cast<int64_t>(h) * 256;
        __nv_bfloat16* yr = out + q_base + static_cast<int64_t>(h) * 256;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float g = sigmoidf_fast(__bfloat162float(gr[lane * 8 + i]));
            yr[lane * 8 + i] = __float2bfloat16(o[i] * g);
        }
    }
}

void launch_qsa_sparse_gqa_bf16(
    const __nv_bfloat16* q, const __nv_bfloat16* gate,
    const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
    const int32_t* selected_indices, const int32_t* num_selected,
    int T, int max_sel_stride, __nv_bfloat16* out, cudaStream_t s,
    const int32_t* block_table, float* split_scratch) {
    if (T <= 0) return;
    if (split_scratch != nullptr && T <= 8) {
        constexpr int NS = 40;
        qsa_sparse_gqa_splitk_kernel<0, NS, true><<<dim3(ModelConfig::ATTN_KV_HEADS, NS, T), 256, 0, s>>>(
            q, k_cache, v_cache, nullptr, nullptr, selected_indices, num_selected,
            T, max_sel_stride, split_scratch, block_table);
        qsa_sparse_gqa_splitk_merge_kernel<0, NS, true><<<dim3(ModelConfig::ATTN_Q_HEADS, T), 256, 0, s>>>(
            split_scratch, gate, T, out);
        return;
    }
    if (T >= 32) {
        qsa_sparse_gqa_mma_kernel<0><<<dim3(ModelConfig::ATTN_KV_HEADS, T), 128, 0, s>>>(
            q, gate, k_cache, v_cache, nullptr, nullptr, selected_indices, num_selected,
            T, max_sel_stride, out, block_table);
        return;
    }
    constexpr int heads = 4;
    dim3 grid(ModelConfig::ATTN_Q_HEADS / heads, T);
    qsa_sparse_gqa_kernel<0, 8, heads><<<grid, 256, 0, s>>>(
        q, gate, k_cache, v_cache, nullptr, nullptr, selected_indices, num_selected,
        T, max_sel_stride, out, block_table);
}

void launch_qsa_sparse_gqa_kv8(
    const __nv_bfloat16* q, const __nv_bfloat16* gate,
    const int8_t* k_cache_i8, const int8_t* v_cache_i8,
    const uint16_t* k_scale, const uint16_t* v_scale,
    const int32_t* selected_indices, const int32_t* num_selected,
    int T, int max_sel_stride, __nv_bfloat16* out, cudaStream_t s,
    const int32_t* block_table, float* split_scratch) {
    if (T <= 0) return;
    if (split_scratch != nullptr && T <= 8) {
        constexpr int NS = 40;
        qsa_sparse_gqa_splitk_kernel<1, NS, true><<<dim3(ModelConfig::ATTN_KV_HEADS, NS, T), 256, 0, s>>>(
            q, k_cache_i8, v_cache_i8, k_scale, v_scale, selected_indices, num_selected,
            T, max_sel_stride, split_scratch, block_table);
        qsa_sparse_gqa_splitk_merge_kernel<1, NS, true><<<dim3(ModelConfig::ATTN_Q_HEADS, T), 256, 0, s>>>(
            split_scratch, gate, T, out);
        return;
    }
    if (T >= 32) {
        qsa_sparse_gqa_mma_kernel<1><<<dim3(ModelConfig::ATTN_KV_HEADS, T), 128, 0, s>>>(
            q, gate, k_cache_i8, v_cache_i8, k_scale, v_scale, selected_indices, num_selected,
            T, max_sel_stride, out, block_table);
        return;
    }
    constexpr int heads = 4;
    dim3 grid(ModelConfig::ATTN_Q_HEADS / heads, T);
    qsa_sparse_gqa_kernel<1, 8, heads><<<grid, 256, 0, s>>>(
        q, gate, k_cache_i8, v_cache_i8, k_scale, v_scale, selected_indices, num_selected,
        T, max_sel_stride, out, block_table);
}

void launch_qsa_sparse_gqa_wht4(
    const __nv_bfloat16* q, const __nv_bfloat16* gate,
    const uint8_t* k_cache, const uint8_t* v_cache,
    const uint16_t* k_scale, const uint16_t* v_scale,
    const int32_t* selected_indices, const int32_t* num_selected,
    int T, int max_sel_stride, __nv_bfloat16* out, cudaStream_t s,
    const int32_t* block_table, float* split_scratch, KvCacheMode mode) {
    auto launch = [&]<int M>() {
        if (T <= 0) return;
        if (split_scratch != nullptr && T <= 8) {
            constexpr int NS = 40;
            qsa_sparse_gqa_splitk_kernel<M, NS, true><<<dim3(ModelConfig::ATTN_KV_HEADS, NS, T), 256, 0, s>>>(
                q, k_cache, v_cache, k_scale, v_scale, selected_indices, num_selected,
                T, max_sel_stride, split_scratch, block_table);
            qsa_sparse_gqa_splitk_merge_kernel<M, NS, true><<<dim3(ModelConfig::ATTN_Q_HEADS, T), 256, 0, s>>>(
                split_scratch, gate, T, out);
            return;
        }
        if (T >= 32) {
            qsa_sparse_gqa_mma_kernel<M><<<dim3(ModelConfig::ATTN_KV_HEADS, T), 128, 0, s>>>(
                q, gate, k_cache, v_cache, k_scale, v_scale, selected_indices, num_selected,
                T, max_sel_stride, out, block_table);
            return;
        }
        constexpr int heads = 4;
        dim3 grid(ModelConfig::ATTN_Q_HEADS / heads, T);
        qsa_sparse_gqa_kernel<M, 8, heads><<<grid, 256, 0, s>>>(
            q, gate, k_cache, v_cache, k_scale, v_scale, selected_indices, num_selected,
            T, max_sel_stride, out, block_table);
    };
    if (mode == KvCacheMode::K8V4) launch.template operator()<3>();
    else if (mode == KvCacheMode::K8V5) launch.template operator()<4>();
    else launch.template operator()<2>();
}

// ============================================================================
// Sparse MoE (256 experts, top_k=8, norm_topk_prob=true, interm=512 + shared)
// ============================================================================

__global__ void moe_router_logits_kernel(
    const __nv_bfloat16* x, const uint16_t* W, float* logits, int hidden, int experts) {
    int t = blockIdx.y, e = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (e >= experts) return;
    const uint4* xt4 = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(t) * hidden);
    const uint4* we = reinterpret_cast<const uint4*>(W + static_cast<int64_t>(e) * hidden);
    float acc = 0.0f;
    for (int idx = lane; idx < (hidden >> 3); idx += 32) {
        uint4 xv = xt4[idx];
        uint4 wv = we[idx];
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float2 x0 = __bfloat1622float2(xp[0]), f0 = __bfloat1622float2(wp[0]);
        float2 x1 = __bfloat1622float2(xp[1]), f1 = __bfloat1622float2(wp[1]);
        float2 x2 = __bfloat1622float2(xp[2]), f2 = __bfloat1622float2(wp[2]);
        float2 x3 = __bfloat1622float2(xp[3]), f3 = __bfloat1622float2(wp[3]);
        acc += x0.x * f0.x + x0.y * f0.y
             + x1.x * f1.x + x1.y * f1.y
             + x2.x * f2.x + x2.y * f2.y
             + x3.x * f3.x + x3.y * f3.y;
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) logits[t * experts + e] = acc;
}

// Match the eight-warp reduction in hc_full_m1_coop_kernel for verification.
__global__ void moe_router_verify_logits_kernel(
    const __nv_bfloat16* x, const uint16_t* W, float* logits, int hidden, int experts) {
    int t = blockIdx.y, e = blockIdx.x;
    int lane = threadIdx.x & 31;
    if (e >= experts) return;
    const uint4* xt4 = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(t) * hidden);
    const uint4* we = reinterpret_cast<const uint4*>(W + static_cast<int64_t>(e) * hidden);
    float acc = 0.0f;
    for (int idx = threadIdx.x; idx < (hidden >> 3); idx += blockDim.x) {
        uint4 xv = xt4[idx];
        uint4 wv = we[idx];
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float2 x0 = __bfloat1622float2(xp[0]), f0 = __bfloat1622float2(wp[0]);
        float2 x1 = __bfloat1622float2(xp[1]), f1 = __bfloat1622float2(wp[1]);
        float2 x2 = __bfloat1622float2(xp[2]), f2 = __bfloat1622float2(wp[2]);
        float2 x3 = __bfloat1622float2(xp[3]), f3 = __bfloat1622float2(wp[3]);
        acc = fmaf(x0.x, f0.x, acc); acc = fmaf(x0.y, f0.y, acc);
        acc = fmaf(x1.x, f1.x, acc); acc = fmaf(x1.y, f1.y, acc);
        acc = fmaf(x2.x, f2.x, acc); acc = fmaf(x2.y, f2.y, acc);
        acc = fmaf(x3.x, f3.x, acc); acc = fmaf(x3.y, f3.y, acc);
    }
    __shared__ float sums[8];
    acc = warp_reduce_sum(acc);
    if (lane == 0) sums[threadIdx.x >> 5] = acc;
    __syncthreads();
    if (threadIdx.x < 32) {
        float total = warp_reduce_sum(lane < 8 ? sums[lane] : 0.0f);
        if (lane == 0) logits[t * experts + e] = total;
    }
}

__global__ void moe_router_topk8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint16_t* __restrict__ W_gate_bf16,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int T, int hidden, int num_experts, int top_k, const float* raw_logits) {
    // More warps shorten the serial expert loop without changing a dot product
    // reduction order. Top-k is parallel; normalization retains the original
    // FP32 summation order so existing quantized-model output stays identical.
    int t = blockIdx.x;
    if (t >= T) return;

    extern __shared__ float x_sh[];  // [hidden]
    const __nv_bfloat16* xt = x + static_cast<int64_t>(t) * hidden;
    for (int d = threadIdx.x; !raw_logits && d < hidden; d += blockDim.x) {
        x_sh[d] = __bfloat162float(xt[d]);
    }
    __syncthreads();

    __shared__ float logits[256];
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n_u4 = hidden >> 3;  // 8 BF16s per uint4
    for (int e = warp; !raw_logits && e < num_experts; e += blockDim.x / 32) {
        const uint4* we4 = reinterpret_cast<const uint4*>(W_gate_bf16 + static_cast<int64_t>(e) * hidden);
        float acc = 0.0f;
        for (int idx = lane; idx < n_u4; idx += 32) {
            uint4 wv = we4[idx];
            const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&wv);
            float2 f0 = __bfloat1622float2(p[0]);
            float2 f1 = __bfloat1622float2(p[1]);
            float2 f2 = __bfloat1622float2(p[2]);
            float2 f3 = __bfloat1622float2(p[3]);
            int d = idx << 3;
            acc += x_sh[d + 0] * f0.x + x_sh[d + 1] * f0.y
                 + x_sh[d + 2] * f1.x + x_sh[d + 3] * f1.y
                 + x_sh[d + 4] * f2.x + x_sh[d + 5] * f2.y
                 + x_sh[d + 6] * f3.x + x_sh[d + 7] * f3.y;
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) logits[e] = acc;
    }
    if (raw_logits && threadIdx.x < num_experts)
        logits[threadIdx.x] = raw_logits[t * num_experts + threadIdx.x];
    __syncthreads();

    __shared__ float best_values[32];
    __shared__ int best_indices[32];
    __shared__ float max_l, inv_sum;
    float my_l = (threadIdx.x < num_experts) ? logits[threadIdx.x] : -FLT_MAX;
    {
        float wm = my_l;
        for (int off = 16; off > 0; off >>= 1) wm = fmaxf(wm, __shfl_xor_sync(0xffffffffu, wm, off));
        if (lane == 0) best_values[warp] = wm;
        __syncthreads();
        if (warp == 0) {
            float bm = (lane < blockDim.x / 32) ? best_values[lane] : -FLT_MAX;
            for (int off = 16; off > 0; off >>= 1) bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, off));
            if (lane == 0) max_l = bm;
        }
    }
    __syncthreads();
    float my_exp = (threadIdx.x < num_experts) ? expf(my_l - max_l) : 0.0f;
    if (threadIdx.x < num_experts) logits[threadIdx.x] = my_exp;
    {
        float ws = warp_reduce_sum(my_exp);
        if (lane == 0) best_values[warp] = ws;
        __syncthreads();
        if (warp == 0) {
            float bs = (lane < blockDim.x / 32) ? best_values[lane] : 0.0f;
            bs = warp_reduce_sum(bs);
            if (lane == 0) inv_sum = 1.0f / bs;
        }
    }
    __syncthreads();
    float p = (threadIdx.x < num_experts) ? (my_exp * inv_sum) : -1.0f;
    float w_sum = 0.0f;
    int32_t* ids = topk_ids + t * top_k;
    float* wts = topk_weights + t * top_k;
    for (int k = 0; k < top_k; ++k) {
        float best_p = p;
        int best_e = threadIdx.x;
        for (int off = 16; off > 0; off >>= 1) {
            float other = __shfl_xor_sync(0xffffffffu, best_p, off);
            int idx = __shfl_xor_sync(0xffffffffu, best_e, off);
            if (other > best_p || (other == best_p && idx < best_e)) {
                best_p = other; best_e = idx;
            }
        }
        if (lane == 0) { best_values[warp] = best_p; best_indices[warp] = best_e; }
        __syncthreads();
        if (warp == 0) {
            best_p = lane < blockDim.x / 32 ? best_values[lane] : -1.0f;
            best_e = lane < blockDim.x / 32 ? best_indices[lane] : 256;
            for (int off = 16; off > 0; off >>= 1) {
                float other = __shfl_xor_sync(0xffffffffu, best_p, off);
                int idx = __shfl_xor_sync(0xffffffffu, best_e, off);
                if (other > best_p || (other == best_p && idx < best_e)) {
                    best_p = other; best_e = idx;
                }
            }
            if (lane == 0) { ids[k] = best_e; wts[k] = best_p; w_sum += best_p; }
        }
        __syncthreads();
        if (threadIdx.x == ids[k]) p = -1.0f;
    }
    if (threadIdx.x == 0) {
        float inv_w = (w_sum > 0.0f) ? (1.0f / w_sum) : 0.0f;
        for (int k = 0; k < top_k; ++k) wts[k] *= inv_w;
    }
}

// Prefill router, logits[T, experts] = X @ W^T. Four warps cover 32 tokens
// by 32 experts. Reuse the swizzled BF16 loads from the W8 input path.
__global__ void moe_router_logits_mma_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint16_t* __restrict__ W,
    float* __restrict__ logits,
    int T, int hidden, int num_experts) {
    const int m0 = blockIdx.y * 32, n0 = blockIdx.x * 32;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int wm = (warp / 2) * 16, wn = (warp % 2) * 16;
    const auto* a = x + int64_t(m0) * hidden;
    const auto* b = reinterpret_cast<const __nv_bfloat16*>(W) + int64_t(n0) * hidden;
    __shared__ uint4 tiles[3][64][8];
    auto preload = [&](int i) {
        w8_x_preload<32, 128>(tiles[i % 3], a + i * 64, T - m0, hidden);
        w8_x_preload<32, 128>(tiles[i % 3] + 32, b + i * 64, num_experts - n0, hidden);
        w8_commit();
    };

    float acc[2][4] = {};
    const int steps = hidden / 64;
    if (steps > 0) preload(0);
    if (steps > 1) preload(1);
#pragma unroll 1
    for (int i = 0; i < steps; ++i) {
        // Allow the next tile to stay in flight. The barrier also retires
        // every warp's reads of i-1 before we reuse that slot for i+2.
        if (i + 1 < steps) asm volatile("cp.async.wait_group 1;" ::: "memory");
        else w8_wait();
        __syncthreads();
        if (i + 2 < steps) preload(i + 2);

        // Two adjacent 16x8 MMAs retain the previous WMMA's K order.
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint4 av = w8_x_read(tiles[i % 3] + wm, k);
            uint4 bv = w8_x_read(tiles[i % 3] + 32 + wn, k);
            mma_m16n8k16_bf16_f32(acc[0][0], acc[0][1], acc[0][2], acc[0][3],
                                  av.x, av.y, av.z, av.w, bv.x, bv.z);
            mma_m16n8k16_bf16_f32(acc[1][0], acc[1][1], acc[1][2], acc[1][3],
                                  av.x, av.y, av.z, av.w, bv.y, bv.w);
        }
    }

#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int r = m0 + wm + lane / 4 + (j / 2) * 8;
            const int c = n0 + wn + i * 8 + lane % 4 * 2 + j % 2;
            if (r < T && c < num_experts) logits[int64_t(r) * num_experts + c] = acc[i][j];
        }
    }
}

// 1-warp (32-thread) register-only softmax + top-8 for num_experts == 256 (0 __syncthreads()!)
__global__ void moe_router_topk8_warp256_kernel(
    const float* __restrict__ raw_logits,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int T, int top_k) {
    int t = blockIdx.x;
    if (t >= T) return;
    int lane = threadIdx.x;  // 0..31
    const float* lr = raw_logits + t * 256;

    float v[8];
    float local_max = -FLT_MAX;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = lr[i * 32 + lane];
        local_max = fmaxf(local_max, v[i]);
    }
    float max_l = local_max;
    for (int off = 16; off > 0; off >>= 1) max_l = fmaxf(max_l, __shfl_xor_sync(0xffffffffu, max_l, off));

    float lane_ws = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = expf(v[i] - max_l);
        float ws = warp_reduce_sum(v[i]);
        if (lane == i) lane_ws = ws;
    }
    float inv_sum = 1.0f / warp_reduce_sum(lane_ws);
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= inv_sum;

    int32_t* ids = topk_ids + t * top_k;
    float* wts = topk_weights + t * top_k;
    float w_sum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        float best_p = -1.0f;
        int best_e = 256;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int e = i * 32 + lane;
            if (v[i] > best_p || (v[i] == best_p && e < best_e)) {
                best_p = v[i];
                best_e = e;
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            float op = __shfl_xor_sync(0xffffffffu, best_p, off);
            int oe = __shfl_xor_sync(0xffffffffu, best_e, off);
            if (op > best_p || (op == best_p && oe < best_e)) {
                best_p = op;
                best_e = oe;
            }
        }
        if (lane == 0) {
            ids[k] = best_e;
            wts[k] = best_p;
            w_sum += best_p;
        }
        if ((best_e & 31) == lane) {
            int slot = best_e >> 5;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (i == slot) v[i] = -1.0f;
            }
        }
    }
    if (lane == 0) {
        float inv_w = (w_sum > 0.0f) ? (1.0f / w_sum) : 0.0f;
        for (int k = 0; k < top_k; ++k) wts[k] *= inv_w;
    }
}

__global__ void __launch_bounds__(64, 16) moe_router_fused_m1_256_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint16_t* __restrict__ W,
    float* __restrict__ raw_logits,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int32_t* __restrict__ done_counter,
    int hidden, int top_k) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int e = blockIdx.x * 2 + warp;
    if (e < 256) {
        const uint4* xt4 = reinterpret_cast<const uint4*>(x);
        const uint4* we = reinterpret_cast<const uint4*>(W + static_cast<int64_t>(e) * hidden);
        float acc = 0.0f;
        for (int idx = lane; idx < (hidden >> 3); idx += 32) {
            uint4 xv = __ldg(&xt4[idx]);
            uint4 wv = __ldcs(&we[idx]);
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
            const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
            float2 x0 = __bfloat1622float2(xp[0]), f0 = __bfloat1622float2(wp[0]);
            float2 x1 = __bfloat1622float2(xp[1]), f1 = __bfloat1622float2(wp[1]);
            float2 x2 = __bfloat1622float2(xp[2]), f2 = __bfloat1622float2(wp[2]);
            float2 x3 = __bfloat1622float2(xp[3]), f3 = __bfloat1622float2(wp[3]);
            acc = fmaf(x0.x, f0.x, acc); acc = fmaf(x0.y, f0.y, acc);
            acc = fmaf(x1.x, f1.x, acc); acc = fmaf(x1.y, f1.y, acc);
            acc = fmaf(x2.x, f2.x, acc); acc = fmaf(x2.y, f2.y, acc);
            acc = fmaf(x3.x, f3.x, acc); acc = fmaf(x3.y, f3.y, acc);
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) {
            raw_logits[e] = acc;
        }
    }
    __syncthreads();
    __shared__ int is_last;
    if (threadIdx.x == 0) {
        __threadfence();
        is_last = (atomicAdd(done_counter, 1) == static_cast<int>(gridDim.x) - 1) ? 1 : 0;
    }
    __syncthreads();
    if (!is_last || warp != 0) return;

    if (lane == 0) *done_counter = 0;
    const volatile float* lr = raw_logits;
    float v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = lr[i * 32 + lane];

    // Softmax is monotonic and its partition function Z cancels in top-k renormalization:
    // select top-k raw logits directly, then evaluate only top_k expf() values.
    float max_top = -FLT_MAX;
    float w_sum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        float best_l = -FLT_MAX;
        int best_e = 256;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int idx_e = i * 32 + lane;
            if (v[i] > best_l || (v[i] == best_l && idx_e < best_e)) {
                best_l = v[i];
                best_e = idx_e;
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            float ol = __shfl_xor_sync(0xffffffffu, best_l, off);
            int oe = __shfl_xor_sync(0xffffffffu, best_e, off);
            if (ol > best_l || (ol == best_l && oe < best_e)) {
                best_l = ol;
                best_e = oe;
            }
        }
        if (lane == 0) {
            if (k == 0) max_top = best_l;
            float w = __expf(best_l - max_top);
            topk_ids[k] = best_e;
            topk_weights[k] = w;
            w_sum += w;
        }
        if ((best_e & 31) == lane) {
            int slot = best_e >> 5;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (i == slot) v[i] = -FLT_MAX;
            }
        }
    }
    if (lane == 0 && w_sum > 0.0f) {
        float inv_w = 1.0f / w_sum;
        for (int k = 0; k < top_k; ++k) topk_weights[k] *= inv_w;
    }
}

void launch_moe_router_topk8(
    const __nv_bfloat16* x, const uint16_t* W_gate_bf16,
    int32_t* topk_ids, float* topk_weights,
    int T, int hidden, int num_experts, int top_k, cudaStream_t s,
    float* logits_scratch, int32_t* done_counter, bool match_decode) {
    if (T <= 0) return;
    if (!match_decode && logits_scratch && done_counter && T == 1 && num_experts == 256) {
        moe_router_fused_m1_256_kernel<<<128, 64, 0, s>>>(
            x, W_gate_bf16, logits_scratch, topk_ids, topk_weights, done_counter, hidden, top_k);
        return;
    }
    if (logits_scratch && T <= 8) {
        if (match_decode && num_experts == 256) {
            moe_router_verify_logits_kernel<<<dim3(num_experts, T), 256, 0, s>>>(
                x, W_gate_bf16, logits_scratch, hidden, num_experts);
            moe_router_verify_topk_kernel<<<T, 32, 0, s>>>(logits_scratch, topk_ids, topk_weights, top_k);
            return;
        }
        moe_router_logits_kernel<<<dim3((num_experts + 1) / 2, T), 64, 0, s>>>(
            x, W_gate_bf16, logits_scratch, hidden, num_experts);
        if (num_experts == 256) {
            moe_router_topk8_warp256_kernel<<<T, 32, 0, s>>>(logits_scratch, topk_ids, topk_weights, T, top_k);
        } else {
            moe_router_topk8_kernel<<<T, 256, 0, s>>>(
                x, W_gate_bf16, topk_ids, topk_weights, T, hidden, num_experts, top_k, logits_scratch);
        }
        return;
    }
    if (logits_scratch && T >= 128 && (hidden & 63) == 0) {
        moe_router_logits_mma_kernel<<<dim3((num_experts + 31) / 32, (T + 31) / 32), 128, 0, s>>>(
            x, W_gate_bf16, logits_scratch, T, hidden, num_experts);
        if (num_experts == 256) {
            moe_router_topk8_warp256_kernel<<<T, 32, 0, s>>>(logits_scratch, topk_ids, topk_weights, T, top_k);
        } else {
            moe_router_topk8_kernel<<<T, 256, 0, s>>>(
                x, W_gate_bf16, topk_ids, topk_weights, T, hidden, num_experts, top_k, logits_scratch);
        }
        return;
    }
    moe_router_topk8_kernel<<<T, 1024, static_cast<size_t>(hidden) * sizeof(float), s>>>(
        x, W_gate_bf16, topk_ids, topk_weights, T, hidden, num_experts, top_k, nullptr);
}

// MoE W4A16 Stage 1: gate_up_proj + SwiGLU for each (t, k) -> d_interm_buf[t, k, interm]
__global__ void moe_gate_up_swiglu_w4a16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ topk_ids,
    const uint32_t* __restrict__ gate_up_packed,
    const uint16_t* __restrict__ gate_up_scale,
    __nv_bfloat16* __restrict__ interm_buf,
    int T, int hidden, int interm, int top_k) {
    // 4 warps/block -> 4 output dims d of interm per block; grid.y = T * top_k
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int d = blockIdx.x * 4 + warp;
    int tk = blockIdx.y;
    if (d >= interm || tk >= T * top_k) return;

    int t = tk / top_k;
    int e = topk_ids[tk];

    const __nv_bfloat16* xt = x + static_cast<int64_t>(t) * hidden;
    int words_per_row = hidden >> 3;
    int scales_per_row = hidden >> 7;
    int64_t expert_p_base = static_cast<int64_t>(e) * (2 * interm) * words_per_row;
    int64_t expert_s_base = static_cast<int64_t>(e) * (2 * interm) * scales_per_row;

    const uint4* wp_g4 = reinterpret_cast<const uint4*>(gate_up_packed + expert_p_base + static_cast<int64_t>(d) * words_per_row);
    const uint16_t* ws_g = gate_up_scale  + expert_s_base + static_cast<int64_t>(d) * scales_per_row;
    const uint4* wp_u4 = reinterpret_cast<const uint4*>(gate_up_packed + expert_p_base + static_cast<int64_t>(interm + d) * words_per_row);
    const uint16_t* ws_u = gate_up_scale  + expert_s_base + static_cast<int64_t>(interm + d) * scales_per_row;

    const uint4* xt4 = reinterpret_cast<const uint4*>(xt);
    int n_u4 = hidden >> 5;
    float acc_g = 0.0f, acc_u = 0.0f;
    for (int idx = lane; idx < n_u4; idx += 32) {
        int wbase = idx << 2;
        uint4 x0 = xt4[wbase + 0], x1 = xt4[wbase + 1], x2 = xt4[wbase + 2], x3 = xt4[wbase + 3];
        uint4 pg = wp_g4[idx];
        uint4 pu = wp_u4[idx];
        float sg = f16_to_f32(ws_g[idx >> 2]);
        float su = f16_to_f32(ws_u[idx >> 2]);
        acc_g += (dot8_bf16_u4_q4(x0, pg.x) + dot8_bf16_u4_q4(x1, pg.y)
                + dot8_bf16_u4_q4(x2, pg.z) + dot8_bf16_u4_q4(x3, pg.w)) * sg;
        acc_u += (dot8_bf16_u4_q4(x0, pu.x) + dot8_bf16_u4_q4(x1, pu.y)
                + dot8_bf16_u4_q4(x2, pu.z) + dot8_bf16_u4_q4(x3, pu.w)) * su;
    }
    acc_g = warp_reduce_sum(acc_g);
    acc_u = warp_reduce_sum(acc_u);
    if (lane == 0) {
        interm_buf[static_cast<int64_t>(tk) * interm + d] = __float2bfloat16(siluf_fast(acc_g) * acc_u);
    }
}

// MoE W4A16 Stage 2: down_proj weighted sum across k=0..top_k-1 -> out[t, hidden]
__global__ void moe_down_weighted_w4a16_kernel(
    const __nv_bfloat16* __restrict__ interm_buf,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const uint32_t* __restrict__ down_packed,
    const uint16_t* __restrict__ down_scale,
    __nv_bfloat16* __restrict__ out,
    int T, int hidden, int interm, int top_k) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 4 + warp;
    int t = blockIdx.y;
    if (n >= hidden || t >= T) return;

    int words_per_row = interm >> 3;
    int scales_per_row = interm >> 7;
    int n_u4 = interm >> 5;  // 16 for interm=512 -> lanes 0..15 do 1 uint4 each!
    float total = 0.0f;

    for (int k = 0; k < top_k; ++k) {
        int tk = t * top_k + k;
        int e = topk_ids[tk];
        float wt = topk_weights[tk];
        const uint4* ik4 = reinterpret_cast<const uint4*>(interm_buf + static_cast<int64_t>(tk) * interm);
        const uint4* wp4 = reinterpret_cast<const uint4*>(down_packed + (static_cast<int64_t>(e) * hidden + n) * words_per_row);
        const uint16_t* ws = down_scale + (static_cast<int64_t>(e) * hidden + n) * scales_per_row;

        float acc = 0.0f;
        for (int idx = lane; idx < n_u4; idx += 32) {
            int wbase = idx << 2;
            uint4 pw = wp4[idx];
            float sc = f16_to_f32(ws[idx >> 2]);
            acc += (dot8_bf16_u4_q4(ik4[wbase + 0], pw.x) + dot8_bf16_u4_q4(ik4[wbase + 1], pw.y)
                  + dot8_bf16_u4_q4(ik4[wbase + 2], pw.z) + dot8_bf16_u4_q4(ik4[wbase + 3], pw.w)) * sc;
        }
        acc = warp_reduce_sum(acc);
        total += wt * acc;
    }
    if (lane == 0) {
        out[static_cast<int64_t>(t) * hidden + n] = __float2bfloat16(total);
    }
}

// Half-warp MoE W4A16 Stage 2 for interm<=512 (16 threads/row -> 0 idle lanes for interm=512)
__global__ void moe_down_weighted_w4a16_shortk_kernel(
    const __nv_bfloat16* __restrict__ interm_buf,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const uint32_t* __restrict__ down_packed,
    const uint16_t* __restrict__ down_scale,
    __nv_bfloat16* __restrict__ out,
    int T, int hidden, int interm, int top_k) {
    int hw = threadIdx.x >> 4;
    int hlane = threadIdx.x & 15;
    int n = blockIdx.x * 8 + hw;
    int t = blockIdx.y;
    if (n >= hidden || t >= T) return;

    int words_per_row = interm >> 3;
    int scales_per_row = interm >> 7;
    int n_u4 = interm >> 5;
    float total = 0.0f;

    for (int k = 0; k < top_k; ++k) {
        int tk = t * top_k + k;
        int e = topk_ids[tk];
        float wt = topk_weights[tk];
        float acc = 0.0f;
        if (hlane < n_u4) {
            const uint4* ik4 = reinterpret_cast<const uint4*>(interm_buf + static_cast<int64_t>(tk) * interm);
            const uint4* wp4 = reinterpret_cast<const uint4*>(down_packed + (static_cast<int64_t>(e) * hidden + n) * words_per_row);
            const uint16_t* ws = down_scale + (static_cast<int64_t>(e) * hidden + n) * scales_per_row;
            int wbase = hlane << 2;
            uint4 pw = wp4[hlane];
            float sc = f16_to_f32(ws[hlane >> 2]);
            acc = (dot8_bf16_u4_q4(ik4[wbase + 0], pw.x) + dot8_bf16_u4_q4(ik4[wbase + 1], pw.y)
                 + dot8_bf16_u4_q4(ik4[wbase + 2], pw.z) + dot8_bf16_u4_q4(ik4[wbase + 3], pw.w)) * sc;
        }
        acc = half_warp_reduce_sum(acc);
        total += wt * acc;
    }
    if (hlane == 0) {
        out[static_cast<int64_t>(t) * hidden + n] = __float2bfloat16(total);
    }
}

// GPU counting sort: groups `N = T * top_k` token-expert assignments by expert ID [0..num_experts-1].
__global__ void moe_group_tokens_by_expert_kernel(
    const int32_t* __restrict__ topk_ids,
    int N, int num_experts,
    int32_t* __restrict__ exp_offsets,
    int32_t* __restrict__ sorted_tk) {
    __shared__ int32_t s_cnt[256];
    __shared__ int32_t s_off[257];
    __shared__ int32_t s_cur[256];
    int tid = threadIdx.x;
    if (tid < 256) s_cnt[tid] = 0;
    __syncthreads();

    for (int i = tid; i < N; i += blockDim.x) {
        int e = topk_ids[i];
        if (e >= 0 && e < num_experts) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int sum = 0;
        for (int e = 0; e < num_experts; ++e) {
            s_off[e] = sum;
            s_cur[e] = sum;
            sum += s_cnt[e];
        }
        s_off[num_experts] = sum;
    }
    __syncthreads();

    // A 256-expert layer needs 257 offsets, including the final end.
    for (int i = tid; i <= num_experts; i += blockDim.x) exp_offsets[i] = s_off[i];
    for (int i = tid; i < N; i += blockDim.x) {
        int e = topk_ids[i];
        if (e >= 0 && e < num_experts) {
            int pos = atomicAdd(&s_cur[e], 1);
            sorted_tk[pos] = i;
        }
    }
}

// Native 2048x512 projections. Short prompts share each unpack over two
// routes. For long chunks keep both packed halves resident and amortize
// each unpack over three routes without changing either dot product.
template<int Routes>
__global__ void moe_gate_up_routes_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ offsets, const int32_t* __restrict__ indices,
    const uint32_t* __restrict__ weights, const uint16_t* __restrict__ scales,
    __nv_bfloat16* __restrict__ out) {
    constexpr int hidden = 2048, interm = 512, top_k = 8;
    constexpr int packs = hidden / 32, groups = hidden / 128;
    int e = blockIdx.y;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    int begin = offsets[e], end = offsets[e + 1];
    if (begin == end) return;
    int r = e * (2 * interm) + row;
    const uint4* packed = reinterpret_cast<const uint4*>(weights) + r * packs + lane;
    scales += r * groups + lane / 4;
    struct Slice {
        uint4 gate, up;
        float sg, su;
    };
    auto load = [&](int i) -> Slice {
        return {packed[i], packed[interm * packs + i],
                f16_to_f32(scales[i / 4]), f16_to_f32(scales[interm * groups + i / 4])};
    };
    static_assert(packs == 64 && (Routes == 2 || Routes == 3));
    Slice first, second;
    if constexpr (Routes == 3) {
        first = load(0);
        second = load(32);
    }
    for (int pos = begin; pos < end; pos += Routes) {
        // A uniform clamped gather also covers ragged groups and keeps
        // register pressure lower than peeling off the first route on SM86.
        int tk[Routes];
#pragma unroll
        for (int t = 0; t < Routes; ++t) tk[t] = indices[min(pos + t, end - 1)];
        float gate[Routes] = {}, up[Routes] = {};
        // Unrolling both halves at once keeps 128 dequantized values live.
#pragma unroll 1
        for (int p = 0; p < 2; ++p) {
            int i = lane + p * 32;
            Slice slice;
            if constexpr (Routes == 3) slice = p ? second : first;
            else slice = load(p * 32);
            uint4 pg = slice.gate, pu = slice.up;
            uint32_t wg[] = {pg.x, pg.y, pg.z, pg.w};
            uint32_t wu[] = {pu.x, pu.y, pu.z, pu.w};
            float gs[Routes] = {}, us[Routes] = {};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                Deq8 g = dequant_q4_u32(wg[j]), u = dequant_q4_u32(wu[j]);
#pragma unroll
                for (int t = 0; t < Routes; ++t) {
                    uint4 a = reinterpret_cast<const uint4*>(x)[(tk[t] / top_k) * (hidden / 8) + i * 4 + j];
                    gs[t] += dot8_bf16_u4_pre(a, g);
                    us[t] += dot8_bf16_u4_pre(a, u);
                }
            }
#pragma unroll
            for (int t = 0; t < Routes; ++t) {
                gate[t] += gs[t] * slice.sg;
                up[t] += us[t] * slice.su;
            }
        }
#pragma unroll
        for (int t = 0; t < Routes; ++t) {
            float g = warp_reduce_sum(gate[t]), u = warp_reduce_sum(up[t]);
            if (lane == 0 && pos + t < end)
                out[tk[t] * interm + row] = __float2bfloat16(siluf_fast(g) * u);
        }
    }
}

// Grouped MoE Stage 1 (prefill): loads each active expert's gate_up weights ONCE per 8 routed tokens!
__global__ void moe_grouped_gate_up_swiglu_w4a16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ sorted_tk,
    const uint32_t* __restrict__ gate_up_packed,
    const uint16_t* __restrict__ gate_up_scale,
    __nv_bfloat16* __restrict__ interm_buf,
    int hidden, int interm, int top_k) {
    int e = blockIdx.y;
    int start = exp_offsets[e];
    int end = exp_offsets[e + 1];
    if (start >= end) return;

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int d = blockIdx.x * 4 + warp;
    if (d >= interm) return;

    int words_per_row = hidden >> 3;
    int scales_per_row = hidden >> 7;
    int64_t expert_p_base = static_cast<int64_t>(e) * (2 * interm) * words_per_row;
    int64_t expert_s_base = static_cast<int64_t>(e) * (2 * interm) * scales_per_row;

    const uint4* wp_g4 = reinterpret_cast<const uint4*>(gate_up_packed + expert_p_base + static_cast<int64_t>(d) * words_per_row);
    const uint16_t* ws_g = gate_up_scale + expert_s_base + static_cast<int64_t>(d) * scales_per_row;
    const uint4* wp_u4 = reinterpret_cast<const uint4*>(gate_up_packed + expert_p_base + static_cast<int64_t>(interm + d) * words_per_row);
    const uint16_t* ws_u = gate_up_scale + expert_s_base + static_cast<int64_t>(interm + d) * scales_per_row;

    int n_u4 = hidden >> 5;
    for (int pos = start; pos < end; pos += 8) {
        int cnt = (end - pos < 8) ? (end - pos) : 8;
        int tk0 = sorted_tk[pos + 0], t0 = tk0 / top_k;
        int tk1 = (1 < cnt) ? sorted_tk[pos + 1] : tk0, t1 = tk1 / top_k;
        int tk2 = (2 < cnt) ? sorted_tk[pos + 2] : tk0, t2 = tk2 / top_k;
        int tk3 = (3 < cnt) ? sorted_tk[pos + 3] : tk0, t3 = tk3 / top_k;
        int tk4 = (4 < cnt) ? sorted_tk[pos + 4] : tk0, t4 = tk4 / top_k;
        int tk5 = (5 < cnt) ? sorted_tk[pos + 5] : tk0, t5 = tk5 / top_k;
        int tk6 = (6 < cnt) ? sorted_tk[pos + 6] : tk0, t6 = tk6 / top_k;
        int tk7 = (7 < cnt) ? sorted_tk[pos + 7] : tk0, t7 = tk7 / top_k;

        const uint4* x_base0 = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(t0) * hidden);
        const uint4* x_base1 = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(t1) * hidden);
        const uint4* x_base2 = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(t2) * hidden);
        const uint4* x_base3 = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(t3) * hidden);
        const uint4* x_base4 = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(t4) * hidden);
        const uint4* x_base5 = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(t5) * hidden);
        const uint4* x_base6 = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(t6) * hidden);
        const uint4* x_base7 = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(t7) * hidden);

        float ag0 = 0, ag1 = 0, ag2 = 0, ag3 = 0, ag4 = 0, ag5 = 0, ag6 = 0, ag7 = 0;
        float au0 = 0, au1 = 0, au2 = 0, au3 = 0, au4 = 0, au5 = 0, au6 = 0, au7 = 0;

        for (int idx = lane; idx < n_u4; idx += 32) {
            uint4 pg = wp_g4[idx];
            uint4 pu = wp_u4[idx];
            float sg = f16_to_f32(ws_g[idx >> 2]);
            float su = f16_to_f32(ws_u[idx >> 2]);
            int wb = idx << 2;

            auto accum_one = [&](const uint4* xb, float& ag, float& au) {
                uint4 x0 = xb[wb + 0], x1 = xb[wb + 1], x2 = xb[wb + 2], x3 = xb[wb + 3];
                ag += (dot8_bf16_u4_q4(x0, pg.x) + dot8_bf16_u4_q4(x1, pg.y)
                     + dot8_bf16_u4_q4(x2, pg.z) + dot8_bf16_u4_q4(x3, pg.w)) * sg;
                au += (dot8_bf16_u4_q4(x0, pu.x) + dot8_bf16_u4_q4(x1, pu.y)
                     + dot8_bf16_u4_q4(x2, pu.z) + dot8_bf16_u4_q4(x3, pu.w)) * su;
            };
            accum_one(x_base0, ag0, au0);
            if (cnt > 1) accum_one(x_base1, ag1, au1);
            if (cnt > 2) accum_one(x_base2, ag2, au2);
            if (cnt > 3) accum_one(x_base3, ag3, au3);
            if (cnt > 4) accum_one(x_base4, ag4, au4);
            if (cnt > 5) accum_one(x_base5, ag5, au5);
            if (cnt > 6) accum_one(x_base6, ag6, au6);
            if (cnt > 7) accum_one(x_base7, ag7, au7);
        }

        auto finish_one = [&](int tk, float ag, float au) {
            float g = warp_reduce_sum(ag);
            float u = warp_reduce_sum(au);
            if (lane == 0) {
                interm_buf[static_cast<int64_t>(tk) * interm + d] = __float2bfloat16(siluf_fast(g) * u);
            }
        };
        finish_one(tk0, ag0, au0);
        if (cnt > 1) finish_one(tk1, ag1, au1);
        if (cnt > 2) finish_one(tk2, ag2, au2);
        if (cnt > 3) finish_one(tk3, ag3, au3);
        if (cnt > 4) finish_one(tk4, ag4, au4);
        if (cnt > 5) finish_one(tk5, ag5, au5);
        if (cnt > 6) finish_one(tk6, ag6, au6);
        if (cnt > 7) finish_one(tk7, ag7, au7);
    }
}

// Grouped MoE Stage 2 (prefill, interm<=512): loads each active expert's down weight row ONCE
// into registers across ALL tokens routed to that expert, writing deterministic conflict-free partials!
__global__ void moe_grouped_down_w4a16_shortk_kernel(
    const __nv_bfloat16* __restrict__ interm_buf,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ sorted_tk,
    const float* __restrict__ topk_weights,
    const uint32_t* __restrict__ down_packed,
    const uint16_t* __restrict__ down_scale,
    float* __restrict__ down_partial,
    int hidden, int interm) {
    int e = blockIdx.y;
    int start = exp_offsets[e];
    int end = exp_offsets[e + 1];
    if (start >= end) return;

    int hw = threadIdx.x >> 4;
    int hlane = threadIdx.x & 15;
    int n = blockIdx.x * 8 + hw;
    if (n >= hidden) return;

    int words_per_row = interm >> 3;
    int scales_per_row = interm >> 7;
    int n_u4 = interm >> 5;

    uint4 pw = make_uint4(0, 0, 0, 0);
    float sc = 0.0f;
    if (hlane < n_u4) {
        const uint4* wp4 = reinterpret_cast<const uint4*>(down_packed + (static_cast<int64_t>(e) * hidden + n) * words_per_row);
        const uint16_t* ws = down_scale + (static_cast<int64_t>(e) * hidden + n) * scales_per_row;
        pw = wp4[hlane];
        sc = f16_to_f32(ws[hlane >> 2]);
    }
    int wbase = hlane << 2;

    for (int pos = start; pos < end; ++pos) {
        int tk = sorted_tk[pos];
        float wt = topk_weights[tk];
        float acc = 0.0f;
        if (hlane < n_u4) {
            const uint4* ik4 = reinterpret_cast<const uint4*>(interm_buf + static_cast<int64_t>(tk) * interm);
            acc = (dot8_bf16_u4_q4(ik4[wbase + 0], pw.x) + dot8_bf16_u4_q4(ik4[wbase + 1], pw.y)
                 + dot8_bf16_u4_q4(ik4[wbase + 2], pw.z) + dot8_bf16_u4_q4(ik4[wbase + 3], pw.w)) * sc;
        }
        acc = half_warp_reduce_sum(acc);
        if (hlane == 0) {
            down_partial[static_cast<int64_t>(tk) * hidden + n] = wt * acc;
        }
    }
}

__global__ void moe_reduce_topk_partial_kernel(
    const float* __restrict__ down_partial,
    __nv_bfloat16* __restrict__ out,
    int T, int hidden, int top_k) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (n >= hidden || t >= T) return;
    const float* base = down_partial + static_cast<int64_t>(t) * top_k * hidden + n;
    float sum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        sum += base[static_cast<int64_t>(k) * hidden];
    }
    out[static_cast<int64_t>(t) * hidden + n] = __float2bfloat16(sum);
}

// A group of four lanes reads 128 weights, one 16-byte vector per lane.
// Each lane extracts its two nibbles from every broadcast word. Moving them
// to the low mantissa bits of BF16 gives (128 + q) - 136 = q - 8 exactly.
__device__ __forceinline__ uint32_t moe_q4_pair(uint32_t word, unsigned selector) {
    uint32_t raw = (__byte_perm(word, word >> 4, selector) & 0x000f000fu) | 0x43004300u;
    auto q = __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&raw), __float2bfloat162_rn(136.0f));
    return *reinterpret_cast<const uint32_t*>(&q);
}

// The 8 extra BF16 elements rotate each row across four more banks. One
// ldmatrix.x2 supplies the warp with an 8-token by 16-channel operand.
constexpr int MOE_STRIDE = 128 + 8;
template<int Tiles>
__device__ __forceinline__ void moe_group_mma(
    const uint32_t* w0, const uint32_t* w1, const uint16_t* scale0, const uint16_t* scale1,
    const __nv_bfloat16 x[][MOE_STRIDE], int group, int active, float (&acc)[Tiles][4]) {
    const int lane = threadIdx.x % 32, part = lane % 4;
    const unsigned selector = 0x0400u + part * 0x0101u;
    const float sc0 = f16_to_f32(__ldg(scale0 + group));
    const float sc1 = f16_to_f32(__ldg(scale1 + group));
    const uint4 p0 = __ldg(reinterpret_cast<const uint4*>(w0) + group * 4 + part);
    const uint4 p1 = __ldg(reinterpret_cast<const uint4*>(w1) + group * 4 + part);
    float tmp[Tiles][4] = {};
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        const uint32_t a0 = moe_q4_pair(__shfl_sync(~0u, (ks & 1) ? p0.z : p0.x, ks / 2, 4), selector);
        const uint32_t a1 = moe_q4_pair(__shfl_sync(~0u, (ks & 1) ? p1.z : p1.x, ks / 2, 4), selector);
        const uint32_t a2 = moe_q4_pair(__shfl_sync(~0u, (ks & 1) ? p0.w : p0.y, ks / 2, 4), selector);
        const uint32_t a3 = moe_q4_pair(__shfl_sync(~0u, (ks & 1) ? p1.w : p1.y, ks / 2, 4), selector);
#pragma unroll
        for (int mt = 0; mt < Tiles; ++mt) {
            if (mt < active) {
                const auto* row = &x[mt * 8 + (lane & 7)][ks * 16 + (lane & 8)];
                uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(row)), b0, b1;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                             : "=r"(b0), "=r"(b1) : "r"(addr));
                mma_m16n8k16_bf16_f32(tmp[mt][0], tmp[mt][1], tmp[mt][2], tmp[mt][3],
                                      a0, a1, a2, a3, b0, b1);
            }
        }
    }
    // Apply the scale once per completed group in the original FP32 order.
#pragma unroll
    for (int mt = 0; mt < Tiles; ++mt) {
        if (mt < active) {
            acc[mt][0] = fmaf(tmp[mt][0], sc0, acc[mt][0]);
            acc[mt][1] = fmaf(tmp[mt][1], sc0, acc[mt][1]);
            acc[mt][2] = fmaf(tmp[mt][2], sc1, acc[mt][2]);
            acc[mt][3] = fmaf(tmp[mt][3], sc1, acc[mt][3]);
        }
    }
}

// Every expert gets its first tile. Extra slots correspond to global
// multiples of 32 strictly inside the sorted array. Fall back to the
// original one-CTA-per-expert loop if an oversized grid would overflow Y.
static int moe_prefill_slots(int experts, int routes) {
    const int extra = routes > 0 ? (routes - 1) / 32 : 0;
    return extra <= 65535 - experts ? experts + extra : experts;
}

// One CTA handles 32 tokens x 64 channels (four 16-channel warps).
__global__ void __launch_bounds__(128, 4) moe_grouped_gate_up_mma_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ sorted_tk,
    const uint32_t* __restrict__ gate_up_packed,
    const uint16_t* __restrict__ gate_up_scale,
    __nv_bfloat16* __restrict__ interm_buf,
    int hidden, int interm, int top_k, int experts) {
    constexpr int BM = 32, BN = 64;
    int e = blockIdx.y;
    int boundary = 0;
    if (e >= experts) {
        boundary = (e - experts + 1) * BM;
        if (boundary >= exp_offsets[experts]) return;
        // Last expert beginning STRICTLY before this boundary. If the
        // boundary is exactly the end of a run, this CTA does no work.
        int lo = 0, hi = experts;
        while (lo + 1 < hi) {
            const int mid = (lo + hi) / 2;
            if (exp_offsets[mid] < boundary) lo = mid;
            else hi = mid;
        }
        e = lo;
    }
    int start = exp_offsets[e];
    int end = exp_offsets[e + 1];
    // For each nonfirst tile [m, m+32), exactly one global boundary
    // lies in (m-32, m]. Round it up relative to the expert's start.
    if (boundary) start += ((boundary - start + BM - 1) / BM) * BM;
    if (start >= end) return;
    if (int(gridDim.y) > experts && end - start > BM) end = start + BM;
    const int d0 = blockIdx.x * BN;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;  // 0..7
    const int tp = lane & 3;    // 0..3

    const int row0 = d0 + warp * 16 + gid;
    const int row1 = row0 + 8;
    const int words_per_row = hidden >> 3;
    const int groups_per_row = hidden >> 7;
    const int64_t exp_p = static_cast<int64_t>(e) * (2 * interm) * words_per_row;
    const int64_t exp_s = static_cast<int64_t>(e) * (2 * interm) * groups_per_row;

    const uint32_t* wg0 = gate_up_packed + exp_p + static_cast<int64_t>(row0) * words_per_row;
    const uint32_t* wg1 = gate_up_packed + exp_p + static_cast<int64_t>(row1) * words_per_row;
    const uint16_t* sg0 = gate_up_scale  + exp_s + static_cast<int64_t>(row0) * groups_per_row;
    const uint16_t* sg1 = gate_up_scale  + exp_s + static_cast<int64_t>(row1) * groups_per_row;

    const uint32_t* wu0 = gate_up_packed + exp_p + static_cast<int64_t>(interm + row0) * words_per_row;
    const uint32_t* wu1 = gate_up_packed + exp_p + static_cast<int64_t>(interm + row1) * words_per_row;
    const uint16_t* su0 = gate_up_scale  + exp_s + static_cast<int64_t>(interm + row0) * groups_per_row;
    const uint16_t* su1 = gate_up_scale  + exp_s + static_cast<int64_t>(interm + row1) * groups_per_row;

    alignas(16) __shared__ __nv_bfloat16 s_X[BM][MOE_STRIDE];
    __shared__ int s_tk[BM];
    __shared__ int s_t[BM];

    for (int m0 = start; m0 < end; m0 += BM) {
        const int cnt = (end - m0 < BM) ? (end - m0) : BM;
        const int n_mt = (cnt + 7) >> 3;  // 1..4
        if (tid < BM) {
            if (tid < cnt) {
                int tk = sorted_tk[m0 + tid];
                s_tk[tid] = tk;
                s_t[tid] = tk / top_k;
            } else {
                s_tk[tid] = 0;
                s_t[tid] = 0;
            }
        }
        __syncthreads();

        float acc_g[4][4] = {};
        float acc_u[4][4] = {};

        for (int g = 0; g < groups_per_row; ++g) {
            const int k0 = g * 128;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                int idx = tid + i * 128;
                int r = idx >> 4;
                int c8 = (idx & 15) * 8;
                uint4 v = (r < cnt)
                    ? *reinterpret_cast<const uint4*>(x + static_cast<int64_t>(s_t[r]) * hidden + k0 + c8)
                    : make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&s_X[r][c8]) = v;
            }
            __syncthreads();

            // Dispatch once per group so both projections have a fixed tile
            // count throughout their eight unrolled K steps.
            auto project = [&](int tiles) {
                moe_group_mma(wg0, wg1, sg0, sg1, s_X, g, tiles, acc_g);
                moe_group_mma(wu0, wu1, su0, su1, s_X, g, tiles, acc_u);
            };
            switch (n_mt) {
                case 1: project(1); break;
                case 2: project(2); break;
                case 3: project(3); break;
                default: project(4); break;
            }
            if (g + 1 < groups_per_row) __syncthreads();
        }

#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            int mc0 = mt * 8 + tp * 2;
            int mc1 = mc0 + 1;
            if (mc0 < cnt) {
                int64_t base = static_cast<int64_t>(s_tk[mc0]) * interm;
                interm_buf[base + row0] = __float2bfloat16(siluf_fast(acc_g[mt][0]) * acc_u[mt][0]);
                interm_buf[base + row1] = __float2bfloat16(siluf_fast(acc_g[mt][2]) * acc_u[mt][2]);
            }
            if (mc1 < cnt) {
                int64_t base = static_cast<int64_t>(s_tk[mc1]) * interm;
                interm_buf[base + row0] = __float2bfloat16(siluf_fast(acc_g[mt][1]) * acc_u[mt][1]);
                interm_buf[base + row1] = __float2bfloat16(siluf_fast(acc_g[mt][3]) * acc_u[mt][3]);
            }
        }
        if (m0 + BM < end) __syncthreads();
    }
}

// SM86 Register-Dequant Tensor Core (mma.sync.m16n8k16) Grouped MoE Stage 2 (prefill):
// BM=32, BN=64 (4 warps x 16 N-rows), BK=128 (1 full Q4 group). Writes deterministic FP32 partials.
// Keep one shared tile and budget registers for at least five CTAs per SM.
__global__ void __launch_bounds__(128, 5) moe_grouped_down_mma_kernel(
    const __nv_bfloat16* __restrict__ interm_buf,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ sorted_tk,
    const float* __restrict__ topk_weights,
    const uint32_t* __restrict__ down_packed,
    const uint16_t* __restrict__ down_scale,
    float* __restrict__ down_partial,
    int hidden, int interm) {
    const int e = blockIdx.y;
    const int start = exp_offsets[e];
    const int end = exp_offsets[e + 1];
    if (start >= end) return;

    constexpr int BM = 32, BN = 64;
    const int n0 = blockIdx.x * BN;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tp = lane & 3;

    const int row0 = n0 + warp * 16 + gid;
    const int row1 = row0 + 8;
    const int words_per_row = interm >> 3;
    const int groups_per_row = interm >> 7;
    const int64_t exp_p = static_cast<int64_t>(e) * hidden * words_per_row;
    const int64_t exp_s = static_cast<int64_t>(e) * hidden * groups_per_row;

    const uint32_t* wd0 = down_packed + exp_p + static_cast<int64_t>(row0) * words_per_row;
    const uint32_t* wd1 = down_packed + exp_p + static_cast<int64_t>(row1) * words_per_row;
    const uint16_t* sd0 = down_scale  + exp_s + static_cast<int64_t>(row0) * groups_per_row;
    const uint16_t* sd1 = down_scale  + exp_s + static_cast<int64_t>(row1) * groups_per_row;

    alignas(16) __shared__ __nv_bfloat16 s_X[BM][MOE_STRIDE];
    __shared__ int s_tk[BM];
    __shared__ float s_wt[BM];

    for (int m0 = start; m0 < end; m0 += BM) {
        const int cnt = (end - m0 < BM) ? (end - m0) : BM;
        const int n_mt = (cnt + 7) >> 3;
        if (tid < BM) {
            if (tid < cnt) {
                int tk = sorted_tk[m0 + tid];
                s_tk[tid] = tk;
                s_wt[tid] = topk_weights[tk];
            } else {
                s_tk[tid] = 0;
                s_wt[tid] = 0.0f;
            }
        }
        __syncthreads();

        float acc[4][4] = {};
        for (int g = 0; g < groups_per_row; ++g) {
            const int k0 = g * 128;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                int idx = tid + i * 128;
                int r = idx >> 4;
                int c8 = (idx & 15) * 8;
                const auto* src = interm_buf + static_cast<int64_t>(s_tk[r]) * interm + k0 + c8;
                w8_copy16(&s_X[r][c8], src, r < cnt ? 16 : 0);
            }
            w8_commit();
            w8_wait();
            __syncthreads();

            moe_group_mma(wd0, wd1, sd0, sd1, s_X, g, n_mt, acc);
            if (g + 1 < groups_per_row) __syncthreads();
        }

#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            int mc0 = mt * 8 + tp * 2;
            int mc1 = mc0 + 1;
            if (mc0 < cnt) {
                float w = s_wt[mc0];
                int64_t base = static_cast<int64_t>(s_tk[mc0]) * hidden;
                down_partial[base + row0] = w * acc[mt][0];
                down_partial[base + row1] = w * acc[mt][2];
            }
            if (mc1 < cnt) {
                float w = s_wt[mc1];
                int64_t base = static_cast<int64_t>(s_tk[mc1]) * hidden;
                down_partial[base + row0] = w * acc[mt][1];
                down_partial[base + row1] = w * acc[mt][3];
            }
        }
        if (m0 + BM < end) __syncthreads();
    }
}

void launch_moe_experts_w4a16(
    const __nv_bfloat16* x, const int32_t* topk_ids, const float* topk_weights,
    const uint32_t* gate_up_packed, const uint16_t* gate_up_scale,
    const uint32_t* down_packed, const uint16_t* down_scale,
    __nv_bfloat16* d_interm_buf, __nv_bfloat16* out,
    int T, int hidden, int interm, int top_k, cudaStream_t s,
    int num_experts, int32_t* d_exp_offsets, int32_t* d_sorted_tk, float* d_down_partial, bool tensor_prefill) {
    if (T <= 0) return;
    if (T >= 16 && num_experts > 0 && num_experts <= 256 &&
        d_exp_offsets != nullptr && d_sorted_tk != nullptr && d_down_partial != nullptr &&
        interm <= 512 && (interm & 31) == 0) {
        moe_group_tokens_by_expert_kernel<<<1, 256, 0, s>>>(
            topk_ids, T * top_k, num_experts, d_exp_offsets, d_sorted_tk);
        const bool native = hidden == 2048 && interm == 512 && top_k == 8;
        // Register-dequant MMA (BM=32, BN=64, BK=128) applies exact FP32 group-128 scales
        // and adapts M-tiles per expert. Keep the scalar path for paired controls.
        if (tensor_prefill && native && T >= 32) {
            // The gate/up grid has only eight CTAs per expert. Split hot
            // experts across more CTAs. Down has 32 and benefits from reuse.
            const int slots = moe_prefill_slots(num_experts, T * top_k);
            moe_grouped_gate_up_mma_kernel<<<dim3(interm / 64, slots), 128, 0, s>>>(
                x, d_exp_offsets, d_sorted_tk, gate_up_packed, gate_up_scale, d_interm_buf,
                hidden, interm, top_k, num_experts);
            moe_grouped_down_mma_kernel<<<dim3(hidden / 64, num_experts), 128, 0, s>>>(
                d_interm_buf, d_exp_offsets, d_sorted_tk, topk_weights, down_packed, down_scale,
                d_down_partial, hidden, interm);
        } else {
            if (native) {
                moe_gate_up_routes_kernel<2><<<dim3(128, num_experts), 128, 0, s>>>(
                    x, d_exp_offsets, d_sorted_tk, gate_up_packed, gate_up_scale, d_interm_buf);
            } else {
                moe_grouped_gate_up_swiglu_w4a16_kernel<<<dim3((interm + 3) / 4, num_experts), 128, 0, s>>>(
                    x, d_exp_offsets, d_sorted_tk, gate_up_packed, gate_up_scale, d_interm_buf,
                    hidden, interm, top_k);
            }
            moe_grouped_down_w4a16_shortk_kernel<<<dim3((hidden + 7) / 8, num_experts), 128, 0, s>>>(
                d_interm_buf, d_exp_offsets, d_sorted_tk, topk_weights, down_packed, down_scale,
                d_down_partial, hidden, interm);
        }
        moe_reduce_topk_partial_kernel<<<dim3((hidden + 255) / 256, T), 256, 0, s>>>(
            d_down_partial, out, T, hidden, top_k);
        return;
    }
    dim3 g1((interm + 3) / 4, T * top_k);
    moe_gate_up_swiglu_w4a16_kernel<<<g1, 128, 0, s>>>(
        x, topk_ids, gate_up_packed, gate_up_scale, d_interm_buf, T, hidden, interm, top_k);
    if (interm <= 512 && (interm & 31) == 0) {
        dim3 g2((hidden + 7) / 8, T);
        moe_down_weighted_w4a16_shortk_kernel<<<g2, 128, 0, s>>>(
            d_interm_buf, topk_ids, topk_weights, down_packed, down_scale, out, T, hidden, interm, top_k);
    } else {
        dim3 g2((hidden + 3) / 4, T);
        moe_down_weighted_w4a16_kernel<<<g2, 128, 0, s>>>(
            d_interm_buf, topk_ids, topk_weights, down_packed, down_scale, out, T, hidden, interm, top_k);
    }
}

// BF16 reference MoE experts
__global__ void moe_gate_up_swiglu_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ topk_ids,
    const uint16_t* __restrict__ gate_up_bf16,
    __nv_bfloat16* __restrict__ interm_buf,
    int T, int hidden, int interm, int top_k) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int d = blockIdx.x * 4 + warp;
    int tk = blockIdx.y;
    if (d >= interm || tk >= T * top_k) return;

    int t = tk / top_k;
    int e = topk_ids[tk];
    const __nv_bfloat16* xt = x + static_cast<int64_t>(t) * hidden;
    const uint16_t* wg = gate_up_bf16 + (static_cast<int64_t>(e) * (2 * interm) + d) * hidden;
    const uint16_t* wu = gate_up_bf16 + (static_cast<int64_t>(e) * (2 * interm) + interm + d) * hidden;

    float acc_g = 0.0f, acc_u = 0.0f;
    for (int i = lane; i < hidden; i += 32) {
        float xv = __bfloat162float(xt[i]);
        acc_g += xv * bf16_to_f32(wg[i]);
        acc_u += xv * bf16_to_f32(wu[i]);
    }
    acc_g = warp_reduce_sum(acc_g);
    acc_u = warp_reduce_sum(acc_u);
    if (lane == 0) {
        interm_buf[static_cast<int64_t>(tk) * interm + d] = __float2bfloat16(siluf_fast(acc_g) * acc_u);
    }
}

__global__ void moe_down_weighted_bf16_kernel(
    const __nv_bfloat16* __restrict__ interm_buf,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const uint16_t* __restrict__ down_bf16,
    __nv_bfloat16* __restrict__ out,
    int T, int hidden, int interm, int top_k) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 4 + warp;
    int t = blockIdx.y;
    if (n >= hidden || t >= T) return;

    float total = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        int tk = t * top_k + k;
        int e = topk_ids[tk];
        float wt = topk_weights[tk];
        const __nv_bfloat16* ik = interm_buf + static_cast<int64_t>(tk) * interm;
        const uint16_t* wd = down_bf16 + (static_cast<int64_t>(e) * hidden + n) * interm;
        float acc = 0.0f;
        for (int i = lane; i < interm; i += 32) {
            acc += __bfloat162float(ik[i]) * bf16_to_f32(wd[i]);
        }
        total += wt * warp_reduce_sum(acc);
    }
    if (lane == 0) out[static_cast<int64_t>(t) * hidden + n] = __float2bfloat16(total);
}

void launch_moe_experts_bf16(
    const __nv_bfloat16* x, const int32_t* topk_ids, const float* topk_weights,
    const uint16_t* gate_up_bf16, const uint16_t* down_bf16,
    __nv_bfloat16* d_interm_buf, __nv_bfloat16* out,
    int T, int hidden, int interm, int top_k, cudaStream_t s) {
    if (T <= 0) return;
    dim3 g1((interm + 3) / 4, T * top_k);
    moe_gate_up_swiglu_bf16_kernel<<<g1, 128, 0, s>>>(
        x, topk_ids, gate_up_bf16, d_interm_buf, T, hidden, interm, top_k);
    dim3 g2((hidden + 3) / 4, T);
    moe_down_weighted_bf16_kernel<<<g2, 128, 0, s>>>(
        d_interm_buf, topk_ids, topk_weights, down_bf16, out, T, hidden, interm, top_k);
}

template <int M_TILE>
__global__ void moe_shared_gate_up_swiglu_w4a16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint32_t* __restrict__ gate_packed,
    const uint16_t* __restrict__ gate_scale,
    const uint32_t* __restrict__ up_packed,
    const uint16_t* __restrict__ up_scale,
    __nv_bfloat16* __restrict__ out,
    int T, int hidden, int interm,
    const uint16_t* __restrict__ shared_gate_w,
    float* __restrict__ d_shared_gate_scalar) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int m0 = blockIdx.y * M_TILE;
    int n_blocks = (interm + 3) / 4;

    // Optional extra block computes shared_gate_scalar[mi] = sigmoid(dot(x[mi], shared_gate_w)) in parallel!
    if (blockIdx.x == n_blocks) {
        if (shared_gate_w == nullptr || d_shared_gate_scalar == nullptr) return;
        __shared__ float smem[4];
        for (int i = 0; i < M_TILE; ++i) {
            int mi = m0 + i;
            if (mi >= T) break;
            const uint4* x4 = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(mi) * hidden);
            const uint4* w4 = reinterpret_cast<const uint4*>(shared_gate_w);
            float acc = 0.0f;
            for (int idx = threadIdx.x; idx < (hidden >> 3); idx += blockDim.x) {
                uint4 xv = x4[idx], wv = w4[idx];
                const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
                const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
                float2 x0 = __bfloat1622float2(xp[0]), f0 = __bfloat1622float2(wp[0]);
                float2 x1 = __bfloat1622float2(xp[1]), f1 = __bfloat1622float2(wp[1]);
                float2 x2 = __bfloat1622float2(xp[2]), f2 = __bfloat1622float2(wp[2]);
                float2 x3 = __bfloat1622float2(xp[3]), f3 = __bfloat1622float2(wp[3]);
                acc = fmaf(x0.x, f0.x, acc); acc = fmaf(x0.y, f0.y, acc);
                acc = fmaf(x1.x, f1.x, acc); acc = fmaf(x1.y, f1.y, acc);
                acc = fmaf(x2.x, f2.x, acc); acc = fmaf(x2.y, f2.y, acc);
                acc = fmaf(x3.x, f3.x, acc); acc = fmaf(x3.y, f3.y, acc);
            }
            acc = warp_reduce_sum(acc);
            if (lane == 0) smem[warp] = acc;
            __syncthreads();
            if (warp == 0) {
                float tot = warp_reduce_sum(lane < 4 ? smem[lane] : 0.0f);
                if (lane == 0) d_shared_gate_scalar[mi] = sigmoidf_fast(tot);
            }
            __syncthreads();
        }
        return;
    }

    int d = blockIdx.x * 4 + warp;
    if (d >= interm || m0 >= T) return;

    int words_per_row = hidden >> 3;
    int scales_per_row = hidden >> 7;
    const uint4* wp_g4 = reinterpret_cast<const uint4*>(gate_packed + static_cast<int64_t>(d) * words_per_row);
    const uint16_t* ws_g = gate_scale + static_cast<int64_t>(d) * scales_per_row;
    const uint4* wp_u4 = reinterpret_cast<const uint4*>(up_packed + static_cast<int64_t>(d) * words_per_row);
    const uint16_t* ws_u = up_scale + static_cast<int64_t>(d) * scales_per_row;

    float acc_g[M_TILE], acc_u[M_TILE];
#pragma unroll
    for (int i = 0; i < M_TILE; ++i) { acc_g[i] = 0.0f; acc_u[i] = 0.0f; }

    int n_u4 = hidden >> 5;
    for (int idx = lane; idx < n_u4; idx += 32) {
        uint4 pg = wp_g4[idx];
        uint4 pu = wp_u4[idx];
        float sg = f16_to_f32(ws_g[idx >> 2]);
        float su = f16_to_f32(ws_u[idx >> 2]);
        int wbase = idx << 2;
#pragma unroll
        for (int i = 0; i < M_TILE; ++i) {
            int mi = m0 + i;
            if (mi < T) {
                const uint4* x4 = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(mi) * hidden) + wbase;
                uint4 x0 = x4[0], x1 = x4[1], x2 = x4[2], x3 = x4[3];
                acc_g[i] += (dot8_bf16_u4_q4(x0, pg.x) + dot8_bf16_u4_q4(x1, pg.y)
                           + dot8_bf16_u4_q4(x2, pg.z) + dot8_bf16_u4_q4(x3, pg.w)) * sg;
                acc_u[i] += (dot8_bf16_u4_q4(x0, pu.x) + dot8_bf16_u4_q4(x1, pu.y)
                           + dot8_bf16_u4_q4(x2, pu.z) + dot8_bf16_u4_q4(x3, pu.w)) * su;
            }
        }
    }
#pragma unroll
    for (int i = 0; i < M_TILE; ++i) {
        acc_g[i] = warp_reduce_sum(acc_g[i]);
        acc_u[i] = warp_reduce_sum(acc_u[i]);
        int mi = m0 + i;
        if (lane == 0 && mi < T) {
            out[static_cast<int64_t>(mi) * interm + d] = __float2bfloat16(siluf_fast(acc_g[i]) * acc_u[i]);
        }
    }
}

__global__ void swiglu_two_buf_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    float g = __bfloat162float(gate[idx]);
    float u = __bfloat162float(up[idx]);
    out[idx] = __float2bfloat16(siluf_fast(g) * u);
}

void launch_moe_shared_gate_up_swiglu_w4a16(
    const __nv_bfloat16* x,
    const uint32_t* gate_packed, const uint16_t* gate_scale,
    const uint32_t* up_packed, const uint16_t* up_scale,
    __nv_bfloat16* d_gu_scratch, __nv_bfloat16* out,
    int T, int hidden, int interm, cudaStream_t s,
    const uint16_t* shared_gate_w, float* d_shared_gate_scalar) {
    if (T <= 0 || interm <= 0) return;
    int extra = (shared_gate_w != nullptr && d_shared_gate_scalar != nullptr) ? 1 : 0;
    if (T == 1) {
        moe_shared_gate_up_swiglu_w4a16_kernel<1><<<dim3((interm + 3) / 4 + extra, 1), 128, 0, s>>>(
            x, gate_packed, gate_scale, up_packed, up_scale, out, T, hidden, interm,
            shared_gate_w, d_shared_gate_scalar);
    } else if (T <= 4) {
        moe_shared_gate_up_swiglu_w4a16_kernel<4><<<dim3((interm + 3) / 4 + extra, 1), 128, 0, s>>>(
            x, gate_packed, gate_scale, up_packed, up_scale, out, T, hidden, interm,
            shared_gate_w, d_shared_gate_scalar);
    } else if (T < 16) {
        moe_shared_gate_up_swiglu_w4a16_kernel<8><<<dim3((interm + 3) / 4 + extra, (T + 7) / 8), 128, 0, s>>>(
            x, gate_packed, gate_scale, up_packed, up_scale, out, T, hidden, interm,
            shared_gate_w, d_shared_gate_scalar);
    } else {
        __nv_bfloat16* g_buf = d_gu_scratch;
        __nv_bfloat16* u_buf = d_gu_scratch + static_cast<size_t>(T) * interm;
        launch_w4a16_linear(x, gate_packed, gate_scale, g_buf, T, interm, hidden, s);
        launch_w4a16_linear(x, up_packed, up_scale, u_buf, T, interm, hidden, s);
        int total = T * interm;
        swiglu_two_buf_kernel<<<(total + 255) / 256, 256, 0, s>>>(g_buf, u_buf, out, total);
    }
}

// Fused shared expert down_proj (W4A16, interm<=512, 16 threads/row) + * shared_gate_scalar[t] + += out[t, n]
template <int M_TILE>
__global__ void moe_shared_down_gate_add_w4a16_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ act,
    const uint32_t* __restrict__ down_packed,
    const uint16_t* __restrict__ down_scale,
    const float* __restrict__ shared_gate_scalar,
    int T, int hidden, int interm) {
    int hw = threadIdx.x >> 4;
    int hlane = threadIdx.x & 15;
    int n = blockIdx.x * 8 + hw;
    int m0 = blockIdx.y * M_TILE;
    if (n >= hidden || m0 >= T) return;

    int words_per_row = interm >> 3;
    int scales_per_row = interm >> 7;
    int n_u4 = interm >> 5;
    uint4 pw = {};
    float sc = 0.0f;
    if (hlane < n_u4) {
        const uint4* w4 = reinterpret_cast<const uint4*>(down_packed + static_cast<int64_t>(n) * words_per_row);
        const uint16_t* ws = down_scale + static_cast<int64_t>(n) * scales_per_row;
        pw = w4[hlane];
        sc = f16_to_f32(ws[hlane >> 2]);
    }
    int wb = hlane << 2;
#pragma unroll
    for (int tm = 0; tm < M_TILE; ++tm) {
        int t = m0 + tm;
        float acc = 0.0f;
        if (t < T && hlane < n_u4) {
            const uint4* a4 = reinterpret_cast<const uint4*>(act + static_cast<int64_t>(t) * interm);
            acc = (dot8_bf16_u4_q4(a4[wb + 0], pw.x) + dot8_bf16_u4_q4(a4[wb + 1], pw.y)
                 + dot8_bf16_u4_q4(a4[wb + 2], pw.z) + dot8_bf16_u4_q4(a4[wb + 3], pw.w)) * sc;
        }
        acc = half_warp_reduce_sum(acc);
        if (hlane == 0 && t < T) {
            int64_t idx = static_cast<int64_t>(t) * hidden + n;
            float g = shared_gate_scalar[t];
            out[idx] = __float2bfloat16(fmaf(g, acc, __bfloat162float(out[idx])));
        }
    }
}

void launch_moe_shared_down_gate_add_w4a16(
    __nv_bfloat16* out, const __nv_bfloat16* act,
    const uint32_t* down_packed, const uint16_t* down_scale,
    const float* shared_gate_scalar,
    int T, int hidden, int interm, cudaStream_t s) {
    if (T <= 0) return;
    int gx = (hidden + 7) / 8;
    if (T == 1) {
        moe_shared_down_gate_add_w4a16_kernel<1><<<dim3(gx, 1), 128, 0, s>>>(
            out, act, down_packed, down_scale, shared_gate_scalar, T, hidden, interm);
    } else if (T <= 5) {
        moe_shared_down_gate_add_w4a16_kernel<5><<<dim3(gx, 1), 128, 0, s>>>(
            out, act, down_packed, down_scale, shared_gate_scalar, T, hidden, interm);
    } else {
        moe_shared_down_gate_add_w4a16_kernel<8><<<dim3(gx, (T + 7) / 8), 128, 0, s>>>(
            out, act, down_packed, down_scale, shared_gate_scalar, T, hidden, interm);
    }
}

__device__ __forceinline__ float shared_gate_block(
    const __nv_bfloat16* xt, const uint16_t* shared_gate_w, int hidden) {
    float dot = 0.0f;
    for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
        dot += __bfloat162float(xt[d]) * bf16_to_f32(shared_gate_w[d]);
    }
    __shared__ float smem[32];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int nwarps = (blockDim.x + 31) >> 5;
    dot = warp_reduce_sum(dot);
    if (lane == 0) smem[warp] = dot;
    __syncthreads();
    if (warp == 0) {
        float tot = warp_reduce_sum((lane < nwarps) ? smem[lane] : 0.0f);
        if (lane == 0) smem[0] = sigmoidf_fast(tot);
    }
    __syncthreads();
    return smem[0];
}

__global__ void moe_shared_gate_add_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ shared_out,
    const __nv_bfloat16* __restrict__ x,
    const uint16_t* __restrict__ shared_gate_w,
    int T, int hidden) {
    int t = blockIdx.x;
    if (t >= T) return;

    const __nv_bfloat16* xt = x + static_cast<int64_t>(t) * hidden;
    float g = shared_gate_block(xt, shared_gate_w, hidden);

    __nv_bfloat16* ot = out + static_cast<int64_t>(t) * hidden;
    const __nv_bfloat16* st = shared_out + static_cast<int64_t>(t) * hidden;
    for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
        ot[d] = __float2bfloat16(__bfloat162float(ot[d]) + g * __bfloat162float(st[d]));
    }
}

void launch_moe_shared_gate_add(
    __nv_bfloat16* out, const __nv_bfloat16* shared_out,
    const __nv_bfloat16* x, const uint16_t* shared_gate_w,
    int T, int hidden, cudaStream_t s) {
    if (T <= 0) return;
    moe_shared_gate_add_kernel<<<T, 256, 0, s>>>(out, shared_out, x, shared_gate_w, T, hidden);
}

// ============================================================================
// MTP 4-stream HC Input Fusion
// ============================================================================

__global__ void mtp_broadcast_add_kernel(
    const __nv_bfloat16* __restrict__ emb_proj,  // [T, hidden]
    __nv_bfloat16* __restrict__ hid_proj,        // [T, hc_count, hidden] (in-place -> H_mtp_out)
    int T, int hc_count, int hidden) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = T * hc_count * hidden;
    if (idx >= total) return;
    int t = idx / (hc_count * hidden);
    int d = idx % hidden;
    float e = __bfloat162float(emb_proj[static_cast<int64_t>(t) * hidden + d]);
    float h = __bfloat162float(hid_proj[idx]);
    hid_proj[idx] = __float2bfloat16(e + h);
}

void launch_mtp_hc_fuse_bf16(
    const __nv_bfloat16* embed, const __nv_bfloat16* H_target,
    const uint16_t* pre_fc_norm_emb_w, const uint16_t* pre_fc_norm_hid_w,
    const uint16_t* fc_emb_w, const uint16_t* fc_hid_w,
    __nv_bfloat16* d_scratch_emb, __nv_bfloat16* d_scratch_hid,
    __nv_bfloat16* H_mtp_out,
    int T, int hc_count, int hidden, float eps, cudaStream_t s) {
    if (T <= 0) return;
    int hc_hidden = hc_count * hidden;
    // 1. emb_norm = GemmaRMSNorm(embed) -> d_scratch_emb; emb_proj = fc_emb(emb_norm) -> reuse H_mtp_out[0..T*hidden] temporarily?
    // Better: norm into d_scratch_emb, then linear into d_scratch_hid? No, use H_mtp_out for hid_proj and a temp.
    // Specifically:
    //   d_scratch_hid = GemmaRMSNorm(H_target, hc_hidden)   (single RMSNorm over 8192!)
    //   H_mtp_out     = fc_hid(d_scratch_hid.view(T*hc_count, hidden))  [T*hc_count, hidden]
    //   d_scratch_emb = GemmaRMSNorm(embed, hidden)
    //   d_scratch_hid[0..T*hidden] = fc_emb(d_scratch_emb)
    //   H_mtp_out[t, s, d] += d_scratch_hid[t, d]
    launch_gemma_rmsnorm(H_target, pre_fc_norm_hid_w, d_scratch_hid, T, hc_hidden, eps, s);
    launch_bf16_linear(d_scratch_hid, fc_hid_w, H_mtp_out, T * hc_count, hidden, hidden, s);
    launch_gemma_rmsnorm(embed, pre_fc_norm_emb_w, d_scratch_emb, T, hidden, eps, s);
    launch_bf16_linear(d_scratch_emb, fc_emb_w, d_scratch_hid, T, hidden, hidden, s);
    int total = T * hc_hidden;
    mtp_broadcast_add_kernel<<<(total + 255) / 256, 256, 0, s>>>(d_scratch_hid, H_mtp_out, T, hc_count, hidden);
}

// ============================================================================
// 11. Speculative Verification Compact Rollback / Commit
// ============================================================================

__global__ void commit_compact_conv_kernel(
    const __nv_bfloat16* conv_backup,
    const __nv_bfloat16* __restrict__ raw_in,
    __nv_bfloat16* conv_state,
    int channels, int state_len, int keep_n, int max_steps) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    raw_in += blockIdx.y * max_steps * channels;
    const size_t offset = (blockIdx.y * channels + c) * state_len;
    const __nv_bfloat16* src = conv_backup + offset;
    __nv_bfloat16* dst = conv_state + offset;

    // Shift in ascending order. For an in-place commit, every source cell
    // is ahead of the destination and still contains the old state.

    int start = keep_n;
    for (int i = 0; i < state_len; ++i) {
        int idx = start + i;
        if (idx < state_len) {
            dst[i] = src[idx];
        } else {
            int t = idx - state_len;
            dst[i] = raw_in[static_cast<int64_t>(t) * channels + c];
        }
    }
}

void launch_commit_compact_conv(
    const __nv_bfloat16* conv_backup, const __nv_bfloat16* raw_in,
    __nv_bfloat16* conv_state, int channels, int state_len, int keep_n, cudaStream_t s,
    int layers, int max_steps) {
    if (layers <= 0) return;
    assert(layers == 1 || max_steps >= keep_n);
    if (channels <= 0 || state_len <= 0) return;
    commit_compact_conv_kernel<<<dim3((channels + 255) / 256, layers), 256, 0, s>>>(
        conv_backup, raw_in, conv_state, channels, state_len, keep_n, max_steps);
}

__global__ void commit_compact_gdn_kernel(
    const float* ssm_backup,
    const float* __restrict__ compact_decay,
    const float* __restrict__ compact_knorm,
    const float* __restrict__ compact_delta,
    float* ssm_state,
    int n_k_heads, int n_v_heads, int head_dim, int keep_n, int max_steps) {
    // Commit independent K rows in parallel. Each lane owns one state
    // cell, including when the backup and destination are the same buffer.
    int hv = blockIdx.y;
    const int layer = blockIdx.z;
    const int row = layer * max_steps;
    compact_decay += row * n_v_heads;
    compact_knorm += row * n_k_heads * head_dim;
    compact_delta += row * n_v_heads * head_dim;
    int d_v = threadIdx.x;
    if (hv >= n_v_heads || d_v >= head_dim) return;
    int group = n_v_heads / n_k_heads;
    int hk = hv / group;

    const float* sb = ssm_backup + static_cast<int64_t>(layer * n_v_heads + hv) * head_dim * head_dim;
    float* sd = ssm_state + static_cast<int64_t>(layer * n_v_heads + hv) * head_dim * head_dim;

    int d_k = blockIdx.x * blockDim.y + threadIdx.y;
    if (d_k < head_dim) {
        float val = sb[d_k * head_dim + d_v];
        for (int t = 0; t < keep_n; ++t) {
            float decay = compact_decay[t * n_v_heads + hv];
            float kn = compact_knorm[(t * n_k_heads + hk) * head_dim + d_k];
            float del = compact_delta[(t * n_v_heads + hv) * head_dim + d_v];
            val = __fmul_rn(val, decay);
            val = val + kn * del;
        }
        sd[d_k * head_dim + d_v] = val;
    }
}

// Each warp owns a K row. Each lane reads and writes four contiguous V
// cells exactly once, including when the state is its own backup. Keep
// state loads ordinary and both pointers unrestricted for that case.
template<int Steps>
__global__ void commit_compact_gdn_128_kernel(
    const float4* backup, const float* __restrict__ decay,
    const float* __restrict__ knorm, const float4* __restrict__ delta,
    float4* state, int max_steps) {
    constexpr int D = ModelConfig::LIN_HEAD_DIM;
    constexpr int NK = ModelConfig::LIN_K_HEADS, NV = ModelConfig::LIN_V_HEADS;
    static_assert(D == 32 * 4 && NV == 2 * NK);
    const int layer = blockIdx.z, hv = blockIdx.y, lane = threadIdx.x;
    const int k = blockIdx.x * 8 + threadIdx.y;
    const int index = ((layer * NV + hv) * D + k) * 32 + lane;
    float4 v = backup[index];
#pragma unroll
    for (int t = 0; t < Steps; ++t) {
        const int row = layer * max_steps + t;
        const float d = decay[row * NV + hv];
        const float kn = knorm[(row * NK + hv / 2) * D + k];
        const float4 dv = delta[(row * NV + hv) * 32 + lane];
        // Decay rounds before the fused outer-product update.
        v.x = fmaf(kn, dv.x, __fmul_rn(v.x, d));
        v.y = fmaf(kn, dv.y, __fmul_rn(v.y, d));
        v.z = fmaf(kn, dv.z, __fmul_rn(v.z, d));
        v.w = fmaf(kn, dv.w, __fmul_rn(v.w, d));
    }
    state[index] = v;
}

void launch_commit_compact_gdn(
    const float* ssm_backup, const float* compact_decay,
    const float* compact_knorm, const float* compact_delta,
    float* ssm_state, int n_k_heads, int n_v_heads, int head_dim, int keep_n, cudaStream_t s,
    int layers, int max_steps) {
    if (layers <= 0) return;
    assert(layers == 1 || max_steps >= keep_n);
    if (n_v_heads <= 0 || head_dim <= 0) return;
    if (n_k_heads == ModelConfig::LIN_K_HEADS && n_v_heads == ModelConfig::LIN_V_HEADS &&
        head_dim == ModelConfig::LIN_HEAD_DIM && layers <= ModelConfig::NUM_LINEAR &&
        max_steps == 8 &&
        ((reinterpret_cast<uintptr_t>(ssm_backup) | reinterpret_cast<uintptr_t>(ssm_state) |
          reinterpret_cast<uintptr_t>(compact_delta)) & 15u) == 0) {
        auto launch = [&]<int Steps>() {
            commit_compact_gdn_128_kernel<Steps>
                <<<dim3(head_dim / 8, n_v_heads, layers), dim3(32, 8), 0, s>>>(
                    reinterpret_cast<const float4*>(ssm_backup), compact_decay, compact_knorm,
                    reinterpret_cast<const float4*>(compact_delta),
                    reinterpret_cast<float4*>(ssm_state), max_steps);
        };
        switch (keep_n) {
            case 1: return launch.template operator()<1>();
            case 2: return launch.template operator()<2>();
            case 3: return launch.template operator()<3>();
            case 4: return launch.template operator()<4>();
            case 5: return launch.template operator()<5>();
            case 6: return launch.template operator()<6>();
            case 7: return launch.template operator()<7>();
            case 8: return launch.template operator()<8>();
        }
    }
    commit_compact_gdn_kernel<<<dim3((head_dim + 1) / 2, n_v_heads, layers), dim3(head_dim, 2), 0, s>>>(
        ssm_backup, compact_decay, compact_knorm, compact_delta, ssm_state,
        n_k_heads, n_v_heads, head_dim, keep_n, max_steps);
}

// ============================================================================
// Fused routed W4 and shared W4/W8 MoE for decode and exact verification
// ============================================================================

// Each 0x4300 | nibble denotes exactly 128..143. The centered -8..7
// integers fit in BF16, so widening after the packed subtraction preserves
// every FP32 operand. Keep the original multiply and seven ordered FMAs.
__device__ __forceinline__ float2 moe_center_pair(uint32_t pw) {
    uint32_t bits = (pw & 0x000F000Fu) | 0x43004300u;
    return __bfloat1622float2(__hsub2(*reinterpret_cast<const __nv_bfloat162*>(&bits),
                                     __float2bfloat162_rn(136.f)));
}

// At 1024 an FP16 ULP is one. Insert two low nibbles at once to get
// 1024 + q, or leave high nibbles in place to get 1024 + 16*q.
// Both paths produce exactly q - 8 before the original FP32 dot.
__device__ __forceinline__ Deq8 moe_unpack_swift_q4(uint32_t pw) {
    auto as_pair = [](uint32_t bits) { return *reinterpret_cast<const __half2*>(&bits); };
    auto low = [&](uint32_t word) {
        auto v = as_pair((word & 0x000F000Fu) | 0x64006400u);
        return __half22float2(__hsub2(v, __float2half2_rn(1032.f)));
    };
    auto high = [&](uint32_t word) {
        auto v = as_pair((word & 0x00F000F0u) | 0x64006400u);
        return __half22float2(__hfma2(v, __float2half2_rn(1.f / 16), __float2half2_rn(-72.f)));
    };
    float2 a = low(pw), b = high(pw), c = low(pw >> 8), d = high(pw >> 8);
    return {{a.x, b.x, c.x, d.x, a.y, b.y, c.y, d.y}};
}

template<bool Fixed, bool SharedW8>
__device__ __forceinline__ float moe_dot8(uint4 xv, uint32_t pw) {
    if constexpr (!Fixed) return dot8_bf16_u4_q4(xv, pw);
    if constexpr (SharedW8) return dot8_bf16_u4_pre(xv, moe_unpack_swift_q4(pw));
    float2 a = moe_center_pair(pw), b = moe_center_pair(pw >> 4);
    float2 c = moe_center_pair(pw >> 8), d = moe_center_pair(pw >> 12);
    return dot8_bf16_u4_pre(xv, Deq8{{a.x, b.x, c.x, d.x, a.y, b.y, c.y, d.y}});
}

template<bool SharedW8, bool Fixed>
__global__ void __launch_bounds__(SharedW8 ? 256 : 128, SharedW8 ? 3 : 8)
moe_gate_up_routed_shared_w4a16_m1_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ topk_ids,
    const uint32_t* __restrict__ gate_up_packed,
    const uint16_t* __restrict__ gate_up_scale,
    const uint32_t* __restrict__ shared_gate_packed,
    const uint16_t* __restrict__ shared_gate_scale,
    const uint32_t* __restrict__ shared_up_packed,
    const uint16_t* __restrict__ shared_up_scale,
    const uint16_t* __restrict__ shared_gate_w,
    __nv_bfloat16* __restrict__ interm_buf,
    __nv_bfloat16* __restrict__ sh_act,
    float* __restrict__ sh_gate_scalar,
    int hidden, int interm, int top_k) {
    if constexpr (Fixed) { hidden = 2048; interm = 512; top_k = 8; }
    constexpr bool swift = SharedW8 && Fixed;
    // Keep blockIdx's unsigned offset arithmetic for the register-limited W4 path.
    const unsigned token = swift ? blockIdx.x : blockIdx.y;
    x += token * hidden;
    topk_ids += token * top_k;
    interm_buf += token * top_k * interm;
    sh_act += token * interm;
    sh_gate_scalar += token;
    constexpr int warps = SharedW8 ? 8 : 4;
    int blocks_per_exp = (interm + warps - 1) / warps;
    int total_routed_blocks = top_k * blocks_per_exp;
    int total_shared_blocks = total_routed_blocks + blocks_per_exp;
    int bx = swift ? blockIdx.y : blockIdx.x;

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    const uint4* x4 = reinterpret_cast<const uint4*>(x);

    if constexpr (SharedW8) {
        // Reserve one 256-thread block for the original sigmoid reduction.
        if (bx == 0) {
            float gate = shared_gate_block(x, shared_gate_w, hidden);
            if (!threadIdx.x) *sh_gate_scalar = gate;
            return;
        }
        --bx;
        if constexpr (swift) {
            // From three tokens on, interleave each shared tile with its
            // eight routed tiles to avoid a tail of shared-only blocks.
            if (gridDim.x >= 3) {
                const int tile = bx / (top_k + 1);
                bx = bx % (top_k + 1) == 0 ? total_routed_blocks + tile : bx - tile - 1;
            }
        }
        if (bx >= total_routed_blocks) {
            int row = (bx - total_routed_blocks) * warps + warp;
            const uint4* wg = reinterpret_cast<const uint4*>(shared_gate_packed) + row * 128;
            const uint4* wu = reinterpret_cast<const uint4*>(shared_gate_packed) + (row + 512) * 128;
            const uint16_t* sg = shared_gate_scale + row * 16;
            const uint16_t* su = shared_gate_scale + (row + 512) * 16;
            float ag = 0.0f, au = 0.0f;
            // Limit register pressure in the kernel shared by both expert types.
            constexpr int shared_unroll = swift ? 1 : 4;
#pragma unroll shared_unroll
            for (int i = lane; i < 128; i += 32) {
                uint4 pg = __ldg(&wg[i]);
                uint4 pu = __ldg(&wu[i]);
                uint4 xv0 = __ldg(&x4[(i << 1) + 0]);
                uint4 xv1 = __ldg(&x4[(i << 1) + 1]);
                uint2 a0 = make_uint2(xv0.x, xv0.y), a1 = make_uint2(xv0.z, xv0.w);
                uint2 a2 = make_uint2(xv1.x, xv1.y), a3 = make_uint2(xv1.z, xv1.w);
                float vg = dot4_bf16_u2_q8(a0, pg.x) + dot4_bf16_u2_q8(a1, pg.y)
                         + dot4_bf16_u2_q8(a2, pg.z) + dot4_bf16_u2_q8(a3, pg.w);
                float vu = dot4_bf16_u2_q8(a0, pu.x) + dot4_bf16_u2_q8(a1, pu.y)
                         + dot4_bf16_u2_q8(a2, pu.z) + dot4_bf16_u2_q8(a3, pu.w);
                ag += vg * f16_to_f32(__ldg(&sg[i >> 3]));
                au += vu * f16_to_f32(__ldg(&su[i >> 3]));
            }
            float g = __bfloat162float(__float2bfloat16(warp_reduce_sum(ag)));
            float u = __bfloat162float(__float2bfloat16(warp_reduce_sum(au)));
            if (!lane) sh_act[row] = __float2bfloat16(siluf_fast(g) * u);
            return;
        }
    } else if (bx == 0 && warp == 0) {
        const uint4* w4 = reinterpret_cast<const uint4*>(shared_gate_w);
        float acc = 0.0f;
        for (int idx = lane; idx < (hidden >> 3); idx += 32) {
            uint4 xv = __ldg(&x4[idx]), wv = __ldg(&w4[idx]);
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
            const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
            float2 x0 = __bfloat1622float2(xp[0]), f0 = __bfloat1622float2(wp[0]);
            float2 x1 = __bfloat1622float2(xp[1]), f1 = __bfloat1622float2(wp[1]);
            float2 x2 = __bfloat1622float2(xp[2]), f2 = __bfloat1622float2(wp[2]);
            float2 x3 = __bfloat1622float2(xp[3]), f3 = __bfloat1622float2(wp[3]);
            acc = fmaf(x0.x, f0.x, acc); acc = fmaf(x0.y, f0.y, acc);
            acc = fmaf(x1.x, f1.x, acc); acc = fmaf(x1.y, f1.y, acc);
            acc = fmaf(x2.x, f2.x, acc); acc = fmaf(x2.y, f2.y, acc);
            acc = fmaf(x3.x, f3.x, acc); acc = fmaf(x3.y, f3.y, acc);
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) sh_gate_scalar[0] = sigmoidf_fast(acc);
    }
    if (bx >= total_shared_blocks) return;

    int words_per_row = hidden >> 3;
    int scales_per_row = hidden >> 7;
    int n_u4 = hidden >> 5;

    const uint4* wp_g4;
    const uint16_t* ws_g;
    const uint4* wp_u4;
    const uint16_t* ws_u;
    __nv_bfloat16* dst;
    int d;

    if (bx < total_routed_blocks) {
        // Visit all tokens and ranks for one channel tile together so that
        // repeated experts can hit the same weights even at different ranks.
        int k = swift ? bx % top_k : bx / blocks_per_exp;
        int d_blk = swift ? bx / top_k : bx - k * blocks_per_exp;
        d = d_blk * warps + warp;
        if (d >= interm) return;
        int e = topk_ids[k];
        int64_t ep = static_cast<int64_t>(e) * (2 * interm) * words_per_row;
        int64_t es = static_cast<int64_t>(e) * (2 * interm) * scales_per_row;
        wp_g4 = reinterpret_cast<const uint4*>(gate_up_packed + ep + static_cast<int64_t>(d) * words_per_row);
        ws_g  = gate_up_scale + es + static_cast<int64_t>(d) * scales_per_row;
        wp_u4 = reinterpret_cast<const uint4*>(gate_up_packed + ep + static_cast<int64_t>(interm + d) * words_per_row);
        ws_u  = gate_up_scale + es + static_cast<int64_t>(interm + d) * scales_per_row;
        dst   = interm_buf + static_cast<int64_t>(k) * interm + d;
    } else {
        int d_blk = bx - total_routed_blocks;
        d = d_blk * warps + warp;
        if (d >= interm) return;
        wp_g4 = reinterpret_cast<const uint4*>(shared_gate_packed + static_cast<int64_t>(d) * words_per_row);
        ws_g  = shared_gate_scale + static_cast<int64_t>(d) * scales_per_row;
        wp_u4 = reinterpret_cast<const uint4*>(shared_up_packed + static_cast<int64_t>(d) * words_per_row);
        ws_u  = shared_up_scale + static_cast<int64_t>(d) * scales_per_row;
        dst   = sh_act + d;
    }

    // All eight warps in a Swift routed block consume the same 2048 inputs.
    // Transpose each group of four uint4s for contiguous warp reads. Pitch
    // 66 puts each eight-thread store on eight disjoint sets of banks.
    __shared__ uint4 tile[4][66];
    if constexpr (swift) {
        const int j = threadIdx.x;
        tile[j & 3][j >> 2] = __ldg(&x4[j]);
        __syncthreads();
    }

    float acc_g = 0.0f, acc_u = 0.0f;
    // Unrolling both 1024-element halves increases register pressure on SM86.
#pragma unroll 1
    for (int idx = lane; idx < n_u4; idx += 32) {
        int wbase = idx << 2;
        uint4 pg = __ldg(&wp_g4[idx]);
        uint4 pu = __ldg(&wp_u4[idx]);
        float sg = f16_to_f32(__ldg(&ws_g[idx >> 2]));
        float su = f16_to_f32(__ldg(&ws_u[idx >> 2]));
        uint4 x0 = swift ? tile[0][idx] : __ldg(&x4[wbase + 0]);
        uint4 x1 = swift ? tile[1][idx] : __ldg(&x4[wbase + 1]);
        uint4 x2 = swift ? tile[2][idx] : __ldg(&x4[wbase + 2]);
        uint4 x3 = swift ? tile[3][idx] : __ldg(&x4[wbase + 3]);
        acc_g += (moe_dot8<Fixed, SharedW8>(x0, pg.x) + moe_dot8<Fixed, SharedW8>(x1, pg.y)
                + moe_dot8<Fixed, SharedW8>(x2, pg.z) + moe_dot8<Fixed, SharedW8>(x3, pg.w)) * sg;
        acc_u += (moe_dot8<Fixed, SharedW8>(x0, pu.x) + moe_dot8<Fixed, SharedW8>(x1, pu.y)
                + moe_dot8<Fixed, SharedW8>(x2, pu.z) + moe_dot8<Fixed, SharedW8>(x3, pu.w)) * su;
    }
    acc_g = warp_reduce_sum(acc_g);
    acc_u = warp_reduce_sum(acc_u);
    if (lane == 0) {
        *dst = __float2bfloat16(siluf_fast(acc_g) * acc_u);
    }
}

template<bool SharedW8, bool Tuned>
__global__ void __launch_bounds__(SharedW8 ? 320 : 288) moe_down_top8_kernel(
    const __nv_bfloat16* __restrict__ interm_buf,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const uint32_t* __restrict__ down_packed,
    const uint16_t* __restrict__ down_scale,
    const __nv_bfloat16* __restrict__ sh_act,
    const uint32_t* __restrict__ shared_down_packed,
    const uint16_t* __restrict__ shared_down_scale,
    const float* __restrict__ sh_gate_scalar,
    __nv_bfloat16* __restrict__ out,
    int hidden, int interm, int top_k) {
    if constexpr (Tuned) { hidden = 2048; interm = 512; top_k = 8; }
    constexpr bool swift = SharedW8 && Tuned;
    const unsigned token = swift ? blockIdx.x : blockIdx.y;
    const unsigned tile = swift ? blockIdx.y : blockIdx.x;
    interm_buf += token * top_k * interm;
    topk_ids += token * top_k;
    topk_weights += token * top_k;
    sh_act += token * interm;
    sh_gate_scalar += token;
    out += token * hidden;

    // Swift reuses one activation slice for four pairs of output channels.
    // The half-warp dot and top-k accumulation order stay per channel.
    constexpr int rows = swift ? 8 : 2;
    const int k = threadIdx.x / 32;
    const int half = (threadIdx.x / 16) % 2;
    const int lane = threadIdx.x & 15;
    __shared__ float partial[9][rows];
    // W8 uses a full warp per shared channel in each pair.
    if (SharedW8 && k >= 8) {
#pragma unroll
        for (int i = 0; i < rows / 2; ++i) {
            int r = k - 8 + 2 * i;
            float v = __bfloat162float(w8_decode_row<512>(sh_act, shared_down_packed, shared_down_scale,
                                                          tile * rows + r));
            if (!(threadIdx.x & 31)) partial[8][r] = v;
        }
    } else {
        const int e = k == 8 ? 0 : topk_ids[k];
        const uint4* x = reinterpret_cast<const uint4*>(k == 8 ? sh_act : interm_buf + k * interm) + lane * 4;
        const uint4* w = reinterpret_cast<const uint4*>(k == 8 ? shared_down_packed : down_packed);
        const uint16_t* sc = k == 8 ? shared_down_scale : down_scale;
        // Two channel pairs at a time keep Swift's packed dot spill-free on SM86.
#pragma unroll 2
        for (int i = 0; i < rows / 2; ++i) {
            const int row = half + 2 * i;
            const int off = e * hidden + tile * rows + row;
            uint4 pw = w[off * 16 + lane];
            float scale = f16_to_f32(sc[off * 4 + lane / 4]);
            float acc = (moe_dot8<Tuned, SharedW8>(x[0],pw.x) + moe_dot8<Tuned, SharedW8>(x[1],pw.y)
                       + moe_dot8<Tuned, SharedW8>(x[2],pw.z) + moe_dot8<Tuned, SharedW8>(x[3],pw.w)) * scale;
            acc = half_warp_reduce_sum(acc);
            if (!lane) partial[k][row] = acc;
        }
    }
    __syncthreads();
    if (threadIdx.x < rows) {
        int r = threadIdx.x;
        float total = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) total = fmaf(topk_weights[j], partial[j][r], total);
        float routed = __bfloat162float(__float2bfloat16(total));
        out[tile * rows + r] = __float2bfloat16(fmaf(sh_gate_scalar[0], partial[8][r], routed));
    }
}

__global__ void __launch_bounds__(128, 8) moe_down_routed_shared_w4a16_m1_kernel(
    const __nv_bfloat16* __restrict__ interm_buf,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const uint32_t* __restrict__ down_packed,
    const uint16_t* __restrict__ down_scale,
    const __nv_bfloat16* __restrict__ sh_act,
    const uint32_t* __restrict__ shared_down_packed,
    const uint16_t* __restrict__ shared_down_scale,
    const float* __restrict__ sh_gate_scalar,
    __nv_bfloat16* __restrict__ out,
    int hidden, int interm, int top_k) {
    interm_buf += blockIdx.y * top_k * interm;
    topk_ids += blockIdx.y * top_k;
    topk_weights += blockIdx.y * top_k;
    sh_act += blockIdx.y * interm;
    sh_gate_scalar += blockIdx.y;
    out += blockIdx.y * hidden;
    __shared__ int32_t s_ids[16];
    __shared__ float s_wts[16];
    __shared__ float s_sh_gate;
    if (threadIdx.x < static_cast<unsigned>(top_k)) {
        s_ids[threadIdx.x] = topk_ids[threadIdx.x];
        s_wts[threadIdx.x] = topk_weights[threadIdx.x];
    }
    if (threadIdx.x == 0) s_sh_gate = sh_gate_scalar[0];
    __syncthreads();

    int warp = threadIdx.x >> 5;
    int half = (threadIdx.x >> 4) & 1;
    int hlane = threadIdx.x & 15;
    int n = blockIdx.x * 4 + warp;
    if (n >= hidden) return;

    int words_per_row = interm >> 3;
    int scales_per_row = interm >> 7;
    int n_u4 = interm >> 5;
    int wbase = hlane << 2;

    if (half == 0) {
        float total = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            int e = s_ids[k];
            float wt = s_wts[k];
            float acc = 0.0f;
            if (hlane < n_u4) {
                const uint4* ik4 = reinterpret_cast<const uint4*>(interm_buf + static_cast<int64_t>(k) * interm);
                const uint4* wp4 = reinterpret_cast<const uint4*>(down_packed + (static_cast<int64_t>(e) * hidden + n) * words_per_row);
                const uint16_t* ws = down_scale + (static_cast<int64_t>(e) * hidden + n) * scales_per_row;
                uint4 pw = __ldg(&wp4[hlane]);
                float sc = f16_to_f32(__ldg(&ws[hlane >> 2]));
                acc = (dot8_bf16_u4_q4(__ldg(&ik4[wbase + 0]), pw.x) + dot8_bf16_u4_q4(__ldg(&ik4[wbase + 1]), pw.y)
                     + dot8_bf16_u4_q4(__ldg(&ik4[wbase + 2]), pw.z) + dot8_bf16_u4_q4(__ldg(&ik4[wbase + 3]), pw.w)) * sc;
            }
            acc = half_warp_reduce_sum(acc);
            total = fmaf(wt, acc, total);
        }
        float acc_sh = 0.0f;
        if (hlane < n_u4) {
            const uint4* a4 = reinterpret_cast<const uint4*>(sh_act);
            const uint4* w4 = reinterpret_cast<const uint4*>(shared_down_packed + static_cast<int64_t>(n) * words_per_row);
            const uint16_t* ws = shared_down_scale + static_cast<int64_t>(n) * scales_per_row;
            uint4 pw = __ldg(&w4[hlane]);
            float sc = f16_to_f32(__ldg(&ws[hlane >> 2]));
            acc_sh = (dot8_bf16_u4_q4(__ldg(&a4[wbase + 0]), pw.x) + dot8_bf16_u4_q4(__ldg(&a4[wbase + 1]), pw.y)
                    + dot8_bf16_u4_q4(__ldg(&a4[wbase + 2]), pw.z) + dot8_bf16_u4_q4(__ldg(&a4[wbase + 3]), pw.w)) * sc;
        }
        acc_sh = half_warp_reduce_sum(acc_sh);
        if (hlane == 0) {
            float routed_r = __bfloat162float(__float2bfloat16(total));
            out[n] = __float2bfloat16(fmaf(s_sh_gate, acc_sh, routed_r));
        }
    }
}

void launch_moe_routed_and_shared_w4a16_m1(
    const __nv_bfloat16* x,
    const int32_t* topk_ids,
    const float* topk_weights,
    const uint32_t* gate_up_packed,
    const uint16_t* gate_up_scale,
    const uint32_t* down_packed,
    const uint16_t* down_scale,
    const uint32_t* shared_gate_packed,
    const uint16_t* shared_gate_scale,
    const uint32_t* shared_up_packed,
    const uint16_t* shared_up_scale,
    const uint32_t* shared_down_packed,
    const uint16_t* shared_down_scale,
    const uint16_t* shared_gate_w,
    __nv_bfloat16* d_interm_buf,
    __nv_bfloat16* d_sh_act,
    float* d_sh_gate_scalar,
    __nv_bfloat16* out,
    int hidden, int interm, int top_k, cudaStream_t s, int rows, bool shared_w8) {
    if (shared_w8) {
        assert(hidden == 2048 && interm == 512 && top_k == 8);
        // The fast grid dimension walks tokens for both projections.
        // Each token has one sigmoid block plus eight routed and one shared expert.
        moe_gate_up_routed_shared_w4a16_m1_kernel<true, true>
            <<<dim3(rows, 1 + (top_k + 1) * (interm / 8)), 256, 0, s>>>(
            x, topk_ids, gate_up_packed, gate_up_scale, shared_gate_packed, shared_gate_scale,
            nullptr, nullptr, shared_gate_w, d_interm_buf, d_sh_act, d_sh_gate_scalar,
            hidden, interm, top_k);
        moe_down_top8_kernel<true, true><<<dim3(rows, hidden / 8), 320, 0, s>>>(
            d_interm_buf, topk_ids, topk_weights, down_packed, down_scale,
            d_sh_act, shared_down_packed, shared_down_scale, d_sh_gate_scalar,
            out, hidden, interm, top_k);
        return;
    }
    int blocks_per_exp = (interm + 3) >> 2;
    int grid_gu = (top_k + 1) * blocks_per_exp;
    const bool fixed = top_k == 8 && interm == 512 && hidden == 2048;
    auto gate_up = fixed ? moe_gate_up_routed_shared_w4a16_m1_kernel<false, true>
                         : moe_gate_up_routed_shared_w4a16_m1_kernel<false, false>;
    gate_up<<<dim3(grid_gu, rows), 128, 0, s>>>(
        x, topk_ids, gate_up_packed, gate_up_scale,
        shared_gate_packed, shared_gate_scale, shared_up_packed, shared_up_scale,
        shared_gate_w, d_interm_buf, d_sh_act, d_sh_gate_scalar,
        hidden, interm, top_k);
    if (fixed) {
        // The scalar conversion wins on batched W4 verification.
        auto down = rows == 1 ? moe_down_top8_kernel<false, true> : moe_down_top8_kernel<false, false>;
        down<<<dim3(hidden / 2, rows), 288, 0, s>>>(
            d_interm_buf, topk_ids, topk_weights, down_packed, down_scale,
            d_sh_act, shared_down_packed, shared_down_scale, d_sh_gate_scalar,
            out, hidden, interm, top_k);
    } else {
        moe_down_routed_shared_w4a16_m1_kernel<<<dim3((hidden + 3) >> 2, rows), 128, 0, s>>>(
            d_interm_buf, topk_ids, topk_weights, down_packed, down_scale,
            d_sh_act, shared_down_packed, shared_down_scale, d_sh_gate_scalar,
            out, hidden, interm, top_k);
    }
}

// ============================================================================
// Exact GPU Top-K Sampling Candidate Extraction (12-bit Radix Histogram)
// ============================================================================

__device__ __forceinline__ float penalized_logit_bf16(
    __nv_bfloat16 raw_v, uint8_t seen, float rep_pen, float pres_pen) {
    float v = __bfloat162float(raw_v);
    if (seen) {
        if (rep_pen != 1.0f && rep_pen > 0.0f) {
            v = (v > 0.0f) ? (v / rep_pen) : (v * rep_pen);
        }
        if (pres_pen != 0.0f) {
            v -= pres_pen;
        }
    }
    return v;
}

__device__ __forceinline__ uint32_t float_to_ordered_u32(float v) {
    if (isnan(v)) return 0u;
    // Keep -0 and +0 in one cutoff bin so the lower token ID can win.
    if (v == 0.0f) return 0x80000000u;
    uint32_t bits = __float_as_uint(v);
    uint32_t mask = (bits & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return bits ^ mask;
}

__global__ void sample_hist12_bf16_kernel(
    const __nv_bfloat16* __restrict__ logits,
    const uint8_t* __restrict__ seen_mask,
    int V, float rep_pen, float pres_pen,
    int32_t* __restrict__ d_hist) {
    __shared__ int32_t s_hist[4096];
    for (int i = threadIdx.x; i < 4096; i += blockDim.x) s_hist[i] = 0;
    __syncthreads();

    int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < V; i += stride) {
        uint8_t seen = seen_mask ? seen_mask[i] : 0;
        float v = penalized_logit_bf16(logits[i], seen, rep_pen, pres_pen);
        uint32_t b = float_to_ordered_u32(v) >> 20;
        atomicAdd(&s_hist[b], 1);
    }
    __syncthreads();

    for (int i = threadIdx.x; i < 4096; i += blockDim.x) {
        int32_t c = s_hist[i];
        if (c > 0) atomicAdd(&d_hist[i], c);
    }
}

__global__ void sample_find_cutoff12_kernel(
    const int32_t* __restrict__ d_hist,
    int top_k,
    int32_t* __restrict__ d_meta,
    GpuSampleCandBuf* __restrict__ d_out_buf) {
    __shared__ int32_t chunk_sum[256];
    int tid = threadIdx.x;
    int b_hi = 4095 - tid * 16;
    int32_t s = 0;
    for (int j = 0; j < 16; ++j) s += d_hist[b_hi - j];
    chunk_sum[tid] = s;
    __syncthreads();

    if (tid == 0) {
        int32_t cum = 0;
        int chunk_idx = 255;
        for (int c = 0; c < 256; ++c) {
            if (cum + chunk_sum[c] >= top_k) {
                chunk_idx = c;
                break;
            }
            cum += chunk_sum[c];
        }
        int b_cut = 0;
        int32_t total = cum;
        int start_b = 4095 - chunk_idx * 16;
        for (int j = 0; j < 16; ++j) {
            int b = start_b - j;
            total += d_hist[b];
            if (total >= top_k) {
                b_cut = b;
                break;
            }
        }
        d_meta[0] = b_cut;
        d_meta[1] = total;
        d_out_buf->total_cand = total;
        d_out_buf->cand_count = 0;
    }
}

__global__ void sample_collect12_bf16_kernel(
    const __nv_bfloat16* __restrict__ logits,
    const uint8_t* __restrict__ seen_mask,
    int V, float rep_pen, float pres_pen,
    const int32_t* __restrict__ d_meta,
    GpuSampleCandBuf* __restrict__ d_out_buf) {
    int32_t total = d_meta[1];
    if (total > GpuSampleCandBuf::MAX_CAND) return;
    uint32_t b_cut = static_cast<uint32_t>(d_meta[0]);

    int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < V; i += stride) {
        uint8_t seen = seen_mask ? seen_mask[i] : 0;
        float v = penalized_logit_bf16(logits[i], seen, rep_pen, pres_pen);
        uint32_t b = float_to_ordered_u32(v) >> 20;
        if (b >= b_cut) {
            int slot = atomicAdd(&d_out_buf->cand_count, 1);
            if (slot < GpuSampleCandBuf::MAX_CAND) {
                d_out_buf->ids[slot] = i;
                d_out_buf->vals[slot] = v;
            }
        }
    }
}

void launch_sample_candidates_bf16(
    const __nv_bfloat16* d_logits,
    const uint8_t* d_seen_mask,
    int vocab_size, int top_k,
    float repetition_penalty, float presence_penalty,
    int32_t* d_hist_4096,
    int32_t* d_meta_4,
    GpuSampleCandBuf* d_out_buf,
    cudaStream_t s) {
    if (vocab_size <= 0) return;
    cudaMemsetAsync(d_hist_4096, 0, 4096 * sizeof(int32_t), s);
    sample_hist12_bf16_kernel<<<64, 256, 0, s>>>(
        d_logits, d_seen_mask, vocab_size, repetition_penalty, presence_penalty, d_hist_4096);
    sample_find_cutoff12_kernel<<<1, 256, 0, s>>>(d_hist_4096, top_k, d_meta_4, d_out_buf);
    sample_collect12_bf16_kernel<<<64, 256, 0, s>>>(
        d_logits, d_seen_mask, vocab_size, repetition_penalty, presence_penalty, d_meta_4, d_out_buf);
}

__global__ void sample_hist12_bf16_dyn_kernel(
    const __nv_bfloat16* __restrict__ logits,
    const uint8_t* __restrict__ seen_mask,
    int V, const GpuSampleParams* __restrict__ d_params,
    int32_t* __restrict__ d_hist) {
    __shared__ int32_t s_hist[4096];
    for (int i = threadIdx.x; i < 4096; i += blockDim.x) s_hist[i] = 0;
    __syncthreads();

    const GpuSampleParams sp = *d_params;
    const bool use_pen = (sp.use_pen != 0 && seen_mask != nullptr);
    int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < V; i += stride) {
        uint8_t seen = use_pen ? seen_mask[i] : 0;
        float v = penalized_logit_bf16(logits[i], seen, sp.rep_pen, sp.pres_pen);
        uint32_t b = float_to_ordered_u32(v) >> 20;
        atomicAdd(&s_hist[b], 1);
    }
    __syncthreads();

    for (int i = threadIdx.x; i < 4096; i += blockDim.x) {
        int32_t c = s_hist[i];
        if (c > 0) atomicAdd(&d_hist[i], c);
    }
}

__global__ void sample_find_cutoff12_dyn_kernel(
    const int32_t* __restrict__ d_hist,
    const GpuSampleParams* __restrict__ d_params,
    int32_t* __restrict__ d_meta,
    GpuSampleCandBuf* __restrict__ d_out_buf) {
    __shared__ int32_t chunk_sum[256];
    int tid = threadIdx.x;
    int b_hi = 4095 - tid * 16;
    int32_t s = 0;
    for (int j = 0; j < 16; ++j) s += d_hist[b_hi - j];
    chunk_sum[tid] = s;
    __syncthreads();

    if (tid == 0) {
        const int top_k = d_params->top_k;
        int32_t cum = 0;
        int chunk_idx = 255;
        for (int c = 0; c < 256; ++c) {
            if (cum + chunk_sum[c] >= top_k) {
                chunk_idx = c;
                break;
            }
            cum += chunk_sum[c];
        }
        int b_cut = 0;
        int32_t total = cum;
        int start_b = 4095 - chunk_idx * 16;
        for (int j = 0; j < 16; ++j) {
            int b = start_b - j;
            total += d_hist[b];
            if (total >= top_k) {
                b_cut = b;
                break;
            }
        }
        d_meta[0] = b_cut;
        d_meta[1] = total;
        d_out_buf->total_cand = total;
        d_out_buf->cand_count = 0;
    }
}

__global__ void sample_collect12_bf16_dyn_kernel(
    const __nv_bfloat16* __restrict__ logits,
    const uint8_t* __restrict__ seen_mask,
    int V, const GpuSampleParams* __restrict__ d_params,
    const int32_t* __restrict__ d_meta,
    GpuSampleCandBuf* __restrict__ d_out_buf) {
    int32_t total = d_meta[1];
    if (total > GpuSampleCandBuf::MAX_CAND) return;
    uint32_t b_cut = static_cast<uint32_t>(d_meta[0]);

    const GpuSampleParams sp = *d_params;
    const bool use_pen = (sp.use_pen != 0 && seen_mask != nullptr);
    int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < V; i += stride) {
        uint8_t seen = use_pen ? seen_mask[i] : 0;
        float v = penalized_logit_bf16(logits[i], seen, sp.rep_pen, sp.pres_pen);
        uint32_t b = float_to_ordered_u32(v) >> 20;
        if (b >= b_cut) {
            int slot = atomicAdd(&d_out_buf->cand_count, 1);
            if (slot < GpuSampleCandBuf::MAX_CAND) {
                d_out_buf->ids[slot] = i;
                d_out_buf->vals[slot] = v;
            }
        }
    }
}

void launch_sample_candidates_bf16_dyn(
    const __nv_bfloat16* d_logits,
    const uint8_t* d_seen_mask,
    int vocab_size,
    const GpuSampleParams* d_params,
    int32_t* d_hist_4096,
    int32_t* d_meta_4,
    GpuSampleCandBuf* d_out_buf,
    cudaStream_t s) {
    if (vocab_size <= 0) return;
    cudaMemsetAsync(d_hist_4096, 0, 4096 * sizeof(int32_t), s);
    sample_hist12_bf16_dyn_kernel<<<64, 256, 0, s>>>(
        d_logits, d_seen_mask, vocab_size, d_params, d_hist_4096);
    sample_find_cutoff12_dyn_kernel<<<1, 256, 0, s>>>(d_hist_4096, d_params, d_meta_4, d_out_buf);
    sample_collect12_bf16_dyn_kernel<<<64, 256, 0, s>>>(
        d_logits, d_seen_mask, vocab_size, d_params, d_meta_4, d_out_buf);
}

}  // namespace qwen4
