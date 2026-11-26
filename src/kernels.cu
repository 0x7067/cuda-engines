#include "kernels.cuh"

#include <cmath>
#include <cstdio>
#include <mma.h>

namespace qwen {

namespace {

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    return __uint_as_float(u);
}

__device__ __forceinline__ float bf16_to_f32(__nv_bfloat16 x) {
    return __bfloat162float(x);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum_256(float v) {
    __shared__ float smem[8];
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    v = warp_reduce_sum(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    float total = 0.0f;
    if (warp == 0) {
        total = (lane < 8) ? smem[lane] : 0.0f;
        total = warp_reduce_sum(total);
        if (lane == 0) smem[0] = total;
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ float block_reduce_max_128(float v) {
    __shared__ float smem[4];
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    v = warp_reduce_max(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    float total = -1e30f;
    if (warp == 0) {
        total = (lane < 4) ? smem[lane] : -1e30f;
        total = warp_reduce_max(total);
        if (lane == 0) smem[0] = total;
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float block_reduce_max_256(float v) {
    __shared__ float smem[8];
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    v = warp_reduce_max(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    float total = -1e30f;
    if (warp == 0) {
        total = (lane < 8) ? smem[lane] : -1e30f;
        total = warp_reduce_max(total);
        if (lane == 0) smem[0] = total;
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float block_reduce_sum_128(float v) {
    __shared__ float smem[4];
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    v = warp_reduce_sum(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    float total = 0.0f;
    if (warp == 0) {
        total = (lane < 4) ? smem[lane] : 0.0f;
        total = warp_reduce_sum(total);
        if (lane == 0) smem[0] = total;
    }
    __syncthreads();
    return smem[0];
}

}  // namespace

// ============================================================================
// 1. Embedding Lookup (W8, BF16 scales, group=128)
// ============================================================================
__global__ void embed_lookup_w8_kernel(
    const int32_t* __restrict__ tok_ids,
    const uint32_t* __restrict__ packed,
    const uint16_t* __restrict__ scale_bf16,
    __nv_bfloat16* __restrict__ out) {
    int t = blockIdx.x;
    int tok = tok_ids[t];
    if (tok < 0 || tok >= 248320) tok = 0;

    const uint32_t* row_w = packed + static_cast<int64_t>(tok) * 1280;
    const uint16_t* row_s = scale_bf16 + static_cast<int64_t>(tok) * 40;
    __nv_bfloat16* dst = out + static_cast<int64_t>(t) * 5120;

    for (int i = threadIdx.x; i < 1280; i += blockDim.x) {
        uint32_t w = row_w[i];
        float s = bf16_bits_to_f32(row_s[i >> 5]);
        int k_base = i * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int q = static_cast<int>((w >> (8 * j)) & 0xFFu) - 128;
            dst[k_base + j] = __float2bfloat16(static_cast<float>(q) * s);
        }
    }
}

void launch_embed_lookup_w8(
    const int32_t* d_tok_ids, int T,
    const uint32_t* packed, const uint16_t* scale_bf16,
    __nv_bfloat16* out, cudaStream_t s) {
    embed_lookup_w8_kernel<<<T, 320, 0, s>>>(d_tok_ids, packed, scale_bf16, out);
}

// ============================================================================
// 2. GemmaRMSNorm (+1) and Fused Add + GemmaRMSNorm
// ============================================================================
__global__ void gemma_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint16_t* __restrict__ weight_bf16,
    __nv_bfloat16* __restrict__ out,
    int hidden, float eps) {
    int t = blockIdx.x;
    const __nv_bfloat16* src = x + static_cast<int64_t>(t) * hidden;
    __nv_bfloat16* dst = out + static_cast<int64_t>(t) * hidden;

    float ss = 0.0f;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        float v = bf16_to_f32(src[i]);
        ss += v * v;
    }
    float total_ss = block_reduce_sum_256(ss);
    float inv_rms = rsqrtf(total_ss / static_cast<float>(hidden) + eps);

    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        float v = bf16_to_f32(src[i]);
        float w = bf16_bits_to_f32(weight_bf16[i]) + 1.0f;
        dst[i] = __float2bfloat16(v * inv_rms * w);
    }
}

__global__ void fused_add_gemma_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ residual,
    const uint16_t* __restrict__ weight_bf16,
    __nv_bfloat16* __restrict__ out,
    int hidden, float eps) {
    int t = blockIdx.x;
    int64_t base = static_cast<int64_t>(t) * hidden;

    float ss = 0.0f;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        float r_sum = bf16_to_f32(residual[base + i]) + bf16_to_f32(x[base + i]);
        __nv_bfloat16 r_bf = __float2bfloat16(r_sum);
        residual[base + i] = r_bf;
        float v = bf16_to_f32(r_bf);
        ss += v * v;
    }
    float total_ss = block_reduce_sum_256(ss);
    float inv_rms = rsqrtf(total_ss / static_cast<float>(hidden) + eps);

    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        float v = bf16_to_f32(residual[base + i]);
        float w = bf16_bits_to_f32(weight_bf16[i]) + 1.0f;
        out[base + i] = __float2bfloat16(v * inv_rms * w);
    }
}

void launch_gemma_rmsnorm(
    const __nv_bfloat16* x, const uint16_t* weight_bf16,
    __nv_bfloat16* out, int T, int hidden, float eps, cudaStream_t s) {
    gemma_rmsnorm_kernel<<<T, 256, 0, s>>>(x, weight_bf16, out, hidden, eps);
}

void launch_fused_add_gemma_rmsnorm(
    const __nv_bfloat16* x, __nv_bfloat16* residual,
    const uint16_t* weight_bf16, __nv_bfloat16* out,
    int T, int hidden, float eps, cudaStream_t s) {
    fused_add_gemma_rmsnorm_kernel<<<T, 256, 0, s>>>(x, residual, weight_bf16, out, hidden, eps);
}

// ============================================================================
// 3. W4A16 Decode GEMV (M=1), Multi-row GEMV (M=2..8), and WMMA GEMM (M>8)
// ============================================================================
template <int WARPS_PER_BLOCK>
__global__ void w4a16_gemv_m1_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint32_t* __restrict__ W_packed,
    const uint16_t* __restrict__ scales_f16,
    __nv_bfloat16* __restrict__ out,
    int N, int K) {
    extern __shared__ __nv_bfloat16 s_x[];  // size K

    int K_u4 = K >> 5;  // K / 32 (since 1 uint4 = 32 INT4 weights)
    int K_s_u4 = K >> 3;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x);
    uint4* sx_u4 = reinterpret_cast<uint4*>(s_x);
    int tid = threadIdx.x;
    for (int i = tid; i < K_s_u4; i += blockDim.x) {
        // Swizzle within each 128-uint4 block so p=0..3 consecutive lanes hit 32 distinct banks (0 bank conflicts)
        int swiz = (i & ~127) | ((i & 3) << 5) | ((i >> 2) & 31);
        sx_u4[swiz] = x_u4[i];
    }
    __syncthreads();

    int warp = tid >> 5;
    int lane = tid & 31;
    int row = blockIdx.x * WARPS_PER_BLOCK + warp;
    if (row >= N) return;

    int n_groups = K >> 7;  // K / 128
    const uint4* w_row = reinterpret_cast<const uint4*>(W_packed + static_cast<int64_t>(row) * (K >> 3));
    const __half* s_row = reinterpret_cast<const __half*>(scales_f16) + static_cast<int64_t>(row) * n_groups;

    float acc = 0.0f;
    for (int u4_idx = lane; u4_idx < K_u4; u4_idx += 32) {
        uint4 w4 = w_row[u4_idx];
        float s = __half2float(s_row[u4_idx >> 2]);

        const uint4* sx_base = sx_u4 + ((u4_idx >> 5) << 7) + lane;
        float sub = 0.0f;

        uint32_t words[4] = {w4.x, w4.y, w4.z, w4.w};
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            uint4 xv = sx_base[p * 32];
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
            float2 xf0 = __bfloat1622float2(x2[0]);
            float2 xf1 = __bfloat1622float2(x2[1]);
            float2 xf2 = __bfloat1622float2(x2[2]);
            float2 xf3 = __bfloat1622float2(x2[3]);

            uint32_t w = words[p];
            uint32_t u04 = (w & 0x000F000Fu) | 0x43004300u;
            uint32_t u15 = ((w >> 4) & 0x000F000Fu) | 0x43004300u;
            uint32_t u26 = ((w >> 8) & 0x000F000Fu) | 0x43004300u;
            uint32_t u37 = ((w >> 12) & 0x000F000Fu) | 0x43004300u;

            float2 q04 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u04));
            float2 q15 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u15));
            float2 q26 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u26));
            float2 q37 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u37));

            sub = fmaf(q04.x - 136.0f, xf0.x, sub);
            sub = fmaf(q15.x - 136.0f, xf0.y, sub);
            sub = fmaf(q26.x - 136.0f, xf1.x, sub);
            sub = fmaf(q37.x - 136.0f, xf1.y, sub);
            sub = fmaf(q04.y - 136.0f, xf2.x, sub);
            sub = fmaf(q15.y - 136.0f, xf2.y, sub);
            sub = fmaf(q26.y - 136.0f, xf3.x, sub);
            sub = fmaf(q37.y - 136.0f, xf3.y, sub);
        }
        acc = fmaf(sub, s, acc);
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        out[row] = __float2bfloat16(acc);
    }
}

// Multi-token W4A16 GEMV for small M (2..8), streaming K in chunks of 1024 weights (32 uint4s)
// so ALL 32 lanes are active, weights are unpacked ONCE across all M tokens, and smem <= 16 KiB!
template <int M_VAL, int WARPS_PER_BLOCK>
__global__ void w4a16_gemv_small_batch_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint32_t* __restrict__ W_packed,
    const uint16_t* __restrict__ scales_f16,
    __nv_bfloat16* __restrict__ out,
    int N, int K) {
    __shared__ __nv_bfloat16 s_x[M_VAL][1024];

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int row = blockIdx.x * WARPS_PER_BLOCK + warp;

    int n_groups = K >> 7;
    const uint4* w_row = (row < N)
        ? reinterpret_cast<const uint4*>(W_packed + static_cast<int64_t>(row) * (K >> 3))
        : nullptr;
    const __half* s_row = (row < N)
        ? reinterpret_cast<const __half*>(scales_f16) + static_cast<int64_t>(row) * n_groups
        : nullptr;

    float acc[M_VAL];
#pragma unroll
    for (int m = 0; m < M_VAL; ++m) acc[m] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += 1024) {
        // Load M_VAL x 1024 BF16 = M_VAL * 128 uint4s (bank-conflict-free swizzle)
        int total_u4 = M_VAL * 128;
        for (int i = tid; i < total_u4; i += blockDim.x) {
            int m = i >> 7;
            int col_u4 = i & 127;
            int p_s = col_u4 & 3;
            int l_s = col_u4 >> 2;
            int swiz = (p_s << 5) | (l_s ^ (p_s << 1));
            reinterpret_cast<uint4*>(s_x[m])[swiz] =
                reinterpret_cast<const uint4*>(x + static_cast<int64_t>(m) * K + k0)[col_u4];
        }
        __syncthreads();

        if (row < N) {
            int u4_idx = (k0 >> 5) + lane;  // 32 uint4s = 1024 weights across all 32 lanes
            uint4 w4 = w_row[u4_idx];
            float s = __half2float(s_row[u4_idx >> 2]);
            uint32_t words[4] = {w4.x, w4.y, w4.z, w4.w};
            float sub[M_VAL];
#pragma unroll
            for (int m = 0; m < M_VAL; ++m) sub[m] = 0.0f;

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

                float w0 = q04.x - 136.0f, w1 = q15.x - 136.0f;
                float w2 = q26.x - 136.0f, w3 = q37.x - 136.0f;
                float w4_f = q04.y - 136.0f, w5 = q15.y - 136.0f;
                float w6 = q26.y - 136.0f, w7 = q37.y - 136.0f;

                int r_idx = p * 32 + (lane ^ (p << 1));
#pragma unroll
                for (int m = 0; m < M_VAL; ++m) {
                    uint4 xv = reinterpret_cast<const uint4*>(s_x[m])[r_idx];
                    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    float2 xf = __bfloat1622float2(x2[0]);
                    sub[m] = fmaf(w0, xf.x, sub[m]);
                    sub[m] = fmaf(w1, xf.y, sub[m]);
                    xf = __bfloat1622float2(x2[1]);
                    sub[m] = fmaf(w2, xf.x, sub[m]);
                    sub[m] = fmaf(w3, xf.y, sub[m]);
                    xf = __bfloat1622float2(x2[2]);
                    sub[m] = fmaf(w4_f, xf.x, sub[m]);
                    sub[m] = fmaf(w5, xf.y, sub[m]);
                    xf = __bfloat1622float2(x2[3]);
                    sub[m] = fmaf(w6, xf.x, sub[m]);
                    sub[m] = fmaf(w7, xf.y, sub[m]);
                }
            }
#pragma unroll
            for (int m = 0; m < M_VAL; ++m) {
                acc[m] = fmaf(sub[m], s, acc[m]);
            }
        }
        __syncthreads();
    }

    if (row < N) {
#pragma unroll
        for (int m = 0; m < M_VAL; ++m) {
            float v = warp_reduce_sum(acc[m]);
            if (lane == 0) {
                out[static_cast<int64_t>(m) * N + row] = __float2bfloat16(v);
            }
        }
    }
}

// SM86 Tensor Core W4A16 GEMM (BM=16 for M=2..16, BM=32 for M>16): BN=64, BK=64, 4 warps (128 threads)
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
    constexpr int LDA = 72;  // padded BF16 stride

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

    constexpr int A_U4S = BM * 8;  // BM x 64 BF16 = BM * 8 uint4s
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

        // Load & dequant B: 64 x 64 INT4 = 128 uint4s -> 1 per thread
        {
            int rn = tid >> 1;       // 0..63
            int half_k = tid & 1;    // 0 or 1 (32 weights each)
            int gn = n0 + rn;
            uint4 w4 = W_u4[static_cast<int64_t>(gn) * K_u4 + (k0 >> 5) + half_k];
            float s = __half2float(S_h[static_cast<int64_t>(gn) * n_groups + (k0 >> 7)]);
            uint32_t words[4] = {w4.x, w4.y, w4.z, w4.w};
            __nv_bfloat16* dst = &s_B[rn][half_k * 32];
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

void launch_w4a16_linear(
    const __nv_bfloat16* x, const uint32_t* W_packed, const uint16_t* scales_f16,
    __nv_bfloat16* out, int M, int N, int K, cudaStream_t s) {
    if (M <= 0) return;
    if (M == 1) {
        constexpr int WPB = 8;
        int blocks = (N + WPB - 1) / WPB;
        size_t smem = static_cast<size_t>(K) * sizeof(__nv_bfloat16);
        w4a16_gemv_m1_kernel<WPB><<<blocks, WPB * 32, smem, s>>>(x, W_packed, scales_f16, out, N, K);
        return;
    }
    if (M <= 8) {
        constexpr int WPB = 8;
        int blocks = (N + WPB - 1) / WPB;
        switch (M) {
            case 2: w4a16_gemv_small_batch_kernel<2, WPB><<<blocks, WPB * 32, 0, s>>>(x, W_packed, scales_f16, out, N, K); return;
            case 3: w4a16_gemv_small_batch_kernel<3, WPB><<<blocks, WPB * 32, 0, s>>>(x, W_packed, scales_f16, out, N, K); return;
            case 4: w4a16_gemv_small_batch_kernel<4, WPB><<<blocks, WPB * 32, 0, s>>>(x, W_packed, scales_f16, out, N, K); return;
            case 5: w4a16_gemv_small_batch_kernel<5, WPB><<<blocks, WPB * 32, 0, s>>>(x, W_packed, scales_f16, out, N, K); return;
            case 6: w4a16_gemv_small_batch_kernel<6, WPB><<<blocks, WPB * 32, 0, s>>>(x, W_packed, scales_f16, out, N, K); return;
            case 7: w4a16_gemv_small_batch_kernel<7, WPB><<<blocks, WPB * 32, 0, s>>>(x, W_packed, scales_f16, out, N, K); return;
            case 8: w4a16_gemv_small_batch_kernel<8, WPB><<<blocks, WPB * 32, 0, s>>>(x, W_packed, scales_f16, out, N, K); return;
        }
    }
    if (M <= 16) {
        dim3 grid((N + 63) / 64, 1);
        w4a16_gemm_wmma_kernel<16><<<grid, 128, 0, s>>>(x, W_packed, scales_f16, out, M, N, K);
        return;
    }
    dim3 grid((N + 63) / 64, (M + 31) / 32);
    w4a16_gemm_wmma_kernel<32><<<grid, 128, 0, s>>>(x, W_packed, scales_f16, out, M, N, K);
}

// ============================================================================
// 4. W8A16 Linear (M=1 GEMV, M=2..8 small batch, M>8 WMMA GEMM)
// ============================================================================
template <int WARPS_PER_BLOCK>
__global__ void w8a16_gemv_m1_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint32_t* __restrict__ W_packed,
    const uint16_t* __restrict__ scales_f16,
    __nv_bfloat16* __restrict__ out,
    int N, int K) {
    extern __shared__ __nv_bfloat16 s_x[];
    int K_s_u4 = K >> 3;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x);
    uint4* sx_u4 = reinterpret_cast<uint4*>(s_x);
    int tid = threadIdx.x;
    for (int i = tid; i < K_s_u4; i += blockDim.x) {
        int swiz = (i & ~63) | ((i & 1) << 5) | ((i >> 1) & 31);
        sx_u4[swiz] = x_u4[i];
    }
    __syncthreads();

    int warp = tid >> 5;
    int lane = tid & 31;
    int row = blockIdx.x * WARPS_PER_BLOCK + warp;
    if (row >= N) return;

    int K_u4 = K >> 4;  // 1 uint4 = 16 INT8 weights
    int n_groups = K >> 7;
    const uint4* w_row = reinterpret_cast<const uint4*>(W_packed + static_cast<int64_t>(row) * (K >> 2));
    const __half* s_row = reinterpret_cast<const __half*>(scales_f16) + static_cast<int64_t>(row) * n_groups;

    float acc = 0.0f;
    for (int u4_idx = lane; u4_idx < K_u4; u4_idx += 32) {
        uint4 w4 = w_row[u4_idx];
        float s = __half2float(s_row[u4_idx >> 3]);  // 8 uint4s per group of 128

        const uint4* sx_base = sx_u4 + ((u4_idx >> 5) << 6) + lane;
        uint32_t words[4] = {w4.x, w4.y, w4.z, w4.w};
        float sub = 0.0f;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            uint4 xv = sx_base[p * 32];
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
            float2 xf0 = __bfloat1622float2(x2[0]);
            float2 xf1 = __bfloat1622float2(x2[1]);
            float2 xf2 = __bfloat1622float2(x2[2]);
            float2 xf3 = __bfloat1622float2(x2[3]);

            uint32_t w_lo = words[p * 2];
            uint32_t w_hi = words[p * 2 + 1];
            uint32_t u02 = (w_lo & 0x00FF00FFu) | 0x64006400u;
            uint32_t u13 = ((w_lo >> 8) & 0x00FF00FFu) | 0x64006400u;
            uint32_t u46 = (w_hi & 0x00FF00FFu) | 0x64006400u;
            uint32_t u57 = ((w_hi >> 8) & 0x00FF00FFu) | 0x64006400u;

            float2 q02 = __half22float2(*reinterpret_cast<const __half2*>(&u02));
            float2 q13 = __half22float2(*reinterpret_cast<const __half2*>(&u13));
            float2 q46 = __half22float2(*reinterpret_cast<const __half2*>(&u46));
            float2 q57 = __half22float2(*reinterpret_cast<const __half2*>(&u57));

            sub = fmaf(q02.x - 1152.0f, xf0.x, sub);
            sub = fmaf(q13.x - 1152.0f, xf0.y, sub);
            sub = fmaf(q02.y - 1152.0f, xf1.x, sub);
            sub = fmaf(q13.y - 1152.0f, xf1.y, sub);
            sub = fmaf(q46.x - 1152.0f, xf2.x, sub);
            sub = fmaf(q57.x - 1152.0f, xf2.y, sub);
            sub = fmaf(q46.y - 1152.0f, xf3.x, sub);
            sub = fmaf(q57.y - 1152.0f, xf3.y, sub);
        }
        acc = fmaf(sub, s, acc);
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) out[row] = __float2bfloat16(acc);
}

template <int M_VAL, int WARPS_PER_BLOCK>
__global__ void w8a16_gemv_small_batch_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint32_t* __restrict__ W_packed,
    const uint16_t* __restrict__ scales_f16,
    __nv_bfloat16* __restrict__ out,
    int N, int K) {
    __shared__ __nv_bfloat16 s_x[M_VAL][512];

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int row = blockIdx.x * WARPS_PER_BLOCK + warp;

    int n_groups = K >> 7;
    const uint4* w_row = (row < N)
        ? reinterpret_cast<const uint4*>(W_packed + static_cast<int64_t>(row) * (K >> 2))
        : nullptr;
    const __half* s_row = (row < N)
        ? reinterpret_cast<const __half*>(scales_f16) + static_cast<int64_t>(row) * n_groups
        : nullptr;

    float acc[M_VAL];
#pragma unroll
    for (int m = 0; m < M_VAL; ++m) acc[m] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += 512) {
        int total_u4 = M_VAL * 64;
        for (int i = tid; i < total_u4; i += blockDim.x) {
            int m = i >> 6;
            int col_u4 = i & 63;
            int p_s = col_u4 & 1;
            int l_s = col_u4 >> 1;
            int swiz = (p_s << 5) | (l_s ^ (p_s << 2));
            reinterpret_cast<uint4*>(s_x[m])[swiz] =
                reinterpret_cast<const uint4*>(x + static_cast<int64_t>(m) * K + k0)[col_u4];
        }
        __syncthreads();

        if (row < N) {
            int u4_idx = (k0 >> 4) + lane;  // 32 uint4s = 512 INT8 weights
            uint4 w4 = w_row[u4_idx];
            float s = __half2float(s_row[u4_idx >> 3]);
            uint32_t words[4] = {w4.x, w4.y, w4.z, w4.w};
            float sub[M_VAL];
#pragma unroll
            for (int m = 0; m < M_VAL; ++m) sub[m] = 0.0f;

#pragma unroll
            for (int p = 0; p < 2; ++p) {
                uint32_t w_lo = words[p * 2];
                uint32_t w_hi = words[p * 2 + 1];
                uint32_t u02 = (w_lo & 0x00FF00FFu) | 0x64006400u;
                uint32_t u13 = ((w_lo >> 8) & 0x00FF00FFu) | 0x64006400u;
                uint32_t u46 = (w_hi & 0x00FF00FFu) | 0x64006400u;
                uint32_t u57 = ((w_hi >> 8) & 0x00FF00FFu) | 0x64006400u;

                float2 q02 = __half22float2(*reinterpret_cast<const __half2*>(&u02));
                float2 q13 = __half22float2(*reinterpret_cast<const __half2*>(&u13));
                float2 q46 = __half22float2(*reinterpret_cast<const __half2*>(&u46));
                float2 q57 = __half22float2(*reinterpret_cast<const __half2*>(&u57));

                float w0 = q02.x - 1152.0f, w1 = q13.x - 1152.0f;
                float w2 = q02.y - 1152.0f, w3 = q13.y - 1152.0f;
                float w4_f = q46.x - 1152.0f, w5 = q57.x - 1152.0f;
                float w6 = q46.y - 1152.0f, w7 = q57.y - 1152.0f;

                int r_idx = p * 32 + (lane ^ (p << 2));
#pragma unroll
                for (int m = 0; m < M_VAL; ++m) {
                    uint4 xv = reinterpret_cast<const uint4*>(s_x[m])[r_idx];
                    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    float2 xf = __bfloat1622float2(x2[0]);
                    sub[m] = fmaf(w0, xf.x, sub[m]);
                    sub[m] = fmaf(w1, xf.y, sub[m]);
                    xf = __bfloat1622float2(x2[1]);
                    sub[m] = fmaf(w2, xf.x, sub[m]);
                    sub[m] = fmaf(w3, xf.y, sub[m]);
                    xf = __bfloat1622float2(x2[2]);
                    sub[m] = fmaf(w4_f, xf.x, sub[m]);
                    sub[m] = fmaf(w5, xf.y, sub[m]);
                    xf = __bfloat1622float2(x2[3]);
                    sub[m] = fmaf(w6, xf.x, sub[m]);
                    sub[m] = fmaf(w7, xf.y, sub[m]);
                }
            }
#pragma unroll
            for (int m = 0; m < M_VAL; ++m) {
                acc[m] = fmaf(sub[m], s, acc[m]);
            }
        }
        __syncthreads();
    }

    if (row < N) {
#pragma unroll
        for (int m = 0; m < M_VAL; ++m) {
            float v = warp_reduce_sum(acc[m]);
            if (lane == 0) out[static_cast<int64_t>(m) * N + row] = __float2bfloat16(v);
        }
    }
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

    int K_u4 = K >> 4;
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
        // Load & dequant B: 64 x 64 INT8 = 256 uint4s -> 2 per thread
        for (int i = tid; i < 256; i += 128) {
            int rn = i >> 2;         // 0..63
            int qk = i & 3;          // 0..3 (16 weights each)
            int gn = n0 + rn;
            uint4 w4 = W_u4[static_cast<int64_t>(gn) * K_u4 + (k0 >> 4) + qk];
            float s = __half2float(S_h[static_cast<int64_t>(gn) * n_groups + (k0 >> 7)]);
            uint32_t words[4] = {w4.x, w4.y, w4.z, w4.w};
            __nv_bfloat16* dst = &s_B[rn][qk * 16];
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                uint32_t w_lo = words[p * 2];
                uint32_t w_hi = words[p * 2 + 1];
                uint32_t u02 = (w_lo & 0x00FF00FFu) | 0x64006400u;
                uint32_t u13 = ((w_lo >> 8) & 0x00FF00FFu) | 0x64006400u;
                uint32_t u46 = (w_hi & 0x00FF00FFu) | 0x64006400u;
                uint32_t u57 = ((w_hi >> 8) & 0x00FF00FFu) | 0x64006400u;
                float2 q02 = __half22float2(*reinterpret_cast<const __half2*>(&u02));
                float2 q13 = __half22float2(*reinterpret_cast<const __half2*>(&u13));
                float2 q46 = __half22float2(*reinterpret_cast<const __half2*>(&u46));
                float2 q57 = __half22float2(*reinterpret_cast<const __half2*>(&u57));
                dst[p * 8 + 0] = __float2bfloat16((q02.x - 1152.0f) * s);
                dst[p * 8 + 1] = __float2bfloat16((q13.x - 1152.0f) * s);
                dst[p * 8 + 2] = __float2bfloat16((q02.y - 1152.0f) * s);
                dst[p * 8 + 3] = __float2bfloat16((q13.y - 1152.0f) * s);
                dst[p * 8 + 4] = __float2bfloat16((q46.x - 1152.0f) * s);
                dst[p * 8 + 5] = __float2bfloat16((q57.x - 1152.0f) * s);
                dst[p * 8 + 6] = __float2bfloat16((q46.y - 1152.0f) * s);
                dst[p * 8 + 7] = __float2bfloat16((q57.y - 1152.0f) * s);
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

void launch_w8a16_linear(
    const __nv_bfloat16* x, const uint32_t* W_packed, const uint16_t* scales_f16,
    __nv_bfloat16* out, int M, int N, int K, cudaStream_t s) {
    if (M <= 0) return;
    if (M == 1) {
        constexpr int WPB = 16;
        int blocks = (N + WPB - 1) / WPB;
        size_t smem = static_cast<size_t>(K) * sizeof(__nv_bfloat16);
        w8a16_gemv_m1_kernel<WPB><<<blocks, WPB * 32, smem, s>>>(x, W_packed, scales_f16, out, N, K);
        return;
    }
    if (M <= 8) {
        constexpr int WPB = 16;
        int blocks = (N + WPB - 1) / WPB;
        switch (M) {
            case 2: w8a16_gemv_small_batch_kernel<2, WPB><<<blocks, WPB * 32, 0, s>>>(x, W_packed, scales_f16, out, N, K); return;
            case 3: w8a16_gemv_small_batch_kernel<3, WPB><<<blocks, WPB * 32, 0, s>>>(x, W_packed, scales_f16, out, N, K); return;
            case 4: w8a16_gemv_small_batch_kernel<4, WPB><<<blocks, WPB * 32, 0, s>>>(x, W_packed, scales_f16, out, N, K); return;
            case 5: w8a16_gemv_small_batch_kernel<5, WPB><<<blocks, WPB * 32, 0, s>>>(x, W_packed, scales_f16, out, N, K); return;
            case 6: w8a16_gemv_small_batch_kernel<6, WPB><<<blocks, WPB * 32, 0, s>>>(x, W_packed, scales_f16, out, N, K); return;
            case 7: w8a16_gemv_small_batch_kernel<7, WPB><<<blocks, WPB * 32, 0, s>>>(x, W_packed, scales_f16, out, N, K); return;
            case 8: w8a16_gemv_small_batch_kernel<8, WPB><<<blocks, WPB * 32, 0, s>>>(x, W_packed, scales_f16, out, N, K); return;
        }
    }
    if (M <= 16) {
        dim3 grid((N + 63) / 64, 1);
        w8a16_gemm_wmma_kernel<16><<<grid, 128, 0, s>>>(x, W_packed, scales_f16, out, M, N, K);
        return;
    }
    dim3 grid((N + 63) / 64, (M + 31) / 32);
    w8a16_gemm_wmma_kernel<32><<<grid, 128, 0, s>>>(x, W_packed, scales_f16, out, M, N, K);
}

// ============================================================================
// 5. Small BF16 Linear (in_proj_a, in_proj_b: [48, 5120])
// ============================================================================
__global__ void bf16_linear_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint16_t* __restrict__ W_bf16,
    __nv_bfloat16* __restrict__ out,
    int M, int N, int K) {
    int m = blockIdx.y;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (m >= M || row >= N) return;

    int K_u4 = K >> 3;  // 8 bf16 per uint4
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(m) * K);
    const uint4* w_u4 = reinterpret_cast<const uint4*>(W_bf16 + static_cast<int64_t>(row) * K);

    float acc = 0.0f;
    for (int i = lane; i < K_u4; i += 32) {
        uint4 xv = x_u4[i];
        uint4 wv = w_u4[i];
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(x2[j]);
            float2 wf = __bfloat1622float2(w2[j]);
            acc = fmaf(xf.x, wf.x, acc);
            acc = fmaf(xf.y, wf.y, acc);
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        out[static_cast<int64_t>(m) * N + row] = __float2bfloat16(acc);
    }
}

void launch_bf16_linear(
    const __nv_bfloat16* x, const uint16_t* W_bf16,
    __nv_bfloat16* out, int M, int N, int K, cudaStream_t s) {
    dim3 grid((N + 3) / 4, M);
    bf16_linear_kernel<<<grid, 128, 0, s>>>(x, W_bf16, out, M, N, K);
}

// ============================================================================
// 6. Linear Attention: Causal Conv1D + SiLU, Gated DeltaNet, RMSNormGated
// ============================================================================
__global__ void causal_conv1d_silu_kernel(
    __nv_bfloat16* __restrict__ qkv,
    __nv_bfloat16* __restrict__ conv_state,
    const uint16_t* __restrict__ conv_w,
    int T,
    __nv_bfloat16* __restrict__ conv_hist) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= 10240) return;

    float w0 = bf16_bits_to_f32(conv_w[c * 4 + 0]);
    float w1 = bf16_bits_to_f32(conv_w[c * 4 + 1]);
    float w2 = bf16_bits_to_f32(conv_w[c * 4 + 2]);
    float w3 = bf16_bits_to_f32(conv_w[c * 4 + 3]);

    __nv_bfloat16* st = conv_state + c * 3;
    float s0 = bf16_to_f32(st[0]);
    float s1 = bf16_to_f32(st[1]);
    float s2 = bf16_to_f32(st[2]);

    for (int t = 0; t < T; ++t) {
        __nv_bfloat16 x_bf = qkv[static_cast<int64_t>(t) * 10240 + c];
        float x = bf16_to_f32(x_bf);
        float y = s0 * w0 + s1 * w1 + s2 * w2 + x * w3;
        s0 = s1;
        s1 = s2;
        s2 = x;
        float out = y / (1.0f + expf(-y));
        qkv[static_cast<int64_t>(t) * 10240 + c] = __float2bfloat16(out);
        if (conv_hist != nullptr && t + 1 < T) {
            __nv_bfloat16* h = conv_hist + (static_cast<int64_t>(t) * 10240 + c) * 3;
            h[0] = __float2bfloat16(s0);
            h[1] = __float2bfloat16(s1);
            h[2] = __float2bfloat16(s2);
        }
    }

    st[0] = __float2bfloat16(s0);
    st[1] = __float2bfloat16(s1);
    st[2] = __float2bfloat16(s2);
}

void launch_causal_conv1d_silu(
    __nv_bfloat16* qkv, __nv_bfloat16* conv_state, const uint16_t* conv_w,
    int T, __nv_bfloat16* conv_hist, cudaStream_t s) {
    causal_conv1d_silu_kernel<<<(10240 + 255) / 256, 256, 0, s>>>(
        qkv, conv_state, conv_w, T, conv_hist);
}

__global__ void gated_deltanet_recurrent_kernel(
    const __nv_bfloat16* __restrict__ qkv_conv,
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ ssm_state,
    __nv_bfloat16* __restrict__ core_out,
    int T,
    float* __restrict__ ssm_hist) {
    int i_v_base = blockIdx.x * 16;  // 0, 16, ..., 112
    int i_hv = blockIdx.y;           // 0..47
    int i_h = i_hv / 3;              // 0..15 (GQA grouping of V heads over K/Q heads)
    int ki = threadIdx.x;            // 0..127
    int warp = ki >> 5;
    int lane = ki & 31;

    __shared__ float smem_red[16][4];
    __shared__ float smem_delta[16];

    float A_exp = expf(A_log[i_hv]);
    float dtb = dt_bias[i_hv];
    const float scale = 0.08838834764831845f;  // 1 / sqrt(128)

    float s[16];
#pragma unroll
    for (int vi = 0; vi < 16; ++vi) {
        s[vi] = ssm_state[(static_cast<int64_t>(i_hv) * 128 + (i_v_base + vi)) * 128 + ki];
    }

    for (int t = 0; t < T; ++t) {
        const __nv_bfloat16* qkv_t = qkv_conv + static_cast<int64_t>(t) * 10240;
        float q_val = bf16_to_f32(qkv_t[i_h * 128 + ki]);
        float k_val = bf16_to_f32(qkv_t[2048 + i_h * 128 + ki]);

        float q2 = block_reduce_sum_128(q_val * q_val);
        float k2 = block_reduce_sum_128(k_val * k_val);
        q_val = q_val * rsqrtf(q2 + 1e-6f) * scale;
        k_val = k_val * rsqrtf(k2 + 1e-6f);

        float x_dt = bf16_to_f32(a[static_cast<int64_t>(t) * 48 + i_hv]) + dtb;
        float sp = (x_dt <= 20.0f) ? log1pf(expf(x_dt)) : x_dt;
        float decay = expf(-A_exp * sp);
        float b_val = bf16_to_f32(b[static_cast<int64_t>(t) * 48 + i_hv]);
        float beta = 1.0f / (1.0f + expf(-b_val));

#pragma unroll
        for (int vi = 0; vi < 16; ++vi) {
            s[vi] *= decay;
            float prod = warp_reduce_sum(s[vi] * k_val);
            if (lane == 0) smem_red[vi][warp] = prod;
        }
        __syncthreads();

        if (ki < 16) {
            float kv_mem = smem_red[ki][0] + smem_red[ki][1] + smem_red[ki][2] + smem_red[ki][3];
            float v_val = bf16_to_f32(qkv_t[4096 + i_hv * 128 + i_v_base + ki]);
            smem_delta[ki] = (v_val - kv_mem) * beta;
        }
        __syncthreads();

#pragma unroll
        for (int vi = 0; vi < 16; ++vi) {
            s[vi] += smem_delta[vi] * k_val;
            float prod = warp_reduce_sum(s[vi] * q_val);
            if (lane == 0) smem_red[vi][warp] = prod;
        }
        __syncthreads();

        if (ki < 16) {
            float o_val = smem_red[ki][0] + smem_red[ki][1] + smem_red[ki][2] + smem_red[ki][3];
            core_out[static_cast<int64_t>(t) * 6144 + i_hv * 128 + i_v_base + ki] =
                __float2bfloat16(o_val);
        }

        if (ssm_hist != nullptr && t + 1 < T) {
            int64_t h_base = (static_cast<int64_t>(t) * 48 + i_hv) * 128 * 128;
#pragma unroll
            for (int vi = 0; vi < 16; ++vi) {
                ssm_hist[h_base + (i_v_base + vi) * 128 + ki] = s[vi];
            }
        }
    }

#pragma unroll
    for (int vi = 0; vi < 16; ++vi) {
        ssm_state[(static_cast<int64_t>(i_hv) * 128 + (i_v_base + vi)) * 128 + ki] = s[vi];
    }
}

void launch_gated_deltanet_recurrent(
    const __nv_bfloat16* qkv_conv, const __nv_bfloat16* a, const __nv_bfloat16* b,
    const float* A_log, const float* dt_bias, float* ssm_state,
    __nv_bfloat16* core_out, int T, float* ssm_hist, cudaStream_t s) {
    dim3 grid(8, 48);
    gated_deltanet_recurrent_kernel<<<grid, 128, 0, s>>>(
        qkv_conv, a, b, A_log, dt_bias, ssm_state, core_out, T, ssm_hist);
}

// RMSNormGated (NO +1.0 on weight, norm_before_gate=True, activation=SiLU)
__global__ void rmsnorm_gated_silu_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ z,
    const uint16_t* __restrict__ weight_bf16,
    __nv_bfloat16* __restrict__ out,
    int n_heads, int head_dim, float eps) {
    // One warp per (t, head) when head_dim == 128 (4 elements/lane)
    int lane = threadIdx.x & 31;
    int t = blockIdx.y;
    int h = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (h >= n_heads) return;

    int64_t base = (static_cast<int64_t>(t) * n_heads + h) * head_dim;
    float xv[4], zv[4], wv[4];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int d = lane + i * 32;
        xv[i] = bf16_to_f32(x[base + d]);
        zv[i] = bf16_to_f32(z[base + d]);
        wv[i] = bf16_bits_to_f32(weight_bf16[d]);
        ss += xv[i] * xv[i];
    }
    float total_ss = warp_reduce_sum(ss);
    float inv_rms = rsqrtf(total_ss / static_cast<float>(head_dim) + eps);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int d = lane + i * 32;
        float silu_z = zv[i] / (1.0f + expf(-zv[i]));
        out[base + d] = __float2bfloat16(xv[i] * inv_rms * wv[i] * silu_z);
    }
}

void launch_rmsnorm_gated_silu(
    const __nv_bfloat16* x, const __nv_bfloat16* z, const uint16_t* weight_bf16,
    __nv_bfloat16* out, int T, int n_heads, int head_dim, float eps, cudaStream_t s) {
    dim3 grid((n_heads + 3) / 4, T);
    rmsnorm_gated_silu_kernel<<<grid, 128, 0, s>>>(x, z, weight_bf16, out, n_heads, head_dim, eps);
}

// ============================================================================
// 7. Full Attention: Split q_gate + GemmaRMSNorm(+1) + Partial NeoX RoPE + KV Store
// ============================================================================
__global__ void qk_norm_rope_split_gate_kernel(
    const __nv_bfloat16* __restrict__ q_gate_in,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const uint16_t* __restrict__ q_norm_w,
    const uint16_t* __restrict__ k_norm_w,
    const int32_t* __restrict__ d_pos_arr,
    int host_pos_start,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ gate_out,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    float rope_theta, float eps) {
    // grid: (28, T) -> heads 0..23 are Q heads, heads 24..27 are KV heads 0..3
    // block: 128 threads (4 warps; 2 threads? No, head_dim=256 -> 2 elements per thread!)
    int head_idx = blockIdx.x;
    int t = blockIdx.y;
    int pos = (d_pos_arr != nullptr ? d_pos_arr[0] : host_pos_start) + t;
    int tid = threadIdx.x;  // 0..127

    if (head_idx < 24) {
        // Q head + gate copy
        const __nv_bfloat16* q_src = q_gate_in + static_cast<int64_t>(t) * 12288 + head_idx * 512;
        const __nv_bfloat16* g_src = q_src + 256;
        __nv_bfloat16* q_dst = q_out + (static_cast<int64_t>(t) * 24 + head_idx) * 256;
        __nv_bfloat16* g_dst = gate_out + (static_cast<int64_t>(t) * 24 + head_idx) * 256;

        // Pass through dims tid (0..127) and tid+128 (128..255)
        float v0 = bf16_to_f32(q_src[tid]);
        float v1 = bf16_to_f32(q_src[tid + 128]);
        g_dst[tid] = g_src[tid];
        g_dst[tid + 128] = g_src[tid + 128];

        float ss = block_reduce_sum_128(v0 * v0 + v1 * v1);
        float inv_rms = rsqrtf(ss / 256.0f + eps);

        float w0 = bf16_bits_to_f32(q_norm_w[tid]) + 1.0f;
        float w1 = bf16_bits_to_f32(q_norm_w[tid + 128]) + 1.0f;
        float n0 = v0 * inv_rms * w0;
        float n1 = v1 * inv_rms * w1;

        // Write normalized values to shared memory for NeoX RoPE pairs (j, j+32) in 0..63
        __shared__ float sq[64];
        if (tid < 64) {
            sq[tid] = n0;
        } else {
            q_dst[tid] = __float2bfloat16(n0);
        }
        q_dst[tid + 128] = __float2bfloat16(n1);
        __syncthreads();

        if (tid < 32) {
            float freq = 1.0f / powf(rope_theta, static_cast<float>(2 * tid) / 64.0f);
            float ang = static_cast<float>(pos) * freq;
            float c, s;
            __sincosf(ang, &s, &c);
            float x0 = sq[tid];
            float x1 = sq[tid + 32];
            q_dst[tid] = __float2bfloat16(x0 * c - x1 * s);
            q_dst[tid + 32] = __float2bfloat16(x1 * c + x0 * s);
        }
    } else {
        // KV head (0..3)
        int kv_h = head_idx - 24;
        const __nv_bfloat16* k_src = k_in + static_cast<int64_t>(t) * 1024 + kv_h * 256;
        const __nv_bfloat16* v_src = v_in + static_cast<int64_t>(t) * 1024 + kv_h * 256;
        __nv_bfloat16* k_dst = k_cache + (static_cast<int64_t>(pos) * 4 + kv_h) * 256;
        __nv_bfloat16* v_dst = v_cache + (static_cast<int64_t>(pos) * 4 + kv_h) * 256;

        float v0 = bf16_to_f32(k_src[tid]);
        float v1 = bf16_to_f32(k_src[tid + 128]);
        v_dst[tid] = v_src[tid];
        v_dst[tid + 128] = v_src[tid + 128];

        float ss = block_reduce_sum_128(v0 * v0 + v1 * v1);
        float inv_rms = rsqrtf(ss / 256.0f + eps);

        float w0 = bf16_bits_to_f32(k_norm_w[tid]) + 1.0f;
        float w1 = bf16_bits_to_f32(k_norm_w[tid + 128]) + 1.0f;
        float n0 = v0 * inv_rms * w0;
        float n1 = v1 * inv_rms * w1;

        __shared__ float sk[64];
        if (tid < 64) {
            sk[tid] = n0;
        } else {
            k_dst[tid] = __float2bfloat16(n0);
        }
        k_dst[tid + 128] = __float2bfloat16(n1);
        __syncthreads();

        if (tid < 32) {
            float freq = 1.0f / powf(rope_theta, static_cast<float>(2 * tid) / 64.0f);
            float ang = static_cast<float>(pos) * freq;
            float c, s;
            __sincosf(ang, &s, &c);
            float x0 = sk[tid];
            float x1 = sk[tid + 32];
            k_dst[tid] = __float2bfloat16(x0 * c - x1 * s);
            k_dst[tid + 32] = __float2bfloat16(x1 * c + x0 * s);
        }
    }
}

__global__ void qk_norm_rope_split_gate_kv8_kernel(
    const __nv_bfloat16* __restrict__ q_gate_in,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const uint16_t* __restrict__ q_norm_w,
    const uint16_t* __restrict__ k_norm_w,
    const int32_t* __restrict__ d_pos_arr,
    int host_pos_start,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ gate_out,
    int8_t* __restrict__ k_cache_i8,
    int8_t* __restrict__ v_cache_i8,
    uint16_t* __restrict__ k_scale,
    uint16_t* __restrict__ v_scale,
    float rope_theta, float eps) {
    int head_idx = blockIdx.x;
    int t = blockIdx.y;
    int pos = (d_pos_arr != nullptr ? d_pos_arr[0] : host_pos_start) + t;
    int tid = threadIdx.x;

    if (head_idx < 24) {
        const __nv_bfloat16* q_src = q_gate_in + static_cast<int64_t>(t) * 12288 + head_idx * 512;
        const __nv_bfloat16* g_src = q_src + 256;
        __nv_bfloat16* q_dst = q_out + (static_cast<int64_t>(t) * 24 + head_idx) * 256;
        __nv_bfloat16* g_dst = gate_out + (static_cast<int64_t>(t) * 24 + head_idx) * 256;

        float v0 = bf16_to_f32(q_src[tid]);
        float v1 = bf16_to_f32(q_src[tid + 128]);
        g_dst[tid] = g_src[tid];
        g_dst[tid + 128] = g_src[tid + 128];

        float ss = block_reduce_sum_128(v0 * v0 + v1 * v1);
        float inv_rms = rsqrtf(ss / 256.0f + eps);

        float w0 = bf16_bits_to_f32(q_norm_w[tid]) + 1.0f;
        float w1 = bf16_bits_to_f32(q_norm_w[tid + 128]) + 1.0f;
        float n0 = v0 * inv_rms * w0;
        float n1 = v1 * inv_rms * w1;

        __shared__ float sq[64];
        if (tid < 64) sq[tid] = n0;
        else q_dst[tid] = __float2bfloat16(n0);
        q_dst[tid + 128] = __float2bfloat16(n1);
        __syncthreads();

        if (tid < 32) {
            float freq = 1.0f / powf(rope_theta, static_cast<float>(2 * tid) / 64.0f);
            float ang = static_cast<float>(pos) * freq;
            float c, s;
            __sincosf(ang, &s, &c);
            float x0 = sq[tid];
            float x1 = sq[tid + 32];
            q_dst[tid] = __float2bfloat16(x0 * c - x1 * s);
            q_dst[tid + 32] = __float2bfloat16(x1 * c + x0 * s);
        }
    } else {
        int kv_h = head_idx - 24;
        const __nv_bfloat16* k_src = k_in + static_cast<int64_t>(t) * 1024 + kv_h * 256;
        const __nv_bfloat16* v_src = v_in + static_cast<int64_t>(t) * 1024 + kv_h * 256;
        int64_t kv_off = (static_cast<int64_t>(pos) * 4 + kv_h) * 256;

        float vv0 = bf16_to_f32(v_src[tid]);
        float vv1 = bf16_to_f32(v_src[tid + 128]);
        float amax_v = block_reduce_max_128(fmaxf(fabsf(vv0), fabsf(vv1)));
        float sv = fmaxf(amax_v / 127.0f, 1e-8f);
        float inv_sv = 1.0f / sv;
        v_cache_i8[kv_off + tid] = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(vv0 * inv_sv, -127.0f), 127.0f)));
        v_cache_i8[kv_off + tid + 128] = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(vv1 * inv_sv, -127.0f), 127.0f)));
        if (tid == 0) {
            reinterpret_cast<__half*>(v_scale)[static_cast<int64_t>(pos) * 4 + kv_h] = __float2half_rn(sv);
        }

        float kv0 = bf16_to_f32(k_src[tid]);
        float kv1 = bf16_to_f32(k_src[tid + 128]);
        float ss = block_reduce_sum_128(kv0 * kv0 + kv1 * kv1);
        float inv_rms = rsqrtf(ss / 256.0f + eps);
        float w0 = bf16_bits_to_f32(k_norm_w[tid]) + 1.0f;
        float w1 = bf16_bits_to_f32(k_norm_w[tid + 128]) + 1.0f;
        float n0 = kv0 * inv_rms * w0;
        float n1 = kv1 * inv_rms * w1;

        __shared__ float sk[64];
        if (tid < 64) sk[tid] = n0;
        __syncthreads();
        if (tid < 32) {
            float freq = 1.0f / powf(rope_theta, static_cast<float>(2 * tid) / 64.0f);
            float ang = static_cast<float>(pos) * freq;
            float c, s;
            __sincosf(ang, &s, &c);
            float x0 = sk[tid];
            float x1 = sk[tid + 32];
            sk[tid] = x0 * c - x1 * s;
            sk[tid + 32] = x1 * c + x0 * s;
        }
        __syncthreads();

        float kf0 = (tid < 64) ? sk[tid] : n0;
        float kf1 = n1;
        float amax_k = block_reduce_max_128(fmaxf(fabsf(kf0), fabsf(kf1)));
        float sk_val = fmaxf(amax_k / 127.0f, 1e-8f);
        float inv_sk = 1.0f / sk_val;
        k_cache_i8[kv_off + tid] = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(kf0 * inv_sk, -127.0f), 127.0f)));
        k_cache_i8[kv_off + tid + 128] = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(kf1 * inv_sk, -127.0f), 127.0f)));
        if (tid == 0) {
            reinterpret_cast<__half*>(k_scale)[static_cast<int64_t>(pos) * 4 + kv_h] = __float2half_rn(sk_val);
        }
    }
}

void launch_qk_norm_rope_split_gate(
    const __nv_bfloat16* q_gate_in, const __nv_bfloat16* k_in, const __nv_bfloat16* v_in,
    const uint16_t* q_norm_w, const uint16_t* k_norm_w,
    const int32_t* d_pos_arr, int host_pos_start, int T,
    __nv_bfloat16* q_out, __nv_bfloat16* gate_out,
    __nv_bfloat16* k_cache, __nv_bfloat16* v_cache,
    float rope_theta, float eps, cudaStream_t s) {
    dim3 grid(28, T);
    qk_norm_rope_split_gate_kernel<<<grid, 128, 0, s>>>(
        q_gate_in, k_in, v_in, q_norm_w, k_norm_w, d_pos_arr, host_pos_start,
        q_out, gate_out, k_cache, v_cache, rope_theta, eps);
}

void launch_qk_norm_rope_split_gate_kv8(
    const __nv_bfloat16* q_gate_in, const __nv_bfloat16* k_in, const __nv_bfloat16* v_in,
    const uint16_t* q_norm_w, const uint16_t* k_norm_w,
    const int32_t* d_pos_arr, int host_pos_start, int T,
    __nv_bfloat16* q_out, __nv_bfloat16* gate_out,
    int8_t* k_cache_i8, int8_t* v_cache_i8,
    uint16_t* k_scale, uint16_t* v_scale,
    float rope_theta, float eps, cudaStream_t s) {
    dim3 grid(28, T);
    qk_norm_rope_split_gate_kv8_kernel<<<grid, 128, 0, s>>>(
        q_gate_in, k_in, v_in, q_norm_w, k_norm_w, d_pos_arr, host_pos_start,
        q_out, gate_out, k_cache_i8, v_cache_i8, k_scale, v_scale, rope_theta, eps);
}

// ============================================================================
// 8. Causal GQA Attention + Gate (Split-KV FlashDecoding + Prefill)
// ============================================================================
__global__ void gqa_attention_split_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ d_pos_arr,
    int host_pos_start,
    int splits,
    float* __restrict__ split_scratch,  // [T, 24, splits, 258] when splits > 1
    __nv_bfloat16* __restrict__ out) {
    // grid: (24, T, splits), block: 256 (8 warps, 32 lanes)
    // Each lane handles 8 contiguous dimensions [lane*8 .. lane*8+7] -> coalesced uint4!
    int hq = blockIdx.x;
    int t = blockIdx.y;
    int sp = blockIdx.z;
    int hkv = hq / 6;

    int cur_pos = (d_pos_arr != nullptr ? d_pos_arr[0] : host_pos_start) + t;
    int kv_len = cur_pos + 1;
    int chunk = (kv_len + splits - 1) / splits;
    int j_start = sp * chunk;
    int j_end = min(kv_len, j_start + chunk);

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    float q8[8];
    {
        uint4 q_u4 = reinterpret_cast<const uint4*>(
            q + (static_cast<int64_t>(t) * 24 + hq) * 256)[lane];
        const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&q_u4);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __bfloat1622float2(q2[i]);
            q8[i * 2] = f.x;
            q8[i * 2 + 1] = f.y;
        }
    }

    float m_w = -1e30f;
    float l_w = 0.0f;
    float acc8[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const float scale = 0.0625f;  // 1 / sqrt(256)

    for (int j = j_start + warp; j < j_end; j += 8) {
        int64_t kv_off = (static_cast<int64_t>(j) * 4 + hkv) * 256;
        uint4 k_u4 = reinterpret_cast<const uint4*>(k_cache + kv_off)[lane];
        uint4 v_u4 = reinterpret_cast<const uint4*>(v_cache + kv_off)[lane];
        const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&k_u4);
        const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&v_u4);

        float dot = 0.0f;
        float vf[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 kf = __bfloat1622float2(k2[i]);
            float2 v_f = __bfloat1622float2(v2[i]);
            dot = fmaf(q8[i * 2], kf.x, dot);
            dot = fmaf(q8[i * 2 + 1], kf.y, dot);
            vf[i * 2] = v_f.x;
            vf[i * 2 + 1] = v_f.y;
        }
        dot = warp_reduce_sum(dot) * scale;

        float m_new = fmaxf(m_w, dot);
        float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
        float beta = expf(dot - m_new);
        l_w = l_w * alpha + beta;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc8[i] = acc8[i] * alpha + beta * vf[i];
        }
        m_w = m_new;
    }

    // Merge the 8 warps inside this block
    __shared__ float smem_m[8];
    __shared__ float smem_l[8];
    __shared__ float smem_acc[8][256];
    if (lane == 0) {
        smem_m[warp] = m_w;
        smem_l[warp] = l_w;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        smem_acc[warp][lane * 8 + i] = acc8[i];
    }
    __syncthreads();

    // Thread tid (0..255) reduces dimension tid across all 8 warps
    float m_blk = -1e30f;
    for (int w = 0; w < 8; ++w) {
        if (smem_l[w] > 0.0f) m_blk = fmaxf(m_blk, smem_m[w]);
    }
    float l_blk = 0.0f;
    float o_blk = 0.0f;
    if (m_blk > -1e29f) {
        for (int w = 0; w < 8; ++w) {
            if (smem_l[w] > 0.0f) {
                float factor = expf(smem_m[w] - m_blk);
                l_blk += smem_l[w] * factor;
                o_blk += smem_acc[w][tid] * factor;
            }
        }
    }

    if (splits == 1) {
        float val = (l_blk > 0.0f) ? (o_blk / l_blk) : 0.0f;
        int64_t idx = (static_cast<int64_t>(t) * 24 + hq) * 256 + tid;
        float g = bf16_to_f32(gate[idx]);
        float sig = 1.0f / (1.0f + expf(-g));
        out[idx] = __float2bfloat16(val * sig);
    } else {
        int64_t sbase = ((static_cast<int64_t>(t) * 24 + hq) * splits + sp) * 258;
        if (tid == 0) {
            split_scratch[sbase + 0] = m_blk;
            split_scratch[sbase + 1] = l_blk;
        }
        split_scratch[sbase + 2 + tid] = o_blk;
    }
}

__global__ void gqa_attention_reduce_gated_kernel(
    const float* __restrict__ split_scratch,
    const __nv_bfloat16* __restrict__ gate,
    int splits,
    __nv_bfloat16* __restrict__ out) {
    int hq = blockIdx.x;
    int t = blockIdx.y;
    int d = threadIdx.x;  // 0..255

    float m_tot = -1e30f;
    for (int sp = 0; sp < splits; ++sp) {
        int64_t sbase = ((static_cast<int64_t>(t) * 24 + hq) * splits + sp) * 258;
        float ls = split_scratch[sbase + 1];
        if (ls > 0.0f) {
            m_tot = fmaxf(m_tot, split_scratch[sbase + 0]);
        }
    }

    float l_tot = 0.0f;
    float o_tot = 0.0f;
    if (m_tot > -1e29f) {
        for (int sp = 0; sp < splits; ++sp) {
            int64_t sbase = ((static_cast<int64_t>(t) * 24 + hq) * splits + sp) * 258;
            float ls = split_scratch[sbase + 1];
            if (ls > 0.0f) {
                float ms = split_scratch[sbase + 0];
                float f = expf(ms - m_tot);
                l_tot += ls * f;
                o_tot += split_scratch[sbase + 2 + d] * f;
            }
        }
    }

    float val = (l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f;
    int64_t idx = (static_cast<int64_t>(t) * 24 + hq) * 256 + d;
    float g = bf16_to_f32(gate[idx]);
    float sig = 1.0f / (1.0f + expf(-g));
    out[idx] = __float2bfloat16(val * sig);
}

__global__ void gqa_attention_split_kv8_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    const int8_t* __restrict__ k_cache_i8,
    const int8_t* __restrict__ v_cache_i8,
    const uint16_t* __restrict__ k_scale,
    const uint16_t* __restrict__ v_scale,
    const int32_t* __restrict__ d_pos_arr,
    int host_pos_start,
    int splits,
    float* __restrict__ split_scratch,
    __nv_bfloat16* __restrict__ out) {
    int hq = blockIdx.x;
    int t = blockIdx.y;
    int sp = blockIdx.z;
    int hkv = hq / 6;

    int cur_pos = (d_pos_arr != nullptr ? d_pos_arr[0] : host_pos_start) + t;
    int kv_len = cur_pos + 1;
    int chunk = (kv_len + splits - 1) / splits;
    int j_start = sp * chunk;
    int j_end = min(kv_len, j_start + chunk);

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    float q8[8];
    {
        uint4 q_u4 = reinterpret_cast<const uint4*>(
            q + (static_cast<int64_t>(t) * 24 + hq) * 256)[lane];
        const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&q_u4);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __bfloat1622float2(q2[i]);
            q8[i * 2] = f.x;
            q8[i * 2 + 1] = f.y;
        }
    }

    float m_w = -1e30f;
    float l_w = 0.0f;
    float acc8[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const float scale = 0.0625f;
    const __half* ks_ptr = reinterpret_cast<const __half*>(k_scale);
    const __half* vs_ptr = reinterpret_cast<const __half*>(v_scale);

    for (int j = j_start + warp; j < j_end; j += 8) {
        int64_t s_idx = static_cast<int64_t>(j) * 4 + hkv;
        int64_t kv_off = s_idx * 256;
        uint2 k_u2 = reinterpret_cast<const uint2*>(k_cache_i8 + kv_off)[lane];
        uint2 v_u2 = reinterpret_cast<const uint2*>(v_cache_i8 + kv_off)[lane];
        float ks = __half2float(ks_ptr[s_idx]);
        float vs = __half2float(vs_ptr[s_idx]);

        const int8_t* kb = reinterpret_cast<const int8_t*>(&k_u2);
        const int8_t* vb = reinterpret_cast<const int8_t*>(&v_u2);

        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            dot = fmaf(q8[i], static_cast<float>(kb[i]), dot);
        }
        dot = warp_reduce_sum(dot) * (ks * scale);

        float m_new = fmaxf(m_w, dot);
        float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
        float beta = expf(dot - m_new);
        float beta_v = beta * vs;
        l_w = l_w * alpha + beta;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc8[i] = acc8[i] * alpha + beta_v * static_cast<float>(vb[i]);
        }
        m_w = m_new;
    }

    __shared__ float smem_m[8];
    __shared__ float smem_l[8];
    __shared__ float smem_acc[8][256];
    if (lane == 0) {
        smem_m[warp] = m_w;
        smem_l[warp] = l_w;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        smem_acc[warp][lane * 8 + i] = acc8[i];
    }
    __syncthreads();

    float m_blk = -1e30f;
    for (int w = 0; w < 8; ++w) {
        if (smem_l[w] > 0.0f) m_blk = fmaxf(m_blk, smem_m[w]);
    }
    float l_blk = 0.0f;
    float o_blk = 0.0f;
    if (m_blk > -1e29f) {
        for (int w = 0; w < 8; ++w) {
            if (smem_l[w] > 0.0f) {
                float factor = expf(smem_m[w] - m_blk);
                l_blk += smem_l[w] * factor;
                o_blk += smem_acc[w][tid] * factor;
            }
        }
    }

    if (splits == 1) {
        float val = (l_blk > 0.0f) ? (o_blk / l_blk) : 0.0f;
        int64_t idx = (static_cast<int64_t>(t) * 24 + hq) * 256 + tid;
        float g = bf16_to_f32(gate[idx]);
        float sig = 1.0f / (1.0f + expf(-g));
        out[idx] = __float2bfloat16(val * sig);
    } else {
        int64_t sbase = ((static_cast<int64_t>(t) * 24 + hq) * splits + sp) * 258;
        if (tid == 0) {
            split_scratch[sbase + 0] = m_blk;
            split_scratch[sbase + 1] = l_blk;
        }
        split_scratch[sbase + 2 + tid] = o_blk;
    }
}

void launch_gqa_attention_gated(
    const __nv_bfloat16* q, const __nv_bfloat16* gate,
    const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
    const int32_t* d_pos_arr, int host_pos_start, int T, int kv_len_hint,
    float* split_scratch, __nv_bfloat16* out, cudaStream_t s) {
    int splits = 1;
    if (T <= 8 && kv_len_hint >= 256) splits = 16;
    else if (T <= 8 && kv_len_hint >= 64) splits = 8;

    dim3 grid(24, T, splits);
    gqa_attention_split_kernel<<<grid, 256, 0, s>>>(
        q, gate, k_cache, v_cache, d_pos_arr, host_pos_start, splits, split_scratch, out);
    if (splits > 1) {
        dim3 rgrid(24, T);
        gqa_attention_reduce_gated_kernel<<<rgrid, 256, 0, s>>>(
            split_scratch, gate, splits, out);
    }
}

void launch_gqa_attention_gated_kv8(
    const __nv_bfloat16* q, const __nv_bfloat16* gate,
    const int8_t* k_cache_i8, const int8_t* v_cache_i8,
    const uint16_t* k_scale, const uint16_t* v_scale,
    const int32_t* d_pos_arr, int host_pos_start, int T, int kv_len_hint,
    float* split_scratch, __nv_bfloat16* out, cudaStream_t s) {
    int splits = 1;
    if (T <= 8 && kv_len_hint >= 256) splits = 16;
    else if (T <= 8 && kv_len_hint >= 64) splits = 8;

    dim3 grid(24, T, splits);
    gqa_attention_split_kv8_kernel<<<grid, 256, 0, s>>>(
        q, gate, k_cache_i8, v_cache_i8, k_scale, v_scale,
        d_pos_arr, host_pos_start, splits, split_scratch, out);
    if (splits > 1) {
        dim3 rgrid(24, T);
        gqa_attention_reduce_gated_kernel<<<rgrid, 256, 0, s>>>(
            split_scratch, gate, splits, out);
    }
}

// ============================================================================
// 9. Elementwise SwiGLU, Residual Add, MTP Concat, Argmax
// ============================================================================
__global__ void swiglu_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    int numel) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < numel) {
        float g = bf16_to_f32(gate[i]);
        float u = bf16_to_f32(up[i]);
        float silu_g = g / (1.0f + expf(-g));
        out[i] = __float2bfloat16(silu_g * u);
    }
}

__global__ void swiglu_split_kernel(
    const __nv_bfloat16* __restrict__ gate_up,
    __nv_bfloat16* __restrict__ out,
    int interm_size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (i < interm_size) {
        const __nv_bfloat16* row = gate_up + static_cast<int64_t>(t) * (2 * interm_size);
        float g = bf16_to_f32(row[i]);
        float u = bf16_to_f32(row[interm_size + i]);
        float silu_g = g / (1.0f + expf(-g));
        out[static_cast<int64_t>(t) * interm_size + i] = __float2bfloat16(silu_g * u);
    }
}

__global__ void add_residual_kernel(
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ x,
    int numel) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < numel) {
        residual[i] = __float2bfloat16(bf16_to_f32(residual[i]) + bf16_to_f32(x[i]));
    }
}

__global__ void concat_normed_mtp_kernel(
    const __nv_bfloat16* __restrict__ emb,
    const uint16_t* __restrict__ emb_norm_w,
    const __nv_bfloat16* __restrict__ hid,
    const uint16_t* __restrict__ hid_norm_w,
    __nv_bfloat16* __restrict__ out_concat,
    int hidden, float eps) {
    int t = blockIdx.x;
    const __nv_bfloat16* e_src = emb + static_cast<int64_t>(t) * hidden;
    const __nv_bfloat16* h_src = hid + static_cast<int64_t>(t) * hidden;
    __nv_bfloat16* dst = out_concat + static_cast<int64_t>(t) * (2 * hidden);

    float ss_e = 0.0f, ss_h = 0.0f;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        float ve = bf16_to_f32(e_src[i]);
        float vh = bf16_to_f32(h_src[i]);
        ss_e += ve * ve;
        ss_h += vh * vh;
    }
    float inv_e = rsqrtf(block_reduce_sum_256(ss_e) / static_cast<float>(hidden) + eps);
    float inv_h = rsqrtf(block_reduce_sum_256(ss_h) / static_cast<float>(hidden) + eps);

    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        float ve = bf16_to_f32(e_src[i]);
        float we = bf16_bits_to_f32(emb_norm_w[i]) + 1.0f;
        dst[i] = __float2bfloat16(ve * inv_e * we);

        float vh = bf16_to_f32(h_src[i]);
        float wh = bf16_bits_to_f32(hid_norm_w[i]) + 1.0f;
        dst[hidden + i] = __float2bfloat16(vh * inv_h * wh);
    }
}

void launch_swiglu(
    const __nv_bfloat16* gate, const __nv_bfloat16* up,
    __nv_bfloat16* out, int numel, cudaStream_t s) {
    swiglu_kernel<<<(numel + 255) / 256, 256, 0, s>>>(gate, up, out, numel);
}

void launch_swiglu_split(
    const __nv_bfloat16* gate_up, __nv_bfloat16* out,
    int T, int interm_size, cudaStream_t s) {
    dim3 grid((interm_size + 255) / 256, T);
    swiglu_split_kernel<<<grid, 256, 0, s>>>(gate_up, out, interm_size);
}

void launch_add_residual(
    __nv_bfloat16* residual, const __nv_bfloat16* x, int numel, cudaStream_t s) {
    add_residual_kernel<<<(numel + 255) / 256, 256, 0, s>>>(residual, x, numel);
}

void launch_concat_normed_mtp(
    const __nv_bfloat16* emb, const uint16_t* emb_norm_w,
    const __nv_bfloat16* hid, const uint16_t* hid_norm_w,
    __nv_bfloat16* out_concat, int T, int hidden, float eps, cudaStream_t s) {
    concat_normed_mtp_kernel<<<T, 256, 0, s>>>(
        emb, emb_norm_w, hid, hid_norm_w, out_concat, hidden, eps);
}

// ============================================================================
// 10. Fast 2-Stage Argmax
// ============================================================================
__global__ void argmax_stage1_kernel(
    const __nv_bfloat16* __restrict__ logits,
    int V, int chunks,
    float* __restrict__ part_vals,
    int32_t* __restrict__ part_idxs) {
    int c = blockIdx.x;
    int m = blockIdx.y;
    const __nv_bfloat16* row = logits + static_cast<int64_t>(m) * V;

    float best_v = -1e38f;
    int32_t best_i = 0;
    int stride = gridDim.x * blockDim.x;
    for (int i = c * blockDim.x + threadIdx.x; i < V; i += stride) {
        float v = bf16_to_f32(row[i]);
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    __shared__ float sv[8];
    __shared__ int32_t si[8];
    if (lane == 0) {
        sv[warp] = best_v;
        si[warp] = best_i;
    }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sv[lane] : -1e38f;
        int32_t idx = (lane < 8) ? si[lane] : 0;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, idx, off);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (lane == 0) {
            part_vals[m * chunks + c] = v;
            part_idxs[m * chunks + c] = idx;
        }
    }
}

__global__ void argmax_stage2_kernel(
    const float* __restrict__ part_vals,
    const int32_t* __restrict__ part_idxs,
    int chunks,
    int32_t* __restrict__ out_idx) {
    int m = blockIdx.x;
    int tid = threadIdx.x;
    float best_v = -1e38f;
    int32_t best_i = 0;
    for (int c = tid; c < chunks; c += blockDim.x) {
        float v = part_vals[m * chunks + c];
        int32_t idx = part_idxs[m * chunks + c];
        if (v > best_v || (v == best_v && idx < best_i)) {
            best_v = v;
            best_i = idx;
        }
    }
    int warp = tid >> 5;
    int lane = tid & 31;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    __shared__ float sv[8];
    __shared__ int32_t si[8];
    if (lane == 0) {
        sv[warp] = best_v;
        si[warp] = best_i;
    }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sv[lane] : -1e38f;
        int32_t idx = (lane < 8) ? si[lane] : 0;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, idx, off);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (lane == 0) out_idx[m] = idx;
    }
}

void launch_argmax_bf16(
    const __nv_bfloat16* logits, int M, int V, int32_t* d_out_idx,
    float* scratch_vals, int32_t* scratch_idxs, cudaStream_t s) {
    constexpr int chunks = 256;
    dim3 grid(chunks, M);
    argmax_stage1_kernel<<<grid, 256, 0, s>>>(logits, V, chunks, scratch_vals, scratch_idxs);
    argmax_stage2_kernel<<<M, 256, 0, s>>>(scratch_vals, scratch_idxs, chunks, d_out_idx);
}

__global__ void bf16_to_f32_kernel(const __nv_bfloat16* __restrict__ in, float* __restrict__ out, int numel) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < numel) out[i] = bf16_to_f32(in[i]);
}

void launch_bf16_to_f32(const __nv_bfloat16* in, float* out, int numel, cudaStream_t s) {
    bf16_to_f32_kernel<<<(numel + 255) / 256, 256, 0, s>>>(in, out, numel);
}

__global__ void deinterleave_2_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst0,
    __nv_bfloat16* __restrict__ dst1,
    int dim0, int dim1) {
    int total = dim0 + dim1;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int m = blockIdx.y;
    if (col >= total) return;
    __nv_bfloat16 val = src[static_cast<int64_t>(m) * total + col];
    if (col < dim0) {
        dst0[static_cast<int64_t>(m) * dim0 + col] = val;
    } else {
        dst1[static_cast<int64_t>(m) * dim1 + (col - dim0)] = val;
    }
}

__global__ void deinterleave_3_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst0,
    __nv_bfloat16* __restrict__ dst1,
    __nv_bfloat16* __restrict__ dst2,
    int dim0, int dim1, int dim2) {
    int total = dim0 + dim1 + dim2;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int m = blockIdx.y;
    if (col >= total) return;
    __nv_bfloat16 val = src[static_cast<int64_t>(m) * total + col];
    if (col < dim0) {
        dst0[static_cast<int64_t>(m) * dim0 + col] = val;
    } else if (col < dim0 + dim1) {
        dst1[static_cast<int64_t>(m) * dim1 + (col - dim0)] = val;
    } else {
        dst2[static_cast<int64_t>(m) * dim2 + (col - dim0 - dim1)] = val;
    }
}

void launch_deinterleave_2(
    const __nv_bfloat16* src, __nv_bfloat16* dst0, __nv_bfloat16* dst1,
    int M, int dim0, int dim1, cudaStream_t s) {
    int total = dim0 + dim1;
    dim3 grid((total + 255) / 256, M);
    deinterleave_2_kernel<<<grid, 256, 0, s>>>(src, dst0, dst1, dim0, dim1);
}

void launch_deinterleave_3(
    const __nv_bfloat16* src, __nv_bfloat16* dst0, __nv_bfloat16* dst1, __nv_bfloat16* dst2,
    int M, int dim0, int dim1, int dim2, cudaStream_t s) {
    int total = dim0 + dim1 + dim2;
    dim3 grid((total + 255) / 256, M);
    deinterleave_3_kernel<<<grid, 256, 0, s>>>(src, dst0, dst1, dst2, dim0, dim1, dim2);
}

// ============================================================================
// 10. Marlin SM86 Tensor Core W4A16 & W8A16 Kernels (mma.m16n8k16)
// ============================================================================
namespace {

constexpr int64_t MARLIN_SPLIT_MAX_FLOATS = 5242880LL;  // 20 MiB persistent split-K workspace
float* g_marlin_split_buf = nullptr;

float* get_marlin_split_buf() {
    if (g_marlin_split_buf == nullptr) {
        cudaError_t err = cudaMalloc(&g_marlin_split_buf, MARLIN_SPLIT_MAX_FLOATS * sizeof(float));
        if (err != cudaSuccess) {
            std::fprintf(stderr, "Marlin split_buf alloc failed: %s\n", cudaGetErrorString(err));
            g_marlin_split_buf = nullptr;
        }
    }
    return g_marlin_split_buf;
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float c[4], const uint32_t a[4], const uint32_t b[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void unpack_w8_pair(uint32_t w, uint32_t& b0, uint32_t& b1) {
    int32_t sw = static_cast<int32_t>(w);
    int v0 = (sw << 24) >> 24;
    int v1 = (sw << 16) >> 24;
    int v2 = (sw << 8) >> 24;
    int v3 = sw >> 24;
    __nv_bfloat162 p0 = __floats2bfloat162_rn(static_cast<float>(v0), static_cast<float>(v1));
    __nv_bfloat162 p1 = __floats2bfloat162_rn(static_cast<float>(v2), static_cast<float>(v3));
    b0 = *reinterpret_cast<const uint32_t*>(&p0);
    b1 = *reinterpret_cast<const uint32_t*>(&p1);
}

template <int BM>
__device__ __forceinline__ void load_sA_and_sum(
    const __nv_bfloat16* __restrict__ x, int M, int K, int m0, int k0_g, int tid,
    __nv_bfloat16 s_A[BM][136], float s_Asum[BM]) {
    if constexpr (BM == 16) {
        int rm = tid >> 3;  // 0..15
        int cp = tid & 7;   // 0..7
        int gm = m0 + rm;
        float rsum = 0.0f;
        if (gm < M) {
            const uint4* gx = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(gm) * K + k0_g) + cp * 2;
            uint4 v0 = gx[0];
            uint4 v1 = gx[1];
            *reinterpret_cast<uint4*>(&s_A[rm][cp * 16 + 0]) = v0;
            *reinterpret_cast<uint4*>(&s_A[rm][cp * 16 + 8]) = v1;
            if (s_Asum != nullptr) {
                const __nv_bfloat162* b2_0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
                const __nv_bfloat162* b2_1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f0 = __bfloat1622float2(b2_0[j]);
                    float2 f1 = __bfloat1622float2(b2_1[j]);
                    rsum += f0.x + f0.y + f1.x + f1.y;
                }
            }
        } else {
            *reinterpret_cast<uint4*>(&s_A[rm][cp * 16 + 0]) = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&s_A[rm][cp * 16 + 8]) = make_uint4(0, 0, 0, 0);
        }
        if (s_Asum != nullptr) {
            rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 4);
            rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2);
            rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 1);
            if (cp == 0) s_Asum[rm] = rsum;
        }
    } else {
        int rm = tid >> 2;  // 0..31
        int cq = tid & 3;   // 0..3
        int gm = m0 + rm;
        float rsum = 0.0f;
        if (gm < M) {
            const uint4* gx = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(gm) * K + k0_g) + cq * 4;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                uint4 v = gx[u];
                *reinterpret_cast<uint4*>(&s_A[rm][cq * 32 + u * 8]) = v;
                if (s_Asum != nullptr) {
                    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 f = __bfloat1622float2(b2[j]);
                        rsum += f.x + f.y;
                    }
                }
            }
        } else {
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                *reinterpret_cast<uint4*>(&s_A[rm][cq * 32 + u * 8]) = make_uint4(0, 0, 0, 0);
            }
        }
        if (s_Asum != nullptr) {
            rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2);
            rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 1);
            if (cq == 0) s_Asum[rm] = rsum;
        }
    }
}

__global__ void split_k_reduce_bf16_kernel(
    const float* __restrict__ split_buf,
    __nv_bfloat16* __restrict__ out,
    int M, int N, int split_k) {
    int col2 = blockIdx.x * blockDim.x + threadIdx.x;
    int m = blockIdx.y;
    int half_N = N >> 1;
    if (col2 >= half_N || m >= M) return;

    float2 acc = make_float2(0.0f, 0.0f);
    int64_t stride = static_cast<int64_t>(M) * half_N;
    const float2* sb2 = reinterpret_cast<const float2*>(split_buf) + static_cast<int64_t>(m) * half_N + col2;
    for (int sk = 0; sk < split_k; ++sk) {
        float2 v = sb2[sk * stride];
        acc.x += v.x;
        acc.y += v.y;
    }
    reinterpret_cast<__nv_bfloat162*>(out + static_cast<int64_t>(m) * N)[col2] =
        __floats2bfloat162_rn(acc.x, acc.y);
}

template <int BM, bool M_LE8, bool SPLIT_K>
__global__ void w4a16_marlin_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint32_t* __restrict__ W_marlin,
    const uint16_t* __restrict__ scales_marlin,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ split_buf,
    int M, int N, int K, int split_k) {
    constexpr int MTILES = (BM == 16) ? 1 : 2;
    constexpr int ACC_REGS = M_LE8 ? 2 : 4;

    __shared__ __nv_bfloat16 s_A[BM][136];
    __shared__ float s_Asum[BM];

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int groupID = lane >> 2;
    int t = lane & 3;

    int m0 = SPLIT_K ? 0 : (blockIdx.y * BM);
    int sk = SPLIT_K ? blockIdx.y : 0;
    int n_tile = blockIdx.x * 4 + warp;

    int n_groups = K >> 7;
    int k_stages = n_groups << 1;
    int g_start = SPLIT_K ? ((sk * n_groups) / split_k) : 0;
    int g_end   = SPLIT_K ? (((sk + 1) * n_groups) / split_k) : n_groups;

    float acc[MTILES][2][ACC_REGS];
#pragma unroll
    for (int mt = 0; mt < MTILES; ++mt) {
#pragma unroll
        for (int st = 0; st < 2; ++st) {
#pragma unroll
            for (int r = 0; r < ACC_REGS; ++r) acc[mt][st][r] = 0.0f;
        }
    }

    const uint4* W_u4 = reinterpret_cast<const uint4*>(W_marlin) +
                        static_cast<int64_t>(n_tile) * k_stages * 32 + lane;
    const __half2* S_h2 = reinterpret_cast<const __half2*>(scales_marlin) +
                          static_cast<int64_t>(n_tile) * n_groups * 8 + t;

    for (int g = g_start; g < g_end; ++g) {
        load_sA_and_sum<BM>(x, M, K, m0, g << 7, tid, s_A, s_Asum);
        __syncthreads();

        if (n_tile * 16 < N) {
            uint4 w4_0 = W_u4[(static_cast<int64_t>(g) * 2 + 0) * 32];
            uint4 w4_1 = W_u4[(static_cast<int64_t>(g) * 2 + 1) * 32];

            uint32_t ws[2][4] = {
                {w4_0.x, w4_0.y, w4_1.x, w4_1.y},
                {w4_0.z, w4_0.w, w4_1.z, w4_1.w},
            };

            float ga[MTILES][2][4] = {};
#pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    int shift = ks * 8;
                    int k_off = wi * 32 + ks * 16;

                    uint32_t b0[2] = {
                        ((ws[0][wi] >> shift) & 0x000F000Fu) | 0x43004300u,
                        ((ws[0][wi] >> (shift + 4)) & 0x000F000Fu) | 0x43004300u,
                    };
                    uint32_t b1[2] = {
                        ((ws[1][wi] >> shift) & 0x000F000Fu) | 0x43004300u,
                        ((ws[1][wi] >> (shift + 4)) & 0x000F000Fu) | 0x43004300u,
                    };

#pragma unroll
                    for (int mt = 0; mt < MTILES; ++mt) {
                        uint32_t a[4];
                        a[0] = *reinterpret_cast<const uint32_t*>(&s_A[mt * 16 + groupID][k_off + t * 2]);
                        a[2] = *reinterpret_cast<const uint32_t*>(&s_A[mt * 16 + groupID][k_off + 8 + t * 2]);
                        if constexpr (M_LE8) {
                            a[1] = 0u;
                            a[3] = 0u;
                        } else {
                            a[1] = *reinterpret_cast<const uint32_t*>(&s_A[mt * 16 + groupID + 8][k_off + t * 2]);
                            a[3] = *reinterpret_cast<const uint32_t*>(&s_A[mt * 16 + groupID + 8][k_off + 8 + t * 2]);
                        }
                        mma_m16n8k16_bf16(ga[mt][0], a, b0);
                        mma_m16n8k16_bf16(ga[mt][1], a, b1);
                    }
                }
            }

            float2 sf0 = __half22float2(S_h2[static_cast<int64_t>(g) * 8]);
            float2 sf1 = __half22float2(S_h2[static_cast<int64_t>(g) * 8 + 4]);

#pragma unroll
            for (int mt = 0; mt < MTILES; ++mt) {
                float asum0 = s_Asum[mt * 16 + groupID] * 136.0f;
                acc[mt][0][0] = fmaf(ga[mt][0][0] - asum0, sf0.x, acc[mt][0][0]);
                acc[mt][0][1] = fmaf(ga[mt][0][1] - asum0, sf0.y, acc[mt][0][1]);
                acc[mt][1][0] = fmaf(ga[mt][1][0] - asum0, sf1.x, acc[mt][1][0]);
                acc[mt][1][1] = fmaf(ga[mt][1][1] - asum0, sf1.y, acc[mt][1][1]);
                if constexpr (!M_LE8) {
                    float asum1 = s_Asum[mt * 16 + groupID + 8] * 136.0f;
                    acc[mt][0][2] = fmaf(ga[mt][0][2] - asum1, sf0.x, acc[mt][0][2]);
                    acc[mt][0][3] = fmaf(ga[mt][0][3] - asum1, sf0.y, acc[mt][0][3]);
                    acc[mt][1][2] = fmaf(ga[mt][1][2] - asum1, sf1.x, acc[mt][1][2]);
                    acc[mt][1][3] = fmaf(ga[mt][1][3] - asum1, sf1.y, acc[mt][1][3]);
                }
            }
        }
        __syncthreads();
    }

    if (n_tile * 16 >= N) return;
    int col0 = n_tile * 16 + t * 2;
    int col1 = col0 + 8;

#pragma unroll
    for (int mt = 0; mt < MTILES; ++mt) {
        int r0 = m0 + mt * 16 + groupID;
        if (r0 < M) {
            if constexpr (SPLIT_K) {
                int64_t base0 = (static_cast<int64_t>(sk) * M + r0) * N + col0;
                int64_t base1 = (static_cast<int64_t>(sk) * M + r0) * N + col1;
                *reinterpret_cast<float2*>(split_buf + base0) = make_float2(acc[mt][0][0], acc[mt][0][1]);
                *reinterpret_cast<float2*>(split_buf + base1) = make_float2(acc[mt][1][0], acc[mt][1][1]);
            } else {
                *reinterpret_cast<__nv_bfloat162*>(out + static_cast<int64_t>(r0) * N + col0) =
                    __floats2bfloat162_rn(acc[mt][0][0], acc[mt][0][1]);
                *reinterpret_cast<__nv_bfloat162*>(out + static_cast<int64_t>(r0) * N + col1) =
                    __floats2bfloat162_rn(acc[mt][1][0], acc[mt][1][1]);
            }
        }
        if constexpr (!M_LE8) {
            int r1 = m0 + mt * 16 + groupID + 8;
            if (r1 < M) {
                if constexpr (SPLIT_K) {
                    int64_t base0 = (static_cast<int64_t>(sk) * M + r1) * N + col0;
                    int64_t base1 = (static_cast<int64_t>(sk) * M + r1) * N + col1;
                    *reinterpret_cast<float2*>(split_buf + base0) = make_float2(acc[mt][0][2], acc[mt][0][3]);
                    *reinterpret_cast<float2*>(split_buf + base1) = make_float2(acc[mt][1][2], acc[mt][1][3]);
                } else {
                    *reinterpret_cast<__nv_bfloat162*>(out + static_cast<int64_t>(r1) * N + col0) =
                        __floats2bfloat162_rn(acc[mt][0][2], acc[mt][0][3]);
                    *reinterpret_cast<__nv_bfloat162*>(out + static_cast<int64_t>(r1) * N + col1) =
                        __floats2bfloat162_rn(acc[mt][1][2], acc[mt][1][3]);
                }
            }
        }
    }
}

template <int BM, bool M_LE8, bool SPLIT_K>
__global__ void w8a16_marlin_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint32_t* __restrict__ W_marlin,
    const uint16_t* __restrict__ scales_marlin,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ split_buf,
    int M, int N, int K, int split_k) {
    constexpr int MTILES = (BM == 16) ? 1 : 2;
    constexpr int ACC_REGS = M_LE8 ? 2 : 4;

    __shared__ __nv_bfloat16 s_A[BM][136];

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int groupID = lane >> 2;
    int t = lane & 3;

    int m0 = SPLIT_K ? 0 : (blockIdx.y * BM);
    int sk = SPLIT_K ? blockIdx.y : 0;
    int n_tile = blockIdx.x * 4 + warp;

    int n_groups = K >> 7;
    int k_stages = n_groups << 1;
    int g_start = SPLIT_K ? ((sk * n_groups) / split_k) : 0;
    int g_end   = SPLIT_K ? (((sk + 1) * n_groups) / split_k) : n_groups;

    float acc[MTILES][2][ACC_REGS];
#pragma unroll
    for (int mt = 0; mt < MTILES; ++mt) {
#pragma unroll
        for (int st = 0; st < 2; ++st) {
#pragma unroll
            for (int r = 0; r < ACC_REGS; ++r) acc[mt][st][r] = 0.0f;
        }
    }

    const uint4* W_u4 = reinterpret_cast<const uint4*>(W_marlin) +
                        static_cast<int64_t>(n_tile) * k_stages * 64;
    const __half2* S_h2 = reinterpret_cast<const __half2*>(scales_marlin) +
                          static_cast<int64_t>(n_tile) * n_groups * 8 + t;

    for (int g = g_start; g < g_end; ++g) {
        load_sA_and_sum<BM>(x, M, K, m0, g << 7, tid, s_A, nullptr);
        __syncthreads();

        if (n_tile * 16 < N) {
            float ga[MTILES][2][4] = {};
#pragma unroll
            for (int ks_half = 0; ks_half < 2; ++ks_half) {
                int64_t st_base = static_cast<int64_t>(g * 2 + ks_half) * 64;
                uint4 w_sub0 = W_u4[st_base + lane];
                uint4 w_sub1 = W_u4[st_base + 32 + lane];
                uint32_t ws0[4] = {w_sub0.x, w_sub0.y, w_sub0.z, w_sub0.w};
                uint32_t ws1[4] = {w_sub1.x, w_sub1.y, w_sub1.z, w_sub1.w};

#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    int k_off = ks_half * 64 + q * 16;
                    uint32_t b0[2], b1[2];
                    unpack_w8_pair(ws0[q], b0[0], b0[1]);
                    unpack_w8_pair(ws1[q], b1[0], b1[1]);

#pragma unroll
                    for (int mt = 0; mt < MTILES; ++mt) {
                        uint32_t a[4];
                        a[0] = *reinterpret_cast<const uint32_t*>(&s_A[mt * 16 + groupID][k_off + t * 2]);
                        a[2] = *reinterpret_cast<const uint32_t*>(&s_A[mt * 16 + groupID][k_off + 8 + t * 2]);
                        if constexpr (M_LE8) {
                            a[1] = 0u;
                            a[3] = 0u;
                        } else {
                            a[1] = *reinterpret_cast<const uint32_t*>(&s_A[mt * 16 + groupID + 8][k_off + t * 2]);
                            a[3] = *reinterpret_cast<const uint32_t*>(&s_A[mt * 16 + groupID + 8][k_off + 8 + t * 2]);
                        }
                        mma_m16n8k16_bf16(ga[mt][0], a, b0);
                        mma_m16n8k16_bf16(ga[mt][1], a, b1);
                    }
                }
            }

            float2 sf0 = __half22float2(S_h2[static_cast<int64_t>(g) * 8]);
            float2 sf1 = __half22float2(S_h2[static_cast<int64_t>(g) * 8 + 4]);

#pragma unroll
            for (int mt = 0; mt < MTILES; ++mt) {
                acc[mt][0][0] = fmaf(ga[mt][0][0], sf0.x, acc[mt][0][0]);
                acc[mt][0][1] = fmaf(ga[mt][0][1], sf0.y, acc[mt][0][1]);
                acc[mt][1][0] = fmaf(ga[mt][1][0], sf1.x, acc[mt][1][0]);
                acc[mt][1][1] = fmaf(ga[mt][1][1], sf1.y, acc[mt][1][1]);
                if constexpr (!M_LE8) {
                    acc[mt][0][2] = fmaf(ga[mt][0][2], sf0.x, acc[mt][0][2]);
                    acc[mt][0][3] = fmaf(ga[mt][0][3], sf0.y, acc[mt][0][3]);
                    acc[mt][1][2] = fmaf(ga[mt][1][2], sf1.x, acc[mt][1][2]);
                    acc[mt][1][3] = fmaf(ga[mt][1][3], sf1.y, acc[mt][1][3]);
                }
            }
        }
        __syncthreads();
    }

    if (n_tile * 16 >= N) return;
    int col0 = n_tile * 16 + t * 2;
    int col1 = col0 + 8;

#pragma unroll
    for (int mt = 0; mt < MTILES; ++mt) {
        int r0 = m0 + mt * 16 + groupID;
        if (r0 < M) {
            if constexpr (SPLIT_K) {
                int64_t base0 = (static_cast<int64_t>(sk) * M + r0) * N + col0;
                int64_t base1 = (static_cast<int64_t>(sk) * M + r0) * N + col1;
                *reinterpret_cast<float2*>(split_buf + base0) = make_float2(acc[mt][0][0], acc[mt][0][1]);
                *reinterpret_cast<float2*>(split_buf + base1) = make_float2(acc[mt][1][0], acc[mt][1][1]);
            } else {
                *reinterpret_cast<__nv_bfloat162*>(out + static_cast<int64_t>(r0) * N + col0) =
                    __floats2bfloat162_rn(acc[mt][0][0], acc[mt][0][1]);
                *reinterpret_cast<__nv_bfloat162*>(out + static_cast<int64_t>(r0) * N + col1) =
                    __floats2bfloat162_rn(acc[mt][1][0], acc[mt][1][1]);
            }
        }
        if constexpr (!M_LE8) {
            int r1 = m0 + mt * 16 + groupID + 8;
            if (r1 < M) {
                if constexpr (SPLIT_K) {
                    int64_t base0 = (static_cast<int64_t>(sk) * M + r1) * N + col0;
                    int64_t base1 = (static_cast<int64_t>(sk) * M + r1) * N + col1;
                    *reinterpret_cast<float2*>(split_buf + base0) = make_float2(acc[mt][0][2], acc[mt][0][3]);
                    *reinterpret_cast<float2*>(split_buf + base1) = make_float2(acc[mt][1][2], acc[mt][1][3]);
                } else {
                    *reinterpret_cast<__nv_bfloat162*>(out + static_cast<int64_t>(r1) * N + col0) =
                        __floats2bfloat162_rn(acc[mt][0][2], acc[mt][0][3]);
                    *reinterpret_cast<__nv_bfloat162*>(out + static_cast<int64_t>(r1) * N + col1) =
                        __floats2bfloat162_rn(acc[mt][1][2], acc[mt][1][3]);
                }
            }
        }
    }
}

int compute_marlin_split_k(int M, int N, int K) {
    if (M > 16) return 1;
    int n_blocks = (N + 63) / 64;
    int n_groups = K >> 7;
    int split_k = 1;
    if (n_blocks <= 96 && n_groups >= 128) split_k = 8;
    else if (n_blocks <= 32 && n_groups >= 32) split_k = 8;
    else if (n_blocks <= 96 && n_groups >= 32) split_k = 6;
    else if (n_blocks <= 300 && n_groups >= 16) split_k = 2;
    while (split_k > 1 &&
           (split_k > n_groups ||
            static_cast<int64_t>(split_k) * M * N > MARLIN_SPLIT_MAX_FLOATS)) {
        split_k = (split_k == 8) ? 6 : (split_k == 6 ? 4 : split_k / 2);
    }
    return (split_k < 1) ? 1 : split_k;
}

}  // namespace

void launch_w4a16_marlin(
    const __nv_bfloat16* x, const uint32_t* W_marlin, const uint16_t* scales_marlin,
    __nv_bfloat16* out, int M, int N, int K, cudaStream_t s) {
    if (M <= 0) return;
    int n_blocks = (N + 63) / 64;
    int split_k = compute_marlin_split_k(M, N, K);
    float* sb = (split_k > 1) ? get_marlin_split_buf() : nullptr;
    if (split_k > 1 && sb == nullptr) split_k = 1;

    if (M <= 8) {
        if (split_k > 1) {
            dim3 grid(n_blocks, split_k);
            w4a16_marlin_kernel<16, true, true><<<grid, 128, 0, s>>>(
                x, W_marlin, scales_marlin, out, sb, M, N, K, split_k);
            dim3 rgrid((N / 2 + 255) / 256, M);
            split_k_reduce_bf16_kernel<<<rgrid, 256, 0, s>>>(sb, out, M, N, split_k);
        } else {
            dim3 grid(n_blocks, 1);
            w4a16_marlin_kernel<16, true, false><<<grid, 128, 0, s>>>(
                x, W_marlin, scales_marlin, out, nullptr, M, N, K, 1);
        }
        return;
    }
    if (M <= 16) {
        if (split_k > 1) {
            dim3 grid(n_blocks, split_k);
            w4a16_marlin_kernel<16, false, true><<<grid, 128, 0, s>>>(
                x, W_marlin, scales_marlin, out, sb, M, N, K, split_k);
            dim3 rgrid((N / 2 + 255) / 256, M);
            split_k_reduce_bf16_kernel<<<rgrid, 256, 0, s>>>(sb, out, M, N, split_k);
        } else {
            dim3 grid(n_blocks, 1);
            w4a16_marlin_kernel<16, false, false><<<grid, 128, 0, s>>>(
                x, W_marlin, scales_marlin, out, nullptr, M, N, K, 1);
        }
        return;
    }
    dim3 grid(n_blocks, (M + 31) / 32);
    w4a16_marlin_kernel<32, false, false><<<grid, 128, 0, s>>>(
        x, W_marlin, scales_marlin, out, nullptr, M, N, K, 1);
}

void launch_w8a16_marlin(
    const __nv_bfloat16* x, const uint32_t* W_marlin, const uint16_t* scales_marlin,
    __nv_bfloat16* out, int M, int N, int K, cudaStream_t s) {
    if (M <= 0) return;
    int n_blocks = (N + 63) / 64;
    int split_k = compute_marlin_split_k(M, N, K);
    float* sb = (split_k > 1) ? get_marlin_split_buf() : nullptr;
    if (split_k > 1 && sb == nullptr) split_k = 1;

    if (M <= 8) {
        if (split_k > 1) {
            dim3 grid(n_blocks, split_k);
            w8a16_marlin_kernel<16, true, true><<<grid, 128, 0, s>>>(
                x, W_marlin, scales_marlin, out, sb, M, N, K, split_k);
            dim3 rgrid((N / 2 + 255) / 256, M);
            split_k_reduce_bf16_kernel<<<rgrid, 256, 0, s>>>(sb, out, M, N, split_k);
        } else {
            dim3 grid(n_blocks, 1);
            w8a16_marlin_kernel<16, true, false><<<grid, 128, 0, s>>>(
                x, W_marlin, scales_marlin, out, nullptr, M, N, K, 1);
        }
        return;
    }
    if (M <= 16) {
        if (split_k > 1) {
            dim3 grid(n_blocks, split_k);
            w8a16_marlin_kernel<16, false, true><<<grid, 128, 0, s>>>(
                x, W_marlin, scales_marlin, out, sb, M, N, K, split_k);
            dim3 rgrid((N / 2 + 255) / 256, M);
            split_k_reduce_bf16_kernel<<<rgrid, 256, 0, s>>>(sb, out, M, N, split_k);
        } else {
            dim3 grid(n_blocks, 1);
            w8a16_marlin_kernel<16, false, false><<<grid, 128, 0, s>>>(
                x, W_marlin, scales_marlin, out, nullptr, M, N, K, 1);
        }
        return;
    }
    dim3 grid(n_blocks, (M + 31) / 32);
    w8a16_marlin_kernel<32, false, false><<<grid, 128, 0, s>>>(
        x, W_marlin, scales_marlin, out, nullptr, M, N, K, 1);
}

// ============================================================================
// 11. GPU Sampling, Penalties, Softmax, Top-K/Top-P, and MTP Rejection Kernels
// ============================================================================
__global__ void apply_penalties_bf16_kernel(
    __nv_bfloat16* __restrict__ logits, int V,
    const int32_t* __restrict__ d_seen_tokens, int num_seen,
    float rep_penalty, float pres_penalty) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int m = blockIdx.y;
    if (idx >= num_seen) return;
    int tok = d_seen_tokens[idx];
    if (tok < 0 || tok >= V) return;
    int64_t off = static_cast<int64_t>(m) * V + tok;
    float v = bf16_to_f32(logits[off]);
    if (rep_penalty != 1.0f) {
        v = (v > 0.0f) ? (v / rep_penalty) : (v * rep_penalty);
    }
    if (pres_penalty != 0.0f) {
        v -= pres_penalty;
    }
    logits[off] = __float2bfloat16(v);
}

void launch_apply_penalties_bf16(
    __nv_bfloat16* logits, int M, int V,
    const int32_t* d_seen_tokens, int num_seen,
    float rep_penalty, float pres_penalty, cudaStream_t s) {
    if (num_seen <= 0 || M <= 0 || (rep_penalty == 1.0f && pres_penalty == 0.0f)) return;
    dim3 grid((num_seen + 255) / 256, M);
    apply_penalties_bf16_kernel<<<grid, 256, 0, s>>>(
        logits, V, d_seen_tokens, num_seen, rep_penalty, pres_penalty);
}

__global__ void softmax_max_stage1_kernel(
    const __nv_bfloat16* __restrict__ logits, int V, int chunks, float* __restrict__ max_chunks) {
    int c = blockIdx.x;
    int m = blockIdx.y;
    const __nv_bfloat16* row = logits + static_cast<int64_t>(m) * V;
    int cs = (V + chunks - 1) / chunks;
    int s = c * cs;
    int e = min(V, s + cs);
    float mx = -1e30f;
    for (int i = s + threadIdx.x; i < e; i += blockDim.x) {
        mx = fmaxf(mx, bf16_to_f32(row[i]));
    }
    mx = block_reduce_max_256(mx);
    if (threadIdx.x == 0) max_chunks[m * chunks + c] = mx;
}

__global__ void softmax_max_stage2_kernel(
    const float* __restrict__ max_chunks, int chunks, float* __restrict__ row_max) {
    int m = blockIdx.x;
    float mx = (threadIdx.x < chunks) ? max_chunks[m * chunks + threadIdx.x] : -1e30f;
    mx = block_reduce_max_256(mx);
    if (threadIdx.x == 0) row_max[m] = mx;
}

__global__ void softmax_exp_stage1_kernel(
    const __nv_bfloat16* __restrict__ logits, float* __restrict__ probs_out,
    int V, int chunks, float inv_temp, const float* __restrict__ row_max,
    float* __restrict__ sum_chunks) {
    int c = blockIdx.x;
    int m = blockIdx.y;
    const __nv_bfloat16* row = logits + static_cast<int64_t>(m) * V;
    float* pout = probs_out + static_cast<int64_t>(m) * V;
    float rmx = row_max[m];
    int cs = (V + chunks - 1) / chunks;
    int s = c * cs;
    int e = min(V, s + cs);
    float sum = 0.0f;
    for (int i = s + threadIdx.x; i < e; i += blockDim.x) {
        float e_val = expf((bf16_to_f32(row[i]) - rmx) * inv_temp);
        pout[i] = e_val;
        sum += e_val;
    }
    sum = block_reduce_sum_256(sum);
    if (threadIdx.x == 0) sum_chunks[m * chunks + c] = sum;
}

__global__ void softmax_sum_stage2_kernel(
    const float* __restrict__ sum_chunks, int chunks, float* __restrict__ row_sum) {
    int m = blockIdx.x;
    float sum = (threadIdx.x < chunks) ? sum_chunks[m * chunks + threadIdx.x] : 0.0f;
    sum = block_reduce_sum_256(sum);
    if (threadIdx.x == 0) row_sum[m] = fmaxf(sum, 1e-30f);
}

__global__ void softmax_norm_stage1_kernel(
    float* __restrict__ probs_out, int V, int chunks, float min_p,
    const float* __restrict__ row_sum, float* __restrict__ sum_chunks) {
    int c = blockIdx.x;
    int m = blockIdx.y;
    float* pout = probs_out + static_cast<int64_t>(m) * V;
    float inv_sum = 1.0f / row_sum[m];
    float cutoff = min_p * inv_sum;  // since p_max unnormalized == exp(0) == 1.0
    int cs = (V + chunks - 1) / chunks;
    int s = c * cs;
    int e = min(V, s + cs);
    float kept_sum = 0.0f;
    for (int i = s + threadIdx.x; i < e; i += blockDim.x) {
        float p = pout[i] * inv_sum;
        if (min_p > 0.0f && p < cutoff) p = 0.0f;
        pout[i] = p;
        kept_sum += p;
    }
    if (min_p > 0.0f && sum_chunks != nullptr) {
        kept_sum = block_reduce_sum_256(kept_sum);
        if (threadIdx.x == 0) sum_chunks[m * chunks + c] = kept_sum;
    }
}

__global__ void probs_div_kernel(float* __restrict__ probs_out, int V, const float* __restrict__ row_sum) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int m = blockIdx.y;
    if (i < V) {
        float inv = 1.0f / fmaxf(row_sum[m], 1e-30f);
        probs_out[static_cast<int64_t>(m) * V + i] *= inv;
    }
}

void launch_softmax_probs_bf16(
    const __nv_bfloat16* logits, float* probs_out, int M, int V,
    float inv_temp, float min_p, float* d_scratch, cudaStream_t s) {
    if (M <= 0) return;
    constexpr int chunks = 256;
    float* max_chunks = d_scratch;
    float* sum_chunks = d_scratch + M * chunks;
    float* row_max = d_scratch + 2 * M * chunks;
    float* row_sum = row_max + M;

    dim3 g1(chunks, M);
    softmax_max_stage1_kernel<<<g1, 256, 0, s>>>(logits, V, chunks, max_chunks);
    softmax_max_stage2_kernel<<<M, 256, 0, s>>>(max_chunks, chunks, row_max);
    softmax_exp_stage1_kernel<<<g1, 256, 0, s>>>(logits, probs_out, V, chunks, inv_temp, row_max, sum_chunks);
    softmax_sum_stage2_kernel<<<M, 256, 0, s>>>(sum_chunks, chunks, row_sum);
    if (min_p > 0.0f) {
        softmax_norm_stage1_kernel<<<g1, 256, 0, s>>>(probs_out, V, chunks, min_p, row_sum, sum_chunks);
        softmax_sum_stage2_kernel<<<M, 256, 0, s>>>(sum_chunks, chunks, row_sum);
        dim3 gd((V + 255) / 256, M);
        probs_div_kernel<<<gd, 256, 0, s>>>(probs_out, V, row_sum);
    } else {
        softmax_norm_stage1_kernel<<<g1, 256, 0, s>>>(probs_out, V, chunks, 0.0f, row_sum, nullptr);
    }
}

__device__ __forceinline__ float block_reduce_sum_1024(float v, int& cnt, float& mx) {
    __shared__ float s_sum[32];
    __shared__ int s_cnt[32];
    __shared__ float s_mx[32];
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    v = warp_reduce_sum(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        cnt += __shfl_xor_sync(0xFFFFFFFFu, cnt, off);
        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
    }
    if (lane == 0) {
        s_sum[warp] = v;
        s_cnt[warp] = cnt;
        s_mx[warp] = mx;
    }
    __syncthreads();
    if (warp == 0) {
        float ws = s_sum[lane];
        int wc = s_cnt[lane];
        float wm = s_mx[lane];
        ws = warp_reduce_sum(ws);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            wc += __shfl_xor_sync(0xFFFFFFFFu, wc, off);
            wm = fmaxf(wm, __shfl_xor_sync(0xFFFFFFFFu, wm, off));
        }
        if (lane == 0) {
            s_sum[0] = ws;
            s_cnt[0] = wc;
            s_mx[0] = wm;
        }
    }
    __syncthreads();
    cnt = s_cnt[0];
    mx = s_mx[0];
    return s_sum[0];
}

__global__ void topk_topp_filter_kernel(
    float* __restrict__ probs, int V, int top_k, float top_p,
    float* __restrict__ c_vals, int32_t* __restrict__ c_idxs) {
    __shared__ int s_compact_cnt;
    __shared__ int s_tie_budget;
    __shared__ float s_keep_sum;
    int tid = threadIdx.x;
    if (tid == 0) {
        s_compact_cnt = 0;
        s_tie_budget = 0;
        s_keep_sum = 0.0f;
    }
    __syncthreads();

    float l_sum = 0.0f;
    int l_cnt = 0;
    float l_mx = 0.0f;
    for (int i = tid; i < V; i += 1024) {
        float p = probs[i];
        l_mx = fmaxf(l_mx, p);
        if (p > 1e-6f) {
            l_sum += p;
            ++l_cnt;
            int slot = atomicAdd(&s_compact_cnt, 1);
            if (slot < 8192) {
                c_vals[slot] = p;
                c_idxs[slot] = i;
            }
        }
    }
    float p_max = l_mx;
    float sum_gt = block_reduce_sum_1024(l_sum, l_cnt, p_max);
    int n_comp = s_compact_cnt;
    bool use_compact = (n_comp > 0 && n_comp <= 8192) &&
                       (top_p >= 0.9999f || sum_gt >= top_p) &&
                       (top_k <= 0 || n_comp >= top_k);

    int search_n = use_compact ? n_comp : V;
    auto get_val = [&](int idx) -> float {
        return use_compact ? c_vals[idx] : probs[idx];
    };

    // 1. Find Top-K cutoff `tau_k` (if active)
    float tau_k = 0.0f;
    float sum_after_k = 1.0f;
    if (top_k > 0 && top_k < V) {
        float lo = 0.0f, hi = p_max;
        for (int it = 0; it < 26; ++it) {
            float mid = 0.5f * (lo + hi);
            int c_ge = 0;
            float dummy_s = 0.0f, dummy_m = 0.0f;
            for (int i = tid; i < search_n; i += 1024) {
                if (get_val(i) >= mid) ++c_ge;
            }
            block_reduce_sum_1024(dummy_s, c_ge, dummy_m);
            if (c_ge >= top_k) lo = mid;
            else hi = mid;
        }
        tau_k = lo;

        // Exact count strictly > tau_k and sum of top-k
        float s_gt = 0.0f, dm = 0.0f;
        int c_gt = 0;
        for (int i = tid; i < search_n; i += 1024) {
            float v = get_val(i);
            if (v > tau_k) { ++c_gt; s_gt += v; }
        }
        float sum_strict = block_reduce_sum_1024(s_gt, c_gt, dm);
        int rem_ties = max(0, top_k - c_gt);
        sum_after_k = sum_strict + static_cast<float>(rem_ties) * tau_k;
    }

    // 2. Find Top-P cutoff `tau_p` (relative to kept sum)
    float tau = tau_k;
    if (top_p < 0.9999f) {
        float target_sum = top_p * sum_after_k;
        float lo = tau_k, hi = p_max;
        for (int it = 0; it < 26; ++it) {
            float mid = 0.5f * (lo + hi);
            float s_ge = 0.0f, dm = 0.0f;
            int dc = 0;
            for (int i = tid; i < search_n; i += 1024) {
                float v = get_val(i);
                if (v >= mid) s_ge += v;
            }
            s_ge = block_reduce_sum_1024(s_ge, dc, dm);
            if (s_ge >= target_sum) lo = mid;
            else hi = mid;
        }
        tau = fmaxf(tau_k, lo);
    }

    // Compute exact tie budget at `tau` if `top_k > 0`
    float s_gt = 0.0f, dm = 0.0f;
    int c_gt = 0;
    for (int i = tid; i < V; i += 1024) {
        float p = probs[i];
        if (p > tau) { ++c_gt; s_gt += p; }
    }
    float total_kept_gt = block_reduce_sum_1024(s_gt, c_gt, dm);
    if (tid == 0) {
        if (top_k > 0 && top_k < V) {
            s_tie_budget = max(0, top_k - c_gt);
        } else {
            s_tie_budget = V;
        }
        s_keep_sum = total_kept_gt;
    }
    __syncthreads();

    for (int i = tid; i < V; i += 1024) {
        float p = probs[i];
        if (p > tau) {
            // keep
        } else if (p == tau && tau > 0.0f) {
            int old = atomicSub(&s_tie_budget, 1);
            if (old > 0) {
                atomicAdd(&s_keep_sum, p);
            } else {
                probs[i] = 0.0f;
            }
        } else {
            probs[i] = 0.0f;
        }
    }
    __syncthreads();

    float inv = (s_keep_sum > 1e-30f) ? (1.0f / s_keep_sum) : 0.0f;
    if (inv > 0.0f) {
        for (int i = tid; i < V; i += 1024) {
            if (probs[i] > 0.0f) probs[i] *= inv;
        }
    } else if (tid == 0) {
        probs[0] = 1.0f;
    }
}

void launch_topk_topp_filter_probs(
    float* probs_row, int V, int top_k, float top_p, float* d_scratch, cudaStream_t s) {
    if (top_p >= 0.9999f && (top_k <= 0 || top_k >= V)) return;
    topk_topp_filter_kernel<<<1, 1024, 0, s>>>(
        probs_row, V, top_k, top_p, d_scratch, reinterpret_cast<int32_t*>(d_scratch + 8192));
}

__device__ __forceinline__ float block_inclusive_scan_256(float val, float& block_total) {
    __shared__ float warp_totals[8];
    __shared__ float s_tot;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        float n = __shfl_up_sync(0xFFFFFFFFu, val, off);
        if (lane >= off) val += n;
    }
    if (lane == 31) warp_totals[warp] = val;
    __syncthreads();

    if (warp == 0) {
        float wt = (lane < 8) ? warp_totals[lane] : 0.0f;
#pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            float n = __shfl_up_sync(0xFFFFFFFFu, wt, off);
            if (lane >= off) wt += n;
        }
        if (lane < 8) warp_totals[lane] = wt;
        if (lane == 7) s_tot = wt;
    }
    __syncthreads();

    float add = (warp > 0) ? warp_totals[warp - 1] : 0.0f;
    block_total = s_tot;
    return val + add;
}

__global__ void sample_chunk_sums_kernel(
    const float* __restrict__ probs, int V, int chunks, float* __restrict__ chunk_sums) {
    int c = blockIdx.x;
    int cs = (V + chunks - 1) / chunks;
    int s = c * cs;
    int e = min(V, s + cs);
    float sum = 0.0f;
    for (int i = s + threadIdx.x; i < e; i += blockDim.x) {
        sum += probs[i];
    }
    sum = block_reduce_sum_256(sum);
    if (threadIdx.x == 0) chunk_sums[c] = sum;
}

__global__ void sample_pick_kernel(
    const float* __restrict__ probs_row, const float* __restrict__ fallback_row,
    int V, int chunks, float u_rand, float* __restrict__ chunk_sums,
    int32_t* __restrict__ out_tok, float* __restrict__ out_prob) {
    __shared__ int win_c;
    __shared__ float win_rem;
    __shared__ int picked_tok;
    int tid = threadIdx.x;

    float cs_val = (tid < chunks) ? chunk_sums[tid] : 0.0f;
    float total = 0.0f;
    float c_incl = block_inclusive_scan_256(cs_val, total);
    float c_excl = c_incl - cs_val;

    const float* active = probs_row;
    if (total <= 1e-8f && fallback_row != nullptr) {
        active = fallback_row;
        int cs = (V + chunks - 1) / chunks;
        int s = tid * cs;
        int e = min(V, s + cs);
        float sum = 0.0f;
        for (int i = s; i < e; ++i) sum += active[i];
        cs_val = sum;
        c_incl = block_inclusive_scan_256(cs_val, total);
        c_excl = c_incl - cs_val;
    }

    if (total <= 0.0f) {
        if (tid == 0) {
            *out_tok = 0;
            *out_prob = active[0];
        }
        return;
    }

    float target = u_rand * total;
    if (tid == 0) win_c = chunks;
    __syncthreads();

    bool hit = (tid < chunks && cs_val > 0.0f && c_excl <= target && c_incl >= target);
    if (hit) {
        atomicMin(&win_c, tid);
    }
    __syncthreads();

    if (win_c >= chunks) {
        if (tid == 0) win_c = -1;
        __syncthreads();
        if (cs_val > 0.0f) atomicMax(&win_c, tid);
        __syncthreads();
        if (win_c < 0) win_c = 0;
        __syncthreads();
    }

    if (tid == win_c) {
        win_rem = fmaxf(0.0f, target - c_excl);
    }
    if (tid == 0) picked_tok = V;
    __syncthreads();

    int c = win_c;
    float rem = win_rem;
    int cs = (V + chunks - 1) / chunks;
    int s = c * cs;
    int e = min(V, s + cs);
    float running = 0.0f;
    int last_nz = s;

    for (int base = s; base < e; base += 256) {
        int idx = base + tid;
        float pv = (idx < e) ? active[idx] : 0.0f;
        float wtot = 0.0f;
        float w_incl = block_inclusive_scan_256(pv, wtot);
        float p_excl = running + (w_incl - pv);
        float p_incl = running + w_incl;
        if (idx < e && pv > 0.0f) {
            last_nz = idx;
            if (p_excl <= rem && p_incl >= rem) {
                atomicMin(&picked_tok, idx);
            }
        }
        __syncthreads();
        if (picked_tok < V) break;
        running += wtot;
    }

    if (picked_tok >= V) {
        // Pick largest index > 0 inside winning chunk
        __shared__ int fallback_idx;
        if (tid == 0) fallback_idx = s;
        __syncthreads();
        if (last_nz > s) atomicMax(&fallback_idx, last_nz);
        __syncthreads();
        if (tid == 0) picked_tok = fallback_idx;
        __syncthreads();
    }

    if (tid == 0) {
        int tok = min(picked_tok, V - 1);
        *out_tok = tok;
        *out_prob = active[tok];
    }
}

void launch_sample_from_probs(
    const float* probs_row, const float* fallback_row, int V, float u_rand,
    int32_t* d_out_tok, float* d_out_prob, float* d_chunk_sums, cudaStream_t s) {
    constexpr int chunks = 256;
    sample_chunk_sums_kernel<<<chunks, 256, 0, s>>>(probs_row, V, chunks, d_chunk_sums);
    sample_pick_kernel<<<1, 256, 0, s>>>(
        probs_row, fallback_row, V, chunks, u_rand, d_chunk_sums, d_out_tok, d_out_prob);
}

__global__ void gather_draft_probs_kernel(
    const float* __restrict__ target_probs, const int32_t* __restrict__ draft_toks,
    float* __restrict__ out_p, int K, int V) {
    int i = threadIdx.x;
    if (i < K) {
        int tok = draft_toks[i];
        out_p[i] = (tok >= 0 && tok < V) ? target_probs[static_cast<int64_t>(i) * V + tok] : 0.0f;
    }
}

void launch_gather_draft_probs(
    const float* target_probs, const int32_t* d_draft_toks,
    float* d_out_p, int K, int V, cudaStream_t s) {
    gather_draft_probs_kernel<<<1, 32, 0, s>>>(target_probs, d_draft_toks, d_out_p, K, V);
}

__global__ void copy_float_kernel(const float* __restrict__ src, float* __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

__global__ void sub_draft_probs_kernel(
    float* __restrict__ out_residual, const float* __restrict__ draft_prob_row,
    const int64_t* __restrict__ draft_vocab_ids, int V, int draft_V) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= draft_V) return;
    int64_t full_id = draft_vocab_ids[j];
    if (full_id >= 0 && full_id < V) {
        out_residual[full_id] = fmaxf(0.0f, out_residual[full_id] - draft_prob_row[j]);
    }
}

void launch_residual_probs(
    const float* target_prob_row, const float* draft_prob_row,
    const int64_t* draft_vocab_ids, int V, int draft_V,
    float* out_residual_row, cudaStream_t s) {
    copy_float_kernel<<<(V + 255) / 256, 256, 0, s>>>(target_prob_row, out_residual_row, V);
    sub_draft_probs_kernel<<<(draft_V + 255) / 256, 256, 0, s>>>(
        out_residual_row, draft_prob_row, draft_vocab_ids, V, draft_V);
}

void init_kernel_attributes() {
    get_marlin_split_buf();
    cudaFuncSetAttribute(w4a16_gemv_m1_kernel<8>,
                         cudaFuncAttributePreferredSharedMemoryCarveout,
                         cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(w8a16_gemv_m1_kernel<16>,
                         cudaFuncAttributePreferredSharedMemoryCarveout,
                         cudaSharedmemCarveoutMaxShared);
}

}  // namespace qwen
