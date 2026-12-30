#include "kernels.cuh"
#include "../../common/paired_sum.cuh"
#include "../../common/wht4.cuh"

#include <cmath>
#include <cstdio>
#include <mma.h>
#include <type_traits>

namespace qwen {

using cuda_engines::pack_wht4_8;
using cuda_engines::quant_wht4_scalar;
using cuda_engines::wht256_rademacher_warp;
using cuda_engines::wht4_dequant_nibble;
using cuda_engines::wht4_load_lut_reg;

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

// Keep the broadcast result separate from partial sums in each block
// reduction. The next call may start writing partials while a slower warp
// still reads the result. Its first barrier protects the next result write.
__device__ __forceinline__ float block_reduce_sum_256(float v) {
    __shared__ float smem[8];
    __shared__ float result;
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
        if (lane == 0) result = total;
    }
    __syncthreads();
    return result;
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
    __shared__ float result;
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
        if (lane == 0) result = total;
    }
    __syncthreads();
    return result;
}

__device__ __forceinline__ float block_reduce_max_256(float v) {
    __shared__ float smem[8];
    __shared__ float result;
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
        if (lane == 0) result = total;
    }
    __syncthreads();
    return result;
}

__device__ __forceinline__ float block_reduce_sum_128(float v) {
    __shared__ float smem[4];
    __shared__ float result;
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
        if (lane == 0) result = total;
    }
    __syncthreads();
    return result;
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

__device__ __forceinline__ uint32_t cvta_smem_u32(const void* smem_ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
}

__device__ __forceinline__ void cp_async_cg_16_zero(
    void* smem_ptr, const void* glob_ptr, bool pred) {
    uint32_t saddr = cvta_smem_u32(smem_ptr);
    int src_size = pred ? 16 : 0;
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(saddr), "l"(glob_ptr), "r"(src_size)
        : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait_group() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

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
template <int Hidden = 0>
__global__ void gemma_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint16_t* __restrict__ weight_bf16,
    __nv_bfloat16* __restrict__ out,
    int hidden, float eps) {
    int t = blockIdx.x;
    const __nv_bfloat16* src = x + static_cast<int64_t>(t) * hidden;
    __nv_bfloat16* dst = out + static_cast<int64_t>(t) * hidden;

    if constexpr (Hidden > 0) {
        float values[Hidden / 256];
        float weights[Hidden / 256];
#pragma unroll
        for (int index = 0; index < Hidden / 256; ++index) {
            values[index] = bf16_to_f32(src[threadIdx.x + index * 256]);
            weights[index] = bf16_bits_to_f32(weight_bf16[threadIdx.x + index * 256]) + 1.0f;
        }
        float sum = 0.0f;
#pragma unroll
        for (int index = 0; index < Hidden / 256; ++index) sum += values[index] * values[index];
        float inverse = rsqrtf(block_reduce_sum_256(sum) / static_cast<float>(Hidden) + eps);
#pragma unroll
        for (int index = 0; index < Hidden / 256; ++index)
            dst[threadIdx.x + index * 256] = __float2bfloat16(values[index] * inverse * weights[index]);
        return;
    }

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

template <int Hidden = 0>
__global__ void fused_add_gemma_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ residual,
    const uint16_t* __restrict__ weight_bf16,
    __nv_bfloat16* __restrict__ out,
    int hidden, float eps) {
    int t = blockIdx.x;
    int64_t base = static_cast<int64_t>(t) * hidden;

    if constexpr (Hidden > 0) {
        float values[Hidden / 256];
        float weights[Hidden / 256];
#pragma unroll
        for (int index = 0; index < Hidden / 256; ++index) {
            int64_t offset = base + threadIdx.x + index * 256;
            __nv_bfloat16 value = __float2bfloat16(bf16_to_f32(residual[offset]) + bf16_to_f32(x[offset]));
            residual[offset] = value;
            values[index] = bf16_to_f32(value);
            weights[index] = bf16_bits_to_f32(weight_bf16[threadIdx.x + index * 256]) + 1.0f;
        }
        float sum = 0.0f;
#pragma unroll
        for (int index = 0; index < Hidden / 256; ++index) sum += values[index] * values[index];
        float inverse = rsqrtf(block_reduce_sum_256(sum) / static_cast<float>(Hidden) + eps);
#pragma unroll
        for (int index = 0; index < Hidden / 256; ++index)
            out[base + threadIdx.x + index * 256] = __float2bfloat16(values[index] * inverse * weights[index]);
        return;
    }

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
    if (hidden == 5120)
        gemma_rmsnorm_kernel<5120><<<T, 256, 0, s>>>(x, weight_bf16, out, hidden, eps);
    else
        gemma_rmsnorm_kernel<><<<T, 256, 0, s>>>(x, weight_bf16, out, hidden, eps);
}

void launch_fused_add_gemma_rmsnorm(
    const __nv_bfloat16* x, __nv_bfloat16* residual,
    const uint16_t* weight_bf16, __nv_bfloat16* out,
    int T, int hidden, float eps, cudaStream_t s) {
    if (hidden == 5120)
        fused_add_gemma_rmsnorm_kernel<5120><<<T, 256, 0, s>>>(x, residual, weight_bf16, out, hidden, eps);
    else
        fused_add_gemma_rmsnorm_kernel<><<<T, 256, 0, s>>>(x, residual, weight_bf16, out, hidden, eps);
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
    int M, int N, int K, const uint16_t* paired_weights = nullptr, __nv_bfloat16* paired_out = nullptr) {
    int m = blockIdx.y;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (paired_weights && row >= N) {
        row -= N;
        W_bf16 = paired_weights;
        out = paired_out;
    }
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

template <int M_VAL>
__global__ void bf16_linear_small_m_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint16_t* __restrict__ W_bf16,
    __nv_bfloat16* __restrict__ out,
    int N, int K) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= N) return;

    int K_u4 = K >> 3;
    const uint4* w_u4 = reinterpret_cast<const uint4*>(W_bf16 + static_cast<int64_t>(row) * K);
    float acc[M_VAL] = {};
    for (int i = lane; i < K_u4; i += 32) {
        uint4 wv = w_u4[i];
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float2 wf[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) wf[j] = __bfloat1622float2(w2[j]);
#pragma unroll
        for (int m = 0; m < M_VAL; ++m) {
            uint4 xv = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(m) * K)[i];
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = __bfloat1622float2(x2[j]);
                acc[m] = fmaf(xf.x, wf[j].x, acc[m]);
                acc[m] = fmaf(xf.y, wf[j].y, acc[m]);
            }
        }
    }
#pragma unroll
    for (int m = 0; m < M_VAL; ++m) {
        float v = warp_reduce_sum(acc[m]);
        if (lane == 0) out[static_cast<int64_t>(m) * N + row] = __float2bfloat16(v);
    }
}

template <bool SPLIT_K>
__global__ void bf16_gemm_mma_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint16_t* __restrict__ W_bf16,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ split_buf,
    int M, int N, int K, int split_k) {
    // BM=16, BN=64, BK=64; 128 threads = 4 warps stacked on N (wn = warp * 16)
    alignas(16) __shared__ __nv_bfloat16 s_A[16][72];
    alignas(16) __shared__ __nv_bfloat16 s_B[64][72];

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int gid = lane >> 2;
    int tp = lane & 3;

    int grid_n = (N + 63) / 64;
    int m0, n0, sk = 0;
    if constexpr (SPLIT_K) {
        m0 = (blockIdx.x / grid_n) * 16;
        n0 = (blockIdx.x % grid_n) * 64;
        sk = blockIdx.y;
    } else {
        m0 = blockIdx.y * 16;
        n0 = blockIdx.x * 64;
    }
    if (m0 >= M || n0 >= N) return;

    int k_blocks = K >> 6;  // K / 64
    int kb_start = SPLIT_K ? ((sk * k_blocks) / split_k) : 0;
    int kb_end = SPLIT_K ? (((sk + 1) * k_blocks) / split_k) : k_blocks;

    float acc[2][4] = {};
    for (int kb = kb_start; kb < kb_end; ++kb) {
        int k0 = kb << 6;
        // Load s_A[16][64]: 128 uint4s -> 1 per thread
        {
            int rm = tid >> 3;        // 0..15
            int ck = (tid & 7) * 8;   // 0..56
            int gm = m0 + rm;
            uint4 va = (gm < M)
                ? *reinterpret_cast<const uint4*>(x + static_cast<int64_t>(gm) * K + k0 + ck)
                : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&s_A[rm][ck]) = va;
        }
        // Load s_B[64][64]: 512 uint4s -> 4 per thread
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            int idx = tid + u * 128;
            int rn = idx >> 3;        // 0..63
            int ck = (idx & 7) * 8;   // 0..56
            int gn = n0 + rn;
            uint4 vb = (gn < N)
                ? *reinterpret_cast<const uint4*>(W_bf16 + static_cast<int64_t>(gn) * K + k0 + ck)
                : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&s_B[rn][ck]) = vb;
        }
        __syncthreads();

        int wn = warp * 16;
#pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            uint32_t a[4];
            a[0] = *reinterpret_cast<const uint32_t*>(&s_A[gid][ks + tp * 2]);
            a[1] = *reinterpret_cast<const uint32_t*>(&s_A[gid + 8][ks + tp * 2]);
            a[2] = *reinterpret_cast<const uint32_t*>(&s_A[gid][ks + 8 + tp * 2]);
            a[3] = *reinterpret_cast<const uint32_t*>(&s_A[gid + 8][ks + 8 + tp * 2]);
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                uint32_t b[2];
                b[0] = *reinterpret_cast<const uint32_t*>(&s_B[wn + nt * 8 + gid][ks + tp * 2]);
                b[1] = *reinterpret_cast<const uint32_t*>(&s_B[wn + nt * 8 + gid][ks + 8 + tp * 2]);
                mma_m16n8k16_bf16(acc[nt], a, b);
            }
        }
        __syncthreads();
    }

    int r0 = m0 + gid;
    int r1 = r0 + 8;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        int col = n0 + warp * 16 + nt * 8 + tp * 2;
        if (col >= N) continue;
        if constexpr (SPLIT_K) {
            if (r0 < M) {
                int64_t off0 = (static_cast<int64_t>(sk) * M + r0) * N + col;
                *reinterpret_cast<float2*>(split_buf + off0) = make_float2(acc[nt][0], acc[nt][1]);
            }
            if (r1 < M) {
                int64_t off1 = (static_cast<int64_t>(sk) * M + r1) * N + col;
                *reinterpret_cast<float2*>(split_buf + off1) = make_float2(acc[nt][2], acc[nt][3]);
            }
        } else {
            if (r0 < M) {
                *reinterpret_cast<__nv_bfloat162*>(out + static_cast<int64_t>(r0) * N + col) =
                    __floats2bfloat162_rn(acc[nt][0], acc[nt][1]);
            }
            if (r1 < M) {
                *reinterpret_cast<__nv_bfloat162*>(out + static_cast<int64_t>(r1) * N + col) =
                    __floats2bfloat162_rn(acc[nt][2], acc[nt][3]);
            }
        }
    }
}

void launch_bf16_linear(
    const __nv_bfloat16* x, const uint16_t* W_bf16,
    __nv_bfloat16* out, int M, int N, int K, cudaStream_t s) {
    if (M <= 0 || N <= 0) return;
    if (M == 1 || (M <= 8 && N <= 96)) {
        dim3 grid((N + 3) / 4, M);
        bf16_linear_kernel<<<grid, 128, 0, s>>>(x, W_bf16, out, M, N, K);
        return;
    }
    if (M <= 8 && (K % 8 == 0)) {
        int grid_x = (N + 3) / 4;
        switch (M) {
            case 2: bf16_linear_small_m_kernel<2><<<grid_x, 128, 0, s>>>(x, W_bf16, out, N, K); return;
            case 3: bf16_linear_small_m_kernel<3><<<grid_x, 128, 0, s>>>(x, W_bf16, out, N, K); return;
            case 4: bf16_linear_small_m_kernel<4><<<grid_x, 128, 0, s>>>(x, W_bf16, out, N, K); return;
            case 5: bf16_linear_small_m_kernel<5><<<grid_x, 128, 0, s>>>(x, W_bf16, out, N, K); return;
            case 6: bf16_linear_small_m_kernel<6><<<grid_x, 128, 0, s>>>(x, W_bf16, out, N, K); return;
            case 7: bf16_linear_small_m_kernel<7><<<grid_x, 128, 0, s>>>(x, W_bf16, out, N, K); return;
            case 8: bf16_linear_small_m_kernel<8><<<grid_x, 128, 0, s>>>(x, W_bf16, out, N, K); return;
        }
    }
    if (M > 8 && (K % 64 == 0) && (N % 2 == 0)) {
        int grid_m = (M + 15) / 16;
        int grid_n = (N + 63) / 64;
        int k_blocks = K >> 6;
        int ctas = grid_m * grid_n;
        int sk = 1;
        if (ctas < 64 && k_blocks >= 8) {
            int want = (ctas <= 16) ? 8 : (ctas <= 32 ? 4 : 2);
            while (want > 1 &&
                   (want > k_blocks || static_cast<int64_t>(want) * M * N > MARLIN_SPLIT_MAX_FLOATS)) {
                want /= 2;
            }
            sk = max(1, want);
        }
        float* sb = (sk > 1) ? get_marlin_split_buf() : nullptr;
        if (sk > 1 && sb != nullptr) {
            dim3 grid(ctas, sk);
            bf16_gemm_mma_kernel<true><<<grid, 128, 0, s>>>(x, W_bf16, out, sb, M, N, K, sk);
            dim3 rgrid((N / 2 + 255) / 256, M);
            split_k_reduce_bf16_kernel<<<rgrid, 256, 0, s>>>(sb, out, M, N, sk);
        } else {
            dim3 grid(grid_n, grid_m);
            bf16_gemm_mma_kernel<false><<<grid, 128, 0, s>>>(x, W_bf16, out, nullptr, M, N, K, 1);
        }
        return;
    }
    dim3 grid((N + 3) / 4, M);
    bf16_linear_kernel<<<grid, 128, 0, s>>>(x, W_bf16, out, M, N, K);
}

void launch_gdn_projections(
    const __nv_bfloat16* input, const uint16_t* weight_a, const uint16_t* weight_b,
    __nv_bfloat16* output_a, __nv_bfloat16* output_b, int rows, cudaStream_t stream,
    bool batch_verify) {
    // The verification batch has 12, 15 or 16 independent decode rows.
    // A prefill MMA here changes the FP32 tree and the saved GDN state.
    if (rows <= 8 || batch_verify) {
        bf16_linear_kernel<<<dim3(24, rows), 128, 0, stream>>>(
            input, weight_a, output_a, rows, 48, 5120, weight_b, output_b);
    } else {
        launch_bf16_linear(input, weight_a, output_a, rows, 48, 5120, stream);
        launch_bf16_linear(input, weight_b, output_b, rows, 48, 5120, stream);
    }
}

// ============================================================================
// 6. Linear Attention: Causal Conv1D + SiLU, Gated DeltaNet, Compact Commit, RMSNormGated
// ============================================================================
__global__ void causal_conv1d_silu_kernel(
    __nv_bfloat16* __restrict__ qkv,
    __nv_bfloat16* __restrict__ conv_state,
    const uint16_t* __restrict__ conv_w,
    int T,
    int qkv_stride,
    __nv_bfloat16* __restrict__ conv_raw_in) {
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
        int64_t off = static_cast<int64_t>(t) * qkv_stride + c;
        __nv_bfloat16 x_bf = qkv[off];
        if (conv_raw_in != nullptr) {
            conv_raw_in[static_cast<int64_t>(t) * 10240 + c] = x_bf;
        }
        float x = bf16_to_f32(x_bf);
        float y = s0 * w0 + s1 * w1 + s2 * w2 + x * w3;
        s0 = s1;
        s1 = s2;
        s2 = x;
        float out = y / (1.0f + expf(-y));
        qkv[off] = __float2bfloat16(out);
    }

    if (conv_raw_in == nullptr) {
        st[0] = __float2bfloat16(s0);
        st[1] = __float2bfloat16(s1);
        st[2] = __float2bfloat16(s2);
    }
}

void launch_causal_conv1d_silu(
    __nv_bfloat16* qkv, __nv_bfloat16* conv_state, const uint16_t* conv_w,
    int T, __nv_bfloat16* conv_raw_in, cudaStream_t s, int qkv_stride) {
    causal_conv1d_silu_kernel<<<(10240 + 255) / 256, 256, 0, s>>>(
        qkv, conv_state, conv_w, T, qkv_stride, conv_raw_in);
}

__global__ void conv_commit_compact_kernel(
    __nv_bfloat16* __restrict__ conv_state_buf,
    const __nv_bfloat16* __restrict__ conv_raw_in,
    int keep_steps) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int layer = blockIdx.y;
    if (c >= 10240 || keep_steps <= 0) return;

    __nv_bfloat16* st = conv_state_buf + (static_cast<int64_t>(layer) * 10240 + c) * 3;
    float s0 = bf16_to_f32(st[0]);
    float s1 = bf16_to_f32(st[1]);
    float s2 = bf16_to_f32(st[2]);
    const __nv_bfloat16* raw = conv_raw_in + static_cast<int64_t>(layer) * (8ULL * 10240) + c;
    for (int t = 0; t < keep_steps; ++t) {
        float x = bf16_to_f32(raw[static_cast<int64_t>(t) * 10240]);
        s0 = s1;
        s1 = s2;
        s2 = x;
    }
    st[0] = __float2bfloat16(s0);
    st[1] = __float2bfloat16(s1);
    st[2] = __float2bfloat16(s2);
}

void launch_conv_commit_compact(
    __nv_bfloat16* conv_state_buf, const __nv_bfloat16* conv_raw_in,
    int keep_steps, cudaStream_t s) {
    if (keep_steps <= 0) return;
    dim3 grid((10240 + 255) / 256, 48);
    conv_commit_compact_kernel<<<grid, 256, 0, s>>>(conv_state_buf, conv_raw_in, keep_steps);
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
    int qkv_stride,
    float* __restrict__ compact_decay,
    float* __restrict__ compact_knorm,
    float* __restrict__ compact_delta) {
    int i_v_base = blockIdx.x * 16;  // 0, 16, ..., 112
    int i_hv = blockIdx.y;           // 0..47
    int i_h = i_hv / 3;              // 0..15 (GQA grouping of V heads over K/Q heads)
    int ki = threadIdx.x;            // 0..127
    int warp = ki >> 5;
    int lane = ki & 31;

    alignas(16) __shared__ float smem_red[16][4];
    alignas(16) __shared__ float smem_delta[16];

    float A_exp = expf(A_log[i_hv]);
    float dtb = dt_bias[i_hv];
    const float scale = 0.08838834764831845f;  // 1 / sqrt(128)
    bool save_compact = (compact_decay != nullptr);

    float s[16];
#pragma unroll
    for (int vi = 0; vi < 16; ++vi) {
        s[vi] = ssm_state[(static_cast<int64_t>(i_hv) * 128 + (i_v_base + vi)) * 128 + ki];
    }

    for (int t = 0; t < T; ++t) {
        const __nv_bfloat16* qkv_t = qkv_conv + static_cast<int64_t>(t) * qkv_stride;
        float q_val = bf16_to_f32(qkv_t[i_h * 128 + ki]);
        float k_val = bf16_to_f32(qkv_t[2048 + i_h * 128 + ki]);

        auto norms = cuda_engines::block_sum_pair<128>(q_val * q_val, k_val * k_val);
        q_val = q_val * rsqrtf(norms.x + 1e-6f) * scale;
        k_val = k_val * rsqrtf(norms.y + 1e-6f);

        float x_dt = bf16_to_f32(a[static_cast<int64_t>(t) * 48 + i_hv]) + dtb;
        float sp = (x_dt <= 20.0f) ? log1pf(expf(x_dt)) : x_dt;
        float decay = expf(-A_exp * sp);
        float b_val = bf16_to_f32(b[static_cast<int64_t>(t) * 48 + i_hv]);
        float beta = 1.0f / (1.0f + expf(-b_val));

        if (save_compact) {
            if (blockIdx.x == 0 && ki == 0) {
                compact_decay[static_cast<int64_t>(t) * 48 + i_hv] = decay;
            }
            if (blockIdx.x == 0 && (i_hv % 3 == 0)) {
                compact_knorm[(static_cast<int64_t>(t) * 16 + i_h) * 128 + ki] = k_val;
            }
        }

#pragma unroll
        for (int vi = 0; vi < 16; ++vi) {
            s[vi] = __fmul_rn(s[vi], decay);
            float prod = warp_reduce_sum(s[vi] * k_val);
            if (lane == 0) smem_red[vi][warp] = prod;
        }
        __syncthreads();

        if (ki < 16) {
            float kv_mem = smem_red[ki][0] + smem_red[ki][1] + smem_red[ki][2] + smem_red[ki][3];
            float v_val = bf16_to_f32(qkv_t[4096 + i_hv * 128 + i_v_base + ki]);
            float dval = (v_val - kv_mem) * beta;
            smem_delta[ki] = dval;
            if (save_compact) {
                compact_delta[(static_cast<int64_t>(t) * 48 + i_hv) * 128 + (i_v_base + ki)] = dval;
            }
        }
        __syncthreads();

#pragma unroll
        for (int vi = 0; vi < 16; ++vi) {
            s[vi] = fmaf(smem_delta[vi], k_val, s[vi]);
            float prod = warp_reduce_sum(s[vi] * q_val);
            if (lane == 0) smem_red[vi][warp] = prod;
        }
        __syncthreads();

        if (ki < 16) {
            float o_val = smem_red[ki][0] + smem_red[ki][1] + smem_red[ki][2] + smem_red[ki][3];
            core_out[static_cast<int64_t>(t) * 6144 + i_hv * 128 + i_v_base + ki] =
                __float2bfloat16(o_val);
        }
    }

    if (!save_compact) {
#pragma unroll
        for (int vi = 0; vi < 16; ++vi) {
            ssm_state[(static_cast<int64_t>(i_hv) * 128 + (i_v_base + vi)) * 128 + ki] = s[vi];
        }
    }
}

// The 48 value heads share 16 query/key pairs. Normalize each pair
// once and evaluate all independent gates concurrently in the last CTA.
__global__ void gdn_prepare_decode_kernel(
    const __nv_bfloat16* qkv, const __nv_bfloat16* gate_a, const __nv_bfloat16* gate_b,
    const float* decay_weight, const float* bias, int stride, float* workspace) {
    int key_head = blockIdx.x;
    int step = blockIdx.y;
    int index = threadIdx.x;
    if (key_head == 16) {
        if (index >= 48) return;
        int head = index;
        float time_delta = bf16_to_f32(gate_a[step * 48 + head]) + bias[head];
        float softplus = time_delta <= 20.0f ? log1pf(expf(time_delta)) : time_delta;
        workspace[step * 4192 + 4096 + head] = expf(-expf(decay_weight[head]) * softplus);
        workspace[step * 4192 + 4144 + head] = 1.0f / (1.0f + expf(-bf16_to_f32(gate_b[step * 48 + head])));
        return;
    }
    const __nv_bfloat16* row = qkv + static_cast<int64_t>(step) * stride;
    float query = bf16_to_f32(row[key_head * 128 + index]);
    float key = bf16_to_f32(row[2048 + key_head * 128 + index]);
    auto norms = cuda_engines::block_sum_pair<128>(query * query, key * key);
    workspace[step * 4192 + key_head * 128 + index] = query * rsqrtf(norms.x + 1e-6f) * 0.08838834764831845f;
    workspace[step * 4192 + 2048 + key_head * 128 + index] = key * rsqrtf(norms.y + 1e-6f);
}

// A half-warp owns two complete value rows. Within each 32-column group,
// four lanes each load four float2s. The first two XORs (16 and 8) and
// the last XOR (1) become local additions, preserving the original tree.
// Products were rounded before the shuffles, so do not contract to FMA.
__device__ __forceinline__ float gdn_group_dot(const float2 x[4], const float2 y[4]) {
    float2 p[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
        p[j] = make_float2(__fmul_rn(x[j].x, y[j].x), __fmul_rn(x[j].y, y[j].y));
    float even = (p[0].x + p[2].x) + (p[1].x + p[3].x);
    float odd = (p[0].y + p[2].y) + (p[1].y + p[3].y);
#pragma unroll
    for (int offset = 2; offset; offset >>= 1) {
        even += __shfl_xor_sync(0xffffffffu, even, offset, 16);
        odd += __shfl_xor_sync(0xffffffffu, odd, offset, 16);
    }
    return even + odd;
}

__device__ __forceinline__ float gdn_warp_dot(const float2 state[4], const float2 input[4]) {
    float sum = gdn_group_dot(state, input);
    // The recurrent state uses a left-to-right fold of the four results.
    return __shfl_sync(0xffffffffu, sum, 0, 16) + __shfl_sync(0xffffffffu, sum, 4, 16)
         + __shfl_sync(0xffffffffu, sum, 8, 16) + __shfl_sync(0xffffffffu, sum, 12, 16);
}

__device__ __forceinline__ float gdn_warp_inv_norm(const float2 x[4]) {
    // block_sum_pair<128> pads the four results with zeros for XOR 16,
    // 8 and 4, then combines them with XOR 2 and 1. See proofs/GdnDot.lean.
    float sum = gdn_group_dot(x, x);
#pragma unroll
    for (int j = 0; j < 3; ++j) sum += 0.0f;
    float even = __shfl_sync(0xffffffffu, sum, 0, 16) + __shfl_sync(0xffffffffu, sum, 8, 16);
    float odd = __shfl_sync(0xffffffffu, sum, 4, 16) + __shfl_sync(0xffffffffu, sum, 12, 16);
    return rsqrtf((even + odd) + 1e-6f);
}

template<bool Single>
__global__ void gated_deltanet_recurrent_warp_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b,
    const float* __restrict__ A_log, const float* __restrict__ dt_bias,
    float* __restrict__ ssm_state, __nv_bfloat16* __restrict__ core_out,
    const float* __restrict__ workspace, int steps, int qkv_stride,
    float* __restrict__ compact_decay,
    float* __restrict__ compact_knorm,
    float* __restrict__ compact_delta) {
    const int lane = threadIdx.x & 15;
    const int value_base = blockIdx.x * 16 + (threadIdx.x >> 4) * 2;
    const int head = blockIdx.y;
    const int key_head = head / 3;
    const int column = (lane >> 2) * 32 + (lane & 3) * 2;
    float* cells = ssm_state + (head * 128 + value_base) * 128 + column;
    float2 state[2][4];
#pragma unroll
    for (int v = 0; v < 2; ++v) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
            state[v][j] = *reinterpret_cast<const float2*>(cells + v * 128 + 8 * j);
    }
    for (int step = 0; step < (Single ? 1 : steps); ++step) {
        const auto* row = qkv + static_cast<int64_t>(step) * qkv_stride;
        float2 query[4], key[4];
        float decay, beta;
        if constexpr (Single) {
            // Inline preparation for one token, without a scratch buffer.
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int i = key_head * 128 + column + 8 * j;
                query[j] = make_float2(bf16_to_f32(row[i]), bf16_to_f32(row[i + 1]));
                key[j] = make_float2(bf16_to_f32(row[2048 + i]), bf16_to_f32(row[2048 + i + 1]));
            }
            float x_dt = bf16_to_f32(a[head]) + dt_bias[head];
            float sp = (x_dt <= 20.0f) ? log1pf(expf(x_dt)) : x_dt;
            decay = expf(-expf(A_log[head]) * sp);
            beta = 1.0f / (1.0f + expf(-bf16_to_f32(b[head])));
            float q_inv = gdn_warp_inv_norm(query);
            float k_inv = gdn_warp_inv_norm(key);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                query[j].x = query[j].x * q_inv * 0.08838834764831845f;
                query[j].y = query[j].y * q_inv * 0.08838834764831845f;
                key[j].x *= k_inv;
                key[j].y *= k_inv;
            }
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int i = step * 4192 + key_head * 128 + column + 8 * j;
                query[j] = *reinterpret_cast<const float2*>(workspace + i);
                key[j] = *reinterpret_cast<const float2*>(workspace + 2048 + i);
            }
            decay = workspace[step * 4192 + 4096 + head];
            beta = workspace[step * 4192 + 4144 + head];
        }
        float delta[2];
#pragma unroll
        for (int v = 0; v < 2; ++v) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                state[v][j].x = __fmul_rn(state[v][j].x, decay);
                state[v][j].y = __fmul_rn(state[v][j].y, decay);
            }
            float memory = gdn_warp_dot(state[v], key);
            delta[v] = (bf16_to_f32(row[4096 + head * 128 + value_base + v]) - memory) * beta;
        }
#pragma unroll
        for (int v = 0; v < 2; ++v) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                state[v][j].x = fmaf(delta[v], key[j].x, state[v][j].x);
                state[v][j].y = fmaf(delta[v], key[j].y, state[v][j].y);
            }
            float output = gdn_warp_dot(state[v], query);
            if (lane == 0) {
                int i = step * 6144 + head * 128 + value_base + v;
                core_out[i] = __float2bfloat16(output);
                if (!Single && compact_decay) compact_delta[i] = delta[v];
            }
        }
        if (!Single && compact_decay && value_base == 0) {
            if (lane == 0) compact_decay[step * 48 + head] = decay;
            if (head % 3 == 0) {
                float* dst = compact_knorm + (step * 16 + key_head) * 128 + column;
#pragma unroll
                for (int j = 0; j < 4; ++j) *reinterpret_cast<float2*>(dst + 8 * j) = key[j];
            }
        }
    }
    if (Single || !compact_decay) {
#pragma unroll
        for (int v = 0; v < 2; ++v) {
#pragma unroll
            for (int j = 0; j < 4; ++j)
                *reinterpret_cast<float2*>(cells + v * 128 + 8 * j) = state[v][j];
        }
    }
}

void launch_gated_deltanet_recurrent(
    const __nv_bfloat16* qkv_conv, const __nv_bfloat16* a, const __nv_bfloat16* b,
    const float* A_log, const float* dt_bias, float* ssm_state,
    __nv_bfloat16* core_out, int T,
    float* compact_decay, float* compact_knorm, float* compact_delta,
    cudaStream_t s, int qkv_stride, float* workspace) {
    // Engine allocations are aligned and all vector row strides are even.
    // Keep the scalar CTA for callers supplying an odd FP32 slice.
    auto aligned = [](const float* p) { return reinterpret_cast<uintptr_t>(p) % alignof(float2) == 0; };
    if (T == 1 && !compact_decay && aligned(ssm_state)) {
        gated_deltanet_recurrent_warp_kernel<true><<<dim3(8, 48), 128, 0, s>>>(
            qkv_conv, a, b, A_log, dt_bias, ssm_state, core_out,
            nullptr, T, qkv_stride, nullptr, nullptr, nullptr);
        return;
    }
    if (T > 1 && T <= 8 && workspace && aligned(ssm_state) && aligned(workspace) &&
        (!compact_decay || aligned(compact_knorm))) {
        gdn_prepare_decode_kernel<<<dim3(17, T), 128, 0, s>>>(
            qkv_conv, a, b, A_log, dt_bias, qkv_stride, workspace);
        gated_deltanet_recurrent_warp_kernel<false><<<dim3(8, 48), 128, 0, s>>>(
            qkv_conv, nullptr, nullptr, nullptr, nullptr, ssm_state, core_out,
            workspace, T, qkv_stride, compact_decay, compact_knorm, compact_delta);
        return;
    }
    dim3 grid(8, 48);
    gated_deltanet_recurrent_kernel<<<grid, 128, 0, s>>>(
        qkv_conv, a, b, A_log, dt_bias, ssm_state, core_out, T, qkv_stride,
        compact_decay, compact_knorm, compact_delta);
}

__global__ void gdn_commit_compact_kernel(
    float* __restrict__ ssm_state_buf,
    const float* __restrict__ compact_decay,
    const float* __restrict__ compact_knorm,
    const float* __restrict__ compact_delta,
    int keep_steps) {
    int i_v_base = blockIdx.x * 16;
    int i_hv = blockIdx.y;
    int layer = blockIdx.z;
    int i_h = i_hv / 3;
    int ki = threadIdx.x;

    float* s_head = ssm_state_buf + (static_cast<int64_t>(layer) * 48 + i_hv) * 128 * 128;
    const float* dec_l = compact_decay + static_cast<int64_t>(layer) * (8 * 48);
    const float* kn_l = compact_knorm + static_cast<int64_t>(layer) * (8 * 16 * 128);
    const float* dt_l = compact_delta + static_cast<int64_t>(layer) * (8 * 48 * 128);

    float s[16];
#pragma unroll
    for (int vi = 0; vi < 16; ++vi) {
        s[vi] = s_head[(i_v_base + vi) * 128 + ki];
    }

    __shared__ float smem_delta[16];
    for (int t = 0; t < keep_steps; ++t) {
        float decay = dec_l[t * 48 + i_hv];
        float k_val = kn_l[(t * 16 + i_h) * 128 + ki];
        if (ki < 16) {
            smem_delta[ki] = dt_l[(t * 48 + i_hv) * 128 + (i_v_base + ki)];
        }
        __syncthreads();
#pragma unroll
        for (int vi = 0; vi < 16; ++vi) {
            s[vi] = __fmul_rn(s[vi], decay);
            s[vi] = fmaf(smem_delta[vi], k_val, s[vi]);
        }
        __syncthreads();
    }

#pragma unroll
    for (int vi = 0; vi < 16; ++vi) {
        s_head[(i_v_base + vi) * 128 + ki] = s[vi];
    }
}

void launch_gdn_commit_compact(
    float* ssm_state_buf, const float* compact_decay,
    const float* compact_knorm, const float* compact_delta,
    int keep_steps, cudaStream_t s) {
    if (keep_steps <= 0) return;
    dim3 grid(8, 48, 48);
    gdn_commit_compact_kernel<<<grid, 128, 0, s>>>(
        ssm_state_buf, compact_decay, compact_knorm, compact_delta, keep_steps);
}

// Chunkwise Tensor-Core Gated DeltaNet (chunk size = 64)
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
    int i_hv = blockIdx.y;
    int i_h = i_hv / 3;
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
    const float q_scale = 0.08838834764831845f;

    // 1. Load & L2-normalize q, k and compute gates g, beta
    for (int r = warp; r < 64; r += 4) {
        if (r < B) {
            int tok = t0 + r;
            if (lane == 0) {
                float x_dt = bf16_to_f32(a[static_cast<int64_t>(tok) * 48 + i_hv]) + dtb;
                float sp = (x_dt <= 20.0f) ? log1pf(expf(x_dt)) : x_dt;
                s_g[r] = -A_exp * sp;
                float b_val = bf16_to_f32(b[static_cast<int64_t>(tok) * 48 + i_hv]);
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
                mma_m16n8k16_bf16(acc[nt], qa, kb);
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
                mma_m16n8k16_bf16(acc[nt], ka, kb);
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
                        val = s_beta[r] * expf(s_G[r]) * bf16_to_f32(s_K[r][d0 + dl]);
                    } else {
                        const __nv_bfloat16* qkv_t = qkv_conv + static_cast<int64_t>(t0 + r) * qkv_stride;
                        val = s_beta[r] * bf16_to_f32(qkv_t[4096 + i_hv * 128 + d0 + dl]);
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
                    mma_m16n8k16_bf16(acc[nt], ta, bb);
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
    int i_hv = blockIdx.y;         // 0..47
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

    // Load initial state tile [32_V, 128_K] into registers (8 tiles x 4 regs)
    float* s_head = ssm_state + static_cast<int64_t>(i_hv) * 128 * 128;
    float S_acc[8][4];
    int v0 = wv * 16;
    int k0 = wk * 64;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        int r0 = v_base + v0 + gid;
        int r1 = r0 + 8;
        int c0 = k0 + nt * 8 + tp * 2;
        S_acc[nt][0] = s_head[r0 * 128 + c0];
        S_acc[nt][1] = s_head[r0 * 128 + c0 + 1];
        S_acc[nt][2] = s_head[r1 * 128 + c0];
        S_acc[nt][3] = s_head[r1 * 128 + c0 + 1];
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
                    mma_m16n8k16_bf16(u_acc[nt], wa, sb);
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
                    mma_m16n8k16_bf16(o_acc[nt], qa, sb);
                }
            }
        }
        __syncthreads();

        // 3b. O += A_causal @ U -> emit core_out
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
                    mma_m16n8k16_bf16(o_acc[nt], aa, ub);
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
                        core_out + static_cast<int64_t>(t0 + r0) * 6144 + i_hv * 128 + vc) =
                        *reinterpret_cast<const uint32_t*>(&p0);
                }
                if (r1 < B) {
                    __nv_bfloat162 p1 = __floats2bfloat162_rn(o_acc[nt][2], o_acc[nt][3]);
                    *reinterpret_cast<uint32_t*>(
                        core_out + static_cast<int64_t>(t0 + r1) * 6144 + i_hv * 128 + vc) =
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
                mma_m16n8k16_bf16(S_acc[nt], ua, kb);
            }
        }
        __syncthreads();
    }

    // Store updated state back to ssm_state
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        int r0 = v_base + v0 + gid;
        int r1 = r0 + 8;
        int c0 = k0 + nt * 8 + tp * 2;
        s_head[r0 * 128 + c0] = S_acc[nt][0];
        s_head[r0 * 128 + c0 + 1] = S_acc[nt][1];
        s_head[r1 * 128 + c0] = S_acc[nt][2];
        s_head[r1 * 128 + c0 + 1] = S_acc[nt][3];
    }
}

void launch_gated_deltanet_chunkwise(
    const __nv_bfloat16* qkv_conv, const __nv_bfloat16* a, const __nv_bfloat16* b,
    const float* A_log, const float* dt_bias, float* ssm_state,
    __nv_bfloat16* core_out, int T, int qkv_stride, void* workspace, cudaStream_t s) {
    if (T <= 0) return;
    int n_chunks = (T + 63) / 64;
    size_t slab_elems = 48ULL * static_cast<size_t>(n_chunks) * 64ULL * 128ULL;
    __nv_bfloat16* ws_bf16 = static_cast<__nv_bfloat16*>(workspace);
    __nv_bfloat16* Q_dec   = ws_bf16;
    __nv_bfloat16* K_hat   = Q_dec + slab_elems;
    __nv_bfloat16* W       = K_hat + slab_elems;
    __nv_bfloat16* U_tilde = W + slab_elems;
    __nv_bfloat16* A_caus  = U_tilde + slab_elems;
    size_t a_elems = 48ULL * static_cast<size_t>(n_chunks) * 64ULL * 64ULL;
    // Align g_last to 16 bytes
    uintptr_t raw_g = reinterpret_cast<uintptr_t>(A_caus + a_elems);
    raw_g = (raw_g + 15) & ~uintptr_t(15);
    float* g_last = reinterpret_cast<float*>(raw_g);

    dim3 g_prep(n_chunks, 48);
    gdn_chunk_prep_wy_kernel<<<g_prep, 128, 0, s>>>(
        qkv_conv, a, b, A_log, dt_bias, Q_dec, K_hat, W, U_tilde, A_caus, g_last,
        T, qkv_stride, n_chunks);

    dim3 g_rec(4, 48);
    gdn_chunk_recurrence_out_kernel<<<g_rec, 128, 0, s>>>(
        Q_dec, K_hat, W, U_tilde, A_caus, g_last, ssm_state, core_out, T, n_chunks);
}

// RMSNormGated (NO +1.0 on weight, norm_before_gate=True, activation=SiLU)
__global__ void rmsnorm_gated_silu_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ z,
    const uint16_t* __restrict__ weight_bf16,
    __nv_bfloat16* __restrict__ out,
    int n_heads, int head_dim, int z_stride, float eps) {
    int lane = threadIdx.x & 31;
    int t = blockIdx.y;
    int h = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (h >= n_heads) return;

    int64_t x_base = (static_cast<int64_t>(t) * n_heads + h) * head_dim;
    int64_t z_base = static_cast<int64_t>(t) * z_stride + static_cast<int64_t>(h) * head_dim;
    float xv[4], zv[4], wv[4];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int d = lane + i * 32;
        xv[i] = bf16_to_f32(x[x_base + d]);
        zv[i] = bf16_to_f32(z[z_base + d]);
        wv[i] = bf16_bits_to_f32(weight_bf16[d]);
        ss += xv[i] * xv[i];
    }
    float total_ss = warp_reduce_sum(ss);
    float inv_rms = rsqrtf(total_ss / static_cast<float>(head_dim) + eps);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int d = lane + i * 32;
        float silu_z = zv[i] / (1.0f + expf(-zv[i]));
        out[x_base + d] = __float2bfloat16(xv[i] * inv_rms * wv[i] * silu_z);
    }
}

void launch_rmsnorm_gated_silu(
    const __nv_bfloat16* x, const __nv_bfloat16* z, const uint16_t* weight_bf16,
    __nv_bfloat16* out, int T, int n_heads, int head_dim, float eps, cudaStream_t s, int z_stride) {
    dim3 grid((n_heads + 3) / 4, T);
    rmsnorm_gated_silu_kernel<<<grid, 128, 0, s>>>(
        x, z, weight_bf16, out, n_heads, head_dim, z_stride, eps);
}

// ============================================================================
// 7. Full Attention: Split q_gate + GemmaRMSNorm(+1) + Partial NeoX RoPE + Paged KV Store
// ============================================================================
// Sections [11,11,10] select H pairs 1,4,...,31 and W pairs 2,5,...,29.
template<bool Multimodal>
__device__ __forceinline__ int rope_position(const int3* positions, int row, int pair, int pos,
                                             const int32_t* d_rope_delta) {
    if constexpr (!Multimodal) return pos + (d_rope_delta ? *d_rope_delta : 0);
    int3 p = positions[row];
    return pair % 3 == 1 ? p.y : pair % 3 == 2 ? p.z : p.x;
}

// Put the four KV heads first so cache-only launches can omit every query CTA.
template<bool Multimodal>
__global__ void qk_norm_rope_split_gate_kernel(
    const __nv_bfloat16* __restrict__ q_gate_in,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const uint16_t* __restrict__ q_norm_w,
    const uint16_t* __restrict__ k_norm_w,
    const int32_t* __restrict__ d_pos_arr,
    int host_pos_start,
    int qg_stride, int kv_stride,
    const int32_t* __restrict__ block_table,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ gate_out,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    float rope_theta, float eps, const int3* positions, const int32_t* d_rope_delta) {
    int t = blockIdx.y;
    int pos = (d_pos_arr != nullptr ? d_pos_arr[0] : host_pos_start) + t;
    int phys_pos = (block_table != nullptr) ? (block_table[pos >> 4] * 16 + (pos & 15)) : pos;
    int tid = threadIdx.x;  // 0..127

    if (blockIdx.x >= 4) {
        int head_idx = blockIdx.x - 4;
        const __nv_bfloat16* q_src = q_gate_in + static_cast<int64_t>(t) * qg_stride + head_idx * 512;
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
        if (tid < 64) {
            sq[tid] = n0;
        } else {
            q_dst[tid] = __float2bfloat16(n0);
        }
        q_dst[tid + 128] = __float2bfloat16(n1);
        __syncthreads();

        if (tid < 32) {
            float freq = 1.0f / powf(rope_theta, static_cast<float>(2 * tid) / 64.0f);
            float ang = static_cast<float>(rope_position<Multimodal>(positions, t, tid, pos, d_rope_delta)) * freq;
            float c, s;
            __sincosf(ang, &s, &c);
            float x0 = sq[tid];
            float x1 = sq[tid + 32];
            q_dst[tid] = __float2bfloat16(x0 * c - x1 * s);
            q_dst[tid + 32] = __float2bfloat16(x1 * c + x0 * s);
        }
    } else {
        int kv_h = blockIdx.x;
        const __nv_bfloat16* k_src = k_in + static_cast<int64_t>(t) * kv_stride + kv_h * 256;
        const __nv_bfloat16* v_src = v_in + static_cast<int64_t>(t) * kv_stride + kv_h * 256;
        __nv_bfloat16* k_dst = k_cache + (static_cast<int64_t>(phys_pos) * 4 + kv_h) * 256;
        __nv_bfloat16* v_dst = v_cache + (static_cast<int64_t>(phys_pos) * 4 + kv_h) * 256;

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
            float ang = static_cast<float>(rope_position<Multimodal>(positions, t, tid, pos, d_rope_delta)) * freq;
            float c, s;
            __sincosf(ang, &s, &c);
            float x0 = sk[tid];
            float x1 = sk[tid + 32];
            k_dst[tid] = __float2bfloat16(x0 * c - x1 * s);
            k_dst[tid + 32] = __float2bfloat16(x1 * c + x0 * s);
        }
    }
}

template<bool Multimodal>
__global__ void qk_norm_rope_split_gate_kv8_kernel(
    const __nv_bfloat16* __restrict__ q_gate_in,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const uint16_t* __restrict__ q_norm_w,
    const uint16_t* __restrict__ k_norm_w,
    const int32_t* __restrict__ d_pos_arr,
    int host_pos_start,
    int qg_stride, int kv_stride,
    const int32_t* __restrict__ block_table,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ gate_out,
    int8_t* __restrict__ k_cache_i8,
    int8_t* __restrict__ v_cache_i8,
    uint16_t* __restrict__ k_scale,
    uint16_t* __restrict__ v_scale,
    float rope_theta, float eps, const int3* positions, const int32_t* d_rope_delta) {
    int t = blockIdx.y;
    int pos = (d_pos_arr != nullptr ? d_pos_arr[0] : host_pos_start) + t;
    int phys_pos = (block_table != nullptr) ? (block_table[pos >> 4] * 16 + (pos & 15)) : pos;
    int tid = threadIdx.x;

    if (blockIdx.x >= 4) {
        int head_idx = blockIdx.x - 4;
        const __nv_bfloat16* q_src = q_gate_in + static_cast<int64_t>(t) * qg_stride + head_idx * 512;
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
            float ang = static_cast<float>(rope_position<Multimodal>(positions, t, tid, pos, d_rope_delta)) * freq;
            float c, s;
            __sincosf(ang, &s, &c);
            float x0 = sq[tid];
            float x1 = sq[tid + 32];
            q_dst[tid] = __float2bfloat16(x0 * c - x1 * s);
            q_dst[tid + 32] = __float2bfloat16(x1 * c + x0 * s);
        }
    } else {
        int kv_h = blockIdx.x;
        const __nv_bfloat16* k_src = k_in + static_cast<int64_t>(t) * kv_stride + kv_h * 256;
        const __nv_bfloat16* v_src = v_in + static_cast<int64_t>(t) * kv_stride + kv_h * 256;
        int64_t kv_off = (static_cast<int64_t>(phys_pos) * 4 + kv_h) * 256;

        float vv0 = bf16_to_f32(v_src[tid]);
        float vv1 = bf16_to_f32(v_src[tid + 128]);
        float amax_v = block_reduce_max_128(fmaxf(fabsf(vv0), fabsf(vv1)));
        float sv = fmaxf(amax_v / 127.0f, 1e-8f);
        float inv_sv = 1.0f / sv;
        v_cache_i8[kv_off + tid] = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(vv0 * inv_sv, -127.0f), 127.0f)));
        v_cache_i8[kv_off + tid + 128] = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(vv1 * inv_sv, -127.0f), 127.0f)));
        if (tid == 0) {
            reinterpret_cast<__half*>(v_scale)[static_cast<int64_t>(phys_pos) * 4 + kv_h] = __float2half_rn(sv);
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
            float ang = static_cast<float>(rope_position<Multimodal>(positions, t, tid, pos, d_rope_delta)) * freq;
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
            reinterpret_cast<__half*>(k_scale)[static_cast<int64_t>(phys_pos) * 4 + kv_h] = __float2half_rn(sk_val);
        }
    }
}

void launch_qk_norm_rope_split_gate(
    const __nv_bfloat16* q_gate_in, const __nv_bfloat16* k_in, const __nv_bfloat16* v_in,
    const uint16_t* q_norm_w, const uint16_t* k_norm_w,
    const int32_t* d_pos_arr, int host_pos_start, int T,
    __nv_bfloat16* q_out, __nv_bfloat16* gate_out,
    __nv_bfloat16* k_cache, __nv_bfloat16* v_cache,
    float rope_theta, float eps, cudaStream_t s,
    int qg_stride, int kv_stride, const int32_t* block_table, const int3* positions, const int32_t* d_rope_delta) {
    dim3 grid(q_gate_in ? 28 : 4, T);
    auto launch = [&]<bool Multimodal>() {
        qk_norm_rope_split_gate_kernel<Multimodal><<<grid, 128, 0, s>>>(
            q_gate_in, k_in, v_in, q_norm_w, k_norm_w, d_pos_arr, host_pos_start,
            qg_stride, kv_stride, block_table,
            q_out, gate_out, k_cache, v_cache, rope_theta, eps, positions, d_rope_delta);
    };
    if (positions) launch.template operator()<true>();
    else launch.template operator()<false>();
}

// ============================================================================
// 7b. Rademacher-signed 256-point WHT & WHT-KV4 Lloyd-Max 4-bit codec
//     (shared single source of truth in ../../common/wht4.cuh)
// ============================================================================

template<bool Multimodal>
__global__ void qk_norm_rope_split_gate_wht4_kernel(
    const __nv_bfloat16* __restrict__ q_gate_in,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const uint16_t* __restrict__ q_norm_w,
    const uint16_t* __restrict__ k_norm_w,
    const int32_t* __restrict__ d_pos_arr,
    int host_pos_start,
    int qg_stride, int kv_stride,
    const int32_t* __restrict__ block_table,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ gate_out,
    uint8_t* __restrict__ k_cache_wht4,
    uint8_t* __restrict__ v_cache_wht4,
    uint16_t* __restrict__ k_scale,
    uint16_t* __restrict__ v_scale,
    float rope_theta, float eps, const int3* positions, const int32_t* d_rope_delta) {
    int t = blockIdx.y;
    int pos = (d_pos_arr != nullptr ? d_pos_arr[0] : host_pos_start) + t;
    int phys_pos = (block_table != nullptr) ? (block_table[pos >> 4] * 16 + (pos & 15)) : pos;
    int tid = threadIdx.x;
    __shared__ float sm[256];

    if (blockIdx.x >= 4) {
        int head_idx = blockIdx.x - 4;
        const __nv_bfloat16* q_src = q_gate_in + static_cast<int64_t>(t) * qg_stride + head_idx * 512;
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
        sm[tid] = v0 * inv_rms * w0;
        sm[tid + 128] = v1 * inv_rms * w1;
        __syncthreads();

        if (tid < 32) {
            float freq = 1.0f / powf(rope_theta, static_cast<float>(2 * tid) / 64.0f);
            float ang = static_cast<float>(rope_position<Multimodal>(positions, t, tid, pos, d_rope_delta)) * freq;
            float c, s;
            __sincosf(ang, &s, &c);
            float x0 = sm[tid];
            float x1 = sm[tid + 32];
            sm[tid] = x0 * c - x1 * s;
            sm[tid + 32] = x1 * c + x0 * s;
        }
        __syncthreads();

        if (tid < 32) {
            float q8[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) q8[i] = sm[tid * 8 + i];
            wht256_rademacher_warp(q8, tid);
            __nv_bfloat16 out_arr[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) out_arr[i] = __float2bfloat16(q8[i]);
            reinterpret_cast<uint4*>(q_dst)[tid] = *reinterpret_cast<const uint4*>(out_arr);
        }
    } else {
        int kv_h = blockIdx.x;
        const __nv_bfloat16* k_src = k_in + static_cast<int64_t>(t) * kv_stride + kv_h * 256;
        const __nv_bfloat16* v_src = v_in + static_cast<int64_t>(t) * kv_stride + kv_h * 256;
        int64_t vec_idx = static_cast<int64_t>(phys_pos) * 4 + kv_h;

        // 1. V: WHT-256 + Lloyd-Max 4-bit
        sm[tid] = bf16_to_f32(v_src[tid]);
        sm[tid + 128] = bf16_to_f32(v_src[tid + 128]);
        __syncthreads();
        if (tid < 32) {
            float v8[8];
            float sq = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                v8[i] = sm[tid * 8 + i];
                sq += v8[i] * v8[i];
            }
            float rms = sqrtf(warp_reduce_sum(sq) * (1.0f / 256.0f));
            __half sh = __float2half_rn(rms);
            float sq_val = __half2float(sh);
            float inv_s = (sq_val > 0.0f) ? (1.0f / sq_val) : 0.0f;
            wht256_rademacher_warp(v8, tid);
            uint32_t packed = pack_wht4_8(v8, inv_s);
            reinterpret_cast<uint32_t*>(v_cache_wht4 + vec_idx * 128)[tid] = packed;
            if (tid == 0) reinterpret_cast<__half*>(v_scale)[vec_idx] = sh;
        }
        __syncthreads();

        // 2. K: RMSNorm + partial RoPE + WHT-256 + Lloyd-Max 4-bit
        float kv0 = bf16_to_f32(k_src[tid]);
        float kv1 = bf16_to_f32(k_src[tid + 128]);
        float ss = block_reduce_sum_128(kv0 * kv0 + kv1 * kv1);
        float inv_rms = rsqrtf(ss / 256.0f + eps);
        float w0 = bf16_bits_to_f32(k_norm_w[tid]) + 1.0f;
        float w1 = bf16_bits_to_f32(k_norm_w[tid + 128]) + 1.0f;
        sm[tid] = kv0 * inv_rms * w0;
        sm[tid + 128] = kv1 * inv_rms * w1;
        __syncthreads();

        if (tid < 32) {
            float freq = 1.0f / powf(rope_theta, static_cast<float>(2 * tid) / 64.0f);
            float ang = static_cast<float>(rope_position<Multimodal>(positions, t, tid, pos, d_rope_delta)) * freq;
            float c, s;
            __sincosf(ang, &s, &c);
            float x0 = sm[tid];
            float x1 = sm[tid + 32];
            sm[tid] = x0 * c - x1 * s;
            sm[tid + 32] = x1 * c + x0 * s;
        }
        __syncthreads();

        if (tid < 32) {
            float k8[8];
            float sq = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                k8[i] = sm[tid * 8 + i];
                sq += k8[i] * k8[i];
            }
            float rms = sqrtf(warp_reduce_sum(sq) * (1.0f / 256.0f));
            __half sh = __float2half_rn(rms);
            float sq_val = __half2float(sh);
            float inv_s = (sq_val > 0.0f) ? (1.0f / sq_val) : 0.0f;
            wht256_rademacher_warp(k8, tid);
            uint32_t packed = pack_wht4_8(k8, inv_s);
            reinterpret_cast<uint32_t*>(k_cache_wht4 + vec_idx * 128)[tid] = packed;
            if (tid == 0) reinterpret_cast<__half*>(k_scale)[vec_idx] = sh;
        }
    }
}

void launch_qk_norm_rope_split_gate_kv8(
    const __nv_bfloat16* q_gate_in, const __nv_bfloat16* k_in, const __nv_bfloat16* v_in,
    const uint16_t* q_norm_w, const uint16_t* k_norm_w,
    const int32_t* d_pos_arr, int host_pos_start, int T,
    __nv_bfloat16* q_out, __nv_bfloat16* gate_out,
    int8_t* k_cache_i8, int8_t* v_cache_i8,
    uint16_t* k_scale, uint16_t* v_scale,
    float rope_theta, float eps, cudaStream_t s,
    int qg_stride, int kv_stride, const int32_t* block_table, const int3* positions, const int32_t* d_rope_delta) {
    dim3 grid(q_gate_in ? 28 : 4, T);
    auto launch = [&]<bool Multimodal>() {
        qk_norm_rope_split_gate_kv8_kernel<Multimodal><<<grid, 128, 0, s>>>(
            q_gate_in, k_in, v_in, q_norm_w, k_norm_w, d_pos_arr, host_pos_start,
            qg_stride, kv_stride, block_table,
            q_out, gate_out, k_cache_i8, v_cache_i8, k_scale, v_scale, rope_theta, eps, positions, d_rope_delta);
    };
    if (positions) launch.template operator()<true>();
    else launch.template operator()<false>();
}

void launch_qk_norm_rope_split_gate_wht4(
    const __nv_bfloat16* q_gate_in, const __nv_bfloat16* k_in, const __nv_bfloat16* v_in,
    const uint16_t* q_norm_w, const uint16_t* k_norm_w,
    const int32_t* d_pos_arr, int host_pos_start, int T,
    __nv_bfloat16* q_out, __nv_bfloat16* gate_out,
    uint8_t* k_cache_wht4, uint8_t* v_cache_wht4,
    uint16_t* k_scale, uint16_t* v_scale,
    float rope_theta, float eps, cudaStream_t s,
    int qg_stride, int kv_stride, const int32_t* block_table, const int3* positions, const int32_t* d_rope_delta) {
    dim3 grid(q_gate_in ? 28 : 4, T);
    auto launch = [&]<bool Multimodal>() {
        qk_norm_rope_split_gate_wht4_kernel<Multimodal><<<grid, 128, 0, s>>>(
            q_gate_in, k_in, v_in, q_norm_w, k_norm_w, d_pos_arr, host_pos_start,
            qg_stride, kv_stride, block_table,
            q_out, gate_out, k_cache_wht4, v_cache_wht4, k_scale, v_scale, rope_theta, eps, positions, d_rope_delta);
    };
    if (positions) launch.template operator()<true>();
    else launch.template operator()<false>();
}

// ============================================================================
// 8. Causal GQA Attention + Gate:
//    - Decode/verify (T<=8): GQA-6 grouped paged Split-KV FlashDecoding
//    - Prefill (T>8): Tensor-Core mma.m16n8k16 FlashAttention-2 paged kernel
// ============================================================================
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

__global__ void gqa6_decode_split_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ d_pos_arr,
    int host_pos_start,
    int splits,
    const int32_t* __restrict__ block_table,
    float* __restrict__ split_scratch,
    __nv_bfloat16* __restrict__ out) {
    // grid: (4, T, splits), block: 192 (6 warps -> 6 Q heads sharing hkv)
    int hkv = blockIdx.x;
    int t = blockIdx.y;
    int sp = blockIdx.z;
    int tid = threadIdx.x;
    int warp = tid >> 5;  // 0..5
    int lane = tid & 31;  // 0..31
    int hq = hkv * 6 + warp;

    int cur_pos = (d_pos_arr != nullptr ? d_pos_arr[0] : host_pos_start) + t;
    int kv_len = cur_pos + 1;
    int num_blk = (kv_len + 15) >> 4;
    int chunk_blk = (num_blk + splits - 1) / splits;
    int b_start = sp * chunk_blk;
    int b_end = min(num_blk, b_start + chunk_blk);
    // Graph replays may have fewer pages than splits. Both reducers
    // ignore the max and accumulator when the normalizer is zero.
    if (splits > 1 && b_start >= b_end) {
        if (lane == 0) split_scratch[((t * 24 + hq) * splits + sp) * 258 + 1] = 0.0f;
        return;
    }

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

    alignas(16) __shared__ __nv_bfloat16 s_K[16][256];
    alignas(16) __shared__ __nv_bfloat16 s_V[16][256];

    float m_w = -1e30f;
    float l_w = 0.0f;
    float acc8[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const float scale = 0.0625f;

    for (int b = b_start; b < b_end; ++b) {
        int phys_b = (block_table != nullptr) ? block_table[b] : b;
        int lim = min(16, kv_len - (b << 4));
        for (int idx = tid; idx < 512; idx += 192) {
            int r = idx >> 5;
            int c32 = idx & 31;
            int64_t kv_off = ((static_cast<int64_t>(phys_b) * 16 + r) * 4 + hkv) * 256;
            reinterpret_cast<uint4*>(s_K[r])[c32] = reinterpret_cast<const uint4*>(k_cache + kv_off)[c32];
            reinterpret_cast<uint4*>(s_V[r])[c32] = reinterpret_cast<const uint4*>(v_cache + kv_off)[c32];
        }
        __syncthreads();

        for (int j = 0; j < lim; ++j) {
            uint4 k_u4 = reinterpret_cast<const uint4*>(s_K[j])[lane];
            uint4 v_u4 = reinterpret_cast<const uint4*>(s_V[j])[lane];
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
        __syncthreads();
    }

    if (splits == 1) {
        float inv_l = (l_w > 0.0f) ? (1.0f / l_w) : 0.0f;
        int64_t out_base = (static_cast<int64_t>(t) * 24 + hq) * 256 + lane * 8;
        uint4 gu = *reinterpret_cast<const uint4*>(gate + out_base);
        const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gu);
        __nv_bfloat16 out_arr[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 gf = __bfloat1622float2(g2[i]);
            float sig0 = 1.0f / (1.0f + expf(-gf.x));
            float sig1 = 1.0f / (1.0f + expf(-gf.y));
            out_arr[i * 2 + 0] = __float2bfloat16(acc8[i * 2 + 0] * inv_l * sig0);
            out_arr[i * 2 + 1] = __float2bfloat16(acc8[i * 2 + 1] * inv_l * sig1);
        }
        *reinterpret_cast<uint4*>(out + out_base) = *reinterpret_cast<const uint4*>(out_arr);
    } else {
        int64_t sbase = ((static_cast<int64_t>(t) * 24 + hq) * splits + sp) * 258;
        if (lane == 0) {
            split_scratch[sbase + 0] = m_w;
            split_scratch[sbase + 1] = l_w;
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            split_scratch[sbase + 2 + lane * 8 + i] = acc8[i];
        }
    }
}

__global__ void gqa6_decode_split_kv8_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    const int8_t* __restrict__ k_cache_i8,
    const int8_t* __restrict__ v_cache_i8,
    const uint16_t* __restrict__ k_scale,
    const uint16_t* __restrict__ v_scale,
    const int32_t* __restrict__ d_pos_arr,
    int host_pos_start,
    int splits,
    const int32_t* __restrict__ block_table,
    float* __restrict__ split_scratch,
    __nv_bfloat16* __restrict__ out) {
    int hkv = blockIdx.x;
    int t = blockIdx.y;
    int sp = blockIdx.z;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int hq = hkv * 6 + warp;

    int cur_pos = (d_pos_arr != nullptr ? d_pos_arr[0] : host_pos_start) + t;
    int kv_len = cur_pos + 1;
    int num_blk = (kv_len + 15) >> 4;
    int chunk_blk = (num_blk + splits - 1) / splits;
    int b_start = sp * chunk_blk;
    int b_end = min(num_blk, b_start + chunk_blk);
    if (splits > 1 && b_start >= b_end) {
        if (lane == 0) split_scratch[((t * 24 + hq) * splits + sp) * 258 + 1] = 0.0f;
        return;
    }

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

    alignas(16) __shared__ int8_t s_K[16][256];
    alignas(16) __shared__ int8_t s_V[16][256];
    alignas(16) __shared__ float s_ks[16];
    alignas(16) __shared__ float s_vs[16];

    float m_w = -1e30f;
    float l_w = 0.0f;
    float acc8[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const float scale = 0.0625f;
    const __half* ks_ptr = reinterpret_cast<const __half*>(k_scale);
    const __half* vs_ptr = reinterpret_cast<const __half*>(v_scale);

    for (int b = b_start; b < b_end; ++b) {
        int phys_b = (block_table != nullptr) ? block_table[b] : b;
        int lim = min(16, kv_len - (b << 4));
        for (int idx = tid; idx < 256; idx += 192) {
            int r = idx >> 4;
            int c16 = idx & 15;
            int64_t kv_off = ((static_cast<int64_t>(phys_b) * 16 + r) * 4 + hkv) * 256;
            reinterpret_cast<uint4*>(s_K[r])[c16] = reinterpret_cast<const uint4*>(k_cache_i8 + kv_off)[c16];
            reinterpret_cast<uint4*>(s_V[r])[c16] = reinterpret_cast<const uint4*>(v_cache_i8 + kv_off)[c16];
        }
        if (tid < 16) {
            int64_t s_idx = (static_cast<int64_t>(phys_b) * 16 + tid) * 4 + hkv;
            s_ks[tid] = __half2float(ks_ptr[s_idx]);
            s_vs[tid] = __half2float(vs_ptr[s_idx]);
        }
        __syncthreads();

        for (int j = 0; j < lim; ++j) {
            uint2 ku = reinterpret_cast<const uint2*>(s_K[j])[lane];
            uint2 vu = reinterpret_cast<const uint2*>(s_V[j])[lane];
            const int8_t* kb = reinterpret_cast<const int8_t*>(&ku);
            const int8_t* vb = reinterpret_cast<const int8_t*>(&vu);
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                dot = fmaf(q8[i], static_cast<float>(kb[i]), dot);
            }
            dot = warp_reduce_sum(dot) * (s_ks[j] * scale);
            float m_new = fmaxf(m_w, dot);
            float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
            float beta = expf(dot - m_new);
            float beta_v = beta * s_vs[j];
            l_w = l_w * alpha + beta;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc8[i] = acc8[i] * alpha + beta_v * static_cast<float>(vb[i]);
            }
            m_w = m_new;
        }
        __syncthreads();
    }

    if (splits == 1) {
        float inv_l = (l_w > 0.0f) ? (1.0f / l_w) : 0.0f;
        int64_t out_base = (static_cast<int64_t>(t) * 24 + hq) * 256 + lane * 8;
        uint4 gu = *reinterpret_cast<const uint4*>(gate + out_base);
        const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gu);
        __nv_bfloat16 out_arr[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 gf = __bfloat1622float2(g2[i]);
            float sig0 = 1.0f / (1.0f + expf(-gf.x));
            float sig1 = 1.0f / (1.0f + expf(-gf.y));
            out_arr[i * 2 + 0] = __float2bfloat16(acc8[i * 2 + 0] * inv_l * sig0);
            out_arr[i * 2 + 1] = __float2bfloat16(acc8[i * 2 + 1] * inv_l * sig1);
        }
        *reinterpret_cast<uint4*>(out + out_base) = *reinterpret_cast<const uint4*>(out_arr);
    } else {
        int64_t sbase = ((static_cast<int64_t>(t) * 24 + hq) * splits + sp) * 258;
        if (lane == 0) {
            split_scratch[sbase + 0] = m_w;
            split_scratch[sbase + 1] = l_w;
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            split_scratch[sbase + 2 + lane * 8 + i] = acc8[i];
        }
    }
}

__global__ void gqa_attention_reduce_gated_wht4_kernel(
    const float* __restrict__ split_scratch,
    const __nv_bfloat16* __restrict__ gate,
    int splits,
    __nv_bfloat16* __restrict__ out) {
    // grid: (24, T), block: 32 (1 warp, 8 dims per lane -> in-warp inverse WHT-256!)
    int hq = blockIdx.x;
    int t = blockIdx.y;
    int lane = threadIdx.x;

    // Per head, [splits][max, sum] followed by [splits][8][32]. One
    // lane reads each split's statistics. Reduce the maximum in parallel,
    // then accumulate active splits in the original ascending order.
    const float* head = split_scratch + (t * 24 + hq) * splits * 258;
    float local_l = lane < splits ? head[lane * 2 + 1] : 0.0f;
    float local_m = local_l > 0.0f ? head[lane * 2] : -1e30f;
    unsigned active = __ballot_sync(0xffffffffu, local_l > 0.0f);
    const float m_tot = warp_reduce_max(local_m);
    const int end = 32 - __clz(active);

    float l_tot = 0.0f;
    float o8[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (m_tot > -1e29f) {
        float local_f = local_l > 0.0f ? expf(local_m - m_tot) : 0.0f;
#pragma unroll 8
        for (int sp = 0; sp < end; ++sp) {
            if (!(active & (1u << sp))) continue;
            float ls = __shfl_sync(0xffffffffu, local_l, sp);
            float f = __shfl_sync(0xffffffffu, local_f, sp);
            l_tot += ls * f;
            const float* src = head + 2 * splits + sp * 256 + lane;
#pragma unroll
            for (int i = 0; i < 8; ++i) o8[i] = fmaf(src[i * 32], f, o8[i]);
        }
    }

    float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) o8[i] *= inv_l;
    wht256_rademacher_warp(o8, lane);

    int64_t out_base = (static_cast<int64_t>(t) * 24 + hq) * 256 + lane * 8;
    uint4 gu = *reinterpret_cast<const uint4*>(gate + out_base);
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gu);
    __nv_bfloat16 out_arr[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 gf = __bfloat1622float2(g2[i]);
        float sig0 = 1.0f / (1.0f + expf(-gf.x));
        float sig1 = 1.0f / (1.0f + expf(-gf.y));
        out_arr[i * 2 + 0] = __float2bfloat16(o8[i * 2 + 0] * sig0);
        out_arr[i * 2 + 1] = __float2bfloat16(o8[i * 2 + 1] * sig1);
    }
    *reinterpret_cast<uint4*>(out + out_base) = *reinterpret_cast<const uint4*>(out_arr);
}

// With several verification rows, a warp can share each K/V shuffle
// across three query heads. Each head retains its own online softmax.
template<int Heads>
__global__ void gqa6_decode_split_wht4_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    const uint8_t* __restrict__ k_cache_wht4,
    const uint8_t* __restrict__ v_cache_wht4,
    const uint16_t* __restrict__ k_scale,
    const uint16_t* __restrict__ v_scale,
    const int32_t* __restrict__ d_pos_arr,
    int host_pos_start,
    int splits,
    const int32_t* __restrict__ block_table,
    float* __restrict__ split_scratch,
    __nv_bfloat16* __restrict__ out) {
    int hkv = blockIdx.x;
    int t = blockIdx.y;
    int sp = blockIdx.z;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    static_assert(Heads == 1 || Heads == 3);
    constexpr int warps = 6 / Heads;
    int hq = hkv * 6 + warp;

    int cur_pos = (d_pos_arr != nullptr ? d_pos_arr[0] : host_pos_start) + t;
    int kv_len = cur_pos + 1;
    int num_blk = (kv_len + 15) >> 4;
    int chunk_blk = (num_blk + splits - 1) / splits;
    int b_start = sp * chunk_blk;
    int b_end = min(num_blk, b_start + chunk_blk);
    int head_base = (t * 24 + hq) * splits * 258;
    if (splits > 1 && b_start >= b_end) {
        if (lane == 0) {
#pragma unroll
            for (int h = 0; h < Heads; ++h)
                split_scratch[head_base + h * warps * splits * 258 + sp * 2 + 1] = 0.0f;
        }
        return;
    }

    float q8[Heads][8];
    float m_w[Heads], l_w[Heads] = {}, acc8[Heads][8] = {};
#pragma unroll
    for (int h = 0; h < Heads; ++h) {
        m_w[h] = -1e30f;
        uint4 q_u4 = reinterpret_cast<const uint4*>(
            q + (static_cast<int64_t>(t) * 24 + hq + h * warps) * 256)[lane];
        const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&q_u4);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __bfloat1622float2(q2[i]);
            q8[h][i * 2] = f.x;
            q8[h][i * 2 + 1] = f.y;
        }
    }

    alignas(16) __shared__ uint8_t s_K[16][128];
    alignas(16) __shared__ uint8_t s_V[16][128];
    alignas(16) __shared__ float s_ks[16];
    alignas(16) __shared__ float s_vs[16];

    const float scale = 0.0625f;
    const float wht4_lut_reg = wht4_load_lut_reg(lane);
    const __half* ks_ptr = reinterpret_cast<const __half*>(k_scale);
    const __half* vs_ptr = reinterpret_cast<const __half*>(v_scale);

    for (int b = b_start; b < b_end; ++b) {
        int phys_b = (block_table != nullptr) ? block_table[b] : b;
        int lim = min(16, kv_len - (b << 4));
        // A two-warp CTA takes two passes to stage the entire page.
#pragma unroll
        for (int i = tid; i < 128; i += 32 * warps) {
            int r = i >> 3;
            int c8 = i & 7;
            int64_t kv_off = ((static_cast<int64_t>(phys_b) * 16 + r) * 4 + hkv) * 128;
            reinterpret_cast<uint4*>(s_K[r])[c8] = reinterpret_cast<const uint4*>(k_cache_wht4 + kv_off)[c8];
            reinterpret_cast<uint4*>(s_V[r])[c8] = reinterpret_cast<const uint4*>(v_cache_wht4 + kv_off)[c8];
        }
        if (tid < 16) {
            int64_t s_idx = (static_cast<int64_t>(phys_b) * 16 + tid) * 4 + hkv;
            s_ks[tid] = __half2float(ks_ptr[s_idx]);
            s_vs[tid] = __half2float(vs_ptr[s_idx]);
        }
        __syncthreads();

        // Pipeline independent QK reductions four at a time. The entire
        // 16-row page is staged, but only valid rows enter the softmax.
        constexpr int Batch = 4;
        for (int first = 0; first < lim; first += Batch) {
            float dot[Batch][Heads] = {};
#pragma unroll
            for (int row = 0; row < Batch; ++row) {
                const int j = first + row;
                const uint32_t kw = reinterpret_cast<const uint32_t*>(s_K[j])[lane];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float key = wht4_dequant_nibble(wht4_lut_reg, kw >> (i * 4));
#pragma unroll
                    for (int h = 0; h < Heads; ++h)
                        dot[row][h] = fmaf(q8[h][i], key, dot[row][h]);
                }
#pragma unroll
                for (int h = 0; h < Heads; ++h)
                    dot[row][h] = warp_reduce_sum(dot[row][h]) * (s_ks[j] * scale);
            }
#pragma unroll
            for (int row = 0; row < Batch; ++row) {
                const int j = first + row;
                if (j >= lim) break;
                const uint32_t vw = reinterpret_cast<const uint32_t*>(s_V[j])[lane];
                float alpha[Heads], beta_v[Heads];
#pragma unroll
                for (int h = 0; h < Heads; ++h) {
                    const float score = dot[row][h];
                    const float m_new = fmaxf(m_w[h], score);
                    alpha[h] = l_w[h] > 0.0f ? expf(m_w[h] - m_new) : 0.0f;
                    const float beta = expf(score - m_new);
                    beta_v[h] = beta * s_vs[j];
                    l_w[h] = l_w[h] * alpha[h] + beta;
                    m_w[h] = m_new;
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float value = wht4_dequant_nibble(wht4_lut_reg, vw >> (i * 4));
                    // Preserve which product rounds before the fused add.
#pragma unroll
                    for (int h = 0; h < Heads; ++h)
                        acc8[h][i] = fmaf(acc8[h][i], alpha[h], __fmul_rn(beta_v[h], value));
                }
            }
        }
        __syncthreads();
    }

    if (Heads == 1 && splits == 1) {
        float inv_l = (l_w[0] > 0.0f) ? (1.0f / l_w[0]) : 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) acc8[0][i] *= inv_l;
        wht256_rademacher_warp(acc8[0], lane);
        int64_t out_base = (static_cast<int64_t>(t) * 24 + hq) * 256 + lane * 8;
        uint4 gu = *reinterpret_cast<const uint4*>(gate + out_base);
        const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gu);
        __nv_bfloat16 out_arr[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 gf = __bfloat1622float2(g2[i]);
            float sig0 = 1.0f / (1.0f + expf(-gf.x));
            float sig1 = 1.0f / (1.0f + expf(-gf.y));
            out_arr[i * 2 + 0] = __float2bfloat16(acc8[0][i * 2 + 0] * sig0);
            out_arr[i * 2 + 1] = __float2bfloat16(acc8[0][i * 2 + 1] * sig1);
        }
        *reinterpret_cast<uint4*>(out + out_base) = *reinterpret_cast<const uint4*>(out_arr);
        return;
    }
#pragma unroll
    for (int h = 0; h < Heads; ++h) {
        float* head = split_scratch + head_base + h * warps * splits * 258;
        if (lane == 0) {
            head[sp * 2] = m_w[h];
            head[sp * 2 + 1] = l_w[h];
        }
        float* dst = head + 2 * splits + sp * 256 + lane;
#pragma unroll
        for (int i = 0; i < 8; ++i) dst[i * 32] = acc8[h][i];
    }
}

template <int KV_MODE>  // 0=BF16, 1=INT8, 2=WHT4
__global__ void gqa_prefill_flash_paged_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const uint16_t* __restrict__ k_scale,
    const uint16_t* __restrict__ v_scale,
    const int32_t* __restrict__ d_pos_arr,
    int host_pos_start,
    int T,
    const int32_t* __restrict__ block_table,
    __nv_bfloat16* __restrict__ out) {
    // GQA-6 packed FlashAttention-2: grid (4, (T+7)/8), block 384 (12 warps: 3 M-tiles x 4 D-slices)
    // B_Q = 8 tokens x 6 Q heads = 48 rows; B_KV = 32 KV tokens (loads each K/V once across all 6 Q heads)
    int hkv = blockIdx.x;
    int q0 = blockIdx.y * 8;
    int valid_t = min(8, T - q0);
    int pos_start = (d_pos_arr != nullptr) ? d_pos_arr[0] : host_pos_start;
    int kv_max = pos_start + q0 + valid_t;

    int tid = threadIdx.x;
    int warp = tid >> 5;   // 0..11
    int lane = tid & 31;
    int gid = lane >> 2;
    int tp = lane & 3;
    int warp_m = warp >> 2;  // 0..2
    int warp_d = warp & 3;   // 0..3
    int m0 = warp_m * 16;
    int d_base = warp_d * 64;
    const float wht4_lut_reg = (KV_MODE == 2) ? wht4_load_lut_reg(lane) : 0.0f;

    alignas(16) __shared__ __nv_bfloat16 s_Q[48][264];
    // A pitch of 20 words separates each group's four P loads.
    alignas(16) __shared__ __nv_bfloat16 s_P[48][40];
    alignas(16) __shared__ float s_m[48];
    alignas(16) __shared__ float s_l[48];
    alignas(16) __shared__ float s_alpha[48];
    alignas(16) __shared__ union {
        __nv_bfloat16 K[32][264];
        // 20 float2s per row put four 8-float fragments in separate banks.
        float2 S[2][48][20];
        // V[d,r] -> VT[d%8][(r/2)*33 + d/8][r%2]. A warp writes 32
        // adjacent words. MMA reads use banks (20*gid + tp + const) % 32.
        __nv_bfloat16 VT[8][16 * 33 + 4][2];
        float2 O_tile[16][4][33];
    } u;

#pragma unroll
    for (int k = 0; k < 4; ++k) {
        int idx = tid + k * 384;
        int r = idx >> 5;           // 0..47
        int d8 = (idx & 31) * 8;
        int t_loc = r / 6;
        int hq = hkv * 6 + (r - t_loc * 6);
        uint4 qv = (t_loc < valid_t)
            ? *reinterpret_cast<const uint4*>(q + (static_cast<int64_t>(q0 + t_loc) * 24 + hq) * 256 + d8)
            : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&s_Q[r][d8]) = qv;
    }
    if (tid < 48) {
        s_m[tid] = -1e30f;
        s_l[tid] = 0.0f;
        s_alpha[tid] = 0.0f;
    }
    __syncthreads();

    float O_acc[8][4] = {};
    const __half* ks_ptr = reinterpret_cast<const __half*>(k_scale);
    const __half* vs_ptr = reinterpret_cast<const __half*>(v_scale);
    const __nv_bfloat16* k_bf16 = static_cast<const __nv_bfloat16*>(k_cache);
    const __nv_bfloat16* v_bf16 = static_cast<const __nv_bfloat16*>(v_cache);
    const int8_t* k_i8 = static_cast<const int8_t*>(k_cache);
    const int8_t* v_i8 = static_cast<const int8_t*>(v_cache);
    const uint8_t* k_w4 = static_cast<const uint8_t*>(k_cache);
    const uint8_t* v_w4 = static_cast<const uint8_t*>(v_cache);

    for (int kb = 0; kb < kv_max; kb += 32) {
        int page0 = kb >> 4;
        int page1 = page0 + 1;
        int phys0 = (block_table != nullptr) ? block_table[page0] : page0;
        int phys1 = (kb + 16 < kv_max) ? ((block_table != nullptr) ? block_table[page1] : page1) : phys0;

        // 1. Load K[32][256] once for all 6 Q heads
        for (int idx = tid; idx < 1024; idx += 384) {
            int r = idx >> 5;
            int d8 = (idx & 31) * 8;
            int kv_pos = kb + r;
            if (kv_pos < kv_max) {
                int phys_b = (r < 16) ? phys0 : phys1;
                int loc_r = r & 15;
                int64_t s_idx = (static_cast<int64_t>(phys_b) * 16 + loc_r) * 4 + hkv;
                if constexpr (KV_MODE == 1) {
                    float ks = __half2float(ks_ptr[s_idx]);
                    uint2 ku = *reinterpret_cast<const uint2*>(k_i8 + s_idx * 256 + d8);
                    const int8_t* kbytes = reinterpret_cast<const int8_t*>(&ku);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        u.K[r][d8 + j] = __float2bfloat16(static_cast<float>(kbytes[j]) * ks);
                    }
                } else if constexpr (KV_MODE == 2) {
                    float ks = __half2float(ks_ptr[s_idx]);
                    uint32_t kw = *reinterpret_cast<const uint32_t*>(k_w4 + s_idx * 128 + (d8 >> 1));
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        float kv_val = wht4_dequant_nibble(wht4_lut_reg, kw >> (j * 4));
                        u.K[r][d8 + j] = __float2bfloat16(kv_val * ks);
                    }
                } else {
                    *reinterpret_cast<uint4*>(&u.K[r][d8]) =
                        *reinterpret_cast<const uint4*>(k_bf16 + s_idx * 256 + d8);
                }
            } else {
                *reinterpret_cast<uint4*>(&u.K[r][d8]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        // 2. Partial S_part = Q[m0..m0+15, d_base..d_base+63] @ K[:, d_base..d_base+63]^T
        float S_part[4][4] = {};
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            int k0 = d_base + kt * 16;
            uint32_t qa[4];
            qa[0] = *reinterpret_cast<const uint32_t*>(&s_Q[m0 + gid][k0 + tp * 2]);
            qa[1] = *reinterpret_cast<const uint32_t*>(&s_Q[m0 + gid + 8][k0 + tp * 2]);
            qa[2] = *reinterpret_cast<const uint32_t*>(&s_Q[m0 + gid][k0 + 8 + tp * 2]);
            qa[3] = *reinterpret_cast<const uint32_t*>(&s_Q[m0 + gid + 8][k0 + 8 + tp * 2]);
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                uint32_t kb_f[2];
                kb_f[0] = *reinterpret_cast<const uint32_t*>(&u.K[nt * 8 + gid][k0 + tp * 2]);
                kb_f[1] = *reinterpret_cast<const uint32_t*>(&u.K[nt * 8 + gid][k0 + 8 + tp * 2]);
                mma_m16n8k16_bf16(S_part[nt], qa, kb_f);
            }
        }
        __syncthreads();

        // 3. Reduce 4 D-warps into 32 scores per row, two per lane.
        if (warp_d >= 2) {
            int bank = warp_d - 2;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int pair = nt * 4 + tp;
                u.S[bank][m0 + gid][pair] = make_float2(S_part[nt][0], S_part[nt][1]);
                u.S[bank][m0 + gid + 8][pair] = make_float2(S_part[nt][2], S_part[nt][3]);
            }
        }
        __syncthreads();
        if (warp_d < 2) {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int pair = nt * 4 + tp;
                float2 lo = u.S[warp_d][m0 + gid][pair];
                float2 hi = u.S[warp_d][m0 + gid + 8][pair];
                u.S[warp_d][m0 + gid][pair] = make_float2(lo.x + S_part[nt][0], lo.y + S_part[nt][1]);
                u.S[warp_d][m0 + gid + 8][pair] = make_float2(hi.x + S_part[nt][2], hi.y + S_part[nt][3]);
            }
        }
        __syncthreads();

        // 4. Causal online softmax across 48 rows (12 warps x 4 steps)
#pragma unroll
        for (int step = 0; step < 4; ++step) {
            int r = warp + step * 12;
            int t_loc = r / 6;
            if (t_loc < valid_t) {
                int q_pos = pos_start + q0 + t_loc;
                int kv_pos = kb + lane;
                float score = (kv_pos <= q_pos && kv_pos < kv_max)
                    ? (reinterpret_cast<const float*>(u.S[0][r])[lane] +
                       reinterpret_cast<const float*>(u.S[1][r])[lane]) * 0.0625f
                    : -1e30f;
                float m_blk = warp_reduce_max(score);
                float m_old = s_m[r];
                float l_old = s_l[r];
                float m_new = fmaxf(m_old, m_blk);
                float alpha = (l_old > 0.0f) ? expf(m_old - m_new) : 0.0f;
                float pv = (score > -1e29f) ? expf(score - m_new) : 0.0f;
                float l_blk = warp_reduce_sum(pv);
                if (lane == 0) {
                    s_m[r] = m_new;
                    s_l[r] = l_old * alpha + l_blk;
                    s_alpha[r] = alpha;
                }
                s_P[r][lane] = __float2bfloat16(pv);
            } else {
                s_P[r][lane] = __float2bfloat16(0.0f);
            }
        }
        __syncthreads();

        // 5. Rescale O_acc and transpose V into pairs of adjacent tokens.
        float a0 = s_alpha[m0 + gid];
        float a1 = s_alpha[m0 + gid + 8];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            O_acc[nt][0] *= a0;
            O_acc[nt][1] *= a0;
            O_acc[nt][2] *= a1;
            O_acc[nt][3] *= a1;
        }

        for (int idx = tid; idx < 1024; idx += 384) {
            int r = idx >> 5;
            int d8 = (idx & 31) * 8;
            int pair = (r >> 1) * 33 + lane;
            int kv_pos = kb + r;
            if (kv_pos < kv_max) {
                int phys_b = (r < 16) ? phys0 : phys1;
                int loc_r = r & 15;
                int64_t s_idx = (static_cast<int64_t>(phys_b) * 16 + loc_r) * 4 + hkv;
                if constexpr (KV_MODE == 1) {
                    float vs = __half2float(vs_ptr[s_idx]);
                    uint2 vu = *reinterpret_cast<const uint2*>(v_i8 + s_idx * 256 + d8);
                    const int8_t* vbytes = reinterpret_cast<const int8_t*>(&vu);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        u.VT[j][pair][r & 1] = __float2bfloat16(static_cast<float>(vbytes[j]) * vs);
                    }
                } else if constexpr (KV_MODE == 2) {
                    float vs = __half2float(vs_ptr[s_idx]);
                    uint32_t vw = *reinterpret_cast<const uint32_t*>(v_w4 + s_idx * 128 + (d8 >> 1));
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        float vv_val = wht4_dequant_nibble(wht4_lut_reg, vw >> (j * 4));
                        u.VT[j][pair][r & 1] = __float2bfloat16(vv_val * vs);
                    }
                } else {
                    uint4 vu = *reinterpret_cast<const uint4*>(v_bf16 + s_idx * 256 + d8);
                    const __nv_bfloat16* vvals = reinterpret_cast<const __nv_bfloat16*>(&vu);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        u.VT[j][pair][r & 1] = vvals[j];
                    }
                }
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    u.VT[j][pair][r & 1] = __float2bfloat16(0.0f);
                }
            }
        }
        __syncthreads();

        // 6. Accumulate O_acc += P @ V
#pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            int kv0 = kt * 16;
            uint32_t pa[4];
            pa[0] = *reinterpret_cast<const uint32_t*>(&s_P[m0 + gid][kv0 + tp * 2]);
            pa[1] = *reinterpret_cast<const uint32_t*>(&s_P[m0 + gid + 8][kv0 + tp * 2]);
            pa[2] = *reinterpret_cast<const uint32_t*>(&s_P[m0 + gid][kv0 + 8 + tp * 2]);
            pa[3] = *reinterpret_cast<const uint32_t*>(&s_P[m0 + gid + 8][kv0 + 8 + tp * 2]);
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                uint32_t vb[2];
                int pair = (kt * 8 + tp) * 33 + warp_d * 8 + nt;
                vb[0] = *reinterpret_cast<const uint32_t*>(u.VT[gid][pair]);
                vb[1] = *reinterpret_cast<const uint32_t*>(u.VT[gid][pair + 4 * 33]);
                mma_m16n8k16_bf16(O_acc[nt], pa, vb);
            }
        }
        __syncthreads();
    }

    // Epilogue: normalize by l, optional inverse WHT-256 (KV_MODE==2), apply * sigmoid(gate), write out
    int lr0 = m0 + gid;
    int lr1 = lr0 + 8;
    float inv_l0 = (s_l[lr0] > 0.0f) ? (1.0f / s_l[lr0]) : 0.0f;
    float inv_l1 = (s_l[lr1] > 0.0f) ? (1.0f / s_l[lr1]) : 0.0f;
    if constexpr (KV_MODE == 2) {
        for (int wm = 0; wm < 3; ++wm) {
            if (warp_m == wm) {
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    int out_lane = warp_d * 8 + nt;
                    u.O_tile[gid][tp][out_lane] = make_float2(O_acc[nt][0] * inv_l0, O_acc[nt][1] * inv_l0);
                    u.O_tile[gid + 8][tp][out_lane] = make_float2(O_acc[nt][2] * inv_l1, O_acc[nt][3] * inv_l1);
                }
            }
            __syncthreads();
            for (int r_loc = warp; r_loc < 16; r_loc += 12) {
                int lr = wm * 16 + r_loc;
                int t_loc = lr / 6, hq = hkv * 6 + (lr - t_loc * 6);
                int gt = q0 + t_loc;
                if (gt < T) {
                    float o8[8];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        float2 v = u.O_tile[r_loc][i][lane];
                        o8[i * 2] = v.x;
                        o8[i * 2 + 1] = v.y;
                    }
                    wht256_rademacher_warp(o8, lane);
                    int64_t off = (static_cast<int64_t>(gt) * 24 + hq) * 256 + lane * 8;
                    uint4 gu = *reinterpret_cast<const uint4*>(gate + off);
                    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gu);
                    __nv_bfloat16 out_arr[8];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        float2 gf = __bfloat1622float2(g2[i]);
                        float sig0 = 1.0f / (1.0f + expf(-gf.x));
                        float sig1 = 1.0f / (1.0f + expf(-gf.y));
                        out_arr[i * 2 + 0] = __float2bfloat16(o8[i * 2 + 0] * sig0);
                        out_arr[i * 2 + 1] = __float2bfloat16(o8[i * 2 + 1] * sig1);
                    }
                    *reinterpret_cast<uint4*>(out + off) = *reinterpret_cast<const uint4*>(out_arr);
                }
            }
            __syncthreads();
        }
    } else {
        int t0 = lr0 / 6, hq0 = hkv * 6 + (lr0 - t0 * 6);
        int t1 = lr1 / 6, hq1 = hkv * 6 + (lr1 - t1 * 6);
        int gt0 = q0 + t0, gt1 = q0 + t1;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int col = d_base + nt * 8 + tp * 2;
            if (gt0 < T) {
                int64_t off0 = (static_cast<int64_t>(gt0) * 24 + hq0) * 256 + col;
                uint32_t graw0 = *reinterpret_cast<const uint32_t*>(gate + off0);
                float2 gf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw0));
                float s00 = 1.0f / (1.0f + expf(-gf0.x));
                float s01 = 1.0f / (1.0f + expf(-gf0.y));
                __nv_bfloat162 o0 = __floats2bfloat162_rn(O_acc[nt][0] * inv_l0 * s00,
                                                          O_acc[nt][1] * inv_l0 * s01);
                *reinterpret_cast<uint32_t*>(out + off0) = *reinterpret_cast<const uint32_t*>(&o0);
            }
            if (gt1 < T) {
                int64_t off1 = (static_cast<int64_t>(gt1) * 24 + hq1) * 256 + col;
                uint32_t graw1 = *reinterpret_cast<const uint32_t*>(gate + off1);
                float2 gf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw1));
                float s10 = 1.0f / (1.0f + expf(-gf1.x));
                float s11 = 1.0f / (1.0f + expf(-gf1.y));
                __nv_bfloat162 o1 = __floats2bfloat162_rn(O_acc[nt][2] * inv_l1 * s10,
                                                          O_acc[nt][3] * inv_l1 * s11);
                *reinterpret_cast<uint32_t*>(out + off1) = *reinterpret_cast<const uint32_t*>(&o1);
            }
        }
    }
}

void launch_gqa_attention_gated(
    const __nv_bfloat16* q, const __nv_bfloat16* gate,
    const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
    const int32_t* d_pos_arr, int host_pos_start, int T, int kv_len_hint,
    float* split_scratch, __nv_bfloat16* out, cudaStream_t s,
    const int32_t* block_table) {
    if (T > 8) {
        dim3 grid(4, (T + 7) / 8);
        gqa_prefill_flash_paged_kernel<0><<<grid, 384, 0, s>>>(
            q, gate, k_cache, v_cache, nullptr, nullptr, d_pos_arr, host_pos_start,
            T, block_table, out);
        return;
    }
    int splits = 1;
    if (kv_len_hint >= 1024) splits = 32;
    else if (kv_len_hint >= 256) splits = 16;
    else if (kv_len_hint >= 64) splits = 8;

    dim3 grid(4, T, splits);
    gqa6_decode_split_kernel<<<grid, 192, 0, s>>>(
        q, gate, k_cache, v_cache, d_pos_arr, host_pos_start, splits, block_table,
        split_scratch, out);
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
    float* split_scratch, __nv_bfloat16* out, cudaStream_t s,
    const int32_t* block_table) {
    if (T > 8) {
        dim3 grid(4, (T + 7) / 8);
        gqa_prefill_flash_paged_kernel<1><<<grid, 384, 0, s>>>(
            q, gate, k_cache_i8, v_cache_i8, k_scale, v_scale, d_pos_arr, host_pos_start,
            T, block_table, out);
        return;
    }
    int splits = 1;
    if (kv_len_hint >= 1024) splits = 32;
    else if (kv_len_hint >= 256) splits = 16;
    else if (kv_len_hint >= 64) splits = 8;

    dim3 grid(4, T, splits);
    gqa6_decode_split_kv8_kernel<<<grid, 192, 0, s>>>(
        q, gate, k_cache_i8, v_cache_i8, k_scale, v_scale,
        d_pos_arr, host_pos_start, splits, block_table, split_scratch, out);
    if (splits > 1) {
        dim3 rgrid(24, T);
        gqa_attention_reduce_gated_kernel<<<rgrid, 256, 0, s>>>(
            split_scratch, gate, splits, out);
    }
}

void launch_gqa_attention_gated_wht4(
    const __nv_bfloat16* q, const __nv_bfloat16* gate,
    const uint8_t* k_cache_wht4, const uint8_t* v_cache_wht4,
    const uint16_t* k_scale, const uint16_t* v_scale,
    const int32_t* d_pos_arr, int host_pos_start, int T, int kv_len_hint,
    float* split_scratch, __nv_bfloat16* out, cudaStream_t s,
    const int32_t* block_table) {
    if (T > 8) {
        dim3 grid(4, (T + 7) / 8);
        gqa_prefill_flash_paged_kernel<2><<<grid, 384, 0, s>>>(
            q, gate, k_cache_wht4, v_cache_wht4, k_scale, v_scale, d_pos_arr, host_pos_start,
            T, block_table, out);
        return;
    }
    int splits = 1;
    if (kv_len_hint >= 1024) splits = 32;
    else if (kv_len_hint >= 256) splits = 16;
    else if (kv_len_hint >= 64) splits = 8;

    dim3 grid(4, T, splits);
    // Keep all six warps for one-row graphs and small eager contexts.
    if (T > 1 && splits >= 16) {
        gqa6_decode_split_wht4_kernel<3><<<grid, 64, 0, s>>>(
            q, gate, k_cache_wht4, v_cache_wht4, k_scale, v_scale,
            d_pos_arr, host_pos_start, splits, block_table, split_scratch, out);
    } else {
        gqa6_decode_split_wht4_kernel<1><<<grid, 192, 0, s>>>(
            q, gate, k_cache_wht4, v_cache_wht4, k_scale, v_scale,
            d_pos_arr, host_pos_start, splits, block_table, split_scratch, out);
    }
    if (splits > 1) {
        dim3 rgrid(24, T);
        gqa_attention_reduce_gated_wht4_kernel<<<rgrid, 32, 0, s>>>(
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
    auto norms = cuda_engines::block_sum_pair<256>(ss_e, ss_h);
    float inv_e = rsqrtf(norms.x / static_cast<float>(hidden) + eps);
    float inv_h = rsqrtf(norms.y / static_cast<float>(hidden) + eps);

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

    // Empty chunks must lose to every finite BF16. If all entries are
    // NaN or -inf, both reduction stages keep the fallback token zero.
    float best_v = -INFINITY;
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
        float v = (lane < 8) ? sv[lane] : -INFINITY;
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
    float best_v = -INFINITY;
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
        float v = (lane < 8) ? sv[lane] : -INFINITY;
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

__device__ __forceinline__ void unpack_w8_pair(uint32_t w, uint32_t& b0, uint32_t& b1) {
    uint32_t wu = w ^ 0x80808080u;
    uint32_t u01 = __byte_perm(wu, 0x64646464u, 0x5140u);
    uint32_t u23 = __byte_perm(wu, 0x64646464u, 0x7362u);
    const uint32_t sub_bits = 0xE480E480u;  // {-1152.0h, -1152.0h}
    __half2 h01 = __hadd2(*reinterpret_cast<const __half2*>(&u01),
                          *reinterpret_cast<const __half2*>(&sub_bits));
    __half2 h23 = __hadd2(*reinterpret_cast<const __half2*>(&u23),
                          *reinterpret_cast<const __half2*>(&sub_bits));
    __nv_bfloat162 p0 = __float22bfloat162_rn(__half22float2(h01));
    __nv_bfloat162 p1 = __float22bfloat162_rn(__half22float2(h23));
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

__device__ __forceinline__ void swizzle_bm64_bn128(
    int block_idx, int M, int N, int& m0, int& pid_n) {
    int M_blocks = (M + 63) >> 6;
    int N_blocks = (N + 127) >> 7;
    constexpr int GROUP_M = 8;
    int group_size = GROUP_M * N_blocks;
    int group_id = block_idx / group_size;
    int first_pid_m = group_id * GROUP_M;
    int group_m = min(M_blocks - first_pid_m, GROUP_M);
    int rem = block_idx - group_id * group_size;
    int pid_m = first_pid_m + (rem % group_m);
    pid_n = rem / group_m;
    m0 = pid_m << 6;
}

__device__ __forceinline__ void mma_m16n8k16_f16(
    uint32_t d[2], const uint32_t a[4], const uint32_t b[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
        : "+r"(d[0]), "+r"(d[1])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t a[4], const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
        : "r"(addr));
}

__device__ __forceinline__ void unpack_w4_f16(uint32_t w, int shift, uint32_t b[2]) {
    // Decode both nibbles from the same shift. The half lanes hold 1024 + n
    // and 1024 + 16*n. Both corrections produce exactly n - 8.
    w >>= shift;
    const uint32_t lo = (w & 0x000f000fu) | 0x64006400u;
    const uint32_t hi = (w & 0x00f000f0u) | 0x64006400u;
    asm("sub.f16x2 %0, %1, %2;\n" : "=r"(b[0]) : "r"(lo), "r"(0x64086408u));
    asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(b[1])
        : "r"(hi), "r"(0x2c002c00u), "r"(0xd480d480u));
}

__device__ __forceinline__ void unpack_w8_pair_f16(uint32_t w, uint32_t& b0, uint32_t& b1) {
    uint32_t wu = w ^ 0x80808080u;
    uint32_t u01 = __byte_perm(wu, 0x64646464u, 0x5140u);
    uint32_t u23 = __byte_perm(wu, 0x64646464u, 0x7362u);
    asm("sub.f16x2 %0, %1, %2;\n" : "=r"(b0) : "r"(u01), "r"(0x64806480u));
    asm("sub.f16x2 %0, %1, %2;\n" : "=r"(b1) : "r"(u23), "r"(0x64806480u));
}

struct alignas(16) MarlinPrefillTile {
    __half values[64][128];
    float scale[64];
};
static_assert(sizeof(MarlinPrefillTile) == marlin_w4_prefill_bytes(64, 128));

// One half warp handles one contiguous 128-element activation group.
// The max is order-independent. Keep the original reciprocal, threshold
// and rounding; the MMA and the FP32 accumulation below are shared.
__global__ void prepare_w4_prefill(const __nv_bfloat16* __restrict__ x,
                                   MarlinPrefillTile* __restrict__ tiles, int M, int K) {
    const int g = blockIdx.x;
    const int lane = threadIdx.x & 15;
    const int row = blockIdx.y * 16 + threadIdx.x / 16;
    auto& tile = tiles[(row / 64) * gridDim.x + g];
    uint4 input = {};
    if (row < M)
        input = *reinterpret_cast<const uint4*>(x + size_t(row) * K + g * 128 + lane * 8);
    float2 values[4];
    float peak = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&input)[j]);
        values[j] = f;
        peak = fmaxf(peak, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
#pragma unroll
    for (int off = 8; off; off >>= 1) peak = fmaxf(peak, __shfl_xor_sync(~0u, peak, off));
    float inv = peak > 1e-30f ? 16.f / peak : 0.f;
    if (!lane) tile.scale[row & 63] = peak > 1e-30f ? peak * .0625f : 0.f;
    uint4 output;
#pragma unroll
    for (int j = 0; j < 4; ++j)
        reinterpret_cast<__half2*>(&output)[j] = __floats2half2_rn(values[j].x * inv, values[j].y * inv);
    reinterpret_cast<uint4*>(tile.values[row & 63])[lane] = output;
}

template<bool Prepared>
__global__ void w4a16_marlin_prefill_kernel(
    const void* __restrict__ input,
    const uint32_t* __restrict__ W_marlin,
    const uint16_t* __restrict__ scales_marlin,
    __nv_bfloat16* __restrict__ out,
    int M, int N, int K) {
    // BM=64, BN=128, BK=128; 256 threads (8 warps: 2 M-halves x 4 N-quarters, each 2x2 MMA tiles)
    // Uses SM86 full-rate f16x2 Tensor Core MMA (mma.m16n8k16.f16) with per-row scaling + outer FP32 accum.
    // Two 16 KiB activation tiles plus two 8 KiB packed weight tiles fit
    // in 48 KiB. XOR the 8-element columns to avoid ldmatrix bank conflicts
    // without padding. The unprepared path uses padding and one scale row.
    alignas(16) __shared__ __nv_bfloat16 s_A[2][64][Prepared ? 128 : 136];
    alignas(16) __shared__ uint4 s_W[2][8][2][32];
    alignas(16) __shared__ float s_Ascale[64];

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int groupID = lane >> 2;
    int t = lane & 3;
    int warp_m = warp >> 2;  // 0..1 -> M rows warp_m*32 .. warp_m*32+31
    int warp_n = warp & 3;   // 0..3 -> n_tiles warp_n*2, warp_n*2+1

    int m0 = 0, pid_n = 0;
    swizzle_bm64_bn128(blockIdx.x, M, N, m0, pid_n);
    int n_tile_base = pid_n * 8 + warp_n * 2;

    int n_groups = K >> 7;
    int k_stages = n_groups << 1;

    float acc[2][2][2][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
            for (int st = 0; st < 2; ++st) {
#pragma unroll
                for (int r = 0; r < 4; ++r) acc[mt][nt][st][r] = 0.0f;
            }
        }
    }

    int cp_rm = tid >> 2;  // 0..63
    int cp_cq = tid & 3;   // 0..3 -> 32 bf16 (4 uint4) per thread
    int cp_gm = m0 + cp_rm;
    bool cp_pred = (cp_gm < M);

    const auto* tiles = Prepared
        ? static_cast<const MarlinPrefillTile*>(input) + (m0 >> 6) * n_groups : nullptr;
    const auto* W_u4 = reinterpret_cast<const uint4*>(W_marlin);
    auto issue_cp_async = [&](int g_idx, int stage) __attribute__((always_inline)) {
        if constexpr (Prepared) {
            const auto& tile = tiles[g_idx];
            const int col = tid & 15;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                int row = (tid >> 4) + i * 16;
                cp_async_cg_16_zero(&s_A[stage][row][(col ^ (row & 7)) * 8],
                                    &tile.values[row][col * 8], true);
            }
            // One warp copies both halves of a 16-column tile. Both M
            // halves consume it after the same wait and barrier as A.
            const auto* src = W_u4 + (pid_n * 8 + warp) * k_stages * 32 + g_idx * 64 + lane;
            cp_async_cg_16_zero(&s_W[stage][warp][0][lane], src, true);
            cp_async_cg_16_zero(&s_W[stage][warp][1][lane], src + 32, true);
            return;
        }
        const auto* x = static_cast<const __nv_bfloat16*>(input);
        int k0_g = g_idx << 7;
        const __nv_bfloat16* gptr = cp_pred
            ? (x + static_cast<int64_t>(cp_gm) * K + k0_g + cp_cq * 32)
            : x;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            cp_async_cg_16_zero(&s_A[stage][cp_rm][cp_cq * 32 + u * 8], gptr + u * 8, cp_pred);
        }
    };

    if (n_groups > 0) {
        issue_cp_async(0, 0);
        cp_async_commit();
        cp_async_wait_group<0>();
        __syncthreads();
    }

    const __half2* S_h2 = reinterpret_cast<const __half2*>(scales_marlin);

    for (int g = 0; g < n_groups; ++g) {
        int cur = g & 1;
        int nxt = cur ^ 1;
        if (g + 1 < n_groups) {
            issue_cp_async(g + 1, nxt);
            cp_async_commit();
        }

        // Read both packed 16-column tiles for this warp.
        uint32_t ws[2][2][4];
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            int n_tile = n_tile_base + nt;
            if (Prepared || n_tile * 16 < N) {
                uint4 w4_0, w4_1;
                if constexpr (Prepared) {
                    w4_0 = s_W[cur][warp_n * 2 + nt][0][lane];
                    w4_1 = s_W[cur][warp_n * 2 + nt][1][lane];
                } else {
                    const uint4* Wt = W_u4 + static_cast<int64_t>(n_tile) * k_stages * 32 + lane;
                    w4_0 = Wt[(static_cast<int64_t>(g) * 2 + 0) * 32];
                    w4_1 = Wt[(static_cast<int64_t>(g) * 2 + 1) * 32];
                }
                ws[nt][0][0] = w4_0.x; ws[nt][0][1] = w4_0.y; ws[nt][0][2] = w4_1.x; ws[nt][0][3] = w4_1.y;
                ws[nt][1][0] = w4_0.z; ws[nt][1][1] = w4_0.w; ws[nt][1][2] = w4_1.z; ws[nt][1][3] = w4_1.w;
            }
        }

        if constexpr (!Prepared) {
            float2 fbuf[16];
            float rmax = 0.0f;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                uint4 v = *reinterpret_cast<const uint4*>(&s_A[cur][cp_rm][cp_cq * 32 + u * 8]);
                const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f = __bfloat1622float2(b2[j]);
                    fbuf[u * 4 + j] = f;
                    rmax = fmaxf(rmax, fmaxf(fabsf(f.x), fabsf(f.y)));
                }
            }
            rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 2));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 1));
            float inv_s = (rmax > 1e-30f) ? (16.0f / rmax) : 0.0f;
            if (cp_cq == 0) {
                s_Ascale[cp_rm] = (rmax > 1e-30f) ? (rmax * 0.0625f) : 0.0f;
            }
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                __half2 h[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f = fbuf[u * 4 + j];
                    h[j] = __floats2half2_rn(f.x * inv_s, f.y * inv_s);
                }
                *reinterpret_cast<uint4*>(&s_A[cur][cp_rm][cp_cq * 32 + u * 8]) =
                    *reinterpret_cast<const uint4*>(h);
            }
            __syncthreads();
        }

        uint32_t ga[2][2][2][2] = {};
#pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                int shift = ks * 8;
                int k_off = wi * 32 + ks * 16;
                uint32_t a[2][4];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    int lm_row = warp_m * 32 + mt * 16 + (lane & 15);
                    int lm_col = k_off + ((lane >> 4) << 3);
                    if constexpr (Prepared) lm_col ^= (lm_row & 7) * 8;
                    ldmatrix_x4(a[mt], &s_A[cur][lm_row][lm_col]);
                }
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    if (Prepared || (n_tile_base + nt) * 16 < N) {
                        uint32_t b0[2], b1[2];
                        unpack_w4_f16(ws[nt][0][wi], shift, b0);
                        unpack_w4_f16(ws[nt][1][wi], shift, b1);
#pragma unroll
                        for (int mt = 0; mt < 2; ++mt) {
                            mma_m16n8k16_f16(ga[mt][nt][0], a[mt], b0);
                            mma_m16n8k16_f16(ga[mt][nt][1], a[mt], b1);
                        }
                    }
                }
            }
        }

#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            int n_tile = n_tile_base + nt;
            if (Prepared || n_tile * 16 < N) {
                const __half2* St = S_h2 + static_cast<int64_t>(n_tile) * n_groups * 8 + t;
                float2 sf0 = __half22float2(St[static_cast<int64_t>(g) * 8]);
                float2 sf1 = __half22float2(St[static_cast<int64_t>(g) * 8 + 4]);
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    int rm0 = warp_m * 32 + mt * 16 + groupID;
                    const float* row_scale = Prepared ? tiles[g].scale : s_Ascale;
                    float asc0 = row_scale[rm0];
                    float asc1 = row_scale[rm0 + 8];
                    float2 g0_r0 = __half22float2(*reinterpret_cast<const __half2*>(&ga[mt][nt][0][0]));
                    float2 g0_r1 = __half22float2(*reinterpret_cast<const __half2*>(&ga[mt][nt][0][1]));
                    float2 g1_r0 = __half22float2(*reinterpret_cast<const __half2*>(&ga[mt][nt][1][0]));
                    float2 g1_r1 = __half22float2(*reinterpret_cast<const __half2*>(&ga[mt][nt][1][1]));
                    acc[mt][nt][0][0] = fmaf(g0_r0.x * asc0, sf0.x, acc[mt][nt][0][0]);
                    acc[mt][nt][0][1] = fmaf(g0_r0.y * asc0, sf0.y, acc[mt][nt][0][1]);
                    acc[mt][nt][1][0] = fmaf(g1_r0.x * asc0, sf1.x, acc[mt][nt][1][0]);
                    acc[mt][nt][1][1] = fmaf(g1_r0.y * asc0, sf1.y, acc[mt][nt][1][1]);
                    acc[mt][nt][0][2] = fmaf(g0_r1.x * asc1, sf0.x, acc[mt][nt][0][2]);
                    acc[mt][nt][0][3] = fmaf(g0_r1.y * asc1, sf0.y, acc[mt][nt][0][3]);
                    acc[mt][nt][1][2] = fmaf(g1_r1.x * asc1, sf1.x, acc[mt][nt][1][2]);
                    acc[mt][nt][1][3] = fmaf(g1_r1.y * asc1, sf1.y, acc[mt][nt][1][3]);
                }
            }
        }

        if (g + 1 < n_groups) {
            cp_async_wait_group<0>();
            __syncthreads();
        }
    }

#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        int n_tile = n_tile_base + nt;
        if (!Prepared && n_tile * 16 >= N) continue;
        int col0 = n_tile * 16 + t * 2;
        int col1 = col0 + 8;
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            int r0 = m0 + warp_m * 32 + mt * 16 + groupID;
            int r1 = r0 + 8;
            if (r0 < M) {
                *reinterpret_cast<__nv_bfloat162*>(out + static_cast<int64_t>(r0) * N + col0) =
                    __floats2bfloat162_rn(acc[mt][nt][0][0], acc[mt][nt][0][1]);
                *reinterpret_cast<__nv_bfloat162*>(out + static_cast<int64_t>(r0) * N + col1) =
                    __floats2bfloat162_rn(acc[mt][nt][1][0], acc[mt][nt][1][1]);
            }
            if (r1 < M) {
                *reinterpret_cast<__nv_bfloat162*>(out + static_cast<int64_t>(r1) * N + col0) =
                    __floats2bfloat162_rn(acc[mt][nt][0][2], acc[mt][nt][0][3]);
                *reinterpret_cast<__nv_bfloat162*>(out + static_cast<int64_t>(r1) * N + col1) =
                    __floats2bfloat162_rn(acc[mt][nt][1][2], acc[mt][nt][1][3]);
            }
        }
    }
}

__global__ void w8a16_marlin_prefill_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint32_t* __restrict__ W_marlin,
    const uint16_t* __restrict__ scales_marlin,
    __nv_bfloat16* __restrict__ out,
    int M, int N, int K) {
    alignas(16) __shared__ __nv_bfloat16 s_A[2][64][136];
    alignas(16) __shared__ float s_Ascale[64];

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int groupID = lane >> 2;
    int t = lane & 3;
    int warp_m = warp >> 2;
    int warp_n = warp & 3;

    int m0 = 0, pid_n = 0;
    swizzle_bm64_bn128(blockIdx.x, M, N, m0, pid_n);
    int n_tile_base = pid_n * 8 + warp_n * 2;

    int n_groups = K >> 7;
    int k_stages = n_groups << 1;

    float acc[2][2][2][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
            for (int st = 0; st < 2; ++st) {
#pragma unroll
                for (int r = 0; r < 4; ++r) acc[mt][nt][st][r] = 0.0f;
            }
        }
    }

    int cp_rm = tid >> 2;
    int cp_cq = tid & 3;
    int cp_gm = m0 + cp_rm;
    bool cp_pred = (cp_gm < M);

    auto issue_cp_async = [&](int g_idx, int stage) __attribute__((always_inline)) {
        int k0_g = g_idx << 7;
        const __nv_bfloat16* gptr = cp_pred
            ? (x + static_cast<int64_t>(cp_gm) * K + k0_g + cp_cq * 32)
            : x;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            cp_async_cg_16_zero(&s_A[stage][cp_rm][cp_cq * 32 + u * 8], gptr + u * 8, cp_pred);
        }
    };

    if (n_groups > 0) {
        issue_cp_async(0, 0);
        cp_async_commit();
        cp_async_wait_group<0>();
        __syncthreads();
    }

    const uint4* W_u4 = reinterpret_cast<const uint4*>(W_marlin);
    const __half2* S_h2 = reinterpret_cast<const __half2*>(scales_marlin);

    for (int g = 0; g < n_groups; ++g) {
        int cur = g & 1;
        int nxt = cur ^ 1;
        if (g + 1 < n_groups) {
            issue_cp_async(g + 1, nxt);
            cp_async_commit();
        }

        // Convert s_A[cur] BF16 -> scaled FP16 with |a| <= 2.0 so max |ga| <= 128*2*128 = 32768 <= 65504
        {
            float2 fbuf[16];
            float rmax = 0.0f;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                uint4 v = *reinterpret_cast<const uint4*>(&s_A[cur][cp_rm][cp_cq * 32 + u * 8]);
                const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f = __bfloat1622float2(b2[j]);
                    fbuf[u * 4 + j] = f;
                    rmax = fmaxf(rmax, fmaxf(fabsf(f.x), fabsf(f.y)));
                }
            }
            rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 2));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 1));
            float inv_s = (rmax > 1e-30f) ? (2.0f / rmax) : 0.0f;
            if (cp_cq == 0) {
                s_Ascale[cp_rm] = (rmax > 1e-30f) ? (rmax * 0.5f) : 0.0f;
            }
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                __half2 h[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f = fbuf[u * 4 + j];
                    h[j] = __floats2half2_rn(f.x * inv_s, f.y * inv_s);
                }
                *reinterpret_cast<uint4*>(&s_A[cur][cp_rm][cp_cq * 32 + u * 8]) =
                    *reinterpret_cast<const uint4*>(h);
            }
        }
        __syncthreads();

        uint32_t ga[2][2][2][2] = {};
#pragma unroll
        for (int ks_half = 0; ks_half < 2; ++ks_half) {
            int64_t st_base = static_cast<int64_t>(g * 2 + ks_half) * 64;
            uint32_t ws0[2][4];
            uint32_t ws1[2][4];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                int n_tile = n_tile_base + nt;
                if (n_tile * 16 < N) {
                    const uint4* Wt = W_u4 + static_cast<int64_t>(n_tile) * k_stages * 64;
                    uint4 w_sub0 = Wt[st_base + lane];
                    uint4 w_sub1 = Wt[st_base + 32 + lane];
                    ws0[nt][0] = w_sub0.x; ws0[nt][1] = w_sub0.y; ws0[nt][2] = w_sub0.z; ws0[nt][3] = w_sub0.w;
                    ws1[nt][0] = w_sub1.x; ws1[nt][1] = w_sub1.y; ws1[nt][2] = w_sub1.z; ws1[nt][3] = w_sub1.w;
                }
            }
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                int k_off = ks_half * 64 + q * 16;
                uint32_t a[2][4];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    int lm_row = warp_m * 32 + mt * 16 + (lane & 15);
                    int lm_col = k_off + ((lane >> 4) << 3);
                    ldmatrix_x4(a[mt], &s_A[cur][lm_row][lm_col]);
                }
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    if ((n_tile_base + nt) * 16 < N) {
                        uint32_t b0[2], b1[2];
                        unpack_w8_pair_f16(ws0[nt][q], b0[0], b0[1]);
                        unpack_w8_pair_f16(ws1[nt][q], b1[0], b1[1]);
#pragma unroll
                        for (int mt = 0; mt < 2; ++mt) {
                            mma_m16n8k16_f16(ga[mt][nt][0], a[mt], b0);
                            mma_m16n8k16_f16(ga[mt][nt][1], a[mt], b1);
                        }
                    }
                }
            }
        }

#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            int n_tile = n_tile_base + nt;
            if (n_tile * 16 < N) {
                const __half2* St = S_h2 + static_cast<int64_t>(n_tile) * n_groups * 8 + t;
                float2 sf0 = __half22float2(St[static_cast<int64_t>(g) * 8]);
                float2 sf1 = __half22float2(St[static_cast<int64_t>(g) * 8 + 4]);
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    int rm0 = warp_m * 32 + mt * 16 + groupID;
                    float asc0 = s_Ascale[rm0];
                    float asc1 = s_Ascale[rm0 + 8];
                    float2 g0_r0 = __half22float2(*reinterpret_cast<const __half2*>(&ga[mt][nt][0][0]));
                    float2 g0_r1 = __half22float2(*reinterpret_cast<const __half2*>(&ga[mt][nt][0][1]));
                    float2 g1_r0 = __half22float2(*reinterpret_cast<const __half2*>(&ga[mt][nt][1][0]));
                    float2 g1_r1 = __half22float2(*reinterpret_cast<const __half2*>(&ga[mt][nt][1][1]));
                    acc[mt][nt][0][0] = fmaf(g0_r0.x * asc0, sf0.x, acc[mt][nt][0][0]);
                    acc[mt][nt][0][1] = fmaf(g0_r0.y * asc0, sf0.y, acc[mt][nt][0][1]);
                    acc[mt][nt][1][0] = fmaf(g1_r0.x * asc0, sf1.x, acc[mt][nt][1][0]);
                    acc[mt][nt][1][1] = fmaf(g1_r0.y * asc0, sf1.y, acc[mt][nt][1][1]);
                    acc[mt][nt][0][2] = fmaf(g0_r1.x * asc1, sf0.x, acc[mt][nt][0][2]);
                    acc[mt][nt][0][3] = fmaf(g0_r1.y * asc1, sf0.y, acc[mt][nt][0][3]);
                    acc[mt][nt][1][2] = fmaf(g1_r1.x * asc1, sf1.x, acc[mt][nt][1][2]);
                    acc[mt][nt][1][3] = fmaf(g1_r1.y * asc1, sf1.y, acc[mt][nt][1][3]);
                }
            }
        }

        if (g + 1 < n_groups) {
            cp_async_wait_group<0>();
            __syncthreads();
        }
    }

#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        int n_tile = n_tile_base + nt;
        if (n_tile * 16 >= N) continue;
        int col0 = n_tile * 16 + t * 2;
        int col1 = col0 + 8;
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            int r0 = m0 + warp_m * 32 + mt * 16 + groupID;
            int r1 = r0 + 8;
            if (r0 < M) {
                *reinterpret_cast<__nv_bfloat162*>(out + static_cast<int64_t>(r0) * N + col0) =
                    __floats2bfloat162_rn(acc[mt][nt][0][0], acc[mt][nt][0][1]);
                *reinterpret_cast<__nv_bfloat162*>(out + static_cast<int64_t>(r0) * N + col1) =
                    __floats2bfloat162_rn(acc[mt][nt][1][0], acc[mt][nt][1][1]);
            }
            if (r1 < M) {
                *reinterpret_cast<__nv_bfloat162*>(out + static_cast<int64_t>(r1) * N + col0) =
                    __floats2bfloat162_rn(acc[mt][nt][0][2], acc[mt][nt][0][3]);
                *reinterpret_cast<__nv_bfloat162*>(out + static_cast<int64_t>(r1) * N + col1) =
                    __floats2bfloat162_rn(acc[mt][nt][1][2], acc[mt][nt][1][3]);
            }
        }
    }
}

// Decode: prepare the exact A fragments and correction sums once, instead
// of computing them again in every 64-column CTA. Read the scratch on the
// same stream. The 136-group capacity covers the 17,408-column down input.
struct MarlinW4Input {
    float sum[136][8];
    uint4 frag[136][4][32];
};
static_assert(sizeof(MarlinW4Input) == MARLIN_W4_WORKSPACE_FLOATS * sizeof(float));

__global__ void prepare_w4_input(const __nv_bfloat16* __restrict__ x, int M, int K,
                                 MarlinW4Input* __restrict__ input) {
    // Two 128-thread blocks per group. A warp owns one row, including
    // zero padding. Lane 4*cp+j handles iteration j of load_sA_and_sum.
    int row = (blockIdx.x & 1) * 4 + (threadIdx.x >> 5);
    int g = blockIdx.x >> 1;
    int cp = (threadIdx.x >> 2) & 7;
    int j = threadIdx.x & 3;
    uint32_t lo = 0, hi = 0;
    if (row < M) {
        const auto* p = reinterpret_cast<const uint32_t*>(x + row * K + g * 128 + cp * 16 + j * 2);
        lo = p[0];
        hi = p[4];
    }
    uint32_t lo2 = __shfl_xor_sync(0xffffffffu, lo, 4);
    uint32_t hi2 = __shfl_xor_sync(0xffffffffu, hi, 4);
    if ((cp & 1) == 0)
        input->frag[g][cp >> 1][row * 4 + j] = make_uint4(lo, hi, lo2, hi2);

    float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&lo));
    float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hi));
    float part = f0.x + f0.y + f1.x + f1.y;
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) sum += __shfl_sync(0xffffffffu, part, i, 4);
    // The former XOR 4,2,1 across cp becomes XOR 16,8,4 across 4*cp+j.
#pragma unroll
    for (int d = 16; d >= 4; d >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, d);
    if ((threadIdx.x & 31) == 0) input->sum[g][row] = sum;
}

struct MarlinW4Group {
    uint4 a[4], w0, w1;
    float s0, s1;
    float2 sum;
};

__device__ __forceinline__ MarlinW4Group read_w4_group(
    const MarlinW4Input* input, const uint4* w, const __half2* s, int g, int lane) {
    MarlinW4Group group;
    // Weights are streamed once. The same activation fragments are read
    // by every output tile.
    group.w0 = w[g * 64];
    group.w1 = w[g * 64 + 32];
    const auto* scales = reinterpret_cast<const __half*>(s + g * 8);
    group.s0 = __half2float(scales[lane >> 2]);
    group.s1 = __half2float(scales[(lane >> 2) + 8]);
#pragma unroll
    for (int i = 0; i < 4; ++i) group.a[i] = input->frag[g][i][lane];
    // Each accumulator lane owns two tokens at the same output
    // column and the corresponding column in the upper eight.
    group.sum = reinterpret_cast<const float2*>(input->sum[g])[lane & 3];
    return group;
}

__device__ __forceinline__ void accumulate_w4_group(float acc[4], const MarlinW4Group& group) {
    uint32_t ws[2][4] = {
        {group.w0.x, group.w0.y, group.w1.x, group.w1.y},
        {group.w0.z, group.w0.w, group.w1.z, group.w1.w},
    };
    // W x X^T fills all 16 rows of A. The old X x W^T issued two
    // m16n8k16 instructions per slice with eight zero rows in each.
    // Both B fragments come from the same prepared BF16 pairs. For each
    // output the eight K slices and FP32 corrections stay in order.
    float ga[4] = {};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint4 f = group.a[i];
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            uint32_t x[2] = {k ? f.z : f.x, k ? f.w : f.y};
            uint32_t w[4];
#pragma unroll
            for (int st = 0; st < 2; ++st) {
                w[st] = ((ws[st][i] >> (k * 8)) & 0x000F000Fu) | 0x43004300u;
                w[2 + st] = ((ws[st][i] >> (k * 8 + 4)) & 0x000F000Fu) | 0x43004300u;
            }
            mma_m16n8k16_bf16(ga, w, x);
        }
    }
    float c0 = group.sum.x * 136.0f, c1 = group.sum.y * 136.0f;
    acc[0] = fmaf(ga[0] - c0, group.s0, acc[0]);
    acc[1] = fmaf(ga[1] - c1, group.s0, acc[1]);
    acc[2] = fmaf(ga[2] - c0, group.s1, acc[2]);
    acc[3] = fmaf(ga[3] - c1, group.s1, acc[3]);
}

template<bool Split>
__global__ void w4a16_marlin_decode_kernel(
    const MarlinW4Input* __restrict__ input,
    const uint4* __restrict__ weights, const __half2* __restrict__ scales,
    __nv_bfloat16* __restrict__ out, float* __restrict__ split_buf,
    int M, int N, int K, int split_k) {
    int lane = threadIdx.x & 31;
    int column = lane >> 2;
    int tile = blockIdx.x * 4 + (threadIdx.x >> 5);
    int sk = blockIdx.y;
    int groups = K >> 7;
    // The five supported shapes divide exactly into equal K ranges.
    int width = Split ? groups / split_k : groups;
    int start = sk * width, end = start + width;
    const uint4* w = weights + tile * (groups * 64) + lane;
    const __half2* s = scales + tile * (groups * 8);
    float acc[4] = {};
    // Overlap four independent loads on split projections. Keep the
    // unsplit gate/up at two groups to limit register pressure.
    constexpr int groups_per_iteration = Split ? 4 : 2;
#pragma unroll groups_per_iteration
    for (int g = start; g < end; ++g)
        accumulate_w4_group(acc, read_w4_group(input, w, s, g, lane));
    const int col = tile * 16 + column;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int m = (lane & 3) * 2 + i;
        if (m >= M) continue;
        if constexpr (Split) {
            float* p = split_buf + (sk * M + m) * N + col;
            p[0] = acc[i];
            p[8] = acc[i + 2];
        } else {
            __nv_bfloat16* p = out + m * N + col;
            p[0] = __float2bfloat16_rn(acc[i]);
            p[8] = __float2bfloat16_rn(acc[i + 2]);
        }
    }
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

template <int BM, bool M_LE8, bool SPLIT_K, bool ASYNC8 = false>
__global__ void w8a16_marlin_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint32_t* __restrict__ W_marlin,
    const uint16_t* __restrict__ scales_marlin,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ split_buf,
    int M, int N, int K, int split_k) {
    constexpr int MTILES = (BM == 16) ? 1 : 2;
    constexpr int ACC_REGS = M_LE8 ? 2 : 4;

    static_assert(!ASYNC8 || (BM == 16 && M_LE8 && !SPLIT_K));
    __shared__ __align__(16) __nv_bfloat16 s_A[ASYNC8 ? 8 : BM][136];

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
        if constexpr (ASYNC8) {
            // Only MMA rows 0..7 read shared memory. One 16-byte copy per
            // thread supplies the same tile, including zeroes for absent rows.
            // Keep the source pointer valid even when the copy length is zero.
            const int row = tid >> 4;
            const int col = (tid & 15) * 8;
            const auto* src = x + static_cast<int64_t>(row < M ? row : 0) * K + (g << 7) + col;
            cp_async_cg_16_zero(&s_A[row][col], src, row < M);
            cp_async_commit();
            cp_async_wait_group<0>();
        } else {
            load_sA_and_sum<BM>(x, M, K, m0, g << 7, tid, s_A, nullptr);
        }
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

void launch_w4a16_marlin_prefill(
    const __nv_bfloat16* x, const uint32_t* weights, const uint16_t* scales,
    __nv_bfloat16* out, int M, int N, int K, cudaStream_t s, void* scratch) {
    // The packed model widths have complete 128-column tiles.
    if (N % 128) {
        launch_w4a16_marlin(x, weights, scales, out, M, N, K, s);
        return;
    }
    const int m_tiles = (M + 63) / 64;
    prepare_w4_prefill<<<dim3(K / 128, m_tiles * 4), 256, 0, s>>>(
        x, static_cast<MarlinPrefillTile*>(scratch), M, K);
    w4a16_marlin_prefill_kernel<true><<<m_tiles * (N / 128), 256, 0, s>>>(
        scratch, weights, scales, out, M, N, K);
}

void launch_w4a16_marlin(
    const __nv_bfloat16* x, const uint32_t* W_marlin, const uint16_t* scales_marlin,
    __nv_bfloat16* out, int M, int N, int K, cudaStream_t s, float* workspace,
    int split_k_parent_n) {
    if (M <= 0) return;
    int n_blocks = (N + 63) / 64;
    int split_k = compute_marlin_split_k(M, split_k_parent_n > N ? split_k_parent_n : N, K);
    float* sb = (split_k > 1) ? get_marlin_split_buf() : nullptr;
    if (split_k > 1 && sb == nullptr) split_k = 1;

    if (M <= 8) {
        bool prepared = workspace && (reinterpret_cast<uintptr_t>(workspace) & 15) == 0 &&
            ((K == 5120 && N == 34816 && split_k == 1) ||
             (K == 5120 && (N == 16384 || N == 14336) && split_k == 2) ||
             (K == 6144 && N == 5120 && split_k == 6) ||
             (K == 17408 && N == 5120 && split_k == 8));
        if (prepared) {
            auto* input = reinterpret_cast<MarlinW4Input*>(workspace);
            const auto* weights = reinterpret_cast<const uint4*>(W_marlin);
            const auto* scales = reinterpret_cast<const __half2*>(scales_marlin);
            prepare_w4_input<<<K / 64, 128, 0, s>>>(x, M, K, input);
            dim3 grid(n_blocks, split_k);
            if (split_k > 1)
                w4a16_marlin_decode_kernel<true><<<grid, 128, 0, s>>>(
                    input, weights, scales, out, sb, M, N, K, split_k);
            else
                w4a16_marlin_decode_kernel<false><<<grid, 128, 0, s>>>(
                    input, weights, scales, out, nullptr, M, N, K, 1);
        } else if (split_k > 1) {
            dim3 grid(n_blocks, split_k);
            w4a16_marlin_kernel<16, true, true><<<grid, 128, 0, s>>>(
                x, W_marlin, scales_marlin, out, sb, M, N, K, split_k);
        } else {
            dim3 grid(n_blocks, 1);
            w4a16_marlin_kernel<16, true, false><<<grid, 128, 0, s>>>(
                x, W_marlin, scales_marlin, out, nullptr, M, N, K, 1);
        }
        if (split_k > 1) {
            dim3 rgrid((N / 2 + 255) / 256, M);
            split_k_reduce_bf16_kernel<<<rgrid, 256, 0, s>>>(sb, out, M, N, split_k);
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
    if (M > 32 && (N % 2 == 0)) {
        static bool carveout_w4 = false;
        if (!carveout_w4) {
            cudaFuncSetAttribute(w4a16_marlin_prefill_kernel<false>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared);
            carveout_w4 = true;
        }
        int m_blocks = (M + 63) >> 6;
        int n_blocks_128 = (N + 127) >> 7;
        w4a16_marlin_prefill_kernel<false><<<m_blocks * n_blocks_128, 256, 0, s>>>(
            x, W_marlin, scales_marlin, out, M, N, K);
        return;
    }
    dim3 grid(n_blocks, (M + 31) / 32);
    w4a16_marlin_kernel<32, false, false><<<grid, 128, 0, s>>>(
        x, W_marlin, scales_marlin, out, nullptr, M, N, K, 1);
}

void launch_w8a16_marlin(
    const __nv_bfloat16* x, const uint32_t* W_marlin, const uint16_t* scales_marlin,
    __nv_bfloat16* out, int M, int N, int K, cudaStream_t s, int split_k_parent_n) {
    if (M <= 0) return;
    int n_blocks = (N + 63) / 64;
    int split_k = compute_marlin_split_k(M, split_k_parent_n > N ? split_k_parent_n : N, K);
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
            if ((reinterpret_cast<uintptr_t>(x) & 15) == 0 && K % 128 == 0) {
                w8a16_marlin_kernel<16, true, false, true><<<grid, 128, 0, s>>>(
                    x, W_marlin, scales_marlin, out, nullptr, M, N, K, 1);
            } else {
                w8a16_marlin_kernel<16, true, false><<<grid, 128, 0, s>>>(
                    x, W_marlin, scales_marlin, out, nullptr, M, N, K, 1);
            }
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
    if (M > 32 && (N % 2 == 0)) {
        static bool carveout_w8 = false;
        if (!carveout_w8) {
            cudaFuncSetAttribute(w8a16_marlin_prefill_kernel,
                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared);
            carveout_w8 = true;
        }
        int m_blocks = (M + 63) >> 6;
        int n_blocks_128 = (N + 127) >> 7;
        w8a16_marlin_prefill_kernel<<<m_blocks * n_blocks_128, 256, 0, s>>>(
            x, W_marlin, scales_marlin, out, M, N, K);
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

// Eager callers pass the settings by value. A captured graph always passes
// the same device address, including when a filter changes or is disabled.
template<class Params>
__device__ __forceinline__ GpuSampleParams sampling_values(Params params) {
    if constexpr (std::is_pointer_v<Params>) return *params;
    else return params;
}

template<class Params>
__global__ void softmax_exp_stage1_kernel(
    const __nv_bfloat16* __restrict__ logits, float* __restrict__ probs_out,
    int V, int chunks, Params params, const float* __restrict__ row_max,
    float* __restrict__ sum_chunks) {
    float inv_temp = sampling_values(params).inv_temp;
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
    const float* __restrict__ sum_chunks, int chunks, float* __restrict__ row_sum,
    const GpuSampleParams* min_p_only) {
    if (min_p_only && !(min_p_only->min_p > 0.0f)) return;
    int m = blockIdx.x;
    float sum = (threadIdx.x < chunks) ? sum_chunks[m * chunks + threadIdx.x] : 0.0f;
    sum = block_reduce_sum_256(sum);
    if (threadIdx.x == 0) row_sum[m] = fmaxf(sum, 1e-30f);
}

template<class Params>
__global__ void softmax_norm_stage1_kernel(
    float* __restrict__ probs_out, int V, int chunks, Params params,
    const float* __restrict__ row_sum, float* __restrict__ sum_chunks) {
    float min_p = sampling_values(params).min_p;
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
    if (min_p > 0.0f) {
        kept_sum = block_reduce_sum_256(kept_sum);
        if (threadIdx.x == 0) sum_chunks[m * chunks + c] = kept_sum;
    }
}

__global__ void probs_div_kernel(float* __restrict__ probs_out, int V, const float* __restrict__ row_sum,
                                 const GpuSampleParams* min_p_only) {
    if (min_p_only && !(min_p_only->min_p > 0.0f)) return;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int m = blockIdx.y;
    if (i < V) {
        float inv = 1.0f / fmaxf(row_sum[m], 1e-30f);
        probs_out[static_cast<int64_t>(m) * V + i] *= inv;
    }
}

template<class Params>
static void enqueue_softmax(
    const __nv_bfloat16* logits, float* probs_out, int M, int V,
    Params params, float* d_scratch, cudaStream_t s) {
    if (M <= 0) return;
    constexpr int chunks = 256;
    float* max_chunks = d_scratch;
    float* sum_chunks = d_scratch + M * chunks;
    float* row_max = d_scratch + 2 * M * chunks;
    float* row_sum = row_max + M;

    dim3 g1(chunks, M);
    softmax_max_stage1_kernel<<<g1, 256, 0, s>>>(logits, V, chunks, max_chunks);
    softmax_max_stage2_kernel<<<M, 256, 0, s>>>(max_chunks, chunks, row_max);
    softmax_exp_stage1_kernel<<<g1, 256, 0, s>>>(logits, probs_out, V, chunks, params, row_max, sum_chunks);
    softmax_sum_stage2_kernel<<<M, 256, 0, s>>>(sum_chunks, chunks, row_sum, nullptr);
    softmax_norm_stage1_kernel<<<g1, 256, 0, s>>>(probs_out, V, chunks, params, row_sum, sum_chunks);

    // Without min-p the row is already normalized. A second division
    // would change rounding even if no probabilities were filtered.
    const GpuSampleParams* min_p_only = nullptr;
    if constexpr (std::is_pointer_v<Params>) min_p_only = params;
    else if (!(params.min_p > 0.0f)) return;
    softmax_sum_stage2_kernel<<<M, 256, 0, s>>>(sum_chunks, chunks, row_sum, min_p_only);
    dim3 gd((V + 255) / 256, M);
    probs_div_kernel<<<gd, 256, 0, s>>>(probs_out, V, row_sum, min_p_only);
}

void launch_softmax_probs_bf16(
    const __nv_bfloat16* logits, float* probs_out, int M, int V,
    float inv_temp, float min_p, float* d_scratch, cudaStream_t s) {
    enqueue_softmax(logits, probs_out, M, V, GpuSampleParams{inv_temp, 0, 1.0f, min_p}, d_scratch, s);
}

__device__ __forceinline__ float block_reduce_sum_1024(float v, int& cnt, float& mx) {
    __shared__ float s_sum[32];
    __shared__ int s_cnt[32];
    __shared__ float s_mx[32];
    __shared__ float total, maximum;
    __shared__ int count;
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
            total = ws;
            count = wc;
            maximum = wm;
        }
    }
    __syncthreads();
    cnt = count;
    mx = maximum;
    return total;
}

// Each warp owns a contiguous interval, and visits it 32 tokens at a
// time. Counting earlier warps, earlier groups, then earlier lanes gives
// the exact rank among selected tokens. No atomic allocation or FP atomics.
struct WarpRanks {
    int prior;
    int total;

    __device__ __forceinline__ int next(bool selected) {
        unsigned mask = __ballot_sync(0xffffffffu, selected);
        unsigned earlier = (1u << (threadIdx.x & 31)) - 1u;
        int rank = prior + __popc(mask & earlier);
        prior += __popc(mask);
        return rank;
    }
};

__device__ __forceinline__ WarpRanks token_ranks(int local, int* warp_counts) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int sum = __reduce_add_sync(0xffffffffu, local);
    if (lane == 0) warp_counts[warp] = sum;
    __syncthreads();
    int n = warp_counts[lane];
    return {__reduce_add_sync(0xffffffffu, lane < warp ? n : 0),
            __reduce_add_sync(0xffffffffu, n)};
}

__host__ __device__ __forceinline__ bool use_topk_radix(int k, int vocabulary) {
    return k > 0 && k <= 64 && k < vocabulary && vocabulary <= 262144;
}

template<class Params>
__global__ void topk_topp_filter_kernel(
    float* __restrict__ probs_rows, int V, Params params,
    float* __restrict__ scratch_base) {
    const auto settings = sampling_values(params);
    int top_k = settings.top_k;
    float top_p = settings.top_p;
    if constexpr (std::is_pointer_v<Params>) {
        if (use_topk_radix(top_k, V) || !(top_p < 0.9999f || (top_k > 0 && top_k < V))) return;
    }
    int m = blockIdx.x;
    float* probs = probs_rows + static_cast<int64_t>(m) * V;
    float* c_vals = scratch_base + static_cast<int64_t>(m) * 16384;
    __shared__ int warp_counts[32];
    int tid = threadIdx.x;
    int groups = (V + 1023) / 1024;
    int begin = (tid >> 5) * groups * 32;
    int end = min(begin + groups * 32, V);
    int first = begin + (tid & 31);

    float l_sum = 0.0f;
    int l_cnt = 0;
    float l_mx = 0.0f;
    for (int i = first; i < end; i += 32) {
        float p = probs[i];
        l_mx = fmaxf(l_mx, p);
        if (p > 1e-6f) {
            l_sum += p;
            ++l_cnt;
        }
    }
    float p_max = l_mx;
    int n_comp = l_cnt;
    float sum_gt = block_reduce_sum_1024(l_sum, n_comp, p_max);
    bool use_compact = (n_comp > 0 && n_comp <= 8192) &&
                       (top_p >= 0.9999f || sum_gt >= top_p) &&
                       (top_k <= 0 || n_comp >= top_k);

    if (p_max <= 0.0f) {
        for (int i = tid; i < V; i += 1024) probs[i] = 0.0f;
        __syncthreads();
        if (tid == 0) probs[0] = 1.0f;
        return;
    }

    // Compact in token order. An atomic append here would change the
    // rounding order of the subsequent probability sums on each run.
    if (use_compact) {
        auto ranks = token_ranks(l_cnt, warp_counts);
        for (int base = begin; base < end; base += 32) {
            int i = base + (tid & 31);
            float p = i < end ? probs[i] : 0.0f;
            int slot = ranks.next(p > 1e-6f);
            if (p > 1e-6f) c_vals[slot] = p;
        }
        __syncthreads();
    }

    int search_n = use_compact ? n_comp : V;
    auto get_val = [&](int idx) -> float {
        return use_compact ? c_vals[idx] : probs[idx];
    };

    // 1. Find Top-K cutoff `tau_k` (if active) via bit-exact uint32 IEEE-754 bisection
    float tau_k = 0.0f;
    float sum_after_k = 1.0f;
    if (top_k > 0 && top_k < V) {
        int c_max = 0;
        float ds0 = 0.0f, dm0 = 0.0f;
        for (int i = tid; i < search_n; i += 1024) {
            if (get_val(i) >= p_max) ++c_max;
        }
        block_reduce_sum_1024(ds0, c_max, dm0);
        if (c_max >= top_k) {
            tau_k = p_max;
        } else {
            uint32_t lo_u = 0u;
            uint32_t hi_u = __float_as_uint(p_max);
            while (hi_u - lo_u > 1u) {
                uint32_t mid_u = lo_u + ((hi_u - lo_u) >> 1);
                float mid = __uint_as_float(mid_u);
                int c_ge = 0;
                float dummy_s = 0.0f, dummy_m = 0.0f;
                for (int i = tid; i < search_n; i += 1024) {
                    if (get_val(i) >= mid) ++c_ge;
                }
                block_reduce_sum_1024(dummy_s, c_ge, dummy_m);
                if (c_ge >= top_k) lo_u = mid_u;
                else hi_u = mid_u;
            }
            tau_k = __uint_as_float(lo_u);
        }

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

    // 2. Find Top-P cutoff `tau_p` (relative to kept sum) via bit-exact uint32 bisection
    float tau = tau_k;
    if (top_p < 0.9999f) {
        float target_sum = top_p * sum_after_k;
        float s_max = 0.0f, dm0 = 0.0f;
        int dc0 = 0;
        for (int i = tid; i < search_n; i += 1024) {
            float v = get_val(i);
            if (v >= p_max) s_max += v;
        }
        s_max = block_reduce_sum_1024(s_max, dc0, dm0);
        if (s_max >= target_sum) {
            tau = p_max;
        } else {
            uint32_t lo_u = __float_as_uint(tau_k);
            uint32_t hi_u = __float_as_uint(p_max);
            while (hi_u - lo_u > 1u) {
                uint32_t mid_u = lo_u + ((hi_u - lo_u) >> 1);
                float mid = __uint_as_float(mid_u);
                float s_ge = 0.0f, dm = 0.0f;
                int dc = 0;
                for (int i = tid; i < search_n; i += 1024) {
                    float v = get_val(i);
                    if (v >= mid) s_ge += v;
                }
                s_ge = block_reduce_sum_1024(s_ge, dc, dm);
                if (s_ge >= target_sum) lo_u = mid_u;
                else hi_u = mid_u;
            }
            tau = fmaxf(tau_k, __uint_as_float(lo_u));
        }
    }

    // Keep all probabilities above tau, then the lowest token IDs
    // tied at tau up to the remaining top-k budget. Top-p alone keeps
    // the whole boundary group, just like the small-k radix path.
    float s_gt = 0.0f, dm = 0.0f;
    int c_gt = 0, c_eq = 0;
    for (int i = first; i < end; i += 32) {
        float p = probs[i];
        if (p > tau) { ++c_gt; s_gt += p; }
        if (p == tau && tau > 0.0f) ++c_eq;
    }
    float total_kept_gt = block_reduce_sum_1024(s_gt, c_gt, dm);
    auto ranks = token_ranks(c_eq, warp_counts);
    int budget = top_k > 0 && top_k < V ? max(0, top_k - c_gt) : V;
    float kept = total_kept_gt + static_cast<float>(min(budget, ranks.total)) * tau;
    float inv = kept > 1e-30f ? 1.0f / kept : 0.0f;
    for (int base = begin; base < end; base += 32) {
        int i = base + (tid & 31);
        float p = i < end ? probs[i] : 0.0f;
        bool tied = p == tau && tau > 0.0f;
        int prior = ranks.next(tied);
        bool keep = p > tau || (tied && prior < budget);
        if (i < end)
            probs[i] = inv > 0.0f ? (keep ? p * inv : 0.0f) : (i == 0 ? 1.0f : 0.0f);
    }
}

// Select k out of 4096 nonnegative probabilities. Compact in input order
// so both the per-tile cut and the final cut prefer lower token IDs on ties.
// Use zero keys to pad the last tile and rows with fewer than k positives.
template<bool Merge>
__device__ __forceinline__ void topk_select(const float* probs, const uint64_t* input, int n,
                                            int base, unsigned k, uint64_t* dst) {
    const unsigned tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    __shared__ unsigned hist[256], totals[8], rank, prefix;
    __shared__ int skip;
    if (!tid) { rank = k; prefix = 0; skip = -1; }
    // Each warp scans 512 consecutive entries, 32 per instruction.
    const unsigned first = base + warp * 512 + lane;
    unsigned scores[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const unsigned i = first + j * 32;
        if constexpr (Merge) {
            scores[j] = i < n ? input[i] >> 32 : 0u;
        } else {
            float p = i < n ? probs[i] : 0.0f;
            scores[j] = p > 0.0f ? __float_as_uint(p) : 0u;
        }
    }
    // Refine the k-th largest positive IEEE key one byte at a time.
    // Most softmax rows contain many zeros. They need no atomics.
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0;
        __syncthreads();
        const unsigned mask = ~(~0u >> (24 - shift)), target = prefix;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const unsigned key = scores[j];
            if (key && (key & mask) == target) atomicAdd(&hist[(key >> shift) & 255], 1u);
        }
        __syncthreads();
        const unsigned bucket = hist[255 - tid];
        const unsigned total = __reduce_add_sync(~0u, bucket), kth = rank;
        if (lane == 0) totals[warp] = total;
        __syncthreads();
        const unsigned before = __reduce_add_sync(~0u, lane < warp ? totals[lane] : 0u);
        if (before < kth && kth <= before + total) {
            unsigned inclusive = bucket;
#pragma unroll
            for (int d = 1; d < 32; d *= 2) {
                unsigned prev = __shfl_up_sync(~0u, inclusive, d);
                if (lane >= d) inclusive += prev;
            }
            inclusive += before;
            if (inclusive >= kth && inclusive - bucket < kth) {
                prefix = target | ((255u - tid) << shift);
                rank = kth - (inclusive - bucket);
                if (bucket == 1 || shift == 0) skip = shift;
            }
        } else if (tid == 255 && before + total < kth) {
            rank = kth - (before + total); // fill the remaining positions with zeros
            skip = 0;
        }
        __syncthreads();
        if (skip >= 0) break;
    }

    // The high and low halves count ties and strictly higher values.
    // Neither count can exceed 4096, even across the entire block.
    const unsigned cutoff = prefix >> skip;
    unsigned counts = 0;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const unsigned key = scores[j] >> skip;
        counts += (key > cutoff) + ((key == cutoff) << 16);
    }
    const unsigned total = __reduce_add_sync(~0u, counts);
    if (lane == 0) totals[warp] = total;
    __syncthreads();
    const unsigned before = __reduce_add_sync(~0u, lane < warp ? totals[lane] : 0u);
    const unsigned ties = min(before >> 16, rank);
    unsigned out = (before & 65535u) + ties;
    if (!total || out >= k) return;
    unsigned left = rank - ties;
    const unsigned lower = (1u << lane) - 1u;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const unsigned key = scores[j] >> skip;
        const unsigned equal = __ballot_sync(~0u, key == cutoff);
        const bool take = key > cutoff || (key == cutoff && unsigned(__popc(equal & lower)) < left);
        const unsigned mask = __ballot_sync(~0u, take);
        if (take) {
            const unsigned i = first + j * 32;
            uint64_t value;
            if constexpr (Merge) value = scores[j] ? input[i] : 0;
            else value = scores[j] ? (uint64_t(scores[j]) << 32) | (0xffffffffu - i) : 0;
            dst[out + __popc(mask & lower)] = value;
        }
        out += __popc(mask);
        left -= min(left, unsigned(__popc(equal)));
    }
}

template<class Params>
__global__ void topk_candidates_kernel(const float* probabilities, int vocabulary, uint64_t* scratch,
                                       Params params) {
    const int k = sampling_values(params).top_k;
    if constexpr (std::is_pointer_v<Params>)
        if (!use_topk_radix(k, vocabulary)) return;
    topk_select<false>(probabilities + int64_t(blockIdx.y) * vocabulary, nullptr, vocabulary,
                       blockIdx.x * 4096, k, scratch + int64_t(blockIdx.y) * 8192 + blockIdx.x * k);
}

template<class Params>
__global__ void topk_cutoff_kernel(uint64_t* scratch, int vocabulary, Params params) {
    const auto settings = sampling_values(params);
    const int k = settings.top_k;
    if constexpr (std::is_pointer_v<Params>)
        if (!use_topk_radix(k, vocabulary)) return;
    const int candidates = ((vocabulary + 4095) / 4096) * k;
    uint64_t* row = scratch + static_cast<int64_t>(blockIdx.x) * 8192;
    __shared__ uint64_t survivors[64], selected[64];
    topk_select<true>(nullptr, row, candidates, 0, k, survivors);
    __syncthreads();
    // Only the surviving k entries need sorting. Stable rank suffices
    // because survivors are already ordered by token ID.
    const int tid = threadIdx.x;
    if (tid < k) {
        const unsigned score = survivors[tid] >> 32;
        int pos = 0;
#pragma unroll
        for (int i = 0; i < 64; ++i) {
            const unsigned other = i < k ? survivors[i] >> 32 : 0;
            pos += other > score || (other == score && i < tid);
        }
        selected[pos] = survivors[tid];
    }
    __syncthreads();
    if (tid == 0) {
        // Preserve the serial FP32 summation and the full boundary tie
        // within top-k. Reuse the prefix sum when top-p stops early.
        float total = 0.0f;
        for (int i = 0; i < k; ++i) total += __uint_as_float(selected[i] >> 32);
        uint64_t cutoff = selected[k - 1];
        if (settings.top_p < 0.9999f) {
            const float target = settings.top_p * total;
            float kept = 0.0f;
            for (int i = 0; i < k; ++i) {
                if (selected[i] < cutoff) break;
                kept += __uint_as_float(selected[i] >> 32);
                if (kept >= target)
                    cutoff = max(cutoff, uint64_t(selected[i] & 0xffffffff00000000ULL));
            }
            total = kept;
        }
        row[0] = cutoff;
        row[1] = __float_as_uint(total);
    }
}

template<class Params>
__global__ void topk_apply_kernel(float* probabilities, int vocabulary, const uint64_t* scratch,
                                  Params params) {
    if constexpr (std::is_pointer_v<Params>)
        if (!use_topk_radix(params->top_k, vocabulary)) return;
    int token = blockIdx.x * blockDim.x + threadIdx.x;
    if (token >= vocabulary) return;
    int row = blockIdx.y;
    float* value = probabilities + static_cast<int64_t>(row) * vocabulary + token;
    float probability = *value;
    uint64_t rank = (static_cast<uint64_t>(__float_as_uint(probability)) << 32) | (0xffffffffu - token);
    float total = __uint_as_float(scratch[static_cast<int64_t>(row) * 8192 + 1]);
    *value = total > 1e-30f ? (probability > 0.0f && rank >= scratch[static_cast<int64_t>(row) * 8192] ? probability * (1.0f / total) : 0.0f)
                          : (token == 0 ? 1.0f : 0.0f);
}

template<class Params>
static void enqueue_sampling_filter(
    float* probs_rows, int M, int V, Params params, float* d_scratch, cudaStream_t s) {
    if (M <= 0) return;
    // Graphs include both paths. Their uniform guards run before any
    // scratch access or barrier, so the two paths can share storage.
    bool radix = V <= 262144;
    bool general = true;
    if constexpr (!std::is_pointer_v<Params>) {
        if (params.top_p >= 0.9999f && (params.top_k <= 0 || params.top_k >= V)) return;
        radix = use_topk_radix(params.top_k, V);
        general = !radix;
    }
    if (radix) {
        int tiles = (V + 4095) / 4096;
        auto* candidates = reinterpret_cast<uint64_t*>(d_scratch);
        topk_candidates_kernel<<<dim3(tiles, M), 256, 0, s>>>(probs_rows, V, candidates, params);
        topk_cutoff_kernel<<<M, 256, 0, s>>>(candidates, V, params);
        topk_apply_kernel<<<dim3((V + 255) / 256, M), 256, 0, s>>>(probs_rows, V, candidates, params);
    }
    if (general)
        topk_topp_filter_kernel<<<M, 1024, 0, s>>>(probs_rows, V, params, d_scratch);
}

void launch_topk_topp_filter_probs(
    float* probs_rows, int M, int V, int top_k, float top_p, float* d_scratch, cudaStream_t s) {
    enqueue_sampling_filter(probs_rows, M, V, GpuSampleParams{1.0f, top_k, top_p, 0.0f}, d_scratch, s);
}

void launch_sampling_probs_bf16(
    const __nv_bfloat16* logits, float* probs_out, int M, int V,
    const GpuSampleParams* d_params, float* d_scratch, cudaStream_t s) {
    enqueue_softmax(logits, probs_out, M, V, d_params, d_scratch, s);
    enqueue_sampling_filter(probs_out, M, V, d_params, d_scratch, s);
}

__device__ __forceinline__ float block_inclusive_scan_256(float val, float& block_total) {
    __shared__ float warp_totals[8];
    // A residual fallback can issue a second scan immediately. Separate
    // its partial writes from the first scan's outstanding prefix reads.
    __shared__ float warp_prefix[8];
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
        if (lane < 8) warp_prefix[lane] = wt;
    }
    __syncthreads();

    float add = (warp > 0) ? warp_prefix[warp - 1] : 0.0f;
    block_total = warp_prefix[7];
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

// Minimize one key across the row. Pick the first positive entry whose
// cumulative mass reaches the draw. If rounding left every prefix below it,
// use the last positive entry. Keep zero mass and padding behind both.
// Reconstructing an interval start as (prefix - mass) can leave gaps.
__device__ __forceinline__ void cdf_update(
    unsigned* best, int i, int n, float mass, float cumulative, float target) {
    unsigned key = 2u * n;
    if (i < n && mass > 0.0f)
        key = cumulative >= target ? static_cast<unsigned>(i) : 2u * n - 1u - i;
    key = __reduce_min_sync(0xffffffffu, key);
    if (!(threadIdx.x & 31) && key < 2u * n) atomicMin(best, key);
}

__device__ __forceinline__ int cdf_index(unsigned key, int n) {
    if (key >= 2u * n) return 0;
    return key < static_cast<unsigned>(n) ? key : 2u * n - 1u - key;
}

__global__ void sample_pick_kernel(
    const float* __restrict__ probs_row, const float* __restrict__ fallback_row,
    const int32_t* __restrict__ d_fallback_row_idx,
    int V, int chunks, float u_rand, const float* __restrict__ d_u_rand,
    float* __restrict__ chunk_sums,
    int32_t* __restrict__ out_tok, float* __restrict__ out_prob) {
    __shared__ unsigned chunk_key, token_key;
    __shared__ float chunk_cdf[256];
    int tid = threadIdx.x;

    float cs_val = (tid < chunks) ? chunk_sums[tid] : 0.0f;
    float total = 0.0f;
    float c_incl = block_inclusive_scan_256(cs_val, total);

    const float* active = probs_row;
    if (total <= 1e-8f && fallback_row != nullptr) {
        active = d_fallback_row_idx
            ? (fallback_row + static_cast<int64_t>(*d_fallback_row_idx) * V)
            : fallback_row;
        int cs = (V + chunks - 1) / chunks;
        int s = tid * cs;
        int e = min(V, s + cs);
        float sum = 0.0f;
        for (int i = s; i < e; ++i) sum += active[i];
        cs_val = sum;
        c_incl = block_inclusive_scan_256(cs_val, total);
    }

    if (total <= 0.0f) {
        if (tid == 0) {
            *out_tok = 0;
            *out_prob = active[0];
        }
        return;
    }

    float u = (d_u_rand != nullptr) ? d_u_rand[0] : u_rand;
    float target = u * total;
    chunk_cdf[tid] = c_incl;
    if (tid == 0) {
        chunk_key = 2u * chunks;
        token_key = 2u * V;
    }
    __syncthreads();
    cdf_update(&chunk_key, tid, chunks, cs_val, c_incl, target);
    __syncthreads();
    int c = cdf_index(chunk_key, chunks);
    float rem = fmaxf(0.0f, target - (c > 0 ? chunk_cdf[c - 1] : 0.0f));
    int cs = (V + chunks - 1) / chunks;
    int s = c * cs;
    int e = min(V, s + cs);
    float running = 0.0f;

    for (int base = s; base < e; base += 256) {
        int idx = base + tid;
        float pv = (idx < e) ? active[idx] : 0.0f;
        float wtot = 0.0f;
        float w_incl = block_inclusive_scan_256(pv, wtot);
        cdf_update(&token_key, idx, V, pv, running + w_incl, rem);
        __syncthreads();
        if (token_key < static_cast<unsigned>(V)) break;
        running += wtot;
    }

    if (tid == 0) {
        int tok = cdf_index(token_key, V);
        *out_tok = tok;
        *out_prob = active[tok];
    }
}

void launch_sample_from_probs(
    const float* probs_row, const float* fallback_row, int V, float u_rand,
    const float* d_u_rand, int32_t* d_out_tok, float* d_out_prob,
    float* d_chunk_sums, cudaStream_t s,
    const int32_t* d_fallback_row_idx) {
    constexpr int chunks = 256;
    sample_chunk_sums_kernel<<<chunks, 256, 0, s>>>(probs_row, V, chunks, d_chunk_sums);
    sample_pick_kernel<<<1, 256, 0, s>>>(
        probs_row, fallback_row, d_fallback_row_idx, V, chunks, u_rand, d_u_rand,
        d_chunk_sums, d_out_tok, d_out_prob);
}

__global__ void spec_accept_decide_kernel(
    const float* __restrict__ target_probs, const int32_t* __restrict__ d_draft_toks,
    const float* __restrict__ d_draft_probs, const float* __restrict__ d_u_acc,
    int K, int V, bool is_suffix, int32_t* __restrict__ d_out_accepted) {
    int acc = 0;
    for (int d = 0; d < K; ++d) {
        int tok = d_draft_toks[d];
        float pv = (tok >= 0 && tok < V) ? target_probs[static_cast<int64_t>(d) * V + tok] : 0.0f;
        float pd = is_suffix ? 1.0f : d_draft_probs[d];
        bool ok = (pd <= 0.0f)
            ? (pv > 0.0f)
            : (static_cast<double>(d_u_acc[d]) * static_cast<double>(pd) < static_cast<double>(pv));
        if (ok) ++acc;
        else break;
    }
    *d_out_accepted = acc;
}

void launch_spec_accept_decide(
    const float* target_probs, const int32_t* d_draft_toks,
    const float* d_draft_probs, const float* d_u_acc,
    int K, int V, bool is_suffix, int32_t* d_out_accepted, cudaStream_t s) {
    spec_accept_decide_kernel<<<1, 1, 0, s>>>(
        target_probs, d_draft_toks, d_draft_probs, d_u_acc, K, V, is_suffix, d_out_accepted);
}

__global__ void spec_copy_accepted_row_kernel(
    const float* __restrict__ target_probs, const int32_t* __restrict__ d_accepted,
    int V, float* __restrict__ out_residual) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < V) {
        int acc = *d_accepted;
        out_residual[i] = target_probs[static_cast<int64_t>(acc) * V + i];
    }
}

__global__ void spec_sub_accepted_draft_kernel(
    float* __restrict__ out_residual, const float* __restrict__ d_mtp_probs_f32,
    const int64_t* __restrict__ draft_vocab_ids, const int32_t* __restrict__ d_accepted,
    int K, int V, int draft_V) {
    int acc = *d_accepted;
    if (acc >= K) return;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= draft_V) return;
    int64_t full_id = draft_vocab_ids[j];
    if (full_id >= 0 && full_id < V) {
        float dp = d_mtp_probs_f32[static_cast<int64_t>(acc) * draft_V + j];
        out_residual[full_id] = fmaxf(0.0f, out_residual[full_id] - dp);
    }
}

__global__ void spec_zero_accepted_point_mass_kernel(
    float* __restrict__ out_residual, const int32_t* __restrict__ d_draft_toks,
    const int32_t* __restrict__ d_accepted, int K, int V) {
    int acc = *d_accepted;
    if (acc >= K) return;
    int tok = d_draft_toks[acc];
    if (tok >= 0 && tok < V) out_residual[tok] = 0.0f;
}

void launch_spec_build_bonus_row(
    const float* target_probs, const float* d_mtp_probs_f32,
    const int64_t* draft_vocab_ids, const int32_t* d_draft_toks,
    const int32_t* d_accepted, int K, int V, int draft_V,
    bool is_suffix, float* out_residual_row, cudaStream_t s) {
    spec_copy_accepted_row_kernel<<<(V + 255) / 256, 256, 0, s>>>(
        target_probs, d_accepted, V, out_residual_row);
    if (is_suffix) {
        spec_zero_accepted_point_mass_kernel<<<1, 1, 0, s>>>(
            out_residual_row, d_draft_toks, d_accepted, K, V);
    } else {
        spec_sub_accepted_draft_kernel<<<(draft_V + 255) / 256, 256, 0, s>>>(
            out_residual_row, d_mtp_probs_f32, draft_vocab_ids, d_accepted, K, V, draft_V);
    }
}

__global__ void map_draft_id_kernel(
    const int32_t* __restrict__ sub_id,
    const int64_t* __restrict__ draft_vocab_ids,
    int32_t* __restrict__ out_full_id) {
    int32_t sid = *sub_id;
    *out_full_id = static_cast<int32_t>(draft_vocab_ids[sid]);
}

void launch_map_draft_id(
    const int32_t* d_sub_id, const int64_t* draft_vocab_ids,
    int32_t* d_out_full_id, cudaStream_t s) {
    map_draft_id_kernel<<<1, 1, 0, s>>>(d_sub_id, draft_vocab_ids, d_out_full_id);
}

__global__ void inc_int32_kernel(int32_t* __restrict__ d_val, int delta) {
    *d_val += delta;
}

void launch_inc_int32(int32_t* d_val, int delta, cudaStream_t s) {
    inc_int32_kernel<<<1, 1, 0, s>>>(d_val, delta);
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

__global__ void zero_point_mass_kernel(float* __restrict__ out_residual, int32_t tok, int V) {
    if (tok >= 0 && tok < V) out_residual[tok] = 0.0f;
}

void launch_residual_point_mass(
    const float* target_prob_row, int32_t draft_tok, int V,
    float* out_residual_row, cudaStream_t s) {
    copy_float_kernel<<<(V + 255) / 256, 256, 0, s>>>(target_prob_row, out_residual_row, V);
    zero_point_mass_kernel<<<1, 1, 0, s>>>(out_residual_row, draft_tok, V);
}

template <bool GATHER>
__global__ void transfer_kv_pages_kv8_kernel(
    const KvLayerDevPtrs* __restrict__ layers, int n_layers,
    const int32_t* __restrict__ page_ids, int n_pages,
    uint8_t* __restrict__ staging) {
    // 1 KV8 page per layer: 16384 B K + 16384 B V + 128 B ks + 128 B vs = 33024 B (2064 uint4s)
    int p = blockIdx.x;
    int l = blockIdx.y;
    if (p >= n_pages || l >= n_layers) return;

    int32_t phys_b = page_ids[p];
    const KvLayerDevPtrs lp = layers[l];
    constexpr size_t KV_BYTES = 16384;
    constexpr size_t SC_BYTES = 128;
    constexpr size_t LAYER_BYTES = 2 * KV_BYTES + 2 * SC_BYTES;  // 33024 B

    uint8_t* stg_layer = staging + (static_cast<size_t>(p) * n_layers + l) * LAYER_BYTES;
    uint4* stg_k = reinterpret_cast<uint4*>(stg_layer);
    uint4* stg_v = reinterpret_cast<uint4*>(stg_layer + KV_BYTES);
    uint4* stg_ks = reinterpret_cast<uint4*>(stg_layer + 2 * KV_BYTES);
    uint4* stg_vs = reinterpret_cast<uint4*>(stg_layer + 2 * KV_BYTES + SC_BYTES);

    uint4* dev_k = reinterpret_cast<uint4*>(static_cast<uint8_t*>(lp.k) + static_cast<size_t>(phys_b) * KV_BYTES);
    uint4* dev_v = reinterpret_cast<uint4*>(static_cast<uint8_t*>(lp.v) + static_cast<size_t>(phys_b) * KV_BYTES);
    uint4* dev_ks = reinterpret_cast<uint4*>(static_cast<uint8_t*>(lp.ks) + static_cast<size_t>(phys_b) * SC_BYTES);
    uint4* dev_vs = reinterpret_cast<uint4*>(static_cast<uint8_t*>(lp.vs) + static_cast<size_t>(phys_b) * SC_BYTES);

    for (int i = threadIdx.x; i < 1024; i += blockDim.x) {
        if constexpr (GATHER) {
            stg_k[i] = dev_k[i];
            stg_v[i] = dev_v[i];
        } else {
            dev_k[i] = stg_k[i];
            dev_v[i] = stg_v[i];
        }
    }
    if (threadIdx.x < 8) {
        int i = threadIdx.x;
        if constexpr (GATHER) {
            stg_ks[i] = dev_ks[i];
            stg_vs[i] = dev_vs[i];
        } else {
            dev_ks[i] = stg_ks[i];
            dev_vs[i] = stg_vs[i];
        }
    }
}

template <bool GATHER>
__global__ void transfer_kv_pages_bf16_kernel(
    const KvLayerDevPtrs* __restrict__ layers, int n_layers,
    const int32_t* __restrict__ page_ids, int n_pages,
    uint8_t* __restrict__ staging) {
    // 1 BF16 page per layer: 32768 B K + 32768 B V = 65536 B
    int p = blockIdx.x;
    int l = blockIdx.y;
    if (p >= n_pages || l >= n_layers) return;

    int32_t phys_b = page_ids[p];
    const KvLayerDevPtrs lp = layers[l];
    constexpr size_t KV_BYTES = 32768;
    constexpr size_t LAYER_BYTES = 2 * KV_BYTES;

    uint8_t* stg_layer = staging + (static_cast<size_t>(p) * n_layers + l) * LAYER_BYTES;
    uint4* stg_k = reinterpret_cast<uint4*>(stg_layer);
    uint4* stg_v = reinterpret_cast<uint4*>(stg_layer + KV_BYTES);

    uint4* dev_k = reinterpret_cast<uint4*>(static_cast<uint8_t*>(lp.k) + static_cast<size_t>(phys_b) * KV_BYTES);
    uint4* dev_v = reinterpret_cast<uint4*>(static_cast<uint8_t*>(lp.v) + static_cast<size_t>(phys_b) * KV_BYTES);

    for (int i = threadIdx.x; i < 2048; i += blockDim.x) {
        if constexpr (GATHER) {
            stg_k[i] = dev_k[i];
            stg_v[i] = dev_v[i];
        } else {
            dev_k[i] = stg_k[i];
            dev_v[i] = stg_v[i];
        }
    }
}

template <bool GATHER>
__global__ void transfer_kv_pages_wht4_kernel(
    const KvLayerDevPtrs* __restrict__ layers, int n_layers,
    const int32_t* __restrict__ page_ids, int n_pages,
    uint8_t* __restrict__ staging) {
    // 1 WHT-KV4 page per layer: 8192 B K + 8192 B V + 128 B ks + 128 B vs = 16640 B (1040 uint4s)
    int p = blockIdx.x;
    int l = blockIdx.y;
    if (p >= n_pages || l >= n_layers) return;

    int32_t phys_b = page_ids[p];
    const KvLayerDevPtrs lp = layers[l];
    constexpr size_t KV_BYTES = 8192;
    constexpr size_t SC_BYTES = 128;
    constexpr size_t LAYER_BYTES = 2 * KV_BYTES + 2 * SC_BYTES;  // 16640 B

    uint8_t* stg_layer = staging + (static_cast<size_t>(p) * n_layers + l) * LAYER_BYTES;
    uint4* stg_k = reinterpret_cast<uint4*>(stg_layer);
    uint4* stg_v = reinterpret_cast<uint4*>(stg_layer + KV_BYTES);
    uint4* stg_ks = reinterpret_cast<uint4*>(stg_layer + 2 * KV_BYTES);
    uint4* stg_vs = reinterpret_cast<uint4*>(stg_layer + 2 * KV_BYTES + SC_BYTES);

    uint4* dev_k = reinterpret_cast<uint4*>(static_cast<uint8_t*>(lp.k) + static_cast<size_t>(phys_b) * KV_BYTES);
    uint4* dev_v = reinterpret_cast<uint4*>(static_cast<uint8_t*>(lp.v) + static_cast<size_t>(phys_b) * KV_BYTES);
    uint4* dev_ks = reinterpret_cast<uint4*>(static_cast<uint8_t*>(lp.ks) + static_cast<size_t>(phys_b) * SC_BYTES);
    uint4* dev_vs = reinterpret_cast<uint4*>(static_cast<uint8_t*>(lp.vs) + static_cast<size_t>(phys_b) * SC_BYTES);

    for (int i = threadIdx.x; i < 512; i += blockDim.x) {
        if constexpr (GATHER) {
            stg_k[i] = dev_k[i];
            stg_v[i] = dev_v[i];
        } else {
            dev_k[i] = stg_k[i];
            dev_v[i] = stg_v[i];
        }
    }
    if (threadIdx.x < 8) {
        int i = threadIdx.x;
        if constexpr (GATHER) {
            stg_ks[i] = dev_ks[i];
            stg_vs[i] = dev_vs[i];
        } else {
            dev_ks[i] = stg_ks[i];
            dev_vs[i] = stg_vs[i];
        }
    }
}

void launch_transfer_kv_pages_kv8(
    const KvLayerDevPtrs* d_layers, int n_layers,
    const int32_t* d_page_ids, int n_pages,
    uint8_t* d_staging, bool gather_to_staging, cudaStream_t s) {
    if (n_layers <= 0 || n_pages <= 0) return;
    dim3 grid(n_pages, n_layers);
    if (gather_to_staging) {
        transfer_kv_pages_kv8_kernel<true><<<grid, 256, 0, s>>>(
            d_layers, n_layers, d_page_ids, n_pages, d_staging);
    } else {
        transfer_kv_pages_kv8_kernel<false><<<grid, 256, 0, s>>>(
            d_layers, n_layers, d_page_ids, n_pages, d_staging);
    }
}

void launch_transfer_kv_pages_wht4(
    const KvLayerDevPtrs* d_layers, int n_layers,
    const int32_t* d_page_ids, int n_pages,
    uint8_t* d_staging, bool gather_to_staging, cudaStream_t s) {
    if (n_layers <= 0 || n_pages <= 0) return;
    dim3 grid(n_pages, n_layers);
    if (gather_to_staging) {
        transfer_kv_pages_wht4_kernel<true><<<grid, 256, 0, s>>>(
            d_layers, n_layers, d_page_ids, n_pages, d_staging);
    } else {
        transfer_kv_pages_wht4_kernel<false><<<grid, 256, 0, s>>>(
            d_layers, n_layers, d_page_ids, n_pages, d_staging);
    }
}

void launch_transfer_kv_pages_bf16(
    const KvLayerDevPtrs* d_layers, int n_layers,
    const int32_t* d_page_ids, int n_pages,
    uint8_t* d_staging, bool gather_to_staging, cudaStream_t s) {
    if (n_layers <= 0 || n_pages <= 0) return;
    dim3 grid(n_pages, n_layers);
    if (gather_to_staging) {
        transfer_kv_pages_bf16_kernel<true><<<grid, 256, 0, s>>>(
            d_layers, n_layers, d_page_ids, n_pages, d_staging);
    } else {
        transfer_kv_pages_bf16_kernel<false><<<grid, 256, 0, s>>>(
            d_layers, n_layers, d_page_ids, n_pages, d_staging);
    }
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
