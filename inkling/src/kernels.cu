#include "kernels.cuh"
#include "gumbel.cuh"
#include "../../common/paired_sum.cuh"
#include "weights.hpp"
#include "../../common/wht4.cuh"

#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace inkling {

using cuda_engines::pack_wht4_4;
using cuda_engines::quant_wht4_scalar;
using cuda_engines::wht128_rademacher_warp;
using cuda_engines::wht4_dequant_nibble;
using cuda_engines::wht4_load_lut_reg;

namespace {

// ============================================================================
// Device math helpers (exact SM86 bit-level E4M3, E2M1, E8M0, rsqrt, sigmoid)
// ============================================================================

__device__ __forceinline__ float rsqrt_approx(float x) {
    float r;
    asm("rsqrt.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float round_bf16_f32(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

// Exact for finite E4M3. The weight audit excludes reserved 0x7f/0xff.
__device__ __forceinline__ float e4m3_to_f32(uint8_t b) {
    uint16_t hbits = static_cast<uint16_t>(((b & 0x7Fu) << 7) | ((b & 0x80u) << 8));
    __half h = *reinterpret_cast<const __half*>(&hbits);
    return __half2float(h) * 256.0f;
}

// Exact software FP32 -> E4M3 (matching vLLM Ampere _f32_to_e4m3)
__device__ __forceinline__ uint8_t f32_to_e4m3(float y) {
    y = fminf(fmaxf(y, -448.0f), 448.0f);
    int32_t bits = __float_as_int(y);
    int32_t mag = bits & 0x7FFFFFFF;
    int32_t normal = ((mag - (120 << 23)) + 0x7FFFF + ((mag >> 20) & 1)) >> 20;
    int32_t sub = __float2int_rn(fabsf(y) * 512.0f);
    int32_t r = (mag >= (121 << 23)) ? normal : sub;
    return static_cast<uint8_t>(((bits >> 24) & 0x80) | min(r, 0x7E));
}

// Exact E8M0 -> FP32 (matching vLLM mxfp8.py)
__device__ __forceinline__ float e8m0_to_f32(uint8_t exp_code) {
    if (exp_code == 0) return __uint_as_float(0x00400000u);  // 2^-127
    if (exp_code == 255) return NAN;
    return __uint_as_float(static_cast<uint32_t>(exp_code) << 23);
}

// Fast FP4-E2M1 LUT (measured 50% faster than bitwise decode on SM86: 88.5% peak DRAM BW!)
__device__ __forceinline__ float e2m1_to_f32(uint32_t nib) {
    static constexpr float LUT[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return LUT[nib & 0xFu];
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v, float* smem) {
    // Another warp may already have begun the next reduction. Its partial
    // sums must not overwrite a result that slow readers still need.
    __shared__ float result;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int nwarps = blockDim.x >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float x = (lane < nwarps) ? smem[lane] : 0.0f;
        x = warp_reduce_sum(x);
        if (lane == 0) result = x;
    }
    __syncthreads();
    return result;
}

__device__ __forceinline__ float compute_tau(int pos) {
    float ratio = static_cast<float>(pos + 1) / static_cast<float>(InklingConfig::LOG_SCALING_N_FLOOR);
    if (ratio <= 1.0f) return 1.0f;
    return 1.0f + InklingConfig::LOG_SCALING_ALPHA * logf(ratio);
}

// ============================================================================
// 1. BF16 GEMV (small M <= 8) and SM86 Tensor Core BF16 GEMM (M > 8)
// ============================================================================

// High-bandwidth vectorized BF16 GEMV: computes up to MAX_M rows of X simultaneously
// Grid: ((N + 3) / 4, S), Block: 128 (4 warps, 1 warp per output row)
template <int MAX_M>
__global__ void bf16_gemv_small_m_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ Y_bf16,
    float* __restrict__ Y_f32,
    int M, int N, int K, int ld_x, int ld_y,
    size_t x_batch_stride, size_t w_batch_stride, size_t y_batch_stride) {
    int s = blockIdx.y;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const __nv_bfloat16* Xs = X + static_cast<size_t>(s) * x_batch_stride;
    const __nv_bfloat16* Wrow = W + static_cast<size_t>(s) * w_batch_stride + static_cast<size_t>(row) * K;

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    int k8 = K >> 3;  // 8 BF16 = 16 bytes = uint4
    for (int i = lane; i < k8; i += 32) {
        uint4 wv = reinterpret_cast<const uint4*>(Wrow)[i];
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float2 wf[4];
        #pragma unroll
        for (int u = 0; u < 4; ++u) wf[u] = __bfloat1622float2(wp[u]);
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                uint4 xv = reinterpret_cast<const uint4*>(Xs + static_cast<size_t>(m) * ld_x)[i];
                const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    float2 xf = __bfloat1622float2(xp[u]);
                    acc[m] = fmaf(xf.x, wf[u].x, acc[m]);
                    acc[m] = fmaf(xf.y, wf[u].y, acc[m]);
                }
            }
        }
    }
    // Tail if K not divisible by 8
    int k_tail = k8 << 3;
    for (int k = k_tail + lane; k < K; k += 32) {
        float w = __bfloat162float(Wrow[k]);
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                acc[m] = fmaf(__bfloat162float(Xs[static_cast<size_t>(m) * ld_x + k]), w, acc[m]);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float sum = warp_reduce_sum(acc[m]);
            if (lane == 0) {
                size_t y_idx = static_cast<size_t>(s) * y_batch_stride + static_cast<size_t>(m) * ld_y + row;
                if (Y_bf16) Y_bf16[y_idx] = __float2bfloat16_rn(sum);
                if (Y_f32)  Y_f32[y_idx] = sum;
            }
        }
    }
}

// SM86 Tensor Core BF16 GEMM: Y[M, N] = X[M, K] @ W[N, K]^T
// Tile: BM=64, BN=64, BK=32, 4 warps (2x2 warps: each warp computes 32x32 = 2x4 mma m16n8k16)
__global__ void bf16_mma_gemm_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ Y_bf16,
    float* __restrict__ Y_f32,
    int M, int N, int K, int ld_x, int ld_y,
    size_t x_batch_stride, size_t w_batch_stride, size_t y_batch_stride) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 32;
    constexpr int S_STRIDE = BK + 8;  // pad 8 bf16 = 16 bytes to avoid smem bank conflicts

    __shared__ __nv_bfloat16 smA[BM * S_STRIDE];
    __shared__ __nv_bfloat16 smB[BN * S_STRIDE];

    int s = blockIdx.z;
    int bm = blockIdx.y * BM;
    int bn = blockIdx.x * BN;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int warp_m = (warp >> 1) * 32;  // 0 or 32
    int warp_n = (warp & 1) * 32;   // 0 or 32

    const __nv_bfloat16* Xs = X + static_cast<size_t>(s) * x_batch_stride;
    const __nv_bfloat16* Ws = W + static_cast<size_t>(s) * w_batch_stride;

    float c[2][4][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                c[i][j][r] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += BK) {
        // Load A [64, 32] and B [64, 32] with 128 threads (each loads 16 bf16 = 2 uint4)
        #pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            int idx = tid + iter * 128;  // 0..255 (256 uint4 = 2048 bf16 = 64 * 32)
            int r = idx >> 2;            // 0..63
            int c8 = (idx & 3) << 3;     // 0, 8, 16, 24
            uint4 va = make_uint4(0, 0, 0, 0);
            if (bm + r < M && k0 + c8 + 7 < K) {
                va = *reinterpret_cast<const uint4*>(Xs + static_cast<size_t>(bm + r) * ld_x + k0 + c8);
            } else if (bm + r < M) {
                __nv_bfloat16* p = reinterpret_cast<__nv_bfloat16*>(&va);
                for (int u = 0; u < 8; ++u) {
                    if (k0 + c8 + u < K) p[u] = Xs[static_cast<size_t>(bm + r) * ld_x + k0 + c8 + u];
                }
            }
            *reinterpret_cast<uint4*>(smA + r * S_STRIDE + c8) = va;

            uint4 vb = make_uint4(0, 0, 0, 0);
            if (bn + r < N && k0 + c8 + 7 < K) {
                vb = *reinterpret_cast<const uint4*>(Ws + static_cast<size_t>(bn + r) * K + k0 + c8);
            } else if (bn + r < N) {
                __nv_bfloat16* p = reinterpret_cast<__nv_bfloat16*>(&vb);
                for (int u = 0; u < 8; ++u) {
                    if (k0 + c8 + u < K) p[u] = Ws[static_cast<size_t>(bn + r) * K + k0 + c8 + u];
                }
            }
            *reinterpret_cast<uint4*>(smB + r * S_STRIDE + c8) = vb;
        }
        __syncthreads();

        // 2 K-steps of 16
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            uint32_t a_frag[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int r0 = warp_m + mi * 16 + (lane >> 2);
                int r1 = r0 + 8;
                int c0 = kk + (lane & 3) * 2;
                int c1 = c0 + 8;
                a_frag[mi][0] = *reinterpret_cast<const uint32_t*>(smA + r0 * S_STRIDE + c0);
                a_frag[mi][1] = *reinterpret_cast<const uint32_t*>(smA + r1 * S_STRIDE + c0);
                a_frag[mi][2] = *reinterpret_cast<const uint32_t*>(smA + r0 * S_STRIDE + c1);
                a_frag[mi][3] = *reinterpret_cast<const uint32_t*>(smA + r1 * S_STRIDE + c1);
            }

            #pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                int br = warp_n + nj * 8 + (lane >> 2);
                int bc0 = kk + (lane & 3) * 2;
                int bc1 = bc0 + 8;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(smB + br * S_STRIDE + bc0);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(smB + br * S_STRIDE + bc1);

                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                        : "+f"(c[mi][nj][0]), "+f"(c[mi][nj][1]),
                          "+f"(c[mi][nj][2]), "+f"(c[mi][nj][3])
                        : "r"(a_frag[mi][0]), "r"(a_frag[mi][1]),
                          "r"(a_frag[mi][2]), "r"(a_frag[mi][3]),
                          "r"(b0), "r"(b1));
                }
            }
        }
        __syncthreads();
    }

    // Store C fragments
    int g_row_off = lane >> 2;
    int g_col_off = (lane & 3) * 2;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = bm + warp_m + mi * 16 + g_row_off;
        int r1 = r0 + 8;
        #pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
            int col0 = bn + warp_n + nj * 8 + g_col_off;
            int col1 = col0 + 1;
            if (r0 < M) {
                size_t base = static_cast<size_t>(s) * y_batch_stride + static_cast<size_t>(r0) * ld_y;
                if (col0 < N) {
                    if (Y_bf16) Y_bf16[base + col0] = __float2bfloat16_rn(c[mi][nj][0]);
                    if (Y_f32)  Y_f32[base + col0] = c[mi][nj][0];
                }
                if (col1 < N) {
                    if (Y_bf16) Y_bf16[base + col1] = __float2bfloat16_rn(c[mi][nj][1]);
                    if (Y_f32)  Y_f32[base + col1] = c[mi][nj][1];
                }
            }
            if (r1 < M) {
                size_t base = static_cast<size_t>(s) * y_batch_stride + static_cast<size_t>(r1) * ld_y;
                if (col0 < N) {
                    if (Y_bf16) Y_bf16[base + col0] = __float2bfloat16_rn(c[mi][nj][2]);
                    if (Y_f32)  Y_f32[base + col0] = c[mi][nj][2];
                }
                if (col1 < N) {
                    if (Y_bf16) Y_bf16[base + col1] = __float2bfloat16_rn(c[mi][nj][3]);
                    if (Y_f32)  Y_f32[base + col1] = c[mi][nj][3];
                }
            }
        }
    }
}

void launch_bf16_gemm_impl(const __nv_bfloat16* X, const __nv_bfloat16* W,
                           __nv_bfloat16* Y_bf16, float* Y_f32,
                           int S, int M, int N, int K, int ld_x, int ld_y,
                           size_t x_bs, size_t w_bs, size_t y_bs,
                           cudaStream_t stream) {
    if (S <= 0 || M <= 0 || N <= 0) return;
    if (M == 1) {
        dim3 grid((N + 3) / 4, S);
        bf16_gemv_small_m_kernel<1><<<grid, 128, 0, stream>>>(
            X, W, Y_bf16, Y_f32, M, N, K, ld_x, ld_y, x_bs, w_bs, y_bs);
    } else if (M <= 4) {
        dim3 grid((N + 3) / 4, S);
        bf16_gemv_small_m_kernel<4><<<grid, 128, 0, stream>>>(
            X, W, Y_bf16, Y_f32, M, N, K, ld_x, ld_y, x_bs, w_bs, y_bs);
    } else if (M <= 8) {
        dim3 grid((N + 3) / 4, S);
        bf16_gemv_small_m_kernel<8><<<grid, 128, 0, stream>>>(
            X, W, Y_bf16, Y_f32, M, N, K, ld_x, ld_y, x_bs, w_bs, y_bs);
    } else {
        dim3 grid((N + 63) / 64, (M + 63) / 64, S);
        bf16_mma_gemm_kernel<<<grid, 128, 0, stream>>>(
            X, W, Y_bf16, Y_f32, M, N, K, ld_x, ld_y, x_bs, w_bs, y_bs);
    }
}

// ============================================================================
// 2. Per-row symmetric INT8 linear (lm_head + DSpark draft layers)
// ============================================================================

template <int MAX_M>
__global__ void int8_linear_small_m_kernel(
    const __nv_bfloat16* __restrict__ X,
    const int8_t* __restrict__ W_i8,
    const float* __restrict__ W_scale,
    const float* __restrict__ bias_f32,
    __nv_bfloat16* __restrict__ Y_bf16,
    float* __restrict__ Y_f32,
    int M, int N, int K, float softcap) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const int8_t* Wrow = W_i8 + static_cast<size_t>(row) * K;
    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    int k16 = K >> 4;  // 16 int8 = 16 bytes = int4
    for (int i = lane; i < k16; i += 32) {
        int4 wv = reinterpret_cast<const int4*>(Wrow)[i];
        const int8_t* wb = reinterpret_cast<const int8_t*>(&wv);
        float wf[16];
        #pragma unroll
        for (int u = 0; u < 16; ++u) wf[u] = static_cast<float>(wb[u]);
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const uint4* xp = reinterpret_cast<const uint4*>(X + static_cast<size_t>(m) * K);
                uint4 x0 = xp[2 * i + 0];
                uint4 x1 = xp[2 * i + 1];
                const __nv_bfloat162* x2_0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
                const __nv_bfloat162* x2_1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    float2 xf = __bfloat1622float2(x2_0[u]);
                    acc[m] = fmaf(xf.x, wf[2 * u], acc[m]);
                    acc[m] = fmaf(xf.y, wf[2 * u + 1], acc[m]);
                }
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    float2 xf = __bfloat1622float2(x2_1[u]);
                    acc[m] = fmaf(xf.x, wf[8 + 2 * u], acc[m]);
                    acc[m] = fmaf(xf.y, wf[8 + 2 * u + 1], acc[m]);
                }
            }
        }
    }

    float sc = W_scale[row];
    float b = bias_f32 ? bias_f32[row] : 0.0f;
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float val = warp_reduce_sum(acc[m]) * sc + b;
            if (softcap > 0.0f) {
                val = softcap * tanhf(val / softcap);
            }
            if (lane == 0) {
                size_t idx = static_cast<size_t>(m) * N + row;
                if (Y_bf16) Y_bf16[idx] = __float2bfloat16_rn(val);
                if (Y_f32)  Y_f32[idx] = val;
            }
        }
    }
}

// SM86 Tensor Core INT8 linear for M >= 5 (BM=16, BN=64, BK=32, 4 warps = 128 threads).
// Every int8_t in [-128, 127] is bit-exact in BF16; hits DRAM bandwidth ceiling on lm_head & draft layers.
__global__ void int8_linear_mma_m16_kernel(
    const __nv_bfloat16* __restrict__ X,
    const int8_t* __restrict__ W_i8,
    const float* __restrict__ W_scale,
    const float* __restrict__ bias_f32,
    __nv_bfloat16* __restrict__ Y_bf16,
    float* __restrict__ Y_f32,
    int M, int N, int K, float softcap) {
    constexpr int BM = 16;
    constexpr int BN = 64;
    constexpr int BK = 32;
    constexpr int S_STRIDE = BK + 8;

    __shared__ __nv_bfloat16 smA[BM * S_STRIDE];
    __shared__ __nv_bfloat16 smB[BN * S_STRIDE];

    int bn = blockIdx.x * BN;
    int bm = blockIdx.y * BM;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int warp_n = warp * 16;

    float c[2][4];
    #pragma unroll
    for (int nj = 0; nj < 2; ++nj)
        #pragma unroll
        for (int r = 0; r < 4; ++r)
            c[nj][r] = 0.0f;

    // Precompute load indices
    int a_r = tid >> 2;         // 0..15 for tid < 64
    int a_c8 = (tid & 3) << 3;  // 0, 8, 16, 24
    int b_r = tid >> 1;         // 0..63
    int b_c16 = (tid & 1) << 4; // 0 or 16

    for (int k0 = 0; k0 < K; k0 += BK) {
        if (tid < 64) {
            uint4 va = make_uint4(0, 0, 0, 0);
            if (bm + a_r < M) {
                va = *reinterpret_cast<const uint4*>(
                    X + static_cast<size_t>(bm + a_r) * K + k0 + a_c8);
            }
            *reinterpret_cast<uint4*>(smA + a_r * S_STRIDE + a_c8) = va;
        }

        int4 wv = make_int4(0, 0, 0, 0);
        if (bn + b_r < N) {
            wv = *reinterpret_cast<const int4*>(
                W_i8 + static_cast<size_t>(bn + b_r) * K + k0 + b_c16);
        }
        const int8_t* wb = reinterpret_cast<const int8_t*>(&wv);
        __nv_bfloat162 bv[8];
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            bv[u] = __floats2bfloat162_rn(
                static_cast<float>(wb[2 * u]), static_cast<float>(wb[2 * u + 1]));
        }
        *reinterpret_cast<uint4*>(smB + b_r * S_STRIDE + b_c16) =
            *reinterpret_cast<const uint4*>(&bv[0]);
        *reinterpret_cast<uint4*>(smB + b_r * S_STRIDE + b_c16 + 8) =
            *reinterpret_cast<const uint4*>(&bv[4]);

        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            int r0 = lane >> 2;
            int r1 = r0 + 8;
            int c0 = kk + (lane & 3) * 2;
            int c1 = c0 + 8;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(smA + r0 * S_STRIDE + c0);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(smA + r1 * S_STRIDE + c0);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(smA + r0 * S_STRIDE + c1);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(smA + r1 * S_STRIDE + c1);

            #pragma unroll
            for (int nj = 0; nj < 2; ++nj) {
                int br = warp_n + nj * 8 + (lane >> 2);
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(smB + br * S_STRIDE + c0);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(smB + br * S_STRIDE + c1);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                    : "+f"(c[nj][0]), "+f"(c[nj][1]), "+f"(c[nj][2]), "+f"(c[nj][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
        __syncthreads();
    }

    int row0 = bm + (lane >> 2);
    int row1 = row0 + 8;
    #pragma unroll
    for (int nj = 0; nj < 2; ++nj) {
        int col0 = bn + warp_n + nj * 8 + (lane & 3) * 2;
        int col1 = col0 + 1;
        float sc0 = (col0 < N) ? W_scale[col0] : 0.0f;
        float sc1 = (col1 < N) ? W_scale[col1] : 0.0f;
        float b0 = (bias_f32 && col0 < N) ? bias_f32[col0] : 0.0f;
        float b1 = (bias_f32 && col1 < N) ? bias_f32[col1] : 0.0f;

        auto finish = [softcap](float v, float sc, float b) -> float {
            v = v * sc + b;
            if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
            return v;
        };

        if (row0 < M) {
            if (col0 < N) {
                float v = finish(c[nj][0], sc0, b0);
                size_t idx = static_cast<size_t>(row0) * N + col0;
                if (Y_bf16) Y_bf16[idx] = __float2bfloat16_rn(v);
                if (Y_f32)  Y_f32[idx] = v;
            }
            if (col1 < N) {
                float v = finish(c[nj][1], sc1, b1);
                size_t idx = static_cast<size_t>(row0) * N + col1;
                if (Y_bf16) Y_bf16[idx] = __float2bfloat16_rn(v);
                if (Y_f32)  Y_f32[idx] = v;
            }
        }
        if (row1 < M) {
            if (col0 < N) {
                float v = finish(c[nj][2], sc0, b0);
                size_t idx = static_cast<size_t>(row1) * N + col0;
                if (Y_bf16) Y_bf16[idx] = __float2bfloat16_rn(v);
                if (Y_f32)  Y_f32[idx] = v;
            }
            if (col1 < N) {
                float v = finish(c[nj][3], sc1, b1);
                size_t idx = static_cast<size_t>(row1) * N + col1;
                if (Y_bf16) Y_bf16[idx] = __float2bfloat16_rn(v);
                if (Y_f32)  Y_f32[idx] = v;
            }
        }
    }
}

// General M > 8 INT8 linear (processes 8 rows per tile across grid.y)
__global__ void int8_linear_tiled_kernel(
    const __nv_bfloat16* __restrict__ X,
    const int8_t* __restrict__ W_i8,
    const float* __restrict__ W_scale,
    const float* __restrict__ bias_f32,
    __nv_bfloat16* __restrict__ Y_bf16,
    float* __restrict__ Y_f32,
    int M, int N, int K, float softcap) {
    int m0 = blockIdx.y * 8;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const int8_t* Wrow = W_i8 + static_cast<size_t>(row) * K;
    float acc[8] = {};
    int k16 = K >> 4;
    for (int i = lane; i < k16; i += 32) {
        int4 wv = reinterpret_cast<const int4*>(Wrow)[i];
        const int8_t* wb = reinterpret_cast<const int8_t*>(&wv);
        float wf[16];
        #pragma unroll
        for (int u = 0; u < 16; ++u) wf[u] = static_cast<float>(wb[u]);
        #pragma unroll
        for (int dm = 0; dm < 8; ++dm) {
            int m = m0 + dm;
            if (m < M) {
                const uint4* xp = reinterpret_cast<const uint4*>(X + static_cast<size_t>(m) * K);
                uint4 x0 = xp[2 * i + 0];
                uint4 x1 = xp[2 * i + 1];
                const __nv_bfloat162* x2_0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
                const __nv_bfloat162* x2_1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    float2 xf = __bfloat1622float2(x2_0[u]);
                    acc[dm] = fmaf(xf.x, wf[2 * u], acc[dm]);
                    acc[dm] = fmaf(xf.y, wf[2 * u + 1], acc[dm]);
                }
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    float2 xf = __bfloat1622float2(x2_1[u]);
                    acc[dm] = fmaf(xf.x, wf[8 + 2 * u], acc[dm]);
                    acc[dm] = fmaf(xf.y, wf[8 + 2 * u + 1], acc[dm]);
                }
            }
        }
    }

    float sc = W_scale[row];
    float b = bias_f32 ? bias_f32[row] : 0.0f;
    #pragma unroll
    for (int dm = 0; dm < 8; ++dm) {
        int m = m0 + dm;
        if (m < M) {
            float val = warp_reduce_sum(acc[dm]) * sc + b;
            if (softcap > 0.0f) val = softcap * tanhf(val / softcap);
            if (lane == 0) {
                size_t idx = static_cast<size_t>(m) * N + row;
                if (Y_bf16) Y_bf16[idx] = __float2bfloat16_rn(val);
                if (Y_f32)  Y_f32[idx] = val;
            }
        }
    }
}

// ============================================================================
// 3. Embeddings, RMSNorm, Block AttnRes, Loop Controllers
// ============================================================================

__global__ void embed_rms_norm_kernel(const int32_t* __restrict__ ids,
                                      const __nv_bfloat16* __restrict__ embed_uva,
                                      const __nv_bfloat16* __restrict__ norm_w,
                                      __nv_bfloat16* __restrict__ out,
                                      int H, float eps) {
    __shared__ float smem[32];
    int t = blockIdx.x;
    int tid = threadIdx.x;
    int32_t id = ids[t];
    const __nv_bfloat16* src = embed_uva + static_cast<size_t>(id) * H;
    __nv_bfloat16* dst = out + static_cast<size_t>(t) * H;

    float sum_sq = 0.0f;
    for (int d = tid; d < H; d += blockDim.x) {
        float v = __bfloat162float(src[d]);
        sum_sq = fmaf(v, v, sum_sq);
    }
    float total_sq = block_reduce_sum(sum_sq, smem);
    float rstd = rsqrt_approx(total_sq / static_cast<float>(H) + eps);
    for (int d = tid; d < H; d += blockDim.x) {
        float v = __bfloat162float(src[d]) * rstd * __bfloat162float(norm_w[d]);
        dst[d] = __float2bfloat16_rn(v);
    }
}

__global__ void rms_norm_kernel(const __nv_bfloat16* __restrict__ X,
                                const __nv_bfloat16* __restrict__ W,
                                __nv_bfloat16* __restrict__ Y,
                                int H, float eps) {
    __shared__ float smem[32];
    int t = blockIdx.x;
    int tid = threadIdx.x;
    const __nv_bfloat16* src = X + static_cast<size_t>(t) * H;
    __nv_bfloat16* dst = Y + static_cast<size_t>(t) * H;

    float sum_sq = 0.0f;
    for (int d = tid; d < H; d += blockDim.x) {
        float v = __bfloat162float(src[d]);
        sum_sq = fmaf(v, v, sum_sq);
    }
    float total_sq = block_reduce_sum(sum_sq, smem);
    float rstd = rsqrt_approx(total_sq / static_cast<float>(H) + eps);
    for (int d = tid; d < H; d += blockDim.x) {
        float v = __bfloat162float(src[d]) * rstd * __bfloat162float(W[d]);
        dst[d] = __float2bfloat16_rn(v);
    }
}

// Block AttnRes: 1 block per (query_idx, token)
// Matches vllm/models/inkling2/nvidia/ops/attn_res.py (normalize_values = true)
template<int Sources = 0>
__global__ void attn_res_kernel(
    const __nv_bfloat16* __restrict__ stack,
    size_t stack_stride_elems,
    int n_stack,
    const __nv_bfloat16* __restrict__ last,
    const __nv_bfloat16* __restrict__ addend,
    const float* __restrict__ queries,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out_bf16,
    float* __restrict__ out_f32,
    int T, int H, float eps) {
    // The model visits two to five sources. In those specializations
    // each thread owns nine columns and keeps their source values until
    // the softmax weights arrive. Other shapes use the original loops.
    constexpr int MAX_SRC = Sources ? Sources : 8;
    constexpr int COLS = InklingConfig::HIDDEN / 256;
    static_assert(COLS * 256 == InklingConfig::HIDDEN);
    __shared__ float smem[32];
    __shared__ float s_probs[MAX_SRC];
    const int q_idx = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const int n_src = Sources ? Sources : n_stack + 1;
    const float* q_ptr = queries + static_cast<size_t>(q_idx) * H;
    const size_t row_off = static_cast<size_t>(t) * H;
    auto load = [&](int n, int d) {
        if (n + 1 < n_src) {
            return __bfloat162float(stack[static_cast<size_t>(n) * stack_stride_elems + row_off + d]);
        }
        float x = __bfloat162float(last[row_off + d]);
        if (addend) x += __bfloat162float(addend[row_off + d]);
        return x;
    };

    float logits[MAX_SRC], inv_rms[MAX_SRC];
    float cache[MAX_SRC][COLS];
    #pragma unroll
    for (int n = 0; n < n_src; ++n) {
        float sq = 0.0f;
        float dot = 0.0f;
        #pragma unroll
        for (int j = 0, d = tid; Sources ? j < COLS : d < H; ++j, d += 256) {
            float x = load(n, d);
            if constexpr (Sources != 0) cache[n][j] = x;
            sq = fmaf(x, x, sq);
            dot = fmaf(q_ptr[d], x, dot);
        }
        auto totals = cuda_engines::block_sum_pair<256>(sq, dot);
        float rstd = rsqrt_approx(totals.x / static_cast<float>(H) + eps);
        inv_rms[n] = rstd;
        logits[n] = totals.y * rstd;
    }

    if (tid == 0) {
        float mx = logits[0];
        for (int n = 1; n < n_src; ++n) mx = fmaxf(mx, logits[n]);
        float sum_exp = 0.0f;
        for (int n = 0; n < n_src; ++n) {
            s_probs[n] = expf(logits[n] - mx);
            sum_exp += s_probs[n];
        }
        float inv_sum = 1.0f / sum_exp;
        for (int n = 0; n < n_src; ++n) {
            s_probs[n] = s_probs[n] * inv_sum * inv_rms[n];  // normalize_values=true
        }
    }
    __syncthreads();

    // Keep the exact order of both sums. The last addend, the mixed
    // vector and its squared norm are all FP32 until the output cast.
    auto mix = [&](int j, int d) {
        float acc = 0.0f;
        #pragma unroll
        for (int n = 0; n < n_src; ++n) {
            float x = Sources ? cache[n][j] : load(n, d);
            acc = fmaf(s_probs[n], x, acc);
        }
        return acc;
    };
    float mixed[COLS];
    float out_rstd = 1.0f;
    if (norm_w) {
        float sum_sq = 0.0f;
        #pragma unroll
        for (int j = 0, d = tid; Sources ? j < COLS : d < H; ++j, d += 256) {
            float acc = mix(j, d);
            if constexpr (Sources != 0) mixed[j] = acc;
            sum_sq = fmaf(acc, acc, sum_sq);
        }
        float total_sq = block_reduce_sum(sum_sq, smem);
        out_rstd = rsqrt_approx(total_sq / static_cast<float>(H) + eps);
    }

    size_t out_off = (static_cast<size_t>(q_idx) * T + t) * H;
    const __nv_bfloat16* nw = norm_w ? (norm_w + static_cast<size_t>(q_idx) * H) : nullptr;
    #pragma unroll
    for (int j = 0, d = tid; Sources ? j < COLS : d < H; ++j, d += 256) {
        float acc = (Sources && nw) ? mixed[j] : mix(j, d);
        if (nw) {
            float y = acc * out_rstd * __bfloat162float(nw[d]);
            out_bf16[out_off + d] = __float2bfloat16_rn(y);
        } else {
            out_f32[out_off + d] = acc;
        }
    }
}

__global__ void pair_rms_norm_kernel(const float* __restrict__ dest, int dest_streams,
                                     const float* __restrict__ msg,
                                     __nv_bfloat16* __restrict__ out,
                                     int T, int H, float eps) {
    int s = blockIdx.x;
    int t = blockIdx.y;
    int tid = threadIdx.x;
    int ds = (dest_streams == 1) ? 0 : s;
    const float* d_ptr = dest + (static_cast<size_t>(ds) * T + t) * H;
    const float* m_ptr = msg + (static_cast<size_t>(s) * T + t) * H;
    __nv_bfloat16* o_ptr = out + (static_cast<size_t>(s) * T + t) * (2 * H);

    float sq_d = 0.0f, sq_m = 0.0f;
    for (int d = tid; d < H; d += blockDim.x) {
        float dv = d_ptr[d];
        float mv = m_ptr[d];
        sq_d = fmaf(dv, dv, sq_d);
        sq_m = fmaf(mv, mv, sq_m);
    }
    auto totals = cuda_engines::block_sum_pair<256>(sq_d, sq_m);
    float rstd_d = rsqrt_approx(totals.x / static_cast<float>(H) + eps);
    float rstd_m = rsqrt_approx(totals.y / static_cast<float>(H) + eps);
    for (int d = tid; d < H; d += blockDim.x) {
        o_ptr[d] = __float2bfloat16_rn(d_ptr[d] * rstd_d);
        o_ptr[H + d] = __float2bfloat16_rn(m_ptr[d] * rstd_m);
    }
}

__global__ void blend_rms_norm_kernel(const float* __restrict__ dest, int dest_streams,
                                      const float* __restrict__ msg,
                                      const float* __restrict__ gf,
                                      const __nv_bfloat16* __restrict__ norm_w, int norm_w_streams,
                                      __nv_bfloat16* __restrict__ out,
                                      int T, int H, float eps) {
    __shared__ float smem[32];
    int s = blockIdx.x;
    int t = blockIdx.y;
    int tid = threadIdx.x;
    int ds = (dest_streams == 1) ? 0 : s;
    int ws = (norm_w_streams == 1) ? 0 : s;
    const float* d_ptr = dest + (static_cast<size_t>(ds) * T + t) * H;
    const float* m_ptr = msg + (static_cast<size_t>(s) * T + t) * H;
    const float* gf_ptr = gf + (static_cast<size_t>(s) * T + t) * (2 * H);
    const __nv_bfloat16* w_ptr = norm_w + static_cast<size_t>(ws) * H;
    __nv_bfloat16* o_ptr = out + (static_cast<size_t>(s) * T + t) * H;

    float sq = 0.0f;
    for (int d = tid; d < H; d += blockDim.x) {
        float gain = tanhf(gf_ptr[d]);
        float forget = tanhf(gf_ptr[H + d]);
        float x = (1.0f - forget) * d_ptr[d] + gain * m_ptr[d];
        sq = fmaf(x, x, sq);
    }
    float rstd = rsqrt_approx(block_reduce_sum(sq, smem) / static_cast<float>(H) + eps);
    for (int d = tid; d < H; d += blockDim.x) {
        float gain = tanhf(gf_ptr[d]);
        float forget = tanhf(gf_ptr[H + d]);
        float x = (1.0f - forget) * d_ptr[d] + gain * m_ptr[d];
        o_ptr[d] = __float2bfloat16_rn(x * rstd * __bfloat162float(w_ptr[d]));
    }
}

// ============================================================================
// 4. Short Convolutions (W=4) & Attention Prologue
// ============================================================================

// The MLP residual may alias out. Each thread reads its element before writing it.
// Hidden-stream static short conv W=4:
//   y[t, c] = (sum_{k=0..3} w[c, k] * x[t - (3 - k), c] + x[t, c]) * (5^-0.5)
//   Then round to BF16, then optional + addend + residual
// 1 thread per channel c in [0, H) loops over t in [0, T), keeping 3 history taps in registers!
__global__ void hidden_sconv_kernel(const __nv_bfloat16* __restrict__ x,
                                    const __nv_bfloat16* __restrict__ weight,
                                    __nv_bfloat16* __restrict__ conv_state,
                                    __nv_bfloat16* __restrict__ verify_hist,
                                    const __nv_bfloat16* __restrict__ addend,
                                    const __nv_bfloat16* residual,
                                    __nv_bfloat16* out,
                                    int T, int H, int start_pos_imm,
                                    const int32_t* __restrict__ d_start_pos) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= H) return;
    int start_pos = d_start_pos ? *d_start_pos : start_pos_imm;

    const float scale = rsqrt_approx(5.0f);
    float w0 = __bfloat162float(weight[c * 4 + 0]);
    float w1 = __bfloat162float(weight[c * 4 + 1]);
    float w2 = __bfloat162float(weight[c * 4 + 2]);
    float w3 = __bfloat162float(weight[c * 4 + 3]);

    // History taps: h0 = pos-3, h1 = pos-2, h2 = pos-1
    float h0 = (start_pos >= 3) ? __bfloat162float(conv_state[0 * H + c]) : 0.0f;
    float h1 = (start_pos >= 2) ? __bfloat162float(conv_state[1 * H + c]) : 0.0f;
    float h2 = (start_pos >= 1) ? __bfloat162float(conv_state[2 * H + c]) : 0.0f;

    if (verify_hist) {
        verify_hist[0 * H + c] = __float2bfloat16_rn(h0);
        verify_hist[1 * H + c] = __float2bfloat16_rn(h1);
        verify_hist[2 * H + c] = __float2bfloat16_rn(h2);
    }

    for (int t = 0; t < T; ++t) {
        size_t idx = static_cast<size_t>(t) * H + c;
        __nv_bfloat16 cur_bf = x[idx];
        float cur = __bfloat162float(cur_bf);
        if (verify_hist) verify_hist[(3 + t) * H + c] = cur_bf;
        float acc = w0 * h0 + w1 * h1 + w2 * h2 + w3 * cur + cur;
        float y = round_bf16_f32(acc * scale);
        if (addend)   y += __bfloat162float(addend[idx]);
        if (residual) y += __bfloat162float(residual[idx]);
        out[idx] = __float2bfloat16_rn(y);
        h0 = h1;
        h1 = h2;
        h2 = cur;
    }

    conv_state[0 * H + c] = __float2bfloat16_rn(h0);
    conv_state[1 * H + c] = __float2bfloat16_rn(h1);
    conv_state[2 * H + c] = __float2bfloat16_rn(h2);
}

// Parallel-over-T width-4 FIR hidden conv for prefill (T >= 16, verify_hist == nullptr).
// Grid: ((H+255)/256, T), Block: 256 -> saturates all 82 SMs with zero serial loop.
__global__ void hidden_sconv_parallel_kernel(const __nv_bfloat16* __restrict__ x,
                                             const __nv_bfloat16* __restrict__ weight,
                                             const __nv_bfloat16* __restrict__ conv_state,
                                             const __nv_bfloat16* __restrict__ addend,
                                             const __nv_bfloat16* residual,
                                             __nv_bfloat16* out,
                                             int T, int H, int start_pos_imm,
                                             const int32_t* __restrict__ d_start_pos) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (c >= H || t >= T) return;
    int start_pos = d_start_pos ? *d_start_pos : start_pos_imm;

    auto tap = [&](int dt) -> float {
        int ti = t - dt;
        if (ti >= 0) return __bfloat162float(x[static_cast<size_t>(ti) * H + c]);
        int st_idx = 3 + ti;  // -3->0, -2->1, -1->2
        return (start_pos + ti >= 0) ? __bfloat162float(conv_state[static_cast<size_t>(st_idx) * H + c]) : 0.0f;
    };

    const float scale = rsqrt_approx(5.0f);
    float w0 = __bfloat162float(weight[c * 4 + 0]);
    float w1 = __bfloat162float(weight[c * 4 + 1]);
    float w2 = __bfloat162float(weight[c * 4 + 2]);
    float w3 = __bfloat162float(weight[c * 4 + 3]);
    float cur = tap(0);
    float acc = w0 * tap(3) + w1 * tap(2) + w2 * tap(1) + w3 * cur + cur;
    float y = round_bf16_f32(acc * scale);
    size_t idx = static_cast<size_t>(t) * H + c;
    if (addend)   y += __bfloat162float(addend[idx]);
    if (residual) y += __bfloat162float(residual[idx]);
    out[idx] = __float2bfloat16_rn(y);
}

__global__ void hidden_sconv_state_tail_kernel(const __nv_bfloat16* __restrict__ x,
                                               __nv_bfloat16* __restrict__ conv_state,
                                               int T, int H) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= H) return;
    // T >= 16 >= 3, so last 3 tokens are always in x[T-3..T-1]
    conv_state[0 * H + c] = x[static_cast<size_t>(T - 3) * H + c];
    conv_state[1 * H + c] = x[static_cast<size_t>(T - 2) * H + c];
    conv_state[2 * H + c] = x[static_cast<size_t>(T - 1) * H + c];
}

// ============================================================================
// 4b. Rademacher-signed 128-point WHT & WHT-KV4 Lloyd-Max 4-bit codec
//     (shared single source of truth in ../../common/wht4.cuh)
// ============================================================================

// Q and R L2-clipping + optional global log-scaling tau + Rademacher-WHT128 rotation on global Q
// Grid: (T, NUM_HEADS=24), Block: 32 (1 warp, 4 Q dims per lane)
__global__ void qr_clip_kernel(const __nv_bfloat16* __restrict__ qkvr, int ld_qkvr,
                               const __nv_bfloat16* __restrict__ q_scale,
                               const __nv_bfloat16* __restrict__ r_scale,
                               __nv_bfloat16* __restrict__ q_out,
                               __nv_bfloat16* __restrict__ r_out,
                               bool has_tau, int start_pos_imm,
                               const int32_t* __restrict__ d_start_pos) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    int lane = threadIdx.x;  // 0..31
    int start_pos = d_start_pos ? *d_start_pos : start_pos_imm;

    float tau = has_tau ? compute_tau(start_pos + t) : 1.0f;

    // Q: 128 dims per head (4 dims per lane)
    const __nv_bfloat16* q_src = qkvr + static_cast<size_t>(t) * ld_qkvr + h * 128 + lane * 4;
    const __nv_bfloat16* qs_ptr = q_scale + h * 128 + lane * 4;
    float q0 = __bfloat162float(q_src[0]) * __bfloat162float(qs_ptr[0]);
    float q1 = __bfloat162float(q_src[1]) * __bfloat162float(qs_ptr[1]);
    float q2 = __bfloat162float(q_src[2]) * __bfloat162float(qs_ptr[2]);
    float q3 = __bfloat162float(q_src[3]) * __bfloat162float(qs_ptr[3]);

    float q_sq = warp_reduce_sum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
    float q_norm = (q_sq > 0.0f) ? (q_sq * rsqrt_approx(q_sq)) : 0.0f;
    float q_mult = fminf(InklingConfig::QK_CLIP / (q_norm + InklingConfig::CLIP_EPS), 1.0f);
    q0 *= q_mult; q1 *= q_mult; q2 *= q_mult; q3 *= q_mult;
    if (has_tau) {
        q0 = round_bf16_f32(q0) * tau;
        q1 = round_bf16_f32(q1) * tau;
        q2 = round_bf16_f32(q2) * tau;
        q3 = round_bf16_f32(q3) * tau;
        // Global layers store WHT-KV4 in the rotated basis, so rotate Q once here.
        wht128_rademacher_warp(q0, q1, q2, q3, lane);
    }
    __nv_bfloat16* q_dst = q_out + (static_cast<size_t>(t) * InklingConfig::NUM_HEADS + h) * 128 + lane * 4;
    q_dst[0] = __float2bfloat16_rn(q0);
    q_dst[1] = __float2bfloat16_rn(q1);
    q_dst[2] = __float2bfloat16_rn(q2);
    q_dst[3] = __float2bfloat16_rn(q3);

    // R: 16 dims per head (first 16 lanes)
    if (lane < 16) {
        const __nv_bfloat16* r_src = qkvr + static_cast<size_t>(t) * ld_qkvr + InklingConfig::Q_DIM + h * 16;
        float rv = __bfloat162float(r_src[lane]) * __bfloat162float(r_scale[h * 16 + lane]);
        float r_sq = rv * rv;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            r_sq += __shfl_xor_sync(0x0000FFFFu, r_sq, off);
        }
        float r_norm = (r_sq > 0.0f) ? (r_sq * rsqrt_approx(r_sq)) : 0.0f;
        float r_mult = fminf(InklingConfig::REL_CLIP / (r_norm + InklingConfig::CLIP_EPS), 1.0f);
        float r_res = rv * r_mult;
        if (has_tau) r_res = round_bf16_f32(r_res) * tau;
        r_out[(static_cast<size_t>(t) * InklingConfig::NUM_HEADS + h) * 16 + lane] = __float2bfloat16_rn(r_res);
    }
}

// Local SWA-1024 K/V short conv + K L2-clip / V RMSNorm + exact BF16 ring buffer store
// Grid: (NUM_KV_HEADS=8, 2 [0=K, 1=V]), Block: 128 (1 thread per head_dim d in 0..127)
__global__ void kv_sconv_store_local_bf16_kernel(
    const __nv_bfloat16* __restrict__ k_in, int ld_k,
    const __nv_bfloat16* __restrict__ v_in, int ld_v,
    const __nv_bfloat16* __restrict__ k_sconv_w,
    const __nv_bfloat16* __restrict__ v_sconv_w,
    __nv_bfloat16* __restrict__ kv_conv_state,  // [2, 3, 1024]
    __nv_bfloat16* __restrict__ kv_verify_hist, // optional [2, 11, 1024]
    __nv_bfloat16* __restrict__ k_cache_bf16,
    __nv_bfloat16* __restrict__ v_cache_bf16,
    int swa_cap,
    int T, int start_pos_imm,
    const int32_t* __restrict__ d_start_pos) {
    __shared__ float smem[32];
    int h = blockIdx.x;
    int is_v = blockIdx.y;
    int d = threadIdx.x;  // 0..127
    int c = h * 128 + d;
    int start_pos = d_start_pos ? *d_start_pos : start_pos_imm;

    const __nv_bfloat16* src_base = is_v ? v_in : k_in;
    int ld = is_v ? ld_v : ld_k;
    const __nv_bfloat16* w_ptr = is_v ? v_sconv_w : k_sconv_w;
    __nv_bfloat16* st = kv_conv_state + static_cast<size_t>(is_v) * 3 * 1024;
    __nv_bfloat16* vh = kv_verify_hist ? (kv_verify_hist + static_cast<size_t>(is_v) * 11 * 1024) : nullptr;
    __nv_bfloat16* dst_cache = is_v ? v_cache_bf16 : k_cache_bf16;

    float sw0 = __bfloat162float(w_ptr[c * 4 + 0]);
    float sw1 = __bfloat162float(w_ptr[c * 4 + 1]);
    float sw2 = __bfloat162float(w_ptr[c * 4 + 2]);
    float sw3 = __bfloat162float(w_ptr[c * 4 + 3]);
    float conv_scale = rsqrt_approx(5.0f);

    float h0 = (start_pos >= 3) ? __bfloat162float(st[0 * 1024 + c]) : 0.0f;
    float h1 = (start_pos >= 2) ? __bfloat162float(st[1 * 1024 + c]) : 0.0f;
    float h2 = (start_pos >= 1) ? __bfloat162float(st[2 * 1024 + c]) : 0.0f;

    if (vh) {
        vh[0 * 1024 + c] = __float2bfloat16_rn(h0);
        vh[1 * 1024 + c] = __float2bfloat16_rn(h1);
        vh[2 * 1024 + c] = __float2bfloat16_rn(h2);
    }

    for (int t = 0; t < T; ++t) {
        int pos = start_pos + t;
        __nv_bfloat16 cur_bf = src_base[static_cast<size_t>(t) * ld + c];
        float cur = __bfloat162float(cur_bf);
        if (vh) vh[(3 + t) * 1024 + c] = cur_bf;

        float acc = sw0 * h0 + sw1 * h1 + sw2 * h2 + sw3 * cur + cur;
        float y = round_bf16_f32(acc * conv_scale);
        float sum_sq = block_reduce_sum(y * y, smem);
        if (is_v) {
            y *= rsqrt_approx(sum_sq / 128.0f + InklingConfig::RMS_NORM_EPS);
        } else {
            float norm = (sum_sq > 0.0f) ? (sum_sq * rsqrt_approx(sum_sq)) : 0.0f;
            y *= fminf(InklingConfig::QK_CLIP / (norm + InklingConfig::CLIP_EPS), 1.0f);
        }

        int slot = pos % swa_cap;
        size_t kv_slot_off = (static_cast<size_t>(slot) * 8 + h) * 128 + d;
        dst_cache[kv_slot_off] = __float2bfloat16_rn(y);

        h0 = h1;
        h1 = h2;
        h2 = cur;
    }

    st[0 * 1024 + c] = __float2bfloat16_rn(h0);
    st[1 * 1024 + c] = __float2bfloat16_rn(h1);
    st[2 * 1024 + c] = __float2bfloat16_rn(h2);
}

// Parallel-over-T local SWA-1024 K/V short conv + norm/clip + BF16 store (T >= 16, no verify_hist)
// Grid: (NUM_KV_HEADS=8, 2 [K/V], T), Block: 128
__global__ void kv_sconv_store_local_bf16_parallel_kernel(
    const __nv_bfloat16* __restrict__ k_in, int ld_k,
    const __nv_bfloat16* __restrict__ v_in, int ld_v,
    const __nv_bfloat16* __restrict__ k_sconv_w,
    const __nv_bfloat16* __restrict__ v_sconv_w,
    const __nv_bfloat16* __restrict__ kv_conv_state,
    __nv_bfloat16* __restrict__ k_cache_bf16,
    __nv_bfloat16* __restrict__ v_cache_bf16,
    int swa_cap, int T, int start_pos_imm,
    const int32_t* __restrict__ d_start_pos) {
    __shared__ float smem[32];
    int h = blockIdx.x;
    int is_v = blockIdx.y;
    int t = blockIdx.z;
    int d = threadIdx.x;
    int c = h * 128 + d;
    if (t >= T) return;
    int start_pos = d_start_pos ? *d_start_pos : start_pos_imm;

    const __nv_bfloat16* src_base = is_v ? v_in : k_in;
    int ld = is_v ? ld_v : ld_k;
    const __nv_bfloat16* w_ptr = is_v ? v_sconv_w : k_sconv_w;
    const __nv_bfloat16* st = kv_conv_state + static_cast<size_t>(is_v) * 3 * 1024;
    __nv_bfloat16* dst_cache = is_v ? v_cache_bf16 : k_cache_bf16;

    auto tap = [&](int dt) -> float {
        int ti = t - dt;
        if (ti >= 0) return __bfloat162float(src_base[static_cast<size_t>(ti) * ld + c]);
        int st_idx = 3 + ti;
        return (start_pos + ti >= 0) ? __bfloat162float(st[static_cast<size_t>(st_idx) * 1024 + c]) : 0.0f;
    };

    float sw0 = __bfloat162float(w_ptr[c * 4 + 0]);
    float sw1 = __bfloat162float(w_ptr[c * 4 + 1]);
    float sw2 = __bfloat162float(w_ptr[c * 4 + 2]);
    float sw3 = __bfloat162float(w_ptr[c * 4 + 3]);
    float cur = tap(0);
    float acc = sw0 * tap(3) + sw1 * tap(2) + sw2 * tap(1) + sw3 * cur + cur;
    float y = round_bf16_f32(acc * rsqrt_approx(5.0f));
    float sum_sq = block_reduce_sum(y * y, smem);
    if (is_v) {
        y *= rsqrt_approx(sum_sq / 128.0f + InklingConfig::RMS_NORM_EPS);
    } else {
        float norm = (sum_sq > 0.0f) ? (sum_sq * rsqrt_approx(sum_sq)) : 0.0f;
        y *= fminf(InklingConfig::QK_CLIP / (norm + InklingConfig::CLIP_EPS), 1.0f);
    }
    int slot = (start_pos + t) % swa_cap;
    dst_cache[(static_cast<size_t>(slot) * 8 + h) * 128 + d] = __float2bfloat16_rn(y);
}

__global__ void kv_sconv_state_tail_kernel(
    const __nv_bfloat16* __restrict__ k_in, int ld_k,
    const __nv_bfloat16* __restrict__ v_in, int ld_v,
    __nv_bfloat16* __restrict__ kv_conv_state, int T) {
    int h = blockIdx.x;
    int is_v = blockIdx.y;
    int d = threadIdx.x;
    int c = h * 128 + d;
    const __nv_bfloat16* src = is_v ? v_in : k_in;
    int ld = is_v ? ld_v : ld_k;
    __nv_bfloat16* st = kv_conv_state + static_cast<size_t>(is_v) * 3 * 1024;
    st[0 * 1024 + c] = src[static_cast<size_t>(T - 3) * ld + c];
    st[1 * 1024 + c] = src[static_cast<size_t>(T - 2) * ld + c];
    st[2 * 1024 + c] = src[static_cast<size_t>(T - 1) * ld + c];
}

// Global NoPE K/V dynamic short conv + K L2-clip / V RMSNorm + Rademacher-WHT128 + WHT-KV4 store
// Grid: (NUM_KV_HEADS=8, 2 [0=K, 1=V]), Block: 32 (1 warp, 4 dims per lane)
__global__ void kv_sconv_store_global_wht4_kernel(
    const __nv_bfloat16* __restrict__ k_in, int ld_k,
    const __nv_bfloat16* __restrict__ v_in, int ld_v,
    const __nv_bfloat16* __restrict__ k_sconv_w,
    const __nv_bfloat16* __restrict__ v_sconv_w,
    const __nv_bfloat16* __restrict__ k_dyn,
    const __nv_bfloat16* __restrict__ v_dyn,
    __nv_bfloat16* __restrict__ kv_conv_state,  // [2, 3, 1024]
    __nv_bfloat16* __restrict__ kv_verify_hist, // optional [2, 11, 1024]
    uint8_t* __restrict__ k_cache_data,
    __half* __restrict__ k_cache_scale,
    uint8_t* __restrict__ v_cache_data,
    __half* __restrict__ v_cache_scale,
    const int32_t* __restrict__ page_table,
    int page_size,
    int T, int start_pos_imm,
    const int32_t* __restrict__ d_start_pos) {
    int h = blockIdx.x;
    int is_v = blockIdx.y;
    int lane = threadIdx.x;  // 0..31
    int c0 = h * 128 + lane * 4;
    int start_pos = d_start_pos ? *d_start_pos : start_pos_imm;

    const __nv_bfloat16* src_base = is_v ? v_in : k_in;
    int ld = is_v ? ld_v : ld_k;
    const __nv_bfloat16* w_ptr = is_v ? v_sconv_w : k_sconv_w;
    const __nv_bfloat16* dyn_ptr = is_v ? v_dyn : k_dyn;
    __nv_bfloat16* st = kv_conv_state + static_cast<size_t>(is_v) * 3 * 1024;
    __nv_bfloat16* vh = kv_verify_hist ? (kv_verify_hist + static_cast<size_t>(is_v) * 11 * 1024) : nullptr;
    uint8_t* dst_data = is_v ? v_cache_data : k_cache_data;
    __half* dst_scale = is_v ? v_cache_scale : k_cache_scale;

    float sw0[4], sw1[4], sw2[4], sw3[4];
    float h0[4], h1[4], h2[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int c = c0 + i;
        sw0[i] = __bfloat162float(w_ptr[0 * 1024 + c]);
        sw1[i] = __bfloat162float(w_ptr[1 * 1024 + c]);
        sw2[i] = __bfloat162float(w_ptr[2 * 1024 + c]);
        sw3[i] = __bfloat162float(w_ptr[3 * 1024 + c]);
        h0[i] = (start_pos >= 3) ? __bfloat162float(st[0 * 1024 + c]) : 0.0f;
        h1[i] = (start_pos >= 2) ? __bfloat162float(st[1 * 1024 + c]) : 0.0f;
        h2[i] = (start_pos >= 1) ? __bfloat162float(st[2 * 1024 + c]) : 0.0f;
        if (vh) {
            vh[0 * 1024 + c] = __float2bfloat16_rn(h0[i]);
            vh[1 * 1024 + c] = __float2bfloat16_rn(h1[i]);
            vh[2 * 1024 + c] = __float2bfloat16_rn(h2[i]);
        }
    }
    const float conv_scale = rsqrt_approx(9.0f);

    for (int t = 0; t < T; ++t) {
        int pos = start_pos + t;
        const __nv_bfloat16* dp = dyn_ptr + static_cast<size_t>(t) * 32 + h * 4;
        float d0 = __bfloat162float(dp[0]);
        float d1 = __bfloat162float(dp[1]);
        float d2 = __bfloat162float(dp[2]);
        float d3 = __bfloat162float(dp[3]);

        float cur[4], y[4];
        float sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int c = c0 + i;
            __nv_bfloat16 cur_bf = src_base[static_cast<size_t>(t) * ld + c];
            cur[i] = __bfloat162float(cur_bf);
            if (vh) vh[(3 + t) * 1024 + c] = cur_bf;
            float acc = (sw0[i] + d0) * cur[i] + (sw1[i] + d1) * h2[i] +
                        (sw2[i] + d2) * h1[i] + (sw3[i] + d3) * h0[i] + cur[i];
            y[i] = round_bf16_f32(acc * conv_scale);
            sq += y[i] * y[i];
        }

        float sum_sq = warp_reduce_sum(sq);
        float mult;
        if (is_v) {
            mult = rsqrt_approx(sum_sq / 128.0f + InklingConfig::RMS_NORM_EPS);
        } else {
            float norm = (sum_sq > 0.0f) ? (sum_sq * rsqrt_approx(sum_sq)) : 0.0f;
            mult = fminf(InklingConfig::QK_CLIP / (norm + InklingConfig::CLIP_EPS), 1.0f);
        }
        float post_sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            y[i] *= mult;
            post_sq += y[i] * y[i];
        }
        // Orthonormal WHT preserves L2 norm, so RMS of T(y) == RMS of y.
        float rms = sqrtf(warp_reduce_sum(post_sq) * (1.0f / 128.0f));
        __half scale_h = __float2half_rn(rms);
        float scale_q = __half2float(scale_h);
        float inv_scale = (scale_q > 0.0f) ? (1.0f / scale_q) : 0.0f;

        wht128_rademacher_warp(y[0], y[1], y[2], y[3], lane);
        uint16_t packed = pack_wht4_4(y[0], y[1], y[2], y[3], inv_scale);

        int pg = page_table[pos / page_size];
        int pg_off = pos % page_size;
        size_t vec_idx = (static_cast<size_t>(pg) * page_size + pg_off) * 8 + h;
        *reinterpret_cast<uint16_t*>(dst_data + vec_idx * 64 + lane * 2) = packed;
        if (lane == 0) {
            dst_scale[vec_idx] = scale_h;
        }

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            h0[i] = h1[i];
            h1[i] = h2[i];
            h2[i] = cur[i];
        }
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int c = c0 + i;
        st[0 * 1024 + c] = __float2bfloat16_rn(h0[i]);
        st[1 * 1024 + c] = __float2bfloat16_rn(h1[i]);
        st[2 * 1024 + c] = __float2bfloat16_rn(h2[i]);
    }
}

// Parallel-over-T global NoPE K/V dynamic short conv + WHT-KV4 store (T >= 16, no verify_hist)
// Grid: (NUM_KV_HEADS=8, 2 [K/V], T), Block: 32
__global__ void kv_sconv_store_global_wht4_parallel_kernel(
    const __nv_bfloat16* __restrict__ k_in, int ld_k,
    const __nv_bfloat16* __restrict__ v_in, int ld_v,
    const __nv_bfloat16* __restrict__ k_sconv_w,
    const __nv_bfloat16* __restrict__ v_sconv_w,
    const __nv_bfloat16* __restrict__ k_dyn,
    const __nv_bfloat16* __restrict__ v_dyn,
    const __nv_bfloat16* __restrict__ kv_conv_state,
    uint8_t* __restrict__ k_cache_data,
    __half* __restrict__ k_cache_scale,
    uint8_t* __restrict__ v_cache_data,
    __half* __restrict__ v_cache_scale,
    const int32_t* __restrict__ page_table,
    int page_size, int T, int start_pos_imm,
    const int32_t* __restrict__ d_start_pos) {
    int h = blockIdx.x;
    int is_v = blockIdx.y;
    int t = blockIdx.z;
    int lane = threadIdx.x;
    if (t >= T) return;
    int c0 = h * 128 + lane * 4;
    int start_pos = d_start_pos ? *d_start_pos : start_pos_imm;

    const __nv_bfloat16* src_base = is_v ? v_in : k_in;
    int ld = is_v ? ld_v : ld_k;
    const __nv_bfloat16* w_ptr = is_v ? v_sconv_w : k_sconv_w;
    const __nv_bfloat16* dyn_ptr = is_v ? v_dyn : k_dyn;
    const __nv_bfloat16* st = kv_conv_state + static_cast<size_t>(is_v) * 3 * 1024;
    uint8_t* dst_data = is_v ? v_cache_data : k_cache_data;
    __half* dst_scale = is_v ? v_cache_scale : k_cache_scale;

    const __nv_bfloat16* dp = dyn_ptr + static_cast<size_t>(t) * 32 + h * 4;
    float d0 = __bfloat162float(dp[0]);
    float d1 = __bfloat162float(dp[1]);
    float d2 = __bfloat162float(dp[2]);
    float d3 = __bfloat162float(dp[3]);
    const float conv_scale = rsqrt_approx(9.0f);

    float y[4];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int c = c0 + i;
        auto tap = [&](int dt) -> float {
            int ti = t - dt;
            if (ti >= 0) return __bfloat162float(src_base[static_cast<size_t>(ti) * ld + c]);
            int st_idx = 3 + ti;
            return (start_pos + ti >= 0) ? __bfloat162float(st[static_cast<size_t>(st_idx) * 1024 + c]) : 0.0f;
        };
        float cur = tap(0);
        float acc = (__bfloat162float(w_ptr[0 * 1024 + c]) + d0) * cur +
                    (__bfloat162float(w_ptr[1 * 1024 + c]) + d1) * tap(1) +
                    (__bfloat162float(w_ptr[2 * 1024 + c]) + d2) * tap(2) +
                    (__bfloat162float(w_ptr[3 * 1024 + c]) + d3) * tap(3) + cur;
        y[i] = round_bf16_f32(acc * conv_scale);
        sq += y[i] * y[i];
    }

    float sum_sq = warp_reduce_sum(sq);
    float mult;
    if (is_v) {
        mult = rsqrt_approx(sum_sq / 128.0f + InklingConfig::RMS_NORM_EPS);
    } else {
        float norm = (sum_sq > 0.0f) ? (sum_sq * rsqrt_approx(sum_sq)) : 0.0f;
        mult = fminf(InklingConfig::QK_CLIP / (norm + InklingConfig::CLIP_EPS), 1.0f);
    }
    float post_sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        y[i] *= mult;
        post_sq += y[i] * y[i];
    }
    float rms = sqrtf(warp_reduce_sum(post_sq) * (1.0f / 128.0f));
    __half scale_h = __float2half_rn(rms);
    float scale_q = __half2float(scale_h);
    float inv_scale = (scale_q > 0.0f) ? (1.0f / scale_q) : 0.0f;

    wht128_rademacher_warp(y[0], y[1], y[2], y[3], lane);
    uint16_t packed = pack_wht4_4(y[0], y[1], y[2], y[3], inv_scale);

    int pos = start_pos + t;
    int pg = page_table[pos / page_size];
    int pg_off = pos % page_size;
    size_t vec_idx = (static_cast<size_t>(pg) * page_size + pg_off) * 8 + h;
    *reinterpret_cast<uint16_t*>(dst_data + vec_idx * 64 + lane * 2) = packed;
    if (lane == 0) dst_scale[vec_idx] = scale_h;
}

// ============================================================================
// 5. Relative-bias GQA-3 Attention (Local BF16 / Global WHT-KV4) + Gate/Sink
// ============================================================================

// GQA-3-in-one-warp online FlashAttention: 1 warp processes ALL 3 Q heads of one (t, kv_h)
// simultaneously, cutting K/V memory reads by 3.0x!
template <bool IS_LOCAL>
__global__ void rel_attention_warp_kernel(
    const __nv_bfloat16* __restrict__ q,
    const void* __restrict__ k_cache_raw,
    const __half* __restrict__ k_scale_ptr,
    const void* __restrict__ v_cache_raw,
    const __half* __restrict__ v_scale_ptr,
    const __nv_bfloat16* __restrict__ rel_bias,  // [T, 24, 1024]
    const __nv_bfloat16* __restrict__ gate, int ld_gate,
    const __nv_bfloat16* __restrict__ sink, int ld_sink,
    const int32_t* __restrict__ page_table,
    int page_size, int swa_cap,
    int T, int start_pos_imm,
    const int32_t* __restrict__ d_start_pos,
    __nv_bfloat16* __restrict__ out) {
    constexpr int G = InklingConfig::GQA_GROUP;  // 3
    int warp_id = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    int total_warps = T * InklingConfig::NUM_KV_HEADS;
    if (warp_id >= total_warps) return;

    int t = warp_id / InklingConfig::NUM_KV_HEADS;
    int kv_h = warp_id % InklingConfig::NUM_KV_HEADS;
    int h0 = kv_h * G;
    int lane = threadIdx.x & 31;
    int start_pos = d_start_pos ? *d_start_pos : start_pos_imm;
    int pos = start_pos + t;
    const float qk_scale = rsqrt_approx(128.0f);
    const float wht4_lut_reg = IS_LOCAL ? 0.0f : wht4_load_lut_reg(lane);

    float qv[G][4];
    const __nv_bfloat16* rb_ptr[G];
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        const __nv_bfloat16* qp = q + (static_cast<size_t>(t) * InklingConfig::NUM_HEADS + h0 + g) * 128;
        #pragma unroll
        for (int i = 0; i < 4; ++i) qv[g][i] = __bfloat162float(qp[lane * 4 + i]);
        rb_ptr[g] = rel_bias + (static_cast<size_t>(t) * InklingConfig::NUM_HEADS + h0 + g) * 1024;
    }

    int k_lo = IS_LOCAL ? max(0, pos - (InklingConfig::SLIDING_WINDOW - 1)) : 0;
    int k_hi = pos;

    float m_i[G] = {-INFINITY, -INFINITY, -INFINITY};
    float l_i[G] = {0.0f, 0.0f, 0.0f};
    float acc[G][4] = {};

    for (int kp = k_lo; kp <= k_hi; ++kp) {
        float kf0, kf1, kf2, kf3;
        float vf0, vf1, vf2, vf3;
        float ks = qk_scale;
        float vs = 1.0f;
        if constexpr (IS_LOCAL) {
            const __nv_bfloat16* k_bf16 = static_cast<const __nv_bfloat16*>(k_cache_raw);
            const __nv_bfloat16* v_bf16 = static_cast<const __nv_bfloat16*>(v_cache_raw);
            size_t kv_base = (static_cast<size_t>(kp % swa_cap) * 8 + kv_h) * 128 + lane * 4;
            const __nv_bfloat16* kp_ptr = k_bf16 + kv_base;
            const __nv_bfloat16* vp_ptr = v_bf16 + kv_base;
            kf0 = __bfloat162float(kp_ptr[0]);
            kf1 = __bfloat162float(kp_ptr[1]);
            kf2 = __bfloat162float(kp_ptr[2]);
            kf3 = __bfloat162float(kp_ptr[3]);
            vf0 = __bfloat162float(vp_ptr[0]);
            vf1 = __bfloat162float(vp_ptr[1]);
            vf2 = __bfloat162float(vp_ptr[2]);
            vf3 = __bfloat162float(vp_ptr[3]);
        } else {
            const uint8_t* k_data = static_cast<const uint8_t*>(k_cache_raw);
            const uint8_t* v_data = static_cast<const uint8_t*>(v_cache_raw);
            int pg = page_table[kp / page_size];
            size_t vec_idx = (static_cast<size_t>(pg) * page_size + (kp % page_size)) * 8 + kv_h;
            uint16_t kp16 = *reinterpret_cast<const uint16_t*>(k_data + vec_idx * 64 + lane * 2);
            uint16_t vp16 = *reinterpret_cast<const uint16_t*>(v_data + vec_idx * 64 + lane * 2);
            ks = __half2float(k_scale_ptr[vec_idx]) * qk_scale;
            vs = __half2float(v_scale_ptr[vec_idx]);
            kf0 = wht4_dequant_nibble(wht4_lut_reg, kp16);
            kf1 = wht4_dequant_nibble(wht4_lut_reg, kp16 >>  4);
            kf2 = wht4_dequant_nibble(wht4_lut_reg, kp16 >>  8);
            kf3 = wht4_dequant_nibble(wht4_lut_reg, kp16 >> 12);
            vf0 = wht4_dequant_nibble(wht4_lut_reg, vp16);
            vf1 = wht4_dequant_nibble(wht4_lut_reg, vp16 >>  4);
            vf2 = wht4_dequant_nibble(wht4_lut_reg, vp16 >>  8);
            vf3 = wht4_dequant_nibble(wht4_lut_reg, vp16 >> 12);
        }

        int dist = pos - kp;
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            float dot = qv[g][0] * kf0 + qv[g][1] * kf1 + qv[g][2] * kf2 + qv[g][3] * kf3;
            dot = warp_reduce_sum(dot) * ks;
            if (dist < InklingConfig::REL_EXTENT) {
                dot += __bfloat162float(rb_ptr[g][dist]);
            }
            float m_new = fmaxf(m_i[g], dot);
            float alpha = (m_i[g] == -INFINITY) ? 0.0f : expf(m_i[g] - m_new);
            float p = expf(dot - m_new);
            l_i[g] = l_i[g] * alpha + p;
            m_i[g] = m_new;
            float pv = p * vs;
            acc[g][0] = acc[g][0] * alpha + pv * vf0;
            acc[g][1] = acc[g][1] * alpha + pv * vf1;
            acc[g][2] = acc[g][2] * alpha + pv * vf2;
            acc[g][3] = acc[g][3] * alpha + pv * vf3;
        }
    }

    #pragma unroll
    for (int g = 0; g < G; ++g) {
        int h = h0 + g;
        float inv_l = (l_i[g] > 0.0f) ? (1.0f / l_i[g]) : 0.0f;
        float lse = (l_i[g] > 0.0f) ? (m_i[g] + logf(l_i[g])) : -INFINITY;
        float o0 = acc[g][0] * inv_l;
        float o1 = acc[g][1] * inv_l;
        float o2 = acc[g][2] * inv_l;
        float o3 = acc[g][3] * inv_l;
        if constexpr (!IS_LOCAL) {
            wht128_rademacher_warp(o0, o1, o2, o3, lane);
        }
        float sink_val = __bfloat162float(sink[static_cast<size_t>(t) * ld_sink + h]);
        float sink_gate = sigmoid_f32(lse - sink_val);
        const __nv_bfloat16* g_ptr = gate + static_cast<size_t>(t) * ld_gate + h * 128 + lane * 4;
        __nv_bfloat16* o_ptr = out + static_cast<size_t>(t) * InklingConfig::Q_DIM + h * 128 + lane * 4;
        o_ptr[0] = __float2bfloat16_rn(o0 * sigmoid_f32(__bfloat162float(g_ptr[0])) * sink_gate);
        o_ptr[1] = __float2bfloat16_rn(o1 * sigmoid_f32(__bfloat162float(g_ptr[1])) * sink_gate);
        o_ptr[2] = __float2bfloat16_rn(o2 * sigmoid_f32(__bfloat162float(g_ptr[2])) * sink_gate);
        o_ptr[3] = __float2bfloat16_rn(o3 * sigmoid_f32(__bfloat162float(g_ptr[3])) * sink_gate);
    }
}

// SM86 Tensor Core FlashAttention-2 prefill (T >= 16):
// Grid: ((T + 63) / 64, NUM_HEADS=24), Block: 128 (4 warps x 16 query rows = BQ=64).
// Uses mma.sync.aligned.m16n8k16 for both S = Q @ K^T and O += P @ V directly in registers
// (zero smem traffic for S/P, zero register spills, 35.5 KB static smem).
template <bool IS_LOCAL>
__global__ void rel_attention_prefill_mma_kernel(
    const __nv_bfloat16* __restrict__ q,
    const void* __restrict__ k_cache_raw,
    const __half* __restrict__ k_scale_ptr,
    const void* __restrict__ v_cache_raw,
    const __half* __restrict__ v_scale_ptr,
    const __nv_bfloat16* __restrict__ rel_bias,  // [T, 24, 1024]
    const __nv_bfloat16* __restrict__ gate, int ld_gate,
    const __nv_bfloat16* __restrict__ sink, int ld_sink,
    const int32_t* __restrict__ page_table,
    int page_size, int swa_cap,
    int T, int start_pos,
    __nv_bfloat16* __restrict__ out) {
    constexpr int BQ = 64;
    constexpr int BKV = 32;
    constexpr int D = 128;
    constexpr int QK_STRIDE = D + 8;     // 136 bf16 (bank-conflict-free)
    constexpr int VT_STRIDE = BKV + 8;   // 40 bf16 (transposed V[128, 32])

    union SharedBuf {
        struct {
            __nv_bfloat16 smQ[BQ * QK_STRIDE];    // 17,408 B
            __nv_bfloat16 smK[BKV * QK_STRIDE];   //  8,704 B
            __nv_bfloat16 smVT[D * VT_STRIDE];    // 10,240 B
        } qkv;
        float smO[BQ * D];                        // 32,768 B (reused for global epilogue WHT)
    };
    __shared__ SharedBuf smem;
    __nv_bfloat16* smQ  = smem.qkv.smQ;
    __nv_bfloat16* smK  = smem.qkv.smK;
    __nv_bfloat16* smVT = smem.qkv.smVT;

    int q_base = blockIdx.x * BQ;
    int h = blockIdx.y;
    int kv_h = h / InklingConfig::GQA_GROUP;
    int tid = threadIdx.x;
    int warp = tid >> 5;       // 0..3
    int lane = tid & 31;       // 0..31
    int group = lane >> 2;     // 0..7
    int tid4 = lane & 3;       // 0..3

    // Load Q[BQ, 128] once: 128 threads x 8 iterations of uint4 (8 bf16 each) = 64 * 128
    #pragma unroll
    for (int iter = 0; iter < 8; ++iter) {
        int idx = tid + iter * 128;   // 0..1023
        int r = idx >> 4;             // 0..63
        int c8 = (idx & 15) << 3;     // 0, 8, ..., 120
        uint4 vq = make_uint4(0, 0, 0, 0);
        if (q_base + r < T) {
            vq = *reinterpret_cast<const uint4*>(
                q + (static_cast<size_t>(q_base + r) * InklingConfig::NUM_HEADS + h) * D + c8);
        }
        *reinterpret_cast<uint4*>(smQ + r * QK_STRIDE + c8) = vq;
    }
    __syncthreads();

    int r0 = warp * 16 + group;
    int r1 = r0 + 8;
    int t0 = q_base + r0;
    int t1 = q_base + r1;
    int pos0 = start_pos + t0;
    int pos1 = start_pos + t1;
    bool act0 = (t0 < T);
    bool act1 = (t1 < T);
    int my_lo0 = IS_LOCAL ? max(0, pos0 - (InklingConfig::SLIDING_WINDOW - 1)) : 0;
    int my_lo1 = IS_LOCAL ? max(0, pos1 - (InklingConfig::SLIDING_WINDOW - 1)) : 0;

    const __nv_bfloat16* rb0 = act0
        ? (rel_bias + (static_cast<size_t>(t0) * InklingConfig::NUM_HEADS + h) * 1024)
        : nullptr;
    const __nv_bfloat16* rb1 = act1
        ? (rel_bias + (static_cast<size_t>(t1) * InklingConfig::NUM_HEADS + h) * 1024)
        : nullptr;

    int pos_lo = start_pos + q_base;
    int pos_hi = start_pos + min(T - 1, q_base + BQ - 1);
    int k_lo = IS_LOCAL ? max(0, pos_lo - (InklingConfig::SLIDING_WINDOW - 1)) : 0;
    int k_hi = pos_hi;

    const float qk_scale = rsqrt_approx(128.0f);

    float m_i0 = -INFINITY, m_i1 = -INFINITY;
    float l_i0 = 0.0f, l_i1 = 0.0f;
    float acc[16][4];
    #pragma unroll
    for (int nj = 0; nj < 16; ++nj) {
        acc[nj][0] = 0.0f;
        acc[nj][1] = 0.0f;
        acc[nj][2] = 0.0f;
        acc[nj][3] = 0.0f;
    }

    // Cooperative K/V loader: 128 threads = 32 KV rows x 4 segments (32 dims/thread)
    int ld_row = tid >> 2;          // 0..31
    int ld_d0 = (tid & 3) << 5;     // 0, 32, 64, 96
    const float wht4_lut_reg = IS_LOCAL ? 0.0f : wht4_load_lut_reg(tid & 31);

    for (int kp_base = k_lo; kp_base <= k_hi; kp_base += BKV) {
        int tile_len = min(BKV, k_hi - kp_base + 1);
        __nv_bfloat16* smK_dst = smK + ld_row * QK_STRIDE + ld_d0;
        if constexpr (IS_LOCAL) {
            if (ld_row < tile_len) {
                int kp = kp_base + ld_row;
                const __nv_bfloat16* k_bf16 = static_cast<const __nv_bfloat16*>(k_cache_raw);
                const __nv_bfloat16* v_bf16 = static_cast<const __nv_bfloat16*>(v_cache_raw);
                size_t kv_base = (static_cast<size_t>(kp % swa_cap) * 8 + kv_h) * D + ld_d0;
                const uint4* kp16 = reinterpret_cast<const uint4*>(k_bf16 + kv_base);
                const __nv_bfloat16* vp = v_bf16 + kv_base;
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    *reinterpret_cast<uint4*>(smK_dst + u * 8) = kp16[u];
                }
                #pragma unroll
                for (int u = 0; u < 32; ++u) {
                    smVT[(ld_d0 + u) * VT_STRIDE + ld_row] = vp[u];
                }
            } else {
                const __nv_bfloat16 zero_bf = __float2bfloat16_rn(0.0f);
                #pragma unroll
                for (int u = 0; u < 32; ++u) {
                    smK_dst[u] = zero_bf;
                    smVT[(ld_d0 + u) * VT_STRIDE + ld_row] = zero_bf;
                }
            }
        } else {
            uint4 k16 = make_uint4(0, 0, 0, 0);
            uint4 v16 = make_uint4(0, 0, 0, 0);
            float ks = 0.0f;
            float vs = 0.0f;
            if (ld_row < tile_len) {
                int kp = kp_base + ld_row;
                const uint8_t* k_data = static_cast<const uint8_t*>(k_cache_raw);
                const uint8_t* v_data = static_cast<const uint8_t*>(v_cache_raw);
                int pg = page_table[kp / page_size];
                size_t vec_idx = (static_cast<size_t>(pg) * page_size + (kp % page_size)) * 8 + kv_h;
                ks = __half2float(k_scale_ptr[vec_idx]);
                vs = __half2float(v_scale_ptr[vec_idx]);
                k16 = *reinterpret_cast<const uint4*>(k_data + vec_idx * 64 + (ld_d0 >> 1));
                v16 = *reinterpret_cast<const uint4*>(v_data + vec_idx * 64 + (ld_d0 >> 1));
            }
            uint32_t kw[4] = {k16.x, k16.y, k16.z, k16.w};
            uint32_t vw[4] = {v16.x, v16.y, v16.z, v16.w};
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                uint32_t kword = kw[u];
                uint32_t vword = vw[u];
                int d_base = ld_d0 + u * 8;
                #pragma unroll
                for (int n = 0; n < 8; ++n) {
                    float kf = wht4_dequant_nibble(wht4_lut_reg, kword >> (n * 4));
                    float vf = wht4_dequant_nibble(wht4_lut_reg, vword >> (n * 4));
                    smK_dst[u * 8 + n] = __float2bfloat16_rn(kf * ks);
                    smVT[(d_base + n) * VT_STRIDE + ld_row] = __float2bfloat16_rn(vf * vs);
                }
            }
        }
        __syncthreads();

        // 1. S[16, 32] = Q[16, 128] @ K[32, 128]^T using 8 K-steps x 4 N-tiles of m16n8k16
        float s[4][4] = {};
        #pragma unroll
        for (int kk = 0; kk < D; kk += 16) {
            int c0 = kk + tid4 * 2;
            int c1 = c0 + 8;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(smQ + r0 * QK_STRIDE + c0);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(smQ + r1 * QK_STRIDE + c0);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(smQ + r0 * QK_STRIDE + c1);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(smQ + r1 * QK_STRIDE + c1);

            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int kr = j * 8 + group;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(smK + kr * QK_STRIDE + c0);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(smK + kr * QK_STRIDE + c1);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                    : "+f"(s[j][0]), "+f"(s[j][1]), "+f"(s[j][2]), "+f"(s[j][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }

        // 2. Scale, add relative bias, causal/SWA mask, online softmax in registers
        float m_tile0 = -INFINITY;
        float m_tile1 = -INFINITY;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int j_col0 = j * 8 + tid4 * 2;
            int kp0 = kp_base + j_col0;
            int kp1 = kp0 + 1;

            if (act0 && j_col0 < tile_len && kp0 >= my_lo0 && kp0 <= pos0) {
                float v = s[j][0] * qk_scale;
                int dist = pos0 - kp0;
                if (dist < InklingConfig::REL_EXTENT) v += __bfloat162float(rb0[dist]);
                s[j][0] = v;
                m_tile0 = fmaxf(m_tile0, v);
            } else {
                s[j][0] = -INFINITY;
            }
            if (act0 && (j_col0 + 1) < tile_len && kp1 >= my_lo0 && kp1 <= pos0) {
                float v = s[j][1] * qk_scale;
                int dist = pos0 - kp1;
                if (dist < InklingConfig::REL_EXTENT) v += __bfloat162float(rb0[dist]);
                s[j][1] = v;
                m_tile0 = fmaxf(m_tile0, v);
            } else {
                s[j][1] = -INFINITY;
            }

            if (act1 && j_col0 < tile_len && kp0 >= my_lo1 && kp0 <= pos1) {
                float v = s[j][2] * qk_scale;
                int dist = pos1 - kp0;
                if (dist < InklingConfig::REL_EXTENT) v += __bfloat162float(rb1[dist]);
                s[j][2] = v;
                m_tile1 = fmaxf(m_tile1, v);
            } else {
                s[j][2] = -INFINITY;
            }
            if (act1 && (j_col0 + 1) < tile_len && kp1 >= my_lo1 && kp1 <= pos1) {
                float v = s[j][3] * qk_scale;
                int dist = pos1 - kp1;
                if (dist < InklingConfig::REL_EXTENT) v += __bfloat162float(rb1[dist]);
                s[j][3] = v;
                m_tile1 = fmaxf(m_tile1, v);
            } else {
                s[j][3] = -INFINITY;
            }
        }

        // Reduce row max across 4 threads in same group (tid4 = 0..3)
        m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xFFFFFFFFu, m_tile0, 1));
        m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xFFFFFFFFu, m_tile0, 2));
        m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xFFFFFFFFu, m_tile1, 1));
        m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xFFFFFFFFu, m_tile1, 2));

        float p[4][4];
        float l_tile0 = 0.0f;
        float alpha0 = 1.0f;
        float m_new0 = m_i0;
        if (m_tile0 > -INFINITY) {
            m_new0 = fmaxf(m_i0, m_tile0);
            alpha0 = (m_i0 == -INFINITY) ? 0.0f : expf(m_i0 - m_new0);
            #pragma unroll
            for (int nj = 0; nj < 16; ++nj) {
                acc[nj][0] *= alpha0;
                acc[nj][1] *= alpha0;
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float p0 = (s[j][0] > -INFINITY) ? expf(s[j][0] - m_new0) : 0.0f;
                float p1 = (s[j][1] > -INFINITY) ? expf(s[j][1] - m_new0) : 0.0f;
                p[j][0] = p0;
                p[j][1] = p1;
                l_tile0 += p0 + p1;
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) { p[j][0] = 0.0f; p[j][1] = 0.0f; }
        }
        l_tile0 += __shfl_xor_sync(0xFFFFFFFFu, l_tile0, 1);
        l_tile0 += __shfl_xor_sync(0xFFFFFFFFu, l_tile0, 2);
        if (m_tile0 > -INFINITY) {
            l_i0 = l_i0 * alpha0 + l_tile0;
            m_i0 = m_new0;
        }

        float l_tile1 = 0.0f;
        float alpha1 = 1.0f;
        float m_new1 = m_i1;
        if (m_tile1 > -INFINITY) {
            m_new1 = fmaxf(m_i1, m_tile1);
            alpha1 = (m_i1 == -INFINITY) ? 0.0f : expf(m_i1 - m_new1);
            #pragma unroll
            for (int nj = 0; nj < 16; ++nj) {
                acc[nj][2] *= alpha1;
                acc[nj][3] *= alpha1;
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float p2 = (s[j][2] > -INFINITY) ? expf(s[j][2] - m_new1) : 0.0f;
                float p3 = (s[j][3] > -INFINITY) ? expf(s[j][3] - m_new1) : 0.0f;
                p[j][2] = p2;
                p[j][3] = p3;
                l_tile1 += p2 + p3;
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) { p[j][2] = 0.0f; p[j][3] = 0.0f; }
        }
        l_tile1 += __shfl_xor_sync(0xFFFFFFFFu, l_tile1, 1);
        l_tile1 += __shfl_xor_sync(0xFFFFFFFFu, l_tile1, 2);
        if (m_tile1 > -INFINITY) {
            l_i1 = l_i1 * alpha1 + l_tile1;
            m_i1 = m_new1;
        }

        // 3. O[16, 128] += P[16, 32] @ V[32, 128] directly from register P fragments!
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int j0 = ks * 2;
            int j1 = j0 + 1;
            __nv_bfloat162 pa0 = __halves2bfloat162(__float2bfloat16_rn(p[j0][0]), __float2bfloat16_rn(p[j0][1]));
            __nv_bfloat162 pa1 = __halves2bfloat162(__float2bfloat16_rn(p[j0][2]), __float2bfloat16_rn(p[j0][3]));
            __nv_bfloat162 pa2 = __halves2bfloat162(__float2bfloat16_rn(p[j1][0]), __float2bfloat16_rn(p[j1][1]));
            __nv_bfloat162 pa3 = __halves2bfloat162(__float2bfloat16_rn(p[j1][2]), __float2bfloat16_rn(p[j1][3]));
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&pa0);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&pa1);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&pa2);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&pa3);

            int vc0 = ks * 16 + tid4 * 2;
            int vc1 = vc0 + 8;
            #pragma unroll
            for (int nj = 0; nj < 16; ++nj) {
                int vr = nj * 8 + group;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(smVT + vr * VT_STRIDE + vc0);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(smVT + vr * VT_STRIDE + vc1);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                    : "+f"(acc[nj][0]), "+f"(acc[nj][1]), "+f"(acc[nj][2]), "+f"(acc[nj][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
        __syncthreads();
    }

    // 4. Epilogue: normalize, optional inverse WHT (global), apply sink gate & output gate, store BF16
    if constexpr (IS_LOCAL) {
        if (act0) {
            float inv_l = (l_i0 > 0.0f) ? (1.0f / l_i0) : 0.0f;
            float lse = (l_i0 > 0.0f) ? (m_i0 + logf(l_i0)) : -INFINITY;
            float sink_val = __bfloat162float(sink[static_cast<size_t>(t0) * ld_sink + h]);
            float sink_gate = sigmoid_f32(lse - sink_val);
            const __nv_bfloat16* g_ptr = gate + static_cast<size_t>(t0) * ld_gate + h * D;
            __nv_bfloat16* o_ptr = out + static_cast<size_t>(t0) * InklingConfig::Q_DIM + h * D;
            #pragma unroll
            for (int nj = 0; nj < 16; ++nj) {
                int c0 = nj * 8 + tid4 * 2;
                float gv0 = sigmoid_f32(__bfloat162float(g_ptr[c0]));
                float gv1 = sigmoid_f32(__bfloat162float(g_ptr[c0 + 1]));
                o_ptr[c0]     = __float2bfloat16_rn((acc[nj][0] * inv_l) * gv0 * sink_gate);
                o_ptr[c0 + 1] = __float2bfloat16_rn((acc[nj][1] * inv_l) * gv1 * sink_gate);
            }
        }
        if (act1) {
            float inv_l = (l_i1 > 0.0f) ? (1.0f / l_i1) : 0.0f;
            float lse = (l_i1 > 0.0f) ? (m_i1 + logf(l_i1)) : -INFINITY;
            float sink_val = __bfloat162float(sink[static_cast<size_t>(t1) * ld_sink + h]);
            float sink_gate = sigmoid_f32(lse - sink_val);
            const __nv_bfloat16* g_ptr = gate + static_cast<size_t>(t1) * ld_gate + h * D;
            __nv_bfloat16* o_ptr = out + static_cast<size_t>(t1) * InklingConfig::Q_DIM + h * D;
            #pragma unroll
            for (int nj = 0; nj < 16; ++nj) {
                int c0 = nj * 8 + tid4 * 2;
                float gv0 = sigmoid_f32(__bfloat162float(g_ptr[c0]));
                float gv1 = sigmoid_f32(__bfloat162float(g_ptr[c0 + 1]));
                o_ptr[c0]     = __float2bfloat16_rn((acc[nj][2] * inv_l) * gv0 * sink_gate);
                o_ptr[c0 + 1] = __float2bfloat16_rn((acc[nj][3] * inv_l) * gv1 * sink_gate);
            }
        }
    } else {
        // Reuse smem.smO[64, 128] to transpose warp's 16 MMA rows into 4-per-lane layout for inverse WHT.
        __shared__ float sm_lse[BQ];
        if (act0) {
            float inv_l = (l_i0 > 0.0f) ? (1.0f / l_i0) : 0.0f;
            if (tid4 == 0) sm_lse[r0] = (l_i0 > 0.0f) ? (m_i0 + logf(l_i0)) : -INFINITY;
            #pragma unroll
            for (int nj = 0; nj < 16; ++nj) {
                int c0 = nj * 8 + tid4 * 2;
                smem.smO[r0 * D + c0]     = acc[nj][0] * inv_l;
                smem.smO[r0 * D + c0 + 1] = acc[nj][1] * inv_l;
            }
        }
        if (act1) {
            float inv_l = (l_i1 > 0.0f) ? (1.0f / l_i1) : 0.0f;
            if (tid4 == 0) sm_lse[r1] = (l_i1 > 0.0f) ? (m_i1 + logf(l_i1)) : -INFINITY;
            #pragma unroll
            for (int nj = 0; nj < 16; ++nj) {
                int c0 = nj * 8 + tid4 * 2;
                smem.smO[r1 * D + c0]     = acc[nj][2] * inv_l;
                smem.smO[r1 * D + c0 + 1] = acc[nj][3] * inv_l;
            }
        }
        __syncwarp();

        for (int dr = 0; dr < 16; ++dr) {
            int r = warp * 16 + dr;
            int tr = q_base + r;
            if (tr >= T) break;
            float o0 = smem.smO[r * D + lane * 4 + 0];
            float o1 = smem.smO[r * D + lane * 4 + 1];
            float o2 = smem.smO[r * D + lane * 4 + 2];
            float o3 = smem.smO[r * D + lane * 4 + 3];
            wht128_rademacher_warp(o0, o1, o2, o3, lane);
            float sink_val = __bfloat162float(sink[static_cast<size_t>(tr) * ld_sink + h]);
            float sink_gate = sigmoid_f32(sm_lse[r] - sink_val);
            const __nv_bfloat16* g_ptr = gate + static_cast<size_t>(tr) * ld_gate + h * D + lane * 4;
            __nv_bfloat16* o_ptr = out + static_cast<size_t>(tr) * InklingConfig::Q_DIM + h * D + lane * 4;
            o_ptr[0] = __float2bfloat16_rn(o0 * sigmoid_f32(__bfloat162float(g_ptr[0])) * sink_gate);
            o_ptr[1] = __float2bfloat16_rn(o1 * sigmoid_f32(__bfloat162float(g_ptr[1])) * sink_gate);
            o_ptr[2] = __float2bfloat16_rn(o2 * sigmoid_f32(__bfloat162float(g_ptr[2])) * sink_gate);
            o_ptr[3] = __float2bfloat16_rn(o3 * sigmoid_f32(__bfloat162float(g_ptr[3])) * sink_gate);
        }
    }
}

// Split-K GQA-3 decode attention for both global (WHT-KV4) and local SWA-1024 (BF16) (T <= 8)
// Grid: (num_splits, T * 8), Block: 32 (1 warp handles all 3 Q heads of one KV head!)
template <bool IS_LOCAL>
__global__ void rel_attention_splitk_kernel(
    const __nv_bfloat16* __restrict__ q,
    const void* __restrict__ k_cache_raw,
    const __half* __restrict__ k_scale_ptr,
    const void* __restrict__ v_cache_raw,
    const __half* __restrict__ v_scale_ptr,
    const __nv_bfloat16* __restrict__ rel_bias,
    const int32_t* __restrict__ page_table,
    int page_size, int swa_cap, int num_splits,
    int T, int start_pos_imm,
    const int32_t* __restrict__ d_start_pos,
    float* __restrict__ split_out,  // [T * 24, num_splits, 128]
    float* __restrict__ split_lse)  // [T * 24, num_splits]
{
    constexpr int G = InklingConfig::GQA_GROUP;  // 3
    int split = blockIdx.x;
    int tkv = blockIdx.y;
    int t = tkv / InklingConfig::NUM_KV_HEADS;
    int kv_h = tkv % InklingConfig::NUM_KV_HEADS;
    int h0 = kv_h * G;
    int lane = threadIdx.x;
    int start_pos = d_start_pos ? *d_start_pos : start_pos_imm;
    int pos = start_pos + t;

    int win_lo = IS_LOCAL ? max(0, pos - (InklingConfig::SLIDING_WINDOW - 1)) : 0;
    int total_keys = pos - win_lo + 1;
    int chunk = (total_keys + num_splits - 1) / num_splits;
    int k_lo = win_lo + split * chunk;
    int k_hi = min(pos, k_lo + chunk - 1);

    float m_i[G] = {-INFINITY, -INFINITY, -INFINITY};
    float l_i[G] = {0.0f, 0.0f, 0.0f};
    float acc[G][4] = {};

    if (k_lo <= k_hi) {
        const float qk_scale = rsqrt_approx(128.0f);
        const float wht4_lut_reg = IS_LOCAL ? 0.0f : wht4_load_lut_reg(lane);
        float qv[G][4];
        const __nv_bfloat16* rb_ptr[G];
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            const __nv_bfloat16* qp = q + (static_cast<size_t>(t) * InklingConfig::NUM_HEADS + h0 + g) * 128;
            #pragma unroll
            for (int i = 0; i < 4; ++i) qv[g][i] = __bfloat162float(qp[lane * 4 + i]);
            rb_ptr[g] = rel_bias + (static_cast<size_t>(t) * InklingConfig::NUM_HEADS + h0 + g) * 1024;
        }

        for (int kp = k_lo; kp <= k_hi; ++kp) {
            float kf0, kf1, kf2, kf3;
            float vf0, vf1, vf2, vf3;
            float ks = qk_scale;
            float vs = 1.0f;
            if constexpr (IS_LOCAL) {
                const __nv_bfloat16* k_bf16 = static_cast<const __nv_bfloat16*>(k_cache_raw);
                const __nv_bfloat16* v_bf16 = static_cast<const __nv_bfloat16*>(v_cache_raw);
                size_t kv_base = (static_cast<size_t>(kp % swa_cap) * 8 + kv_h) * 128 + lane * 4;
                const __nv_bfloat16* kp_ptr = k_bf16 + kv_base;
                const __nv_bfloat16* vp_ptr = v_bf16 + kv_base;
                kf0 = __bfloat162float(kp_ptr[0]);
                kf1 = __bfloat162float(kp_ptr[1]);
                kf2 = __bfloat162float(kp_ptr[2]);
                kf3 = __bfloat162float(kp_ptr[3]);
                vf0 = __bfloat162float(vp_ptr[0]);
                vf1 = __bfloat162float(vp_ptr[1]);
                vf2 = __bfloat162float(vp_ptr[2]);
                vf3 = __bfloat162float(vp_ptr[3]);
            } else {
                const uint8_t* k_data = static_cast<const uint8_t*>(k_cache_raw);
                const uint8_t* v_data = static_cast<const uint8_t*>(v_cache_raw);
                int pg = page_table[kp / page_size];
                size_t vec_idx = (static_cast<size_t>(pg) * page_size + (kp % page_size)) * 8 + kv_h;
                uint16_t kp16 = *reinterpret_cast<const uint16_t*>(k_data + vec_idx * 64 + lane * 2);
                uint16_t vp16 = *reinterpret_cast<const uint16_t*>(v_data + vec_idx * 64 + lane * 2);
                ks = __half2float(k_scale_ptr[vec_idx]) * qk_scale;
                vs = __half2float(v_scale_ptr[vec_idx]);
                kf0 = wht4_dequant_nibble(wht4_lut_reg, kp16);
                kf1 = wht4_dequant_nibble(wht4_lut_reg, kp16 >>  4);
                kf2 = wht4_dequant_nibble(wht4_lut_reg, kp16 >>  8);
                kf3 = wht4_dequant_nibble(wht4_lut_reg, kp16 >> 12);
                vf0 = wht4_dequant_nibble(wht4_lut_reg, vp16);
                vf1 = wht4_dequant_nibble(wht4_lut_reg, vp16 >>  4);
                vf2 = wht4_dequant_nibble(wht4_lut_reg, vp16 >>  8);
                vf3 = wht4_dequant_nibble(wht4_lut_reg, vp16 >> 12);
            }

            int dist = pos - kp;
            #pragma unroll
            for (int g = 0; g < G; ++g) {
                float dot = qv[g][0] * kf0 + qv[g][1] * kf1 + qv[g][2] * kf2 + qv[g][3] * kf3;
                dot = warp_reduce_sum(dot) * ks;
                if (dist < InklingConfig::REL_EXTENT) {
                    dot += __bfloat162float(rb_ptr[g][dist]);
                }
                float m_new = fmaxf(m_i[g], dot);
                float alpha = (m_i[g] == -INFINITY) ? 0.0f : expf(m_i[g] - m_new);
                float p = expf(dot - m_new);
                l_i[g] = l_i[g] * alpha + p;
                m_i[g] = m_new;
                float pv = p * vs;
                acc[g][0] = acc[g][0] * alpha + pv * vf0;
                acc[g][1] = acc[g][1] * alpha + pv * vf1;
                acc[g][2] = acc[g][2] * alpha + pv * vf2;
                acc[g][3] = acc[g][3] * alpha + pv * vf3;
            }
        }
    }

    #pragma unroll
    for (int g = 0; g < G; ++g) {
        int th = t * InklingConfig::NUM_HEADS + h0 + g;
        float inv_l = (l_i[g] > 0.0f) ? (1.0f / l_i[g]) : 0.0f;
        float lse = (l_i[g] > 0.0f) ? (m_i[g] + logf(l_i[g])) : -INFINITY;
        size_t so_base = (static_cast<size_t>(th) * num_splits + split) * 128;
        #pragma unroll
        for (int i = 0; i < 4; ++i) split_out[so_base + lane * 4 + i] = acc[g][i] * inv_l;
        if (lane == 0) split_lse[static_cast<size_t>(th) * num_splits + split] = lse;
    }
}

// Grid: T * NUM_HEADS, Block: 32 (1 warp, 4 dims per lane -> in-warp inverse WHT for global!)
template <bool IS_LOCAL>
__global__ void rel_attention_splitk_reduce_kernel(
    const float* __restrict__ split_out,
    const float* __restrict__ split_lse,
    const __nv_bfloat16* __restrict__ gate, int ld_gate,
    const __nv_bfloat16* __restrict__ sink, int ld_sink,
    int num_splits,
    __nv_bfloat16* __restrict__ out) {
    int th = blockIdx.x;
    int t = th / InklingConfig::NUM_HEADS;
    int h = th % InklingConfig::NUM_HEADS;
    int lane = threadIdx.x;  // 0..31

    float mx = -INFINITY;
    for (int s = 0; s < num_splits; ++s) {
        mx = fmaxf(mx, split_lse[static_cast<size_t>(th) * num_splits + s]);
    }
    float sum_w = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    if (mx > -INFINITY) {
        for (int s = 0; s < num_splits; ++s) {
            float l = split_lse[static_cast<size_t>(th) * num_splits + s];
            if (l > -INFINITY) {
                float w = expf(l - mx);
                sum_w += w;
                const float* sp = split_out + (static_cast<size_t>(th) * num_splits + s) * 128 + lane * 4;
                acc0 = fmaf(w, sp[0], acc0);
                acc1 = fmaf(w, sp[1], acc1);
                acc2 = fmaf(w, sp[2], acc2);
                acc3 = fmaf(w, sp[3], acc3);
            }
        }
    }
    float inv_w = (sum_w > 0.0f) ? (1.0f / sum_w) : 0.0f;
    float o0 = acc0 * inv_w;
    float o1 = acc1 * inv_w;
    float o2 = acc2 * inv_w;
    float o3 = acc3 * inv_w;
    if constexpr (!IS_LOCAL) {
        wht128_rademacher_warp(o0, o1, o2, o3, lane);
    }
    float lse = (sum_w > 0.0f) ? (mx + logf(sum_w)) : -INFINITY;
    float sink_val = __bfloat162float(sink[static_cast<size_t>(t) * ld_sink + h]);
    float sink_gate = sigmoid_f32(lse - sink_val);
    const __nv_bfloat16* g_ptr = gate + static_cast<size_t>(t) * ld_gate + h * 128 + lane * 4;
    __nv_bfloat16* o_ptr = out + static_cast<size_t>(t) * InklingConfig::Q_DIM + h * 128 + lane * 4;
    o_ptr[0] = __float2bfloat16_rn(o0 * sigmoid_f32(__bfloat162float(g_ptr[0])) * sink_gate);
    o_ptr[1] = __float2bfloat16_rn(o1 * sigmoid_f32(__bfloat162float(g_ptr[1])) * sink_gate);
    o_ptr[2] = __float2bfloat16_rn(o2 * sigmoid_f32(__bfloat162float(g_ptr[2])) * sink_gate);
    o_ptr[3] = __float2bfloat16_rn(o3 * sigmoid_f32(__bfloat162float(g_ptr[3])) * sink_gate);
}

// ============================================================================
// 6. MoE Router, NVFP4 & MXFP8 Experts + Softcapped SiTU + Combine
// ============================================================================

// Preserve the serial scan's strict comparison against an initial -infinity.
// NaNs, -infinity and removed entries tie below every eligible score.
__device__ __forceinline__ unsigned route_key(float score) {
    if (!(score > -INFINITY)) return 0u;
    if (score == 0.0f) return 0x80000000u;
    unsigned bits = __float_as_uint(score);
    return (bits & 0x80000000u) ? ~bits : bits ^ 0x80000000u;
}

__global__ void moe_route_kernel(const float* __restrict__ logits,
                                 const float* __restrict__ bias,
                                 int32_t* __restrict__ topk_ids,
                                 float* __restrict__ topk_weights,
                                 float route_scale) {
    // 1 block of 128 threads per token (1 thread per expert)
    __shared__ unsigned s_key[128];
    __shared__ float s_logit[128];
    __shared__ float s_logp[8];

    int t = blockIdx.x;
    int e = threadIdx.x;
    float lg = logits[static_cast<size_t>(t) * 128 + e];
    float sig = 1.0f / (1.0f + expf(-lg));
    s_key[e] = route_key(sig + bias[e]);
    s_logit[e] = lg;
    __syncthreads();
    if (e >= 32) return;

    // Warp 0 selects the lowest expert ID attaining each maximum. With
    // all keys zero this returns ID 0, even if it was already selected.
    unsigned keys[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) keys[j] = s_key[e + 32 * j];
    int selected = 0;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        unsigned local = max(max(keys[0], keys[1]), max(keys[2], keys[3]));
        unsigned best = __reduce_max_sync(~0u, local);
        int id = 128;
        #pragma unroll
        for (int j = 3; j >= 0; --j) {
            if (keys[j] == best) id = e + 32 * j;
        }
        int winner = __reduce_min_sync(~0u, id);
        if (e == k) selected = winner;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (e + 32 * j == winner) keys[j] = 0;
        }
    }

    if (e < 8) {
        topk_ids[t * 8 + e] = selected;
        float sel = s_logit[selected];
        s_logp[e] = fminf(sel, 0.0f) - log1pf(expf(-fabsf(sel)));
    }
    __syncwarp();
    // Keep the serial normalization order for bitwise identical weights.
    if (e == 0) {
        float mx = s_logp[0];
        for (int k = 1; k < 8; ++k) mx = fmaxf(mx, s_logp[k]);
        float sum = 0.0f;
        float ex[8];
        for (int k = 0; k < 8; ++k) {
            ex[k] = expf(s_logp[k] - mx);
            sum += ex[k];
        }
        float lse = mx + logf(sum);
        for (int k = 0; k < 8; ++k) {
            topk_weights[t * 8 + k] = expf(s_logp[k] - lse) * route_scale;
        }
    }
}

__device__ __forceinline__ float softcap_f32(float x, float cap) {
    return cap * tanhf(x / cap);
}

// Single-block GPU expert grouping: builds CSR `exp_offsets[129]` and `exp_sorted_ts[T*8]` in <4 us!
__global__ void moe_group_experts_kernel(const int32_t* __restrict__ topk_ids,
                                         int32_t* __restrict__ exp_offsets,
                                         int32_t* __restrict__ exp_sorted_ts,
                                         int total_ts) {
    __shared__ int32_t counts[128];
    __shared__ int32_t cursor[128];
    int e = threadIdx.x;  // 0..127
    counts[e] = 0;
    __syncthreads();

    for (int i = e; i < total_ts; i += 128) {
        atomicAdd(&counts[topk_ids[i]], 1);
    }
    __syncthreads();

    if (e == 0) {
        int acc = 0;
        for (int j = 0; j < 128; ++j) {
            exp_offsets[j] = acc;
            cursor[j] = acc;
            acc += counts[j];
        }
        exp_offsets[128] = acc;
    }
    __syncthreads();

    for (int i = e; i < total_ts; i += 128) {
        int exp_id = topk_ids[i];
        int pos = atomicAdd(&cursor[exp_id], 1);
        exp_sorted_ts[pos] = i;
    }
}

// Grouped NVFP4 w13 + SiTU: 1 CTA processes up to 8 tokens sharing `exp_id = blockIdx.y` in ONE weight load!
// Grid: (INTER_SIZE / 4 = 288, NUM_EXPERTS = 128), Block: 128 (4 warps)
__global__ void moe_nvfp4_w13_situ_grouped_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ w13_weight,
    const uint8_t* __restrict__ w13_scale,
    const float* __restrict__ w13_global_scale,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ exp_sorted_ts,
    __nv_bfloat16* __restrict__ inter_out) {
    constexpr int K = InklingConfig::HIDDEN;
    constexpr int K_PACK = K / 2;
    constexpr int K_GRP = K / 16;
    constexpr int INTER = InklingConfig::INTER_SIZE;

    int exp_id = blockIdx.y;
    int s0 = exp_offsets[exp_id];
    int s1 = exp_offsets[exp_id + 1];
    if (s0 >= s1) return;

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int j = blockIdx.x * 4 + warp;
    if (j >= INTER) return;

    float gscale = w13_global_scale[exp_id];
    size_t r_gate = (static_cast<size_t>(exp_id) * 2304) + (2 * j);
    size_t r_up   = r_gate + 1;
    const uint8_t* wg_ptr = w13_weight + r_gate * K_PACK;
    const uint8_t* wu_ptr = w13_weight + r_up   * K_PACK;
    const uint8_t* sg_ptr = w13_scale  + r_gate * K_GRP;
    const uint8_t* su_ptr = w13_scale  + r_up   * K_GRP;

    // Process expert's tokens in batches of 8 (reusing each weight load 8x!)
    for (int base = s0; base < s1; base += 8) {
        int cnt = min(8, s1 - base);
        int ts_arr[8];
        int tok_arr[8];
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            ts_arr[b] = (b < cnt) ? exp_sorted_ts[base + b] : 0;
            tok_arr[b] = ts_arr[b] >> 3;
        }

        float acc_g[8] = {}, acc_u[8] = {};
        for (int g = lane; g < K_GRP; g += 32) {
            uint2 wg_pack = reinterpret_cast<const uint2*>(wg_ptr)[g];
            uint2 wu_pack = reinterpret_cast<const uint2*>(wu_ptr)[g];
            float sg = e4m3_to_f32(sg_ptr[g]);
            float su = e4m3_to_f32(su_ptr[g]);

            float wg_f[16], wu_f[16];
            uint32_t bg0 = wg_pack.x, bg1 = wg_pack.y;
            uint32_t bu0 = wu_pack.x, bu1 = wu_pack.y;
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                wg_f[2 * u]     = e2m1_to_f32(bg0 & 0xFu);
                wg_f[2 * u + 1] = e2m1_to_f32((bg0 >> 4) & 0xFu);
                wu_f[2 * u]     = e2m1_to_f32(bu0 & 0xFu);
                wu_f[2 * u + 1] = e2m1_to_f32((bu0 >> 4) & 0xFu);
                bg0 >>= 8; bu0 >>= 8;
            }
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                wg_f[8 + 2 * u]     = e2m1_to_f32(bg1 & 0xFu);
                wg_f[8 + 2 * u + 1] = e2m1_to_f32((bg1 >> 4) & 0xFu);
                wu_f[8 + 2 * u]     = e2m1_to_f32(bu1 & 0xFu);
                wu_f[8 + 2 * u + 1] = e2m1_to_f32((bu1 >> 4) & 0xFu);
                bg1 >>= 8; bu1 >>= 8;
            }

            #pragma unroll
            for (int b = 0; b < 8; ++b) {
                if (b < cnt) {
                    const uint4* xp = reinterpret_cast<const uint4*>(X + static_cast<size_t>(tok_arr[b]) * K + g * 16);
                    uint4 x0 = xp[0], x1 = xp[1];
                    const __nv_bfloat162* x2_0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
                    const __nv_bfloat162* x2_1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
                    float dg = 0.0f, du = 0.0f;
                    #pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        float2 xf = __bfloat1622float2(x2_0[u]);
                        dg = fmaf(xf.x, wg_f[2 * u], dg);
                        dg = fmaf(xf.y, wg_f[2 * u + 1], dg);
                        du = fmaf(xf.x, wu_f[2 * u], du);
                        du = fmaf(xf.y, wu_f[2 * u + 1], du);
                    }
                    #pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        float2 xf = __bfloat1622float2(x2_1[u]);
                        dg = fmaf(xf.x, wg_f[8 + 2 * u], dg);
                        dg = fmaf(xf.y, wg_f[8 + 2 * u + 1], dg);
                        du = fmaf(xf.x, wu_f[8 + 2 * u], du);
                        du = fmaf(xf.y, wu_f[8 + 2 * u + 1], du);
                    }
                    acc_g[b] = fmaf(dg, sg, acc_g[b]);
                    acc_u[b] = fmaf(du, su, acc_u[b]);
                }
            }
        }

        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            if (b < cnt) {
                float gv = round_bf16_f32(warp_reduce_sum(acc_g[b]) * gscale);
                float uv = round_bf16_f32(warp_reduce_sum(acc_u[b]) * gscale);
                if (lane == 0) {
                    float sig = sigmoid_f32(gv);
                    float g_cap = softcap_f32(gv, InklingConfig::MLP_GATE_CAP);
                    float u_cap = softcap_f32(uv, InklingConfig::MLP_UP_CAP);
                    float gamma = topk_weights[ts_arr[b]];
                    inter_out[static_cast<size_t>(ts_arr[b]) * INTER + j] =
                        __float2bfloat16_rn(((g_cap * sig) * u_cap) * gamma);
                }
            }
        }
    }
}

// Grouped NVFP4 w2 into w2_slots [T*8, 2304] (for T > 1), followed by fast combine_top8!
__global__ void moe_nvfp4_w2_grouped_kernel(
    const __nv_bfloat16* __restrict__ inter,
    const uint8_t* __restrict__ w2_weight,
    const uint8_t* __restrict__ w2_scale,
    const float* __restrict__ w2_global_scale,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ exp_sorted_ts,
    __nv_bfloat16* __restrict__ w2_slots) {
    constexpr int H = InklingConfig::HIDDEN;
    constexpr int K = InklingConfig::INTER_SIZE;
    constexpr int K_PACK = K / 2;
    constexpr int K_GRP = K / 16;

    int exp_id = blockIdx.y;
    int s0 = exp_offsets[exp_id];
    int s1 = exp_offsets[exp_id + 1];
    if (s0 >= s1) return;

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= H) return;

    float gscale = w2_global_scale[exp_id];
    size_t w_row = static_cast<size_t>(exp_id) * H + row;
    const uint8_t* w_ptr = w2_weight + w_row * K_PACK;
    const uint8_t* s_ptr = w2_scale  + w_row * K_GRP;

    for (int base = s0; base < s1; base += 8) {
        int cnt = min(8, s1 - base);
        int ts_arr[8];
        #pragma unroll
        for (int b = 0; b < 8; ++b) ts_arr[b] = (b < cnt) ? exp_sorted_ts[base + b] : 0;

        float acc[8] = {};
        for (int g = lane; g < K_GRP; g += 32) {
            uint2 wp = reinterpret_cast<const uint2*>(w_ptr)[g];
            float sc = e4m3_to_f32(s_ptr[g]);
            float wf[16];
            uint32_t b0 = wp.x, b1 = wp.y;
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                wf[2 * u]     = e2m1_to_f32(b0 & 0xFu);
                wf[2 * u + 1] = e2m1_to_f32((b0 >> 4) & 0xFu);
                b0 >>= 8;
            }
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                wf[8 + 2 * u]     = e2m1_to_f32(b1 & 0xFu);
                wf[8 + 2 * u + 1] = e2m1_to_f32((b1 >> 4) & 0xFu);
                b1 >>= 8;
            }

            #pragma unroll
            for (int b = 0; b < 8; ++b) {
                if (b < cnt) {
                    const uint4* xp = reinterpret_cast<const uint4*>(inter + static_cast<size_t>(ts_arr[b]) * K + g * 16);
                    uint4 x0 = xp[0], x1 = xp[1];
                    const __nv_bfloat162* x2_0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
                    const __nv_bfloat162* x2_1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
                    float d = 0.0f;
                    #pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        float2 xf = __bfloat1622float2(x2_0[u]);
                        d = fmaf(xf.x, wf[2 * u], d);
                        d = fmaf(xf.y, wf[2 * u + 1], d);
                    }
                    #pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        float2 xf = __bfloat1622float2(x2_1[u]);
                        d = fmaf(xf.x, wf[8 + 2 * u], d);
                        d = fmaf(xf.y, wf[8 + 2 * u + 1], d);
                    }
                    acc[b] = fmaf(d, sc, acc[b]);
                }
            }
        }
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            if (b < cnt) {
                float val = warp_reduce_sum(acc[b]) * gscale;
                if (lane == 0) w2_slots[static_cast<size_t>(ts_arr[b]) * H + row] = __float2bfloat16_rn(val);
            }
        }
    }
}

__global__ void moe_mxfp8_w13_situ_grouped_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ w13_weight,
    const uint8_t* __restrict__ w13_scale,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ exp_sorted_ts,
    __nv_bfloat16* __restrict__ inter_out) {
    constexpr int K = InklingConfig::HIDDEN;
    constexpr int K_GRP = K / 32;
    constexpr int INTER = InklingConfig::INTER_SIZE;

    int exp_id = blockIdx.y;
    int s0 = exp_offsets[exp_id];
    int s1 = exp_offsets[exp_id + 1];
    if (s0 >= s1) return;

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int j = blockIdx.x * 4 + warp;
    if (j >= INTER) return;

    size_t r_gate = (static_cast<size_t>(exp_id) * 2304) + (2 * j);
    size_t r_up   = r_gate + 1;
    const uint8_t* wg_ptr = w13_weight + r_gate * K;
    const uint8_t* wu_ptr = w13_weight + r_up   * K;
    const uint8_t* sg_ptr = w13_scale  + r_gate * K_GRP;
    const uint8_t* su_ptr = w13_scale  + r_up   * K_GRP;

    for (int base = s0; base < s1; base += 8) {
        int cnt = min(8, s1 - base);
        int ts_arr[8], tok_arr[8];
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            ts_arr[b] = (b < cnt) ? exp_sorted_ts[base + b] : 0;
            tok_arr[b] = ts_arr[b] >> 3;
        }
        float acc_g[8] = {}, acc_u[8] = {};
        for (int g = lane; g < K_GRP; g += 32) {
            float sg = e8m0_to_f32(sg_ptr[g]);
            float su = e8m0_to_f32(su_ptr[g]);
            const uint4* wg_v = reinterpret_cast<const uint4*>(wg_ptr + g * 32);
            const uint4* wu_v = reinterpret_cast<const uint4*>(wu_ptr + g * 32);
            uint4 wg0 = wg_v[0], wg1 = wg_v[1];
            uint4 wu0 = wu_v[0], wu1 = wu_v[1];
            const uint8_t* bg0 = reinterpret_cast<const uint8_t*>(&wg0);
            const uint8_t* bg1 = reinterpret_cast<const uint8_t*>(&wg1);
            const uint8_t* bu0 = reinterpret_cast<const uint8_t*>(&wu0);
            const uint8_t* bu1 = reinterpret_cast<const uint8_t*>(&wu1);

            // Decode all 32 E4M3 weights ONCE for all `cnt` tokens (up to 8x fewer decodes!)
            float wgf[32], wuf[32];
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                wgf[i]      = e4m3_to_f32(bg0[i]);
                wgf[16 + i] = e4m3_to_f32(bg1[i]);
                wuf[i]      = e4m3_to_f32(bu0[i]);
                wuf[16 + i] = e4m3_to_f32(bu1[i]);
            }

            #pragma unroll
            for (int b = 0; b < 8; ++b) {
                if (b < cnt) {
                    const uint4* xp = reinterpret_cast<const uint4*>(X + static_cast<size_t>(tok_arr[b]) * K + g * 32);
                    float dg = 0.0f, du = 0.0f;
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        uint4 x8 = xp[q];
                        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&x8);
                        #pragma unroll
                        for (int u = 0; u < 4; ++u) {
                            float2 xf = __bfloat1622float2(x2[u]);
                            int idx = q * 8 + 2 * u;
                            dg = fmaf(xf.x, wgf[idx], dg);
                            dg = fmaf(xf.y, wgf[idx + 1], dg);
                            du = fmaf(xf.x, wuf[idx], du);
                            du = fmaf(xf.y, wuf[idx + 1], du);
                        }
                    }
                    acc_g[b] = fmaf(dg, sg, acc_g[b]);
                    acc_u[b] = fmaf(du, su, acc_u[b]);
                }
            }
        }
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            if (b < cnt) {
                float gv = round_bf16_f32(warp_reduce_sum(acc_g[b]));
                float uv = round_bf16_f32(warp_reduce_sum(acc_u[b]));
                if (lane == 0) {
                    float sig = sigmoid_f32(gv);
                    float g_cap = softcap_f32(gv, InklingConfig::MLP_GATE_CAP);
                    float u_cap = softcap_f32(uv, InklingConfig::MLP_UP_CAP);
                    inter_out[static_cast<size_t>(ts_arr[b]) * INTER + j] =
                        __float2bfloat16_rn(((g_cap * sig) * u_cap) * topk_weights[ts_arr[b]]);
                }
            }
        }
    }
}

__global__ void moe_mxfp8_w2_grouped_kernel(
    const __nv_bfloat16* __restrict__ inter,
    const uint8_t* __restrict__ w2_weight,
    const uint8_t* __restrict__ w2_scale,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ exp_sorted_ts,
    __nv_bfloat16* __restrict__ w2_slots) {
    constexpr int H = InklingConfig::HIDDEN;
    constexpr int K = InklingConfig::INTER_SIZE;
    constexpr int K_GRP = K / 32;

    int exp_id = blockIdx.y;
    int s0 = exp_offsets[exp_id];
    int s1 = exp_offsets[exp_id + 1];
    if (s0 >= s1) return;

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= H) return;

    size_t w_row = static_cast<size_t>(exp_id) * H + row;
    const uint8_t* w_ptr = w2_weight + w_row * K;
    const uint8_t* s_ptr = w2_scale  + w_row * K_GRP;

    for (int base = s0; base < s1; base += 8) {
        int cnt = min(8, s1 - base);
        int ts_arr[8];
        #pragma unroll
        for (int b = 0; b < 8; ++b) ts_arr[b] = (b < cnt) ? exp_sorted_ts[base + b] : 0;
        float acc[8] = {};
        for (int g = lane; g < K_GRP; g += 32) {
            float sc = e8m0_to_f32(s_ptr[g]);
            const uint4* wv = reinterpret_cast<const uint4*>(w_ptr + g * 32);
            uint4 w0 = wv[0], w1 = wv[1];
            const uint8_t* bw0 = reinterpret_cast<const uint8_t*>(&w0);
            const uint8_t* bw1 = reinterpret_cast<const uint8_t*>(&w1);
            float wf[32];
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                wf[i]      = e4m3_to_f32(bw0[i]);
                wf[16 + i] = e4m3_to_f32(bw1[i]);
            }
            #pragma unroll
            for (int b = 0; b < 8; ++b) {
                if (b < cnt) {
                    const uint4* xp = reinterpret_cast<const uint4*>(inter + static_cast<size_t>(ts_arr[b]) * K + g * 32);
                    float d = 0.0f;
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        uint4 x8 = xp[q];
                        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&x8);
                        #pragma unroll
                        for (int u = 0; u < 4; ++u) {
                            float2 xf = __bfloat1622float2(x2[u]);
                            int idx = q * 8 + 2 * u;
                            d = fmaf(xf.x, wf[idx], d);
                            d = fmaf(xf.y, wf[idx + 1], d);
                        }
                    }
                    acc[b] = fmaf(d, sc, acc[b]);
                }
            }
        }
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            if (b < cnt) {
                float val = warp_reduce_sum(acc[b]);
                if (lane == 0) w2_slots[static_cast<size_t>(ts_arr[b]) * H + row] = __float2bfloat16_rn(val);
            }
        }
    }
}

// ============================================================================
// SM86 Tensor Core (mma.sync.m16n8k16) Grouped MoE Prefill Kernels (T >= 16)
// Tile: BM=32, BN=64, BK=32, 128 threads (4 warps: 1x4 warps -> 32x16 per warp)
// Finite E2M1 * E4M3 fits BF16. For E4M3 * E8M0, scale codes 3..246
// suffice for every finite weight. Outside that range, check the group
// (proofs/Experts.lean and check_pack.py). MMA accumulation can still differ.
// ============================================================================
__device__ __forceinline__ void dequant_nvfp4_16_to_smem(
    const uint8_t* __restrict__ w_row_ptr,
    const uint8_t* __restrict__ s_row_ptr,
    int g,
    __nv_bfloat16* __restrict__ dst) {
    uint2 wp = reinterpret_cast<const uint2*>(w_row_ptr)[g];
    float sc = e4m3_to_f32(s_row_ptr[g]);
    __nv_bfloat162 out[8];
    uint32_t b0 = wp.x, b1 = wp.y;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        out[u] = __floats2bfloat162_rn(
            e2m1_to_f32(b0 & 0xFu) * sc,
            e2m1_to_f32((b0 >> 4) & 0xFu) * sc);
        b0 >>= 8;
    }
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        out[4 + u] = __floats2bfloat162_rn(
            e2m1_to_f32(b1 & 0xFu) * sc,
            e2m1_to_f32((b1 >> 4) & 0xFu) * sc);
        b1 >>= 8;
    }
    const uint4* src4 = reinterpret_cast<const uint4*>(out);
    uint4* dst4 = reinterpret_cast<uint4*>(dst);
    dst4[0] = src4[0];
    dst4[1] = src4[1];
}

__device__ __forceinline__ void dequant_mxfp8_16_to_smem(
    const uint8_t* __restrict__ w_row_ptr,
    const uint8_t* __restrict__ s_row_ptr,
    int k0, int half,
    __nv_bfloat16* __restrict__ dst) {
    uint4 wp = *reinterpret_cast<const uint4*>(w_row_ptr + k0 + half * 16);
    float sc = e8m0_to_f32(s_row_ptr[k0 >> 5]);
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&wp);
    __nv_bfloat162 out[8];
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        out[u] = __floats2bfloat162_rn(
            e4m3_to_f32(bytes[2 * u]) * sc,
            e4m3_to_f32(bytes[2 * u + 1]) * sc);
    }
    const uint4* src4 = reinterpret_cast<const uint4*>(out);
    uint4* dst4 = reinterpret_cast<uint4*>(dst);
    dst4[0] = src4[0];
    dst4[1] = src4[1];
}

template <bool IS_MXFP8>
__global__ void moe_w13_situ_mma_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ w13_weight,
    const uint8_t* __restrict__ w13_scale,
    const float* __restrict__ w13_global_scale,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ exp_sorted_ts,
    __nv_bfloat16* __restrict__ inter_out) {
    constexpr int BM = 32;
    constexpr int BN = 64;
    constexpr int BK = 32;
    constexpr int S_STRIDE = BK + 8;
    constexpr int K = InklingConfig::HIDDEN;
    constexpr int INTER = InklingConfig::INTER_SIZE;
    constexpr int W_ROW_BYTES = IS_MXFP8 ? K : (K / 2);
    constexpr int S_ROW_BYTES = IS_MXFP8 ? (K / 32) : (K / 16);

    int exp_id = blockIdx.y;
    int s0 = exp_offsets[exp_id];
    int s1 = exp_offsets[exp_id + 1];
    if (s0 >= s1) return;

    __shared__ __nv_bfloat16 smA[BM * S_STRIDE];
    __shared__ __nv_bfloat16 smB[BN * S_STRIDE];
    __shared__ int32_t sm_ts[BM];
    __shared__ int32_t sm_tok[BM];
    __shared__ float sm_gamma[BM];

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int bn = blockIdx.x * BN;
    int warp_n = warp * 16;

    float gscale = IS_MXFP8 ? 1.0f : w13_global_scale[exp_id];
    int b_row = tid >> 1;   // 0..63
    int b_half = tid & 1;   // 0..1
    size_t global_w_row = static_cast<size_t>(exp_id) * 2304 + (bn + b_row);
    const uint8_t* w_row_ptr = w13_weight + global_w_row * W_ROW_BYTES;
    const uint8_t* s_row_ptr = w13_scale  + global_w_row * S_ROW_BYTES;

    int a_row = tid >> 2;        // 0..31
    int a_c8 = (tid & 3) << 3;   // 0, 8, 16, 24

    for (int base = s0; base < s1; base += BM) {
        int cnt = min(BM, s1 - base);
        if (tid < BM) {
            if (tid < cnt) {
                int ts = exp_sorted_ts[base + tid];
                sm_ts[tid] = ts;
                sm_tok[tid] = ts >> 3;
                sm_gamma[tid] = topk_weights[ts];
            } else {
                sm_ts[tid] = 0;
                sm_tok[tid] = 0;
                sm_gamma[tid] = 0.0f;
            }
        }
        __syncthreads();

        float c[2][2][4];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
            #pragma unroll
            for (int nj = 0; nj < 2; ++nj)
                #pragma unroll
                for (int r = 0; r < 4; ++r)
                    c[mi][nj][r] = 0.0f;

        for (int k0 = 0; k0 < K; k0 += BK) {
            uint4 va = make_uint4(0, 0, 0, 0);
            if (a_row < cnt) {
                va = *reinterpret_cast<const uint4*>(
                    X + static_cast<size_t>(sm_tok[a_row]) * K + k0 + a_c8);
            }
            *reinterpret_cast<uint4*>(smA + a_row * S_STRIDE + a_c8) = va;

            if constexpr (IS_MXFP8) {
                dequant_mxfp8_16_to_smem(w_row_ptr, s_row_ptr, k0, b_half,
                                         smB + b_row * S_STRIDE + b_half * 16);
            } else {
                dequant_nvfp4_16_to_smem(w_row_ptr, s_row_ptr, (k0 >> 4) + b_half,
                                         smB + b_row * S_STRIDE + b_half * 16);
            }
            __syncthreads();

            #pragma unroll
            for (int kk = 0; kk < BK; kk += 16) {
                uint32_t a_frag[2][4];
                int c0 = kk + (lane & 3) * 2;
                int c1 = c0 + 8;
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    int r0 = mi * 16 + (lane >> 2);
                    int r1 = r0 + 8;
                    a_frag[mi][0] = *reinterpret_cast<const uint32_t*>(smA + r0 * S_STRIDE + c0);
                    a_frag[mi][1] = *reinterpret_cast<const uint32_t*>(smA + r1 * S_STRIDE + c0);
                    a_frag[mi][2] = *reinterpret_cast<const uint32_t*>(smA + r0 * S_STRIDE + c1);
                    a_frag[mi][3] = *reinterpret_cast<const uint32_t*>(smA + r1 * S_STRIDE + c1);
                }

                #pragma unroll
                for (int nj = 0; nj < 2; ++nj) {
                    int br = warp_n + nj * 8 + (lane >> 2);
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(smB + br * S_STRIDE + c0);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(smB + br * S_STRIDE + c1);
                    #pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                            : "+f"(c[mi][nj][0]), "+f"(c[mi][nj][1]),
                              "+f"(c[mi][nj][2]), "+f"(c[mi][nj][3])
                            : "r"(a_frag[mi][0]), "r"(a_frag[mi][1]),
                              "r"(a_frag[mi][2]), "r"(a_frag[mi][3]),
                              "r"(b0), "r"(b1));
                    }
                }
            }
            __syncthreads();
        }

        // Fused SiTU epilogue: col0 is even (gate), col1 is odd (up) — same thread holds both!
        int g_row_off = lane >> 2;
        int g_col_off = (lane & 3) * 2;
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            int r0 = mi * 16 + g_row_off;
            int r1 = r0 + 8;
            #pragma unroll
            for (int nj = 0; nj < 2; ++nj) {
                int j = (bn + warp_n + nj * 8 + g_col_off) >> 1;
                if (r0 < cnt) {
                    float gv = round_bf16_f32(c[mi][nj][0] * gscale);
                    float uv = round_bf16_f32(c[mi][nj][1] * gscale);
                    float sig = sigmoid_f32(gv);
                    float g_cap = softcap_f32(gv, InklingConfig::MLP_GATE_CAP);
                    float u_cap = softcap_f32(uv, InklingConfig::MLP_UP_CAP);
                    inter_out[static_cast<size_t>(sm_ts[r0]) * INTER + j] =
                        __float2bfloat16_rn(((g_cap * sig) * u_cap) * sm_gamma[r0]);
                }
                if (r1 < cnt) {
                    float gv = round_bf16_f32(c[mi][nj][2] * gscale);
                    float uv = round_bf16_f32(c[mi][nj][3] * gscale);
                    float sig = sigmoid_f32(gv);
                    float g_cap = softcap_f32(gv, InklingConfig::MLP_GATE_CAP);
                    float u_cap = softcap_f32(uv, InklingConfig::MLP_UP_CAP);
                    inter_out[static_cast<size_t>(sm_ts[r1]) * INTER + j] =
                        __float2bfloat16_rn(((g_cap * sig) * u_cap) * sm_gamma[r1]);
                }
            }
        }
        __syncthreads();
    }
}

template <bool IS_MXFP8>
__global__ void moe_w2_mma_kernel(
    const __nv_bfloat16* __restrict__ inter,
    const uint8_t* __restrict__ w2_weight,
    const uint8_t* __restrict__ w2_scale,
    const float* __restrict__ w2_global_scale,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ exp_sorted_ts,
    __nv_bfloat16* __restrict__ w2_slots) {
    constexpr int BM = 32;
    constexpr int BN = 64;
    constexpr int BK = 32;
    constexpr int S_STRIDE = BK + 8;
    constexpr int H = InklingConfig::HIDDEN;
    constexpr int K = InklingConfig::INTER_SIZE;
    constexpr int W_ROW_BYTES = IS_MXFP8 ? K : (K / 2);
    constexpr int S_ROW_BYTES = IS_MXFP8 ? (K / 32) : (K / 16);

    int exp_id = blockIdx.y;
    int s0 = exp_offsets[exp_id];
    int s1 = exp_offsets[exp_id + 1];
    if (s0 >= s1) return;

    __shared__ __nv_bfloat16 smA[BM * S_STRIDE];
    __shared__ __nv_bfloat16 smB[BN * S_STRIDE];
    __shared__ int32_t sm_ts[BM];

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int bn = blockIdx.x * BN;
    int warp_n = warp * 16;

    float gscale = IS_MXFP8 ? 1.0f : w2_global_scale[exp_id];
    int b_row = tid >> 1;
    int b_half = tid & 1;
    size_t global_w_row = static_cast<size_t>(exp_id) * H + (bn + b_row);
    const uint8_t* w_row_ptr = w2_weight + global_w_row * W_ROW_BYTES;
    const uint8_t* s_row_ptr = w2_scale  + global_w_row * S_ROW_BYTES;

    int a_row = tid >> 2;
    int a_c8 = (tid & 3) << 3;

    for (int base = s0; base < s1; base += BM) {
        int cnt = min(BM, s1 - base);
        if (tid < BM) {
            sm_ts[tid] = (tid < cnt) ? exp_sorted_ts[base + tid] : 0;
        }
        __syncthreads();

        float c[2][2][4];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
            #pragma unroll
            for (int nj = 0; nj < 2; ++nj)
                #pragma unroll
                for (int r = 0; r < 4; ++r)
                    c[mi][nj][r] = 0.0f;

        for (int k0 = 0; k0 < K; k0 += BK) {
            uint4 va = make_uint4(0, 0, 0, 0);
            if (a_row < cnt) {
                va = *reinterpret_cast<const uint4*>(
                    inter + static_cast<size_t>(sm_ts[a_row]) * K + k0 + a_c8);
            }
            *reinterpret_cast<uint4*>(smA + a_row * S_STRIDE + a_c8) = va;

            if constexpr (IS_MXFP8) {
                dequant_mxfp8_16_to_smem(w_row_ptr, s_row_ptr, k0, b_half,
                                         smB + b_row * S_STRIDE + b_half * 16);
            } else {
                dequant_nvfp4_16_to_smem(w_row_ptr, s_row_ptr, (k0 >> 4) + b_half,
                                         smB + b_row * S_STRIDE + b_half * 16);
            }
            __syncthreads();

            #pragma unroll
            for (int kk = 0; kk < BK; kk += 16) {
                uint32_t a_frag[2][4];
                int c0 = kk + (lane & 3) * 2;
                int c1 = c0 + 8;
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    int r0 = mi * 16 + (lane >> 2);
                    int r1 = r0 + 8;
                    a_frag[mi][0] = *reinterpret_cast<const uint32_t*>(smA + r0 * S_STRIDE + c0);
                    a_frag[mi][1] = *reinterpret_cast<const uint32_t*>(smA + r1 * S_STRIDE + c0);
                    a_frag[mi][2] = *reinterpret_cast<const uint32_t*>(smA + r0 * S_STRIDE + c1);
                    a_frag[mi][3] = *reinterpret_cast<const uint32_t*>(smA + r1 * S_STRIDE + c1);
                }

                #pragma unroll
                for (int nj = 0; nj < 2; ++nj) {
                    int br = warp_n + nj * 8 + (lane >> 2);
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(smB + br * S_STRIDE + c0);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(smB + br * S_STRIDE + c1);
                    #pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                            : "+f"(c[mi][nj][0]), "+f"(c[mi][nj][1]),
                              "+f"(c[mi][nj][2]), "+f"(c[mi][nj][3])
                            : "r"(a_frag[mi][0]), "r"(a_frag[mi][1]),
                              "r"(a_frag[mi][2]), "r"(a_frag[mi][3]),
                              "r"(b0), "r"(b1));
                    }
                }
            }
            __syncthreads();
        }

        int g_row_off = lane >> 2;
        int g_col_off = (lane & 3) * 2;
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            int r0 = mi * 16 + g_row_off;
            int r1 = r0 + 8;
            #pragma unroll
            for (int nj = 0; nj < 2; ++nj) {
                int col0 = bn + warp_n + nj * 8 + g_col_off;
                if (r0 < cnt) {
                    __nv_bfloat162 v = __floats2bfloat162_rn(
                        c[mi][nj][0] * gscale, c[mi][nj][1] * gscale);
                    *reinterpret_cast<__nv_bfloat162*>(
                        w2_slots + static_cast<size_t>(sm_ts[r0]) * H + col0) = v;
                }
                if (r1 < cnt) {
                    __nv_bfloat162 v = __floats2bfloat162_rn(
                        c[mi][nj][2] * gscale, c[mi][nj][3] * gscale);
                    *reinterpret_cast<__nv_bfloat162*>(
                        w2_slots + static_cast<size_t>(sm_ts[r1]) * H + col0) = v;
                }
            }
        }
        __syncthreads();
    }
}

__global__ void moe_combine_top8_kernel(const __nv_bfloat16* __restrict__ w2_slots,
                                        __nv_bfloat16* __restrict__ out,
                                        int T, int H) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * H) return;
    int t = idx / H;
    int d = idx % H;
    float acc = 0.0f;
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        acc += __bfloat162float(w2_slots[static_cast<size_t>(t * 8 + s) * H + d]);
    }
    out[idx] = __float2bfloat16_rn(acc);
}

// NVFP4 MoE w13 + fused softcapped SiTU * gamma (T=1 fast path)
// Grid: (INTER_SIZE / 4 = 288, T * 8), Block: 128 (4 warps = 4 output features j per block)
// Each warp computes BOTH row 2*j (gate) and row 2*j+1 (up) for one (t, slot)
__global__ void moe_nvfp4_w13_situ_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ w13_weight,       // [128, 2304, 1152]
    const uint8_t* __restrict__ w13_scale,        // [128, 2304, 144] E4M3
    const float* __restrict__ w13_global_scale,   // [128]
    const int32_t* __restrict__ topk_ids,         // [T, 8]
    const float* __restrict__ topk_weights,       // [T, 8]
    __nv_bfloat16* __restrict__ inter_out)        // [T * 8, 1152]
{
    constexpr int K = InklingConfig::HIDDEN;       // 2304
    constexpr int K_PACK = K / 2;                  // 1152 bytes/row
    constexpr int K_GRP = K / 16;                  // 144 groups/row
    constexpr int INTER = InklingConfig::INTER_SIZE; // 1152

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int j = blockIdx.x * 4 + warp;
    if (j >= INTER) return;

    int ts = blockIdx.y;
    int t = ts >> 3;
    int exp_id = topk_ids[ts];
    float gamma = topk_weights[ts];
    float gscale = w13_global_scale[exp_id];

    const __nv_bfloat16* x_row = X + static_cast<size_t>(t) * K;
    size_t r_gate = (static_cast<size_t>(exp_id) * 2304) + (2 * j);
    size_t r_up   = r_gate + 1;
    const uint8_t* wg_ptr = w13_weight + r_gate * K_PACK;
    const uint8_t* wu_ptr = w13_weight + r_up   * K_PACK;
    const uint8_t* sg_ptr = w13_scale  + r_gate * K_GRP;
    const uint8_t* su_ptr = w13_scale  + r_up   * K_GRP;

    float acc_g = 0.0f;
    float acc_u = 0.0f;

    // 144 groups of 16 elements: each lane handles 1 group per iteration (8 bytes = uint2)
    for (int g = lane; g < K_GRP; g += 32) {
        uint2 wg_pack = reinterpret_cast<const uint2*>(wg_ptr)[g];
        uint2 wu_pack = reinterpret_cast<const uint2*>(wu_ptr)[g];
        float sg = e4m3_to_f32(sg_ptr[g]);
        float su = e4m3_to_f32(su_ptr[g]);

        const uint4* xp = reinterpret_cast<const uint4*>(x_row + g * 16);
        uint4 x0 = xp[0];
        uint4 x1 = xp[1];
        const __nv_bfloat162* x2_0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
        const __nv_bfloat162* x2_1 = reinterpret_cast<const __nv_bfloat162*>(&x1);

        float dg = 0.0f, du = 0.0f;
        uint32_t bg0 = wg_pack.x, bg1 = wg_pack.y;
        uint32_t bu0 = wu_pack.x, bu1 = wu_pack.y;
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            float2 xf = __bfloat1622float2(x2_0[u]);
            dg = fmaf(xf.x, e2m1_to_f32(bg0 & 0xFu), dg);
            dg = fmaf(xf.y, e2m1_to_f32((bg0 >> 4) & 0xFu), dg);
            du = fmaf(xf.x, e2m1_to_f32(bu0 & 0xFu), du);
            du = fmaf(xf.y, e2m1_to_f32((bu0 >> 4) & 0xFu), du);
            bg0 >>= 8; bu0 >>= 8;
        }
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            float2 xf = __bfloat1622float2(x2_1[u]);
            dg = fmaf(xf.x, e2m1_to_f32(bg1 & 0xFu), dg);
            dg = fmaf(xf.y, e2m1_to_f32((bg1 >> 4) & 0xFu), dg);
            du = fmaf(xf.x, e2m1_to_f32(bu1 & 0xFu), du);
            du = fmaf(xf.y, e2m1_to_f32((bu1 >> 4) & 0xFu), du);
            bg1 >>= 8; bu1 >>= 8;
        }
        acc_g = fmaf(dg, sg, acc_g);
        acc_u = fmaf(du, su, acc_u);
    }

    float gate_val = round_bf16_f32(warp_reduce_sum(acc_g) * gscale);
    float up_val   = round_bf16_f32(warp_reduce_sum(acc_u) * gscale);
    if (lane == 0) {
        float sig = sigmoid_f32(gate_val);
        float g_cap = softcap_f32(gate_val, InklingConfig::MLP_GATE_CAP);
        float u_cap = softcap_f32(up_val, InklingConfig::MLP_UP_CAP);
        float res = ((g_cap * sig) * u_cap) * gamma;
        inter_out[static_cast<size_t>(ts) * INTER + j] = __float2bfloat16_rn(res);
    }
}

// NVFP4 MoE w2 + fused top-8 combine across slots -> out[T, 2304] BF16
// Grid: (HIDDEN / 4 = 576, T), Block: 128 (4 warps = 4 output dims per block)
// Each warp loops over all 8 routed experts for token t and sums into FP32!
__global__ void moe_nvfp4_w2_combine_kernel(
    const __nv_bfloat16* __restrict__ inter,      // [T * 8, 1152]
    const uint8_t* __restrict__ w2_weight,        // [128, 2304, 576]
    const uint8_t* __restrict__ w2_scale,         // [128, 2304, 72] E4M3
    const float* __restrict__ w2_global_scale,    // [128]
    const int32_t* __restrict__ topk_ids,         // [T, 8]
    __nv_bfloat16* __restrict__ out)              // [T, 2304]
{
    constexpr int H = InklingConfig::HIDDEN;       // 2304
    constexpr int K = InklingConfig::INTER_SIZE;   // 1152
    constexpr int K_PACK = K / 2;                  // 576
    constexpr int K_GRP = K / 16;                  // 72

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= H) return;
    int t = blockIdx.y;

    float total = 0.0f;
    for (int slot = 0; slot < 8; ++slot) {
        int ts = t * 8 + slot;
        int exp_id = topk_ids[ts];
        float gscale = w2_global_scale[exp_id];
        const __nv_bfloat16* x_row = inter + static_cast<size_t>(ts) * K;
        size_t w_row = static_cast<size_t>(exp_id) * H + row;
        const uint8_t* w_ptr = w2_weight + w_row * K_PACK;
        const uint8_t* s_ptr = w2_scale  + w_row * K_GRP;

        float acc = 0.0f;
        for (int g = lane; g < K_GRP; g += 32) {
            uint2 wp = reinterpret_cast<const uint2*>(w_ptr)[g];
            float sc = e4m3_to_f32(s_ptr[g]);
            const uint4* xp = reinterpret_cast<const uint4*>(x_row + g * 16);
            uint4 x0 = xp[0];
            uint4 x1 = xp[1];
            const __nv_bfloat162* x2_0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
            const __nv_bfloat162* x2_1 = reinterpret_cast<const __nv_bfloat162*>(&x1);

            float d = 0.0f;
            uint32_t b0 = wp.x, b1 = wp.y;
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                float2 xf = __bfloat1622float2(x2_0[u]);
                d = fmaf(xf.x, e2m1_to_f32(b0 & 0xFu), d);
                d = fmaf(xf.y, e2m1_to_f32((b0 >> 4) & 0xFu), d);
                b0 >>= 8;
            }
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                float2 xf = __bfloat1622float2(x2_1[u]);
                d = fmaf(xf.x, e2m1_to_f32(b1 & 0xFu), d);
                d = fmaf(xf.y, e2m1_to_f32((b1 >> 4) & 0xFu), d);
                b1 >>= 8;
            }
            acc = fmaf(d, sc, acc);
        }
        float slot_val = round_bf16_f32(warp_reduce_sum(acc) * gscale);
        total += slot_val;
    }

    if (lane == 0) {
        out[static_cast<size_t>(t) * H + row] = __float2bfloat16_rn(total);
    }
}

// MXFP8 MoE w13 + fused softcapped SiTU * gamma (layers 20..23)
__global__ void moe_mxfp8_w13_situ_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ w13_weight,       // [128, 2304, 2304] E4M3
    const uint8_t* __restrict__ w13_scale,        // [128, 2304, 72] E8M0
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    __nv_bfloat16* __restrict__ inter_out) {
    constexpr int K = InklingConfig::HIDDEN;       // 2304
    constexpr int K_GRP = K / 32;                  // 72 groups of 32
    constexpr int INTER = InklingConfig::INTER_SIZE;

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int j = blockIdx.x * 4 + warp;
    if (j >= INTER) return;

    int ts = blockIdx.y;
    int t = ts >> 3;
    int exp_id = topk_ids[ts];
    float gamma = topk_weights[ts];

    const __nv_bfloat16* x_row = X + static_cast<size_t>(t) * K;
    size_t r_gate = (static_cast<size_t>(exp_id) * 2304) + (2 * j);
    size_t r_up   = r_gate + 1;
    const uint8_t* wg_ptr = w13_weight + r_gate * K;
    const uint8_t* wu_ptr = w13_weight + r_up   * K;
    const uint8_t* sg_ptr = w13_scale  + r_gate * K_GRP;
    const uint8_t* su_ptr = w13_scale  + r_up   * K_GRP;

    float acc_g = 0.0f, acc_u = 0.0f;
    for (int g = lane; g < K_GRP; g += 32) {
        float sg = e8m0_to_f32(sg_ptr[g]);
        float su = e8m0_to_f32(su_ptr[g]);
        const uint4* wg_v = reinterpret_cast<const uint4*>(wg_ptr + g * 32);
        const uint4* wu_v = reinterpret_cast<const uint4*>(wu_ptr + g * 32);
        const uint4* xp   = reinterpret_cast<const uint4*>(x_row + g * 32);

        float dg = 0.0f, du = 0.0f;
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            uint4 wg16 = wg_v[half];
            uint4 wu16 = wu_v[half];
            const uint8_t* bg = reinterpret_cast<const uint8_t*>(&wg16);
            const uint8_t* bu = reinterpret_cast<const uint8_t*>(&wu16);
            #pragma unroll
            for (int q = 0; q < 2; ++q) {
                uint4 x8 = xp[half * 2 + q];
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&x8);
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    float2 xf = __bfloat1622float2(x2[u]);
                    int idx = q * 8 + 2 * u;
                    dg = fmaf(xf.x, e4m3_to_f32(bg[idx]), dg);
                    dg = fmaf(xf.y, e4m3_to_f32(bg[idx + 1]), dg);
                    du = fmaf(xf.x, e4m3_to_f32(bu[idx]), du);
                    du = fmaf(xf.y, e4m3_to_f32(bu[idx + 1]), du);
                }
            }
        }
        acc_g = fmaf(dg, sg, acc_g);
        acc_u = fmaf(du, su, acc_u);
    }

    float gate_val = round_bf16_f32(warp_reduce_sum(acc_g));
    float up_val   = round_bf16_f32(warp_reduce_sum(acc_u));
    if (lane == 0) {
        float sig = sigmoid_f32(gate_val);
        float g_cap = softcap_f32(gate_val, InklingConfig::MLP_GATE_CAP);
        float u_cap = softcap_f32(up_val, InklingConfig::MLP_UP_CAP);
        inter_out[static_cast<size_t>(ts) * INTER + j] = __float2bfloat16_rn(((g_cap * sig) * u_cap) * gamma);
    }
}

__global__ void moe_mxfp8_w2_combine_kernel(
    const __nv_bfloat16* __restrict__ inter,
    const uint8_t* __restrict__ w2_weight,        // [128, 2304, 1152] E4M3
    const uint8_t* __restrict__ w2_scale,         // [128, 2304, 36] E8M0
    const int32_t* __restrict__ topk_ids,
    __nv_bfloat16* __restrict__ out) {
    constexpr int H = InklingConfig::HIDDEN;
    constexpr int K = InklingConfig::INTER_SIZE;   // 1152
    constexpr int K_GRP = K / 32;                  // 36

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= H) return;
    int t = blockIdx.y;

    float total = 0.0f;
    for (int slot = 0; slot < 8; ++slot) {
        int ts = t * 8 + slot;
        int exp_id = topk_ids[ts];
        const __nv_bfloat16* x_row = inter + static_cast<size_t>(ts) * K;
        size_t w_row = static_cast<size_t>(exp_id) * H + row;
        const uint8_t* w_ptr = w2_weight + w_row * K;
        const uint8_t* s_ptr = w2_scale  + w_row * K_GRP;

        float acc = 0.0f;
        for (int g = lane; g < K_GRP; g += 32) {
            float sc = e8m0_to_f32(s_ptr[g]);
            const uint4* wv = reinterpret_cast<const uint4*>(w_ptr + g * 32);
            const uint4* xp = reinterpret_cast<const uint4*>(x_row + g * 32);
            float d = 0.0f;
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                uint4 w16 = wv[half];
                const uint8_t* bw = reinterpret_cast<const uint8_t*>(&w16);
                #pragma unroll
                for (int q = 0; q < 2; ++q) {
                    uint4 x8 = xp[half * 2 + q];
                    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&x8);
                    #pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        float2 xf = __bfloat1622float2(x2[u]);
                        int idx = q * 8 + 2 * u;
                        d = fmaf(xf.x, e4m3_to_f32(bw[idx]), d);
                        d = fmaf(xf.y, e4m3_to_f32(bw[idx + 1]), d);
                    }
                }
            }
            acc = fmaf(d, sc, acc);
        }
        total += round_bf16_f32(warp_reduce_sum(acc));
    }

    if (lane == 0) {
        out[static_cast<size_t>(t) * H + row] = __float2bfloat16_rn(total);
    }
}

// ============================================================================
// 7. DSpark Draft & Markov Head Kernels
// ============================================================================

__global__ void dflare_mix_kernel(const __nv_bfloat16* tap0,
                                  const __nv_bfloat16* tap1,
                                  const __nv_bfloat16* tap2,
                                  const __nv_bfloat16* tap3,
                                  const float* __restrict__ alpha,
                                  const __nv_bfloat16* __restrict__ norm_w,
                                  __nv_bfloat16* __restrict__ out,
                                  int H, float eps) {
    __shared__ float smem[32];
    int t = blockIdx.x;
    int tid = threadIdx.x;
    float a0 = alpha[0], a1 = alpha[1], a2 = alpha[2], a3 = alpha[3];
    size_t row = static_cast<size_t>(t) * H;

    float sq = 0.0f;
    for (int d = tid; d < H; d += blockDim.x) {
        float m = a0 * __bfloat162float(tap0[row + d]) +
                  a1 * __bfloat162float(tap1[row + d]) +
                  a2 * __bfloat162float(tap2[row + d]) +
                  a3 * __bfloat162float(tap3[row + d]);
        sq = fmaf(m, m, sq);
    }
    float rstd = rsqrt_approx(block_reduce_sum(sq, smem) / static_cast<float>(H) + eps);
    for (int d = tid; d < H; d += blockDim.x) {
        float m = a0 * __bfloat162float(tap0[row + d]) +
                  a1 * __bfloat162float(tap1[row + d]) +
                  a2 * __bfloat162float(tap2[row + d]) +
                  a3 * __bfloat162float(tap3[row + d]);
        out[row + d] = __float2bfloat16_rn(m * rstd * __bfloat162float(norm_w[d]));
    }
}

__global__ void draft_embed_block_kernel(int32_t anchor_id_imm,
                                         const int32_t* __restrict__ d_anchor_id,
                                         const __nv_bfloat16* __restrict__ embed_uva,
                                         const __nv_bfloat16* __restrict__ embed_norm_w,
                                         const __nv_bfloat16* __restrict__ mask_embed,
                                         __nv_bfloat16* __restrict__ out,
                                         int H, float eps) {
    __shared__ float smem[32];
    int row = blockIdx.x;  // 0..7
    int tid = threadIdx.x;
    if (row == 0) {
        int32_t anchor_id = d_anchor_id ? *d_anchor_id : anchor_id_imm;
        const __nv_bfloat16* src = embed_uva + static_cast<size_t>(anchor_id) * H;
        float sq = 0.0f;
        for (int d = tid; d < H; d += blockDim.x) {
            float v = __bfloat162float(src[d]);
            sq = fmaf(v, v, sq);
        }
        float rstd = rsqrt_approx(block_reduce_sum(sq, smem) / static_cast<float>(H) + eps);
        for (int d = tid; d < H; d += blockDim.x) {
            out[d] = __float2bfloat16_rn(__bfloat162float(src[d]) * rstd * __bfloat162float(embed_norm_w[d]));
        }
    } else {
        __nv_bfloat16* dst = out + static_cast<size_t>(row) * H;
        for (int d = tid; d < H; d += blockDim.x) dst[d] = mask_embed[d];
    }
}

__global__ void add_rms_norm_kernel(__nv_bfloat16* __restrict__ residual,
                                    const __nv_bfloat16* __restrict__ x,
                                    const __nv_bfloat16* __restrict__ norm_w,
                                    __nv_bfloat16* __restrict__ out,
                                    int H, float eps) {
    __shared__ float smem[32];
    int t = blockIdx.x;
    int tid = threadIdx.x;
    size_t row = static_cast<size_t>(t) * H;
    float sq = 0.0f;
    for (int d = tid; d < H; d += blockDim.x) {
        float r = __bfloat162float(residual[row + d]) + __bfloat162float(x[row + d]);
        residual[row + d] = __float2bfloat16_rn(r);
        sq = fmaf(r, r, sq);
    }
    float rstd = rsqrt_approx(block_reduce_sum(sq, smem) / static_cast<float>(H) + eps);
    for (int d = tid; d < H; d += blockDim.x) {
        float r = __bfloat162float(residual[row + d]);
        out[row + d] = __float2bfloat16_rn(r * rstd * __bfloat162float(norm_w[d]));
    }
}

// Per-head Q/K RMSNorm (rounded to BF16) + NeoX RoPE on qkv [T, 5120]
// Grid: (T, 32 [24 Q + 8 K]), Block: 64 (1 thread per pair (i, i+64))
__global__ void draft_qk_norm_rope_kernel(__nv_bfloat16* __restrict__ qkv,
                                          const __nv_bfloat16* __restrict__ q_norm_w,
                                          const __nv_bfloat16* __restrict__ k_norm_w,
                                          int start_pos_imm,
                                          const int32_t* __restrict__ d_start_pos,
                                          float rope_theta, float eps) {
    __shared__ float smem[32];
    int t = blockIdx.x;
    int h = blockIdx.y;
    int i = threadIdx.x;  // 0..63
    int start_pos = d_start_pos ? *d_start_pos : start_pos_imm;
    int pos = start_pos + t;

    bool is_q = (h < 24);
    int col0 = is_q ? (h * 128) : (3072 + (h - 24) * 128);
    __nv_bfloat16* row = qkv + static_cast<size_t>(t) * 5120 + col0;
    const __nv_bfloat16* nw = is_q ? q_norm_w : k_norm_w;

    float v1 = __bfloat162float(row[i]);
    float v2 = __bfloat162float(row[i + 64]);
    float sq = block_reduce_sum(v1 * v1 + v2 * v2, smem);
    float inv = 1.0f / sqrtf(sq / 128.0f + eps);

    float x1 = round_bf16_f32(v1 * inv * __bfloat162float(nw[i]));
    float x2 = round_bf16_f32(v2 * inv * __bfloat162float(nw[i + 64]));

    float freq = powf(rope_theta, -static_cast<float>(2 * i) / 128.0f);
    float angle = static_cast<float>(pos) * freq;
    float c, s;
    __sincosf(angle, &s, &c);
    row[i]      = __float2bfloat16_rn(x1 * c - x2 * s);
    row[i + 64] = __float2bfloat16_rn(x2 * c + x1 * s);
}

// Store draft context (with k_norm_ctx + NeoX RoPE) or block self KV
// Local (`IS_LOCAL == true`): BF16 ring buffer; Global (`IS_LOCAL == false`): FP8 E4M3 paged cache
// Grid: (T, 8), Block: 64
template <bool IS_LOCAL>
__global__ void draft_store_kv_kernel(const __nv_bfloat16* __restrict__ kv_in, int ld_kv, int k_off, int v_off,
                                      const __nv_bfloat16* __restrict__ k_norm_w,
                                      void* __restrict__ k_cache_raw,
                                      void* __restrict__ v_cache_raw,
                                      const int32_t* __restrict__ page_table,
                                      int page_size, int swa_cap,
                                      bool apply_norm_rope,
                                      int start_pos_imm,
                                      const int32_t* __restrict__ d_start_pos,
                                      float rope_theta, float eps) {
    __shared__ float smem[32];
    int t = blockIdx.x;
    int h = blockIdx.y;
    int i = threadIdx.x;  // 0..63
    int start_pos = d_start_pos ? *d_start_pos : start_pos_imm;
    int pos = start_pos + t;

    const __nv_bfloat16* k_src = kv_in + static_cast<size_t>(t) * ld_kv + k_off + h * 128;
    const __nv_bfloat16* v_src = kv_in + static_cast<size_t>(t) * ld_kv + v_off + h * 128;

    float k1 = __bfloat162float(k_src[i]);
    float k2 = __bfloat162float(k_src[i + 64]);
    if (apply_norm_rope) {
        float sq = block_reduce_sum(k1 * k1 + k2 * k2, smem);
        float inv = 1.0f / sqrtf(sq / 128.0f + eps);
        k1 = round_bf16_f32(k1 * inv * __bfloat162float(k_norm_w[i]));
        k2 = round_bf16_f32(k2 * inv * __bfloat162float(k_norm_w[i + 64]));
        float freq = powf(rope_theta, -static_cast<float>(2 * i) / 128.0f);
        float angle = static_cast<float>(pos) * freq;
        float c, s;
        __sincosf(angle, &s, &c);
        float o1 = k1 * c - k2 * s;
        float o2 = k2 * c + k1 * s;
        k1 = o1; k2 = o2;
    }

    if constexpr (IS_LOCAL) {
        __nv_bfloat16* k_cache = static_cast<__nv_bfloat16*>(k_cache_raw);
        __nv_bfloat16* v_cache = static_cast<__nv_bfloat16*>(v_cache_raw);
        size_t dst_off = (static_cast<size_t>(pos % swa_cap) * 8 + h) * 128;
        k_cache[dst_off + i]      = __float2bfloat16_rn(k1);
        k_cache[dst_off + i + 64] = __float2bfloat16_rn(k2);
        v_cache[dst_off + i]      = v_src[i];
        v_cache[dst_off + i + 64] = v_src[i + 64];
    } else {
        uint8_t* k_cache = static_cast<uint8_t*>(k_cache_raw);
        uint8_t* v_cache = static_cast<uint8_t*>(v_cache_raw);
        int pg = page_table[pos / page_size];
        size_t dst_off = ((static_cast<size_t>(pg) * page_size + (pos % page_size)) * 8 + h) * 128;
        k_cache[dst_off + i]      = f32_to_e4m3(k1);
        k_cache[dst_off + i + 64] = f32_to_e4m3(k2);
        v_cache[dst_off + i]      = f32_to_e4m3(__bfloat162float(v_src[i]));
        v_cache[dst_off + i + 64] = f32_to_e4m3(__bfloat162float(v_src[i + 64]));
    }
}

// Draft bidirectional block attention: 8 tokens x 24 heads = 192 warps (all see [k_lo, seq_len))
template <bool IS_LOCAL>
__global__ void draft_block_attention_kernel(const __nv_bfloat16* __restrict__ q,
                                             const void* __restrict__ k_cache_raw,
                                             const void* __restrict__ v_cache_raw,
                                             const int32_t* __restrict__ page_table,
                                             int page_size, int swa_cap,
                                             int seq_len_imm,
                                             const int32_t* __restrict__ d_anchor_pos,
                                             __nv_bfloat16* __restrict__ out) {
    int warp_id = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    if (warp_id >= 8 * 24) return;
    int t = warp_id / 24;
    int h = warp_id % 24;
    int kv_h = h / 3;
    int lane = threadIdx.x & 31;
    int seq_len = d_anchor_pos ? (*d_anchor_pos + InklingConfig::DRAFT_BLOCK_SIZE) : seq_len_imm;

    const __nv_bfloat16* q_ptr = q + static_cast<size_t>(t) * 5120 + h * 128;
    const float qk_scale = rsqrt_approx(128.0f);
    float qv[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) qv[i] = __bfloat162float(q_ptr[lane * 4 + i]);

    int win = InklingConfig::SLIDING_WINDOW + InklingConfig::DRAFT_BLOCK_SIZE;
    int k_lo = IS_LOCAL ? max(0, seq_len - win) : 0;

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float acc[4] = {};

    for (int kp = k_lo; kp < seq_len; ++kp) {
        float kf0, kf1, kf2, kf3;
        float vf0, vf1, vf2, vf3;
        if constexpr (IS_LOCAL) {
            const __nv_bfloat16* k_cache = static_cast<const __nv_bfloat16*>(k_cache_raw);
            const __nv_bfloat16* v_cache = static_cast<const __nv_bfloat16*>(v_cache_raw);
            size_t kv_base = (static_cast<size_t>(kp % swa_cap) * 8 + kv_h) * 128 + lane * 4;
            const __nv_bfloat16* kp_ptr = k_cache + kv_base;
            const __nv_bfloat16* vp_ptr = v_cache + kv_base;
            kf0 = __bfloat162float(kp_ptr[0]);
            kf1 = __bfloat162float(kp_ptr[1]);
            kf2 = __bfloat162float(kp_ptr[2]);
            kf3 = __bfloat162float(kp_ptr[3]);
            vf0 = __bfloat162float(vp_ptr[0]);
            vf1 = __bfloat162float(vp_ptr[1]);
            vf2 = __bfloat162float(vp_ptr[2]);
            vf3 = __bfloat162float(vp_ptr[3]);
        } else {
            const uint8_t* k_cache = static_cast<const uint8_t*>(k_cache_raw);
            const uint8_t* v_cache = static_cast<const uint8_t*>(v_cache_raw);
            int pg = page_table[kp / page_size];
            size_t kv_base = ((static_cast<size_t>(pg) * page_size + (kp % page_size)) * 8 + kv_h) * 128 + lane * 4;
            uint32_t k4 = *reinterpret_cast<const uint32_t*>(k_cache + kv_base);
            uint32_t v4 = *reinterpret_cast<const uint32_t*>(v_cache + kv_base);
            kf0 = e4m3_to_f32(k4 & 0xFFu);
            kf1 = e4m3_to_f32((k4 >> 8) & 0xFFu);
            kf2 = e4m3_to_f32((k4 >> 16) & 0xFFu);
            kf3 = e4m3_to_f32((k4 >> 24) & 0xFFu);
            vf0 = e4m3_to_f32(v4 & 0xFFu);
            vf1 = e4m3_to_f32((v4 >> 8) & 0xFFu);
            vf2 = e4m3_to_f32((v4 >> 16) & 0xFFu);
            vf3 = e4m3_to_f32((v4 >> 24) & 0xFFu);
        }

        float dot = qv[0] * kf0 + qv[1] * kf1 + qv[2] * kf2 + qv[3] * kf3;
        dot = warp_reduce_sum(dot) * qk_scale;

        float m_new = fmaxf(m_i, dot);
        float alpha = (m_i == -INFINITY) ? 0.0f : expf(m_i - m_new);
        float p = expf(dot - m_new);
        l_i = l_i * alpha + p;
        m_i = m_new;

        acc[0] = acc[0] * alpha + p * vf0;
        acc[1] = acc[1] * alpha + p * vf1;
        acc[2] = acc[2] * alpha + p * vf2;
        acc[3] = acc[3] * alpha + p * vf3;
    }

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    __nv_bfloat16* o_ptr = out + static_cast<size_t>(t) * 3072 + h * 128;
    #pragma unroll
    for (int i = 0; i < 4; ++i) o_ptr[lane * 4 + i] = __float2bfloat16_rn(acc[i] * inv_l);
}

__global__ void silu_mul_kernel(const __nv_bfloat16* __restrict__ gate_up,
                                __nv_bfloat16* __restrict__ out,
                                int T, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = T * N;
    if (idx >= total) return;
    int t = idx / N;
    int c = idx % N;
    float g = __bfloat162float(gate_up[static_cast<size_t>(t) * (2 * N) + c]);
    float u = __bfloat162float(gate_up[static_cast<size_t>(t) * (2 * N) + N + c]);
    float silu = g / (1.0f + expf(-g));
    out[idx] = __float2bfloat16_rn(silu * u);
}

__global__ void add_bias_f32_kernel(float* __restrict__ out, const float* __restrict__ bias, int M, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N) return;
    out[idx] += bias[idx % N];
}

// Single-block Markov step: 256 threads (1 per rank dim c in 0..255)
__global__ void markov_step_kernel(const __nv_bfloat16* __restrict__ state_in,
                                   int32_t prev_token_imm,
                                   const int32_t* __restrict__ prev_token_dev,
                                   const __nv_bfloat16* __restrict__ markov_w1_uva,
                                   const float* __restrict__ ctx_step,
                                   const __nv_bfloat16* __restrict__ rnn_proj_step,
                                   __nv_bfloat16* __restrict__ state_out,
                                   __nv_bfloat16* __restrict__ latent_out) {
    constexpr int R = InklingConfig::MARKOV_RANK;  // 256
    __shared__ float s_in[2 * R];
    int c = threadIdx.x;
    int32_t prev_token = prev_token_dev ? prev_token_dev[0] : prev_token_imm;
    s_in[c] = __bfloat162float(state_in[c]);
    s_in[R + c] = __bfloat162float(markov_w1_uva[static_cast<size_t>(prev_token) * R + c]);
    __syncthreads();

    float raw[3];
    #pragma unroll 1
    for (int k = 0; k < 3; ++k) {
        int row = k * R + c;
        const __nv_bfloat16* wrow = rnn_proj_step + static_cast<size_t>(row) * (2 * R);
        float acc = ctx_step[row];
        #pragma unroll 4
        for (int j = 0; j < 2 * R; ++j) {
            acc = fmaf(s_in[j], __bfloat162float(wrow[j]), acc);
        }
        raw[k] = round_bf16_f32(acc);
    }

    // Exact match to vllm/models/inkling2/nvidia/ops/dspark.py _markov_gate_kernel
    float gate = round_bf16_f32(1.0f / (1.0f + expf(-raw[0])));
    float cand = round_bf16_f32(tanhf(raw[1]));
    float keep = round_bf16_f32(gate * s_in[c]);
    float upd  = round_bf16_f32(round_bf16_f32(1.0f - gate) * cand);
    state_out[c] = __float2bfloat16_rn(keep + upd);
    latent_out[c] = __float2bfloat16_rn(tanhf(raw[2]));
}

// Coalesced half-warp-per-row Markov logits + argmax over unpadded_vocab (200058):
// 16 threads read one contiguous 256-byte row of fold_w_i8[v, 0..255] with 100% DRAM coalescing!
__global__ void markov_logits_stage1_kernel(
    const float* __restrict__ base_logits,
    const float* __restrict__ fold_bias,
    const __nv_bfloat16* __restrict__ latent,
    const int8_t* __restrict__ fold_w_i8,
    const float* __restrict__ fold_w_scale,
    float* __restrict__ logits_out,
    float* __restrict__ block_max_val,
    int32_t* __restrict__ block_max_idx,
    int V, float softcap) {
    constexpr int R = InklingConfig::MARKOV_RANK;  // 256
    __shared__ float s_lat[R];
    __shared__ float s_val[16];
    __shared__ int32_t s_idx[16];

    int tid = threadIdx.x;  // 0..255 (16 half-warps of 16 threads)
    s_lat[tid] = __bfloat162float(latent[tid]);
    __syncthreads();

    int hw = tid >> 4;      // 0..15
    int lane16 = tid & 15;  // 0..15 (reads 16 bytes = int4)

    float lat16[16];
    #pragma unroll
    for (int u = 0; u < 16; ++u) lat16[u] = s_lat[lane16 * 16 + u];

    float best_v = -INFINITY;
    int32_t best_i = 0;

    int stride = gridDim.x * 16;
    for (int v = blockIdx.x * 16 + hw; v < V; v += stride) {
        int4 q16 = reinterpret_cast<const int4*>(fold_w_i8 + static_cast<size_t>(v) * R)[lane16];
        const int8_t* qb = reinterpret_cast<const int8_t*>(&q16);
        float dot = 0.0f;
        #pragma unroll
        for (int u = 0; u < 16; ++u) {
            dot = fmaf(lat16[u], static_cast<float>(qb[u]), dot);
        }
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        }
        if (lane16 == 0) {
            float bias = dot * fold_w_scale[v] + fold_bias[v];
            float x = round_bf16_f32(base_logits[v] + bias);
            float lg = softcap * tanhf(x / softcap);
            if (logits_out) logits_out[v] = lg;
            if (lg > best_v) {
                best_v = lg;
                best_i = v;
            }
        }
    }

    if (lane16 == 0) {
        s_val[hw] = best_v;
        s_idx[hw] = best_i;
    }
    __syncthreads();
    if (tid == 0) {
        float bv = s_val[0];
        int32_t bi = s_idx[0];
        #pragma unroll
        for (int k = 1; k < 16; ++k) {
            if (s_val[k] > bv) {
                bv = s_val[k];
                bi = s_idx[k];
            }
        }
        block_max_val[blockIdx.x] = bv;
        block_max_idx[blockIdx.x] = bi;
    }
}

__global__ void argmax_reduce_stage2_kernel(const float* __restrict__ bval,
                                            const int32_t* __restrict__ bidx,
                                            int n, int32_t* __restrict__ out) {
    float best_v = -INFINITY;
    int32_t best_i = 0;
    for (int i = 0; i < n; ++i) {
        if (bval[i] > best_v) {
            best_v = bval[i];
            best_i = bidx[i];
        }
    }
    out[0] = best_i;
}

// Within a thread IDs are visited in ascending order. Across threads the
// shuffle and shared-memory trees visit IDs out of order.
__device__ __forceinline__ bool better_f32(float value, int32_t id, float best, int32_t best_id) {
    return value > best || (value == best && id < best_id);
}

__global__ void argmax_f32_kernel(const float* __restrict__ logits,
                                  int32_t* __restrict__ out_ids,
                                  int V, int ld) {
    __shared__ float s_val[256];
    __shared__ int32_t s_idx[256];
    int t = blockIdx.x;
    int tid = threadIdx.x;
    const float* row = logits + static_cast<size_t>(t) * ld;

    float best_v = -INFINITY;
    int32_t best_i = 0;
    for (int v = tid; v < V; v += blockDim.x) {
        float x = row[v];
        if (x > best_v) {
            best_v = x;
            best_i = v;
        }
    }
    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && better_f32(s_val[tid + s], s_idx[tid + s], s_val[tid], s_idx[tid])) {
            s_val[tid] = s_val[tid + s];
            s_idx[tid] = s_idx[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) out_ids[t] = s_idx[0];
}

}  // namespace

// ============================================================================
// Host launch wrappers
// ============================================================================

void launch_bf16_gemm(const __nv_bfloat16* X, const __nv_bfloat16* W,
                      __nv_bfloat16* Y_bf16, float* Y_f32,
                      int M, int N, int K, int ld_x, int ld_y,
                      cudaStream_t stream) {
    launch_bf16_gemm_impl(X, W, Y_bf16, Y_f32, 1, M, N, K, ld_x, ld_y, 0, 0, 0, stream);
}

void launch_bf16_bmm(const __nv_bfloat16* X, const __nv_bfloat16* W,
                     __nv_bfloat16* Y_bf16, float* Y_f32,
                     int S, int M, int N, int K, cudaStream_t stream) {
    launch_bf16_gemm_impl(X, W, Y_bf16, Y_f32, S, M, N, K, K, N,
                          static_cast<size_t>(M) * K,
                          static_cast<size_t>(N) * K,
                          static_cast<size_t>(M) * N, stream);
}

void launch_int8_linear(const __nv_bfloat16* X,
                        const int8_t* W_i8, const float* W_scale,
                        const float* bias_f32,
                        __nv_bfloat16* Y_bf16, float* Y_f32,
                        int M, int N, int K, float softcap,
                        cudaStream_t stream) {
    if (M <= 0 || N <= 0) return;
    int gx = (N + 3) / 4;
    if (M == 1) {
        int8_linear_small_m_kernel<1><<<gx, 128, 0, stream>>>(
            X, W_i8, W_scale, bias_f32, Y_bf16, Y_f32, M, N, K, softcap);
    } else if (M <= 4) {
        int8_linear_small_m_kernel<4><<<gx, 128, 0, stream>>>(
            X, W_i8, W_scale, bias_f32, Y_bf16, Y_f32, M, N, K, softcap);
    } else if ((K & 31) == 0 && (M > 8 || softcap == 0.0f)) {
        // Keep the single-token reduction order for softcapped DSpark verification.
        dim3 grid((N + 63) / 64, (M + 15) / 16);
        int8_linear_mma_m16_kernel<<<grid, 128, 0, stream>>>(
            X, W_i8, W_scale, bias_f32, Y_bf16, Y_f32, M, N, K, softcap);
    } else if (M <= 8) {
        int8_linear_small_m_kernel<8><<<gx, 128, 0, stream>>>(
            X, W_i8, W_scale, bias_f32, Y_bf16, Y_f32, M, N, K, softcap);
    } else {
        dim3 grid(gx, (M + 7) / 8);
        int8_linear_tiled_kernel<<<grid, 128, 0, stream>>>(
            X, W_i8, W_scale, bias_f32, Y_bf16, Y_f32, M, N, K, softcap);
    }
}

void launch_embed_rms_norm(const int32_t* token_ids,
                           const __nv_bfloat16* embed_uva,
                           const __nv_bfloat16* norm_w,
                           __nv_bfloat16* out,
                           int T, int H, float eps,
                           cudaStream_t stream) {
    if (T <= 0) return;
    embed_rms_norm_kernel<<<T, 256, 0, stream>>>(token_ids, embed_uva, norm_w, out, H, eps);
}

void launch_rms_norm(const __nv_bfloat16* X, const __nv_bfloat16* W,
                     __nv_bfloat16* Y, int T, int H, float eps,
                     cudaStream_t stream) {
    if (T <= 0) return;
    rms_norm_kernel<<<T, 256, 0, stream>>>(X, W, Y, H, eps);
}

void launch_attn_res(const __nv_bfloat16* stack, size_t stack_stride_elems, int n_stack,
                     const __nv_bfloat16* last, const __nv_bfloat16* addend,
                     const float* queries, int num_queries,
                     const __nv_bfloat16* norm_w,
                     __nv_bfloat16* out_bf16, float* out_f32,
                     int T, int H, float eps,
                     cudaStream_t stream) {
    if (T <= 0 || num_queries <= 0) return;
    dim3 grid(num_queries, T);
    auto launch = [&]<int Sources>() {
        attn_res_kernel<Sources><<<grid, 256, 0, stream>>>(
            stack, stack_stride_elems, n_stack, last, addend, queries,
            norm_w, out_bf16, out_f32, T, H, eps);
    };
    if (H == InklingConfig::HIDDEN) {
        switch (n_stack) {
            case 1: return launch.template operator()<2>();
            case 2: return launch.template operator()<3>();
            case 3: return launch.template operator()<4>();
            case 4: return launch.template operator()<5>();
        }
    }
    launch.template operator()<0>();
}

void launch_pair_rms_norm(const float* dest, int dest_streams,
                          const float* msg, __nv_bfloat16* out,
                          int S, int T, int H, float eps,
                          cudaStream_t stream) {
    if (S <= 0 || T <= 0) return;
    dim3 grid(S, T);
    pair_rms_norm_kernel<<<grid, 256, 0, stream>>>(dest, dest_streams, msg, out, T, H, eps);
}

void launch_blend_rms_norm(const float* dest, int dest_streams,
                           const float* msg, const float* gain_forget,
                           const __nv_bfloat16* norm_w, int norm_w_streams,
                           __nv_bfloat16* out,
                           int S, int T, int H, float eps,
                           cudaStream_t stream) {
    if (S <= 0 || T <= 0) return;
    dim3 grid(S, T);
    blend_rms_norm_kernel<<<grid, 256, 0, stream>>>(
        dest, dest_streams, msg, gain_forget, norm_w, norm_w_streams, out, T, H, eps);
}

__global__ void commit_conv_hist_kernel(const __nv_bfloat16* __restrict__ hist,
                                        __nv_bfloat16* __restrict__ state,
                                        int num_streams, int dim, int commit_count) {
    int s = blockIdx.x;
    int tid = threadIdx.x;
    const __nv_bfloat16* h_ptr = hist + static_cast<size_t>(s) * 11 * dim;
    __nv_bfloat16* st_ptr = state + static_cast<size_t>(s) * 3 * dim;
    for (int d = tid; d < dim; d += blockDim.x) {
        st_ptr[0 * dim + d] = h_ptr[(commit_count + 0) * dim + d];
        st_ptr[1 * dim + d] = h_ptr[(commit_count + 1) * dim + d];
        st_ptr[2 * dim + d] = h_ptr[(commit_count + 2) * dim + d];
    }
}

void launch_hidden_sconv(const __nv_bfloat16* x,
                         const __nv_bfloat16* weight,
                         __nv_bfloat16* conv_state,
                         __nv_bfloat16* verify_hist,
                         const __nv_bfloat16* addend,
                         const __nv_bfloat16* residual,
                         __nv_bfloat16* out,
                         int T, int H, int start_pos,
                         cudaStream_t stream,
                         const int32_t* d_start_pos) {
    if (T <= 0) return;
    int blocks = (H + 255) / 256;
    if (T >= 16 && verify_hist == nullptr) {
        hidden_sconv_parallel_kernel<<<dim3(blocks, T), 256, 0, stream>>>(
            x, weight, conv_state, addend, residual, out, T, H, start_pos, d_start_pos);
        hidden_sconv_state_tail_kernel<<<blocks, 256, 0, stream>>>(x, conv_state, T, H);
        return;
    }
    hidden_sconv_kernel<<<blocks, 256, 0, stream>>>(
        x, weight, conv_state, verify_hist, addend, residual, out, T, H, start_pos, d_start_pos);
}

void launch_attn_prologue(const __nv_bfloat16* qkvr,
                          const __nv_bfloat16* k_in,
                          const __nv_bfloat16* v_in,
                          int ld_qkvr, int ld_k, int ld_v,
                          const __nv_bfloat16* q_scale,
                          const __nv_bfloat16* r_scale,
                          const __nv_bfloat16* k_sconv_w,
                          const __nv_bfloat16* v_sconv_w,
                          const __nv_bfloat16* k_dyn,
                          const __nv_bfloat16* v_dyn,
                          __nv_bfloat16* kv_conv_state,
                          __nv_bfloat16* kv_verify_hist,
                          __nv_bfloat16* q_out,
                          __nv_bfloat16* r_out,
                          void* k_cache,
                          __half* k_scale,
                          void* v_cache,
                          __half* v_scale,
                          const int32_t* page_table,
                          int page_size, int swa_cap,
                          bool is_local,
                          int T, int start_pos,
                          cudaStream_t stream,
                          const int32_t* d_start_pos) {
    if (T <= 0) return;
    dim3 qr_grid(T, InklingConfig::NUM_HEADS);
    qr_clip_kernel<<<qr_grid, 32, 0, stream>>>(
        qkvr, ld_qkvr, q_scale, r_scale, q_out, r_out, !is_local, start_pos, d_start_pos);

    if (T >= 16 && kv_verify_hist == nullptr && (!is_local || T <= swa_cap)) {
        dim3 kv_pgrid(InklingConfig::NUM_KV_HEADS, 2, T);
        if (is_local) {
            kv_sconv_store_local_bf16_parallel_kernel<<<kv_pgrid, 128, 0, stream>>>(
                k_in, ld_k, v_in, ld_v, k_sconv_w, v_sconv_w,
                kv_conv_state,
                static_cast<__nv_bfloat16*>(k_cache), static_cast<__nv_bfloat16*>(v_cache),
                swa_cap, T, start_pos, d_start_pos);
        } else {
            kv_sconv_store_global_wht4_parallel_kernel<<<kv_pgrid, 32, 0, stream>>>(
                k_in, ld_k, v_in, ld_v, k_sconv_w, v_sconv_w, k_dyn, v_dyn,
                kv_conv_state,
                static_cast<uint8_t*>(k_cache), k_scale,
                static_cast<uint8_t*>(v_cache), v_scale,
                page_table, page_size, T, start_pos, d_start_pos);
        }
        kv_sconv_state_tail_kernel<<<dim3(InklingConfig::NUM_KV_HEADS, 2), 128, 0, stream>>>(
            k_in, ld_k, v_in, ld_v, kv_conv_state, T);
        return;
    }
    dim3 kv_grid(InklingConfig::NUM_KV_HEADS, 2);
    if (is_local) {
        kv_sconv_store_local_bf16_kernel<<<kv_grid, 128, 0, stream>>>(
            k_in, ld_k, v_in, ld_v, k_sconv_w, v_sconv_w,
            kv_conv_state, kv_verify_hist,
            static_cast<__nv_bfloat16*>(k_cache), static_cast<__nv_bfloat16*>(v_cache),
            swa_cap, T, start_pos, d_start_pos);
    } else {
        kv_sconv_store_global_wht4_kernel<<<kv_grid, 32, 0, stream>>>(
            k_in, ld_k, v_in, ld_v, k_sconv_w, v_sconv_w, k_dyn, v_dyn,
            kv_conv_state, kv_verify_hist,
            static_cast<uint8_t*>(k_cache), k_scale,
            static_cast<uint8_t*>(v_cache), v_scale,
            page_table, page_size, T, start_pos, d_start_pos);
    }
}

void launch_commit_conv_hist(const __nv_bfloat16* hidden_hist,
                             __nv_bfloat16* hidden_state,
                             const __nv_bfloat16* kv_hist,
                             __nv_bfloat16* kv_state,
                             int num_visits, int commit_count,
                             cudaStream_t stream) {
    commit_conv_hist_kernel<<<num_visits * 2, 256, 0, stream>>>(
        hidden_hist, hidden_state, num_visits * 2, InklingConfig::HIDDEN, commit_count);
    commit_conv_hist_kernel<<<num_visits * 2, 256, 0, stream>>>(
        kv_hist, kv_state, num_visits * 2, 1024, commit_count);
}

void launch_rel_attention(const __nv_bfloat16* q,
                          const void* k_cache,
                          const __half* k_scale,
                          const void* v_cache,
                          const __half* v_scale,
                          const __nv_bfloat16* rel_bias,
                          const __nv_bfloat16* gate, int ld_gate,
                          const __nv_bfloat16* sink, int ld_sink,
                          const int32_t* page_table,
                          int page_size, int swa_cap,
                          bool is_local,
                          int T, int start_pos,
                          __nv_bfloat16* out,
                          float* split_out_buf,
                          float* split_lse_buf,
                          cudaStream_t stream,
                          const int32_t* d_start_pos) {
    if (T <= 0) return;
    int max_pos = start_pos + T - 1;
    bool use_splitk = (T <= 8 && split_out_buf && split_lse_buf &&
                       (d_start_pos != nullptr || max_pos >= 256));
    if (use_splitk) {
        int num_splits;
        if (d_start_pos != nullptr) {
            // Keep DSpark's eight causal rows on the same reduction tree
            // as serial decode. Eight local splits can change BF16 rounding
            // and eventually the greedy token, even on a short prefix.
            num_splits = 16;
        } else {
            int eff_len = is_local ? std::min(max_pos + 1, InklingConfig::SLIDING_WINDOW) : (max_pos + 1);
            num_splits = std::min(32, std::max(2, (eff_len + 63) / 64));
        }
        int tkv = T * InklingConfig::NUM_KV_HEADS;
        int th = T * InklingConfig::NUM_HEADS;
        dim3 g1(num_splits, tkv);
        if (is_local) {
            rel_attention_splitk_kernel<true><<<g1, 32, 0, stream>>>(
                q, k_cache, k_scale, v_cache, v_scale, rel_bias, page_table, page_size, swa_cap,
                num_splits, T, start_pos, d_start_pos, split_out_buf, split_lse_buf);
            rel_attention_splitk_reduce_kernel<true><<<th, 32, 0, stream>>>(
                split_out_buf, split_lse_buf, gate, ld_gate, sink, ld_sink, num_splits, out);
        } else {
            rel_attention_splitk_kernel<false><<<g1, 32, 0, stream>>>(
                q, k_cache, k_scale, v_cache, v_scale, rel_bias, page_table, page_size, swa_cap,
                num_splits, T, start_pos, d_start_pos, split_out_buf, split_lse_buf);
            rel_attention_splitk_reduce_kernel<false><<<th, 32, 0, stream>>>(
                split_out_buf, split_lse_buf, gate, ld_gate, sink, ld_sink, num_splits, out);
        }
    } else if (T >= 16 && d_start_pos == nullptr) {
        dim3 grid((T + 63) / 64, InklingConfig::NUM_HEADS);
        if (is_local) {
            rel_attention_prefill_mma_kernel<true><<<grid, 128, 0, stream>>>(
                q, k_cache, k_scale, v_cache, v_scale, rel_bias, gate, ld_gate, sink, ld_sink,
                page_table, page_size, swa_cap, T, start_pos, out);
        } else {
            rel_attention_prefill_mma_kernel<false><<<grid, 128, 0, stream>>>(
                q, k_cache, k_scale, v_cache, v_scale, rel_bias, gate, ld_gate, sink, ld_sink,
                page_table, page_size, swa_cap, T, start_pos, out);
        }
    } else {
        int total_warps = T * InklingConfig::NUM_KV_HEADS;
        int blocks = (total_warps + 3) / 4;
        if (is_local) {
            rel_attention_warp_kernel<true><<<blocks, 128, 0, stream>>>(
                q, k_cache, k_scale, v_cache, v_scale, rel_bias, gate, ld_gate, sink, ld_sink,
                page_table, page_size, swa_cap, T, start_pos, d_start_pos, out);
        } else {
            rel_attention_warp_kernel<false><<<blocks, 128, 0, stream>>>(
                q, k_cache, k_scale, v_cache, v_scale, rel_bias, gate, ld_gate, sink, ld_sink,
                page_table, page_size, swa_cap, T, start_pos, d_start_pos, out);
        }
    }
}

void launch_moe_route(const float* router_logits,
                      const float* bias,
                      int32_t* topk_ids,
                      float* topk_weights,
                      int T, float route_scale,
                      cudaStream_t stream) {
    if (T <= 0) return;
    moe_route_kernel<<<T, 128, 0, stream>>>(router_logits, bias, topk_ids, topk_weights, route_scale);
}

void launch_moe_nvfp4_w13_situ(const __nv_bfloat16* X,
                               const uint8_t* w13_weight,
                               const uint8_t* w13_scale,
                               const float* w13_global_scale,
                               const int32_t* topk_ids,
                               const float* topk_weights,
                               int32_t* exp_offsets,
                               int32_t* exp_sorted_ts,
                               __nv_bfloat16* inter_out,
                               int T,
                               cudaStream_t stream) {
    if (T <= 0) return;
    if (T == 1 || !exp_offsets || !exp_sorted_ts) {
        dim3 grid(InklingConfig::INTER_SIZE / 4, T * InklingConfig::TOPK);
        moe_nvfp4_w13_situ_kernel<<<grid, 128, 0, stream>>>(
            X, w13_weight, w13_scale, w13_global_scale, topk_ids, topk_weights, inter_out);
    } else if (T >= 16) {
        moe_group_experts_kernel<<<1, 128, 0, stream>>>(
            topk_ids, exp_offsets, exp_sorted_ts, T * InklingConfig::TOPK);
        dim3 grid(InklingConfig::HIDDEN / 64, InklingConfig::NUM_EXPERTS);
        moe_w13_situ_mma_kernel<false><<<grid, 128, 0, stream>>>(
            X, w13_weight, w13_scale, w13_global_scale, topk_weights,
            exp_offsets, exp_sorted_ts, inter_out);
    } else {
        moe_group_experts_kernel<<<1, 128, 0, stream>>>(
            topk_ids, exp_offsets, exp_sorted_ts, T * InklingConfig::TOPK);
        dim3 grid(InklingConfig::INTER_SIZE / 4, InklingConfig::NUM_EXPERTS);
        moe_nvfp4_w13_situ_grouped_kernel<<<grid, 128, 0, stream>>>(
            X, w13_weight, w13_scale, w13_global_scale, topk_weights,
            exp_offsets, exp_sorted_ts, inter_out);
    }
}

void launch_moe_nvfp4_w2_combine(const __nv_bfloat16* inter,
                                 const uint8_t* w2_weight,
                                 const uint8_t* w2_scale,
                                 const float* w2_global_scale,
                                 const int32_t* topk_ids,
                                 const int32_t* exp_offsets,
                                 const int32_t* exp_sorted_ts,
                                 __nv_bfloat16* w2_slots,
                                 __nv_bfloat16* out,
                                 int T,
                                 cudaStream_t stream) {
    if (T <= 0) return;
    if (T == 1 || !exp_offsets || !exp_sorted_ts || !w2_slots) {
        dim3 grid(InklingConfig::HIDDEN / 4, T);
        moe_nvfp4_w2_combine_kernel<<<grid, 128, 0, stream>>>(
            inter, w2_weight, w2_scale, w2_global_scale, topk_ids, out);
    } else {
        if (T >= 16) {
            dim3 grid(InklingConfig::HIDDEN / 64, InklingConfig::NUM_EXPERTS);
            moe_w2_mma_kernel<false><<<grid, 128, 0, stream>>>(
                inter, w2_weight, w2_scale, w2_global_scale, exp_offsets, exp_sorted_ts, w2_slots);
        } else {
            dim3 grid(InklingConfig::HIDDEN / 4, InklingConfig::NUM_EXPERTS);
            moe_nvfp4_w2_grouped_kernel<<<grid, 128, 0, stream>>>(
                inter, w2_weight, w2_scale, w2_global_scale, exp_offsets, exp_sorted_ts, w2_slots);
        }
        int total = T * InklingConfig::HIDDEN;
        moe_combine_top8_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
            w2_slots, out, T, InklingConfig::HIDDEN);
    }
}

void launch_moe_mxfp8_w13_situ(const __nv_bfloat16* X,
                               const uint8_t* w13_weight,
                               const uint8_t* w13_scale,
                               const int32_t* topk_ids,
                               const float* topk_weights,
                               int32_t* exp_offsets,
                               int32_t* exp_sorted_ts,
                               __nv_bfloat16* inter_out,
                               int T,
                               cudaStream_t stream) {
    if (T <= 0) return;
    if (T == 1 || !exp_offsets || !exp_sorted_ts) {
        dim3 grid(InklingConfig::INTER_SIZE / 4, T * InklingConfig::TOPK);
        moe_mxfp8_w13_situ_kernel<<<grid, 128, 0, stream>>>(
            X, w13_weight, w13_scale, topk_ids, topk_weights, inter_out);
    } else if (T >= 16) {
        moe_group_experts_kernel<<<1, 128, 0, stream>>>(
            topk_ids, exp_offsets, exp_sorted_ts, T * InklingConfig::TOPK);
        dim3 grid(InklingConfig::HIDDEN / 64, InklingConfig::NUM_EXPERTS);
        moe_w13_situ_mma_kernel<true><<<grid, 128, 0, stream>>>(
            X, w13_weight, w13_scale, nullptr, topk_weights,
            exp_offsets, exp_sorted_ts, inter_out);
    } else {
        moe_group_experts_kernel<<<1, 128, 0, stream>>>(
            topk_ids, exp_offsets, exp_sorted_ts, T * InklingConfig::TOPK);
        dim3 grid(InklingConfig::INTER_SIZE / 4, InklingConfig::NUM_EXPERTS);
        moe_mxfp8_w13_situ_grouped_kernel<<<grid, 128, 0, stream>>>(
            X, w13_weight, w13_scale, topk_weights, exp_offsets, exp_sorted_ts, inter_out);
    }
}

void launch_moe_mxfp8_w2_combine(const __nv_bfloat16* inter,
                                 const uint8_t* w2_weight,
                                 const uint8_t* w2_scale,
                                 const int32_t* topk_ids,
                                 const int32_t* exp_offsets,
                                 const int32_t* exp_sorted_ts,
                                 __nv_bfloat16* w2_slots,
                                 __nv_bfloat16* out,
                                 int T,
                                 cudaStream_t stream) {
    if (T <= 0) return;
    if (T == 1 || !exp_offsets || !exp_sorted_ts || !w2_slots) {
        dim3 grid(InklingConfig::HIDDEN / 4, T);
        moe_mxfp8_w2_combine_kernel<<<grid, 128, 0, stream>>>(
            inter, w2_weight, w2_scale, topk_ids, out);
    } else {
        if (T >= 16) {
            dim3 grid(InklingConfig::HIDDEN / 64, InklingConfig::NUM_EXPERTS);
            moe_w2_mma_kernel<true><<<grid, 128, 0, stream>>>(
                inter, w2_weight, w2_scale, nullptr, exp_offsets, exp_sorted_ts, w2_slots);
        } else {
            dim3 grid(InklingConfig::HIDDEN / 4, InklingConfig::NUM_EXPERTS);
            moe_mxfp8_w2_grouped_kernel<<<grid, 128, 0, stream>>>(
                inter, w2_weight, w2_scale, exp_offsets, exp_sorted_ts, w2_slots);
        }
        int total = T * InklingConfig::HIDDEN;
        moe_combine_top8_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
            w2_slots, out, T, InklingConfig::HIDDEN);
    }
}

void launch_dflare_mix(const __nv_bfloat16* const* tap_ptrs,
                       const float* alpha_row,
                       const __nv_bfloat16* norm_w,
                       __nv_bfloat16* out,
                       int T, int H, float eps,
                       cudaStream_t stream) {
    if (T <= 0) return;
    dflare_mix_kernel<<<T, 256, 0, stream>>>(
        tap_ptrs[0], tap_ptrs[1], tap_ptrs[2], tap_ptrs[3], alpha_row, norm_w, out, H, eps);
}

void launch_draft_embed_block(int32_t anchor_id,
                              const __nv_bfloat16* embed_uva,
                              const __nv_bfloat16* embed_norm_w,
                              const __nv_bfloat16* mask_embed,
                              __nv_bfloat16* out,
                              int H, float eps,
                              cudaStream_t stream,
                              const int32_t* d_anchor_id) {
    draft_embed_block_kernel<<<InklingConfig::DRAFT_BLOCK_SIZE, 256, 0, stream>>>(
        anchor_id, d_anchor_id, embed_uva, embed_norm_w, mask_embed, out, H, eps);
}

void launch_add_rms_norm(__nv_bfloat16* residual,
                         const __nv_bfloat16* x,
                         const __nv_bfloat16* norm_w,
                         __nv_bfloat16* out,
                         int T, int H, float eps,
                         cudaStream_t stream) {
    if (T <= 0) return;
    add_rms_norm_kernel<<<T, 256, 0, stream>>>(residual, x, norm_w, out, H, eps);
}

void launch_draft_qk_norm_rope(__nv_bfloat16* qkv,
                               const __nv_bfloat16* q_norm_w,
                               const __nv_bfloat16* k_norm_w,
                               int T, int start_pos,
                               float rope_theta, float eps,
                               cudaStream_t stream,
                               const int32_t* d_start_pos) {
    if (T <= 0) return;
    dim3 grid(T, InklingConfig::NUM_HEADS + InklingConfig::NUM_KV_HEADS);
    draft_qk_norm_rope_kernel<<<grid, 64, 0, stream>>>(
        qkv, q_norm_w, k_norm_w, start_pos, d_start_pos, rope_theta, eps);
}

void launch_draft_store_kv(const __nv_bfloat16* kv_in,
                           const __nv_bfloat16* k_norm_w,
                           void* k_cache,
                           void* v_cache,
                           const int32_t* page_table,
                           int page_size, int swa_cap,
                           bool is_local, bool apply_norm_rope,
                           int T, int start_pos,
                           float rope_theta, float eps,
                           cudaStream_t stream,
                           const int32_t* d_start_pos) {
    if (T <= 0) return;
    int ld_kv = apply_norm_rope ? 2048 : 5120;
    int k_off = apply_norm_rope ? 0 : 3072;
    int v_off = apply_norm_rope ? 1024 : 4096;
    dim3 grid(T, InklingConfig::NUM_KV_HEADS);
    if (is_local) {
        draft_store_kv_kernel<true><<<grid, 64, 0, stream>>>(
            kv_in, ld_kv, k_off, v_off, k_norm_w, k_cache, v_cache,
            page_table, page_size, swa_cap, apply_norm_rope,
            start_pos, d_start_pos, rope_theta, eps);
    } else {
        draft_store_kv_kernel<false><<<grid, 64, 0, stream>>>(
            kv_in, ld_kv, k_off, v_off, k_norm_w, k_cache, v_cache,
            page_table, page_size, swa_cap, apply_norm_rope,
            start_pos, d_start_pos, rope_theta, eps);
    }
}

void launch_draft_block_attention(const __nv_bfloat16* q,
                                  const void* k_cache,
                                  const void* v_cache,
                                  const int32_t* page_table,
                                  int page_size, int swa_cap,
                                  bool is_local,
                                  int seq_len,
                                  __nv_bfloat16* out,
                                  cudaStream_t stream,
                                  const int32_t* d_anchor_pos) {
    int total_warps = InklingConfig::DRAFT_BLOCK_SIZE * InklingConfig::NUM_HEADS;
    int blocks = (total_warps + 3) / 4;
    if (is_local) {
        draft_block_attention_kernel<true><<<blocks, 128, 0, stream>>>(
            q, k_cache, v_cache, page_table, page_size, swa_cap, seq_len, d_anchor_pos, out);
    } else {
        draft_block_attention_kernel<false><<<blocks, 128, 0, stream>>>(
            q, k_cache, v_cache, page_table, page_size, swa_cap, seq_len, d_anchor_pos, out);
    }
}

void launch_silu_mul(const __nv_bfloat16* gate_up, __nv_bfloat16* out,
                     int T, int N, cudaStream_t stream) {
    if (T <= 0) return;
    int total = T * N;
    silu_mul_kernel<<<(total + 255) / 256, 256, 0, stream>>>(gate_up, out, T, N);
}

void launch_add_bias_f32(float* out, const float* bias, int M, int N, cudaStream_t stream) {
    int total = M * N;
    if (total <= 0) return;
    add_bias_f32_kernel<<<(total + 255) / 256, 256, 0, stream>>>(out, bias, M, N);
}

void launch_markov_step(const __nv_bfloat16* state_in,
                        int32_t prev_token_imm,
                        const int32_t* prev_token_dev,
                        const __nv_bfloat16* markov_w1_uva,
                        const float* ctx_step,
                        const __nv_bfloat16* rnn_proj_step,
                        __nv_bfloat16* state_out,
                        __nv_bfloat16* latent_out,
                        cudaStream_t stream) {
    markov_step_kernel<<<1, InklingConfig::MARKOV_RANK, 0, stream>>>(
        state_in, prev_token_imm, prev_token_dev, markov_w1_uva, ctx_step, rnn_proj_step, state_out, latent_out);
}

static float* g_markov_bval = nullptr;
static int32_t* g_markov_bidx = nullptr;
static constexpr int MARKOV_NBLOCKS = 328;  // 4 blocks/SM x 82 SMs on RTX 3090

void prealloc_markov_scratch() {
    if (!g_markov_bval) {
        cudaMalloc(&g_markov_bval, MARKOV_NBLOCKS * sizeof(float));
        cudaMalloc(&g_markov_bidx, MARKOV_NBLOCKS * sizeof(int32_t));
    }
}

void launch_markov_logits_argmax(const float* base_logits,
                                 const float* fold_bias,
                                 const __nv_bfloat16* latent,
                                 const int8_t* fold_w_i8,
                                 const float* fold_w_scale,
                                 float* logits_out,
                                 int32_t* argmax_out,
                                 int unpadded_vocab,
                                 float softcap,
                                 cudaStream_t stream) {
    prealloc_markov_scratch();
    markov_logits_stage1_kernel<<<MARKOV_NBLOCKS, 256, 0, stream>>>(
        base_logits, fold_bias, latent, fold_w_i8, fold_w_scale,
        logits_out, g_markov_bval, g_markov_bidx, unpadded_vocab, softcap);
    argmax_reduce_stage2_kernel<<<1, 1, 0, stream>>>(g_markov_bval, g_markov_bidx, MARKOV_NBLOCKS, argmax_out);
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ float hash_gumbel(uint64_t seed, uint32_t row, uint32_t idx) {
    uint64_t x = seed ^ (static_cast<uint64_t>(row) * 0x9E3779B97F4A7C15ull) ^
                 (static_cast<uint64_t>(idx) * 0xBF58476D1CE4E5B9ull);
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBull;
    x ^= x >> 31;
    return gumbel_from_bucket(static_cast<uint32_t>(x >> 40));
}

// GPU speculative rejection sampling (8 blocks x 256 threads):
//   - Row r < 7: computes p_r(spec_ids[r]) and Gumbel-Max sample over i != spec_ids[r]
//   - Row r == 7: computes Gumbel-Max sample over all i in [0..V)
__global__ void spec_verify_sample_f32_kernel(
    const float* __restrict__ logits,
    const int32_t* __restrict__ spec_ids,
    float inv_temp,
    float cutoff_width,
    float min_scaled,
    uint64_t rng_seed,
    float* __restrict__ out_spec_probs,
    int32_t* __restrict__ out_bonus_ids,
    int V, int ld) {
    int r = blockIdx.x;
    int tid = threadIdx.x;
    const float* row = logits + static_cast<size_t>(r) * ld;
    int32_t excl = (r < 7) ? spec_ids[r] : -1;

    // Pass 1: row max
    float mx = -INFINITY;
    for (int i = tid; i < V; i += blockDim.x) {
        float v = row[i];
        if (v > mx) mx = v;
    }
    __shared__ float sm_val[8];
    __shared__ float sm_row_max;  // sm_val[0] may be reused before the last warp reads the maximum.
    __shared__ int32_t sm_idx[8];
    mx = warp_reduce_max(mx);
    if ((tid & 31) == 0) sm_val[tid >> 5] = mx;
    __syncthreads();
    if (tid == 0) {
        float m = sm_val[0];
        for (int w = 1; w < 8; ++w) if (sm_val[w] > m) m = sm_val[w];
        sm_row_max = m;
    }
    __syncthreads();
    const float row_max = sm_row_max;
    const float cutoff = row_max - cutoff_width;

    // Pass 2: the serial sampler always applies the raw logit cutoff
    // before min_p, even when min_p is smaller than exp(-16).
    float sum_e = 0.0f;
    float best_g = -INFINITY;
    int32_t best_id = (excl >= 0 && excl < V) ? excl : 0;
    for (int i = tid; i < V; i += blockDim.x) {
        float scaled = (row[i] - row_max) * inv_temp;
        if (row[i] >= cutoff && scaled >= min_scaled) {
            sum_e += __expf(scaled);
            if (i != excl) {
                float gumbel = hash_gumbel(rng_seed, static_cast<uint32_t>(r), static_cast<uint32_t>(i));
                float score = scaled + gumbel;
                if (score > best_g) {
                    best_g = score;
                    best_id = i;
                }
            }
        }
    }

    // Reduce sum_e across block
    sum_e = warp_reduce_sum(sum_e);
    if ((tid & 31) == 0) sm_val[tid >> 5] = sum_e;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += sm_val[w];
        if (r < 7) {
            float p_tok = 0.0f;
            if (excl >= 0 && excl < V && tot > 0.0f) {
                float sc = (row[excl] - row_max) * inv_temp;
                p_tok = (row[excl] >= cutoff && sc >= min_scaled) ? (__expf(sc) / tot) : 0.0f;
            }
            out_spec_probs[r] = p_tok;
        }
    }
    __syncthreads();

    // Reduce (best_g, best_id) across block
    for (int off = 16; off > 0; off >>= 1) {
        float og = __shfl_down_sync(0xFFFFFFFFu, best_g, off);
        int32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_id, off);
        if (better_f32(og, oi, best_g, best_id)) { best_g = og; best_id = oi; }
    }
    if ((tid & 31) == 0) {
        sm_val[tid >> 5] = best_g;
        sm_idx[tid >> 5] = best_id;
    }
    __syncthreads();
    if (tid == 0) {
        float bg = sm_val[0];
        int32_t bi = sm_idx[0];
        for (int w = 1; w < 8; ++w) {
            if (better_f32(sm_val[w], sm_idx[w], bg, bi)) { bg = sm_val[w]; bi = sm_idx[w]; }
        }
        if (r < 7) {
            // If no other token survived min_p (best_g == -INFINITY), clamp p_tok = 1.0
            // so FP32 rounding can never reject to an invalid residual token.
            if (bg == -INFINITY && excl >= 0 && excl < V) {
                out_spec_probs[r] = 1.0f;
            }
        }
        out_bonus_ids[r] = bi;
    }
}

void launch_argmax_f32(const float* logits, int32_t* out_ids, int T, int V, int ld,
                       cudaStream_t stream) {
    if (T <= 0) return;
    argmax_f32_kernel<<<T, 256, 0, stream>>>(logits, out_ids, V, ld);
}

void launch_spec_verify_sample_f32(const float* logits,
                                   const int32_t* spec_ids,
                                   float temperature,
                                   uint64_t rng_seed,
                                   float* out_spec_probs,
                                   int32_t* out_bonus_ids,
                                   int V, int ld,
                                   cudaStream_t stream,
                                   float min_p) {
    const float temp = fmaxf(temperature, 1e-6f);
    const float min_scaled = min_p > 0.0f ? logf(fminf(min_p, 1.0f)) : -INFINITY;
    spec_verify_sample_f32_kernel<<<8, 256, 0, stream>>>(
        logits, spec_ids, 1.0f / temp, 16.0f * temp, min_scaled, rng_seed,
        out_spec_probs, out_bonus_ids, V, ld);
}

}  // namespace inkling
