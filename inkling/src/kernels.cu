#include "kernels.cuh"
#include "bf16_gemm.cuh"
#include "gumbel.cuh"
#include "nvfp4.cuh"
#include "../../common/paired_sum.cuh"
#include "weights.hpp"
#include "../../common/wht4.cuh"

#include <cmath>
#include <cstdint>
#include <type_traits>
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

// A null table denotes linear storage. A mapped caller may still
// remap pages, including non-monotone layouts used by the kernel tests.
__device__ __forceinline__ size_t global_slot(int pos, const int32_t* table, int page_size) {
    if (!table) return pos;
    return static_cast<size_t>(table[pos / page_size]) * page_size + pos % page_size;
}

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

// Same E4M3 half bits as e4m3_to_f32, for even and odd pairs.
__device__ __forceinline__ float4 unpack_e4m3x4(uint32_t b) {
    uint32_t a = ((b & 0x007f007fu) << 7) | ((b & 0x00800080u) << 8);
    uint32_t c = ((b & 0x7f007f00u) >> 1) | (b & 0x80008000u);
    float2 even = __half22float2(*reinterpret_cast<const __half2*>(&a));
    float2 odd  = __half22float2(*reinterpret_cast<const __half2*>(&c));
    return make_float4(even.x*256.f, odd.x*256.f, even.y*256.f, odd.y*256.f);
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

// One column per warp, or per eight lanes for K=64. QKVR slices and
// ordinary batches use the same dot products, including the scalar tail.
template<int MAX_M, int Unroll, int Lanes = 32>
__device__ __forceinline__ void bf16_gemv_column(
    const __nv_bfloat16* Xs, const __nv_bfloat16* Wrow,
    __nv_bfloat16* Y_bf16, float* Y_f32, int M, int K, int ld_x, int ld_y) {
    const int lane = threadIdx.x & (Lanes - 1);
    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    int k8 = K >> 3;  // 8 BF16 = 16 bytes = uint4
    #pragma unroll Unroll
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
            float sum;
            if constexpr (Lanes == 8) {
                // At K=64 the unused lanes contribute +0 in the first two
                // XOR steps. Keep both adds to preserve signed zero.
                sum = __fadd_rn(__fadd_rn(acc[m], 0.f), 0.f);
                #pragma unroll
                for (int off = 4; off > 0; off >>= 1)
                    sum += __shfl_xor_sync(0xffffffffu, sum, off, 8);
            } else {
                sum = warp_reduce_sum(acc[m]);
            }
            if (lane == 0) {
                size_t y_idx = static_cast<size_t>(m) * ld_y;
                if (Y_bf16) Y_bf16[y_idx] = __float2bfloat16_rn(sum);
                if (Y_f32)  Y_f32[y_idx] = sum;
            }
        }
    }
}

// High-bandwidth vectorized BF16 GEMV: computes up to MAX_M rows of X simultaneously
// Four warps per block, with one or four output columns per warp.
template <int MAX_M, bool FullTile, bool SplitRows = false, int Lanes = 32>
__global__ void bf16_gemv_small_m_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ Y_bf16,
    float* __restrict__ Y_f32,
    int rows, int N, int depth, int ld_x, int ld_y,
    size_t x_batch_stride, size_t w_batch_stride, size_t y_batch_stride) {
    const int K = Lanes == 8 ? 64 : depth;
    int s = blockIdx.y;
    const int first = SplitRows ? blockIdx.z * MAX_M : 0;
    const int M = FullTile ? MAX_M : rows;
    int row = blockIdx.x * (128 / Lanes) + threadIdx.x / Lanes;
    if (row >= N) return;

    const __nv_bfloat16* Xs = X + static_cast<size_t>(s) * x_batch_stride + static_cast<size_t>(first) * ld_x;
    const __nv_bfloat16* Wrow = W + static_cast<size_t>(s) * w_batch_stride + static_cast<size_t>(row) * K;

    size_t out = static_cast<size_t>(s) * y_batch_stride + static_cast<size_t>(first) * ld_y + row;
    // 2304 and 4608 input elements give 9 or 18 vectors per lane.
    bf16_gemv_column<MAX_M, SplitRows ? 9 : 1, Lanes>(
        Xs, Wrow, Y_bf16 ? Y_bf16 + out : nullptr, Y_f32 ? Y_f32 + out : nullptr,
        M, K, ld_x, ld_y);
}

// SM86 Tensor Core BF16 GEMM: Y[M, N] = X[M, K] @ W[N, K]^T
// Tile: BM=64, BN=64, BK=32, 4 warps (2x2 warps: each warp computes 32x32 = 2x4 mma m16n8k16)
__device__ __forceinline__ void bf16_mma_tile(
    const __nv_bfloat16* Xs, const __nv_bfloat16* Ws,
    __nv_bfloat16* Y_bf16, float* Y_f32, int M, int N, int K, int ld_x, int ld_y) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 32;
    constexpr int S_STRIDE = BK + 8;  // pad 8 bf16 = 16 bytes to avoid smem bank conflicts

    __shared__ __nv_bfloat16 smA[BM * S_STRIDE];
    __shared__ __nv_bfloat16 smB[BN * S_STRIDE];

    int bm = blockIdx.y * BM;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int warp_m = (warp >> 1) * 32;  // 0 or 32
    int warp_n = (warp & 1) * 32;   // 0 or 32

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
            if (r < N && k0 + c8 + 7 < K) {
                vb = *reinterpret_cast<const uint4*>(Ws + static_cast<size_t>(r) * K + k0 + c8);
            } else if (r < N) {
                __nv_bfloat16* p = reinterpret_cast<__nv_bfloat16*>(&vb);
                for (int u = 0; u < 8; ++u) {
                    if (k0 + c8 + u < K) p[u] = Ws[static_cast<size_t>(r) * K + k0 + c8 + u];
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
                    bf16_gemm::mma(c[mi][nj], a_frag[mi], b0, b1);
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
            int col0 = warp_n + nj * 8 + g_col_off;
            int col1 = col0 + 1;
            if (r0 < M) {
                size_t base = static_cast<size_t>(r0) * ld_y;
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
                size_t base = static_cast<size_t>(r1) * ld_y;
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

__global__ void bf16_mma_gemm_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ Y_bf16,
    float* __restrict__ Y_f32,
    int M, int N, int K, int ld_x, int ld_y,
    size_t x_batch_stride, size_t w_batch_stride, size_t y_batch_stride) {
    const int s = blockIdx.z, col = blockIdx.x * 64;
    const size_t out = s * y_batch_stride + col;
    bf16_mma_tile(X + s * x_batch_stride, W + s * w_batch_stride + size_t(col) * K,
                  Y_bf16 ? Y_bf16 + out : nullptr, Y_f32 ? Y_f32 + out : nullptr,
                  M, N - col, K, ld_x, ld_y);
}

template<int MaxRows, bool Full>
__global__ void qkvr_gemv_kernel(bf16_gemm::Qkvr p) {
    constexpr int H = InklingConfig::HIDDEN;
    static_assert(InklingConfig::Q_SIDE_DIM % 4 == 0 && H % 256 == 0);
    const int warp = threadIdx.x >> 5;
    const auto t = bf16_gemm::Partition<4>::get(p, blockIdx.x);
    bf16_gemv_column<MaxRows, MaxRows == 8 ? 3 : 1>(
        t.x, t.w + warp * H, t.bf + warp, nullptr, Full ? MaxRows : p.rows, H, H, t.ldy);
}

void launch_bf16_gemm_impl(const __nv_bfloat16* X, const __nv_bfloat16* W,
                           __nv_bfloat16* Y_bf16, float* Y_f32,
                           int S, int M, int N, int K, int ld_x, int ld_y,
                           size_t x_bs, size_t w_bs, size_t y_bs,
                           cudaStream_t stream) {
    if (S <= 0 || M <= 0 || N <= 0) return;
    if (M <= 8) {
        auto run = [&]<int Rows, bool Full, bool Split = false, int Lanes = 32>() {
            constexpr int cols = 128 / Lanes;
            dim3 grid((N + cols - 1) / cols, S, Split ? M / Rows : 1);
            bf16_gemv_small_m_kernel<Rows, Full, Split, Lanes><<<grid, 128, 0, stream>>>(
                X, W, Y_bf16, Y_f32, M, N, K, ld_x, ld_y, x_bs, w_bs, y_bs);
        };
        if (N <= 128 && K >= 2304) {
            // Split independent rows for the narrow controller and router.
            if (M == 8 && S > 1) run.operator()<2, true, true>();
            else                 run.operator()<1, true, true>();
        } else if (K == 64 && N % 4 == 0) {
            // Each warp must own four valid columns or be entirely idle.
            if (M == 1)      run.operator()<1, true, false, 8>();
            else if (M <= 4) run.operator()<4, false, false, 8>();
            else if (M == 8) run.operator()<8, true, false, 8>();
            else             run.operator()<8, false, false, 8>();
        } else {
            if (M == 1)      run.operator()<1, true>();
            else if (M <= 4) run.operator()<4, false>();
            else if (M == 8) run.operator()<8, true>();
            else             run.operator()<8, false>();
        }
    } else if (!bf16_gemm::project({X, W, Y_bf16, Y_f32, M, N, K, ld_x, ld_y}, S, stream)) {
        dim3 grid((N + 63) / 64, (M + 63) / 64, S);
        bf16_mma_gemm_kernel<<<grid, 128, 0, stream>>>(
            X, W, Y_bf16, Y_f32, M, N, K, ld_x, ld_y, x_bs, w_bs, y_bs);
    }
}

// ============================================================================
// 2. Per-row symmetric INT8 linear (lm_head + DSpark draft layers)
// ============================================================================

template <int MAX_M, bool FullTile = false>
__global__ void int8_linear_small_m_kernel(
    const __nv_bfloat16* __restrict__ X,
    const int8_t* __restrict__ W_i8,
    const float* __restrict__ W_scale,
    const float* __restrict__ bias_f32,
    __nv_bfloat16* __restrict__ Y_bf16,
    float* __restrict__ Y_f32,
    int rows, int N, int K, float softcap) {
    const int M = FullTile ? MAX_M : rows;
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

// At each XOR step lanes keep the half of the outputs selected by their
// lane bit and send the other half to the partner. The sum for each output
// follows the decode kernel's 16, 8, 4, 2, 1 tree. Each lane finishes one.
template<int Off>
__device__ __forceinline__ float verify_head_fold(float* sums, int lane) {
    #pragma unroll
    for (int j = 0; j < Off; ++j) {
        const float a = sums[j], b = sums[j + Off];
        const float keep = (lane & Off) ? b : a;
        const float send = (lane & Off) ? a : b;
        sums[j] = keep + __shfl_xor_sync(0xffffffffu, send, Off);
    }
    if constexpr (Off > 1) return verify_head_fold<Off / 2>(sums, lane);
    return sums[0];
}

// DSpark target verification. A warp reuses each activation across four
// vocabulary columns. Keep the per-lane FMA sequence of one-token decode,
// including its last 16 active lanes at K=2304.
__global__ void int8_verify_head_kernel(
    const __nv_bfloat16* __restrict__ x, const int8_t* __restrict__ weights,
    const float* __restrict__ scales, const float* __restrict__ bias,
    float* __restrict__ logits, int N, float softcap) {
    constexpr int rows = InklingConfig::DRAFT_BLOCK_SIZE, cols = 4;
    constexpr int chunks = InklingConfig::HIDDEN / 16;
    static_assert(rows * cols == 32 && InklingConfig::HIDDEN % 16 == 0);
    const int lane = threadIdx.x & 31;
    const int first = (blockIdx.x * 2 + threadIdx.x / 32) * cols;
    if (first >= N) return;
    const auto* base = reinterpret_cast<const uint4*>(weights) + first * chunks;
    float sums[rows * cols] = {};
    #pragma unroll 1
    for (int i = lane; i < chunks; i += 32) {
        uint4 w[cols];
        #pragma unroll
        for (int c = 0; c < cols; ++c) w[c] = base[c * chunks + i];
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            float wf[cols][8];
            #pragma unroll
            for (int c = 0; c < cols; ++c) {
                const auto* b = reinterpret_cast<const int8_t*>(&w[c]) + 8 * h;
                #pragma unroll
                for (int u = 0; u < 8; ++u) wf[c][u] = float(b[u]);
            }
            #pragma unroll
            for (int m = 0; m < rows; ++m) {
                const uint4 xv = reinterpret_cast<const uint4*>(x)[2 * (m * chunks + i) + h];
                const auto* bf = reinterpret_cast<const __nv_bfloat162*>(&xv);
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const float2 f = __bfloat1622float2(bf[u]);
                    #pragma unroll
                    for (int c = 0; c < cols; ++c) {
                        float& v = sums[c * rows + m];
                        v = fmaf(f.x, wf[c][2 * u], v);
                        v = fmaf(f.y, wf[c][2 * u + 1], v);
                    }
                }
            }
        }
    }
    const int n = first + lane / rows, m = lane % rows;
    // Match decode's single rounding even when the optional bias load
    // would otherwise split the multiply and add into two instructions.
    float v = __fmaf_rn(verify_head_fold<16>(sums, lane), scales[n], bias ? bias[n] : 0.f);
    if (softcap > 0.f) v = softcap * tanhf(v / softcap);
    logits[m * N + n] = v;
}

// Recover two signed bytes as BF16 without a lookup. For each byte s,
// 128 + (s & 127) and the offset (128 for s >= 0, 256 otherwise) are
// exactly representable in BF16, as is their difference.
__device__ __forceinline__ uint32_t int8_pair_bf16(uint16_t bytes) {
    const uint32_t pair = __byte_perm(bytes, 0, 0x4140);
    const uint32_t a = (pair & 0x007f007fu) | 0x43004300u;
    const uint32_t b = (pair & 0x00800080u) | 0xc300c300u;
    uint32_t result;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(result) : "r"(a), "r"(0x3f803f80u), "r"(b));
    return result;
}

// Uncapped draft projections with 5..8 rows. Put weights on the 16-row
// MMA operand so each warp computes a complete 16-output tile without a
// CTA barrier. Stage signed bytes, expand them in registers, and keep the
// M16 kernel's K order and FP32 scale/bias epilogue.
__global__ void int8_linear_mma_m8_kernel(
    const __nv_bfloat16* __restrict__ X,
    const int8_t* __restrict__ W_i8, const float* __restrict__ W_scale,
    const float* __restrict__ bias_f32,
    __nv_bfloat16* __restrict__ Y_bf16, float* __restrict__ Y_f32,
    int M, int N, int K) {
    constexpr int BK = 128;
    const int warp = threadIdx.x / 32;
    const int row = (blockIdx.x * 4 + warp) * 16;
    const int lane = threadIdx.x & 31, r = lane / 4, p = lane % 4;
    // The launcher bounds the matrix size. Keeping this byte offset in
    // 32 bits lets ptxas schedule the next four vector loads before MMA.
    const int8_t* w = W_i8 + row * K;
    const __nv_bfloat16* x = X + (r < M ? r : 0) * K + p * 2;
    alignas(16) __shared__ int8_t sm[4][16][BK + 16];
    float c[4] = {};
    const int wr = lane / 8, wc = lane % 8 * 16;
    uint4 next[4];
    auto read = [&](int k) {
#pragma unroll
        for (int t = 0; t < 4; ++t)
            next[t] = *reinterpret_cast<const uint4*>(w + (wr + t * 4) * K + k + wc);
    };
    read(0);
    for (int k = 0; k < K; k += BK) {
        __syncwarp();
#pragma unroll
        for (int t = 0; t < 4; ++t)
            *reinterpret_cast<uint4*>(&sm[warp][wr + t * 4][wc]) = next[t];
        if (k + BK < K) read(k + BK);
        __syncwarp();
#pragma unroll
        for (int i = 0; i < BK; i += 16) {
            auto load = [&](int h, int offset) {
                const auto* ptr = &sm[warp][r + h][i + p * 2 + offset];
                return int8_pair_bf16(*reinterpret_cast<const uint16_t*>(ptr));
            };
            uint32_t a0 = load(0, 0), a1 = load(8, 0), a2 = load(0, 8), a3 = load(8, 8);
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(x + k + i);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(x + k + i + 8);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int n = row + r + h * 8;
        const float scale = W_scale[n], bias = bias_f32 ? bias_f32[n] : 0.0f;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int m = p * 2 + j;
            if (m < M) {
                const float v = c[2 * h + j] * scale + bias;
                if (Y_bf16) Y_bf16[m * N + n] = __float2bfloat16_rn(v);
                if (Y_f32) Y_f32[m * N + n] = v;
            }
        }
    }
}

// SM86 Tensor Core INT8 linear for M >= 5 (BM=16, BN=64, BK=32, 4 warps = 128 threads).
// General tensor-core fallback, including output tails and prefill.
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
template<int Sources, bool Grouped>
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
    // Each source keeps the same XOR reduction tree. Give each a
    // separate row so all sources can share the same two barriers.
    __shared__ float2 partial[Grouped ? MAX_SRC : 1][8];
    __shared__ float2 totals_by_source[Grouped ? MAX_SRC : 1];
    const int warp = tid / 32, lane = tid % 32;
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
        if constexpr (Grouped) {
            float2 v = cuda_engines::warp_sum_pair(make_float2(sq, dot));
            if (!lane) partial[n][warp] = v;
        } else {
            auto totals = cuda_engines::block_sum_pair<256>(sq, dot);
            inv_rms[n] = rsqrt_approx(totals.x / static_cast<float>(H) + eps);
            logits[n] = totals.y * inv_rms[n];
        }
    }
    if constexpr (Grouped) {
        static_assert(Sources > 0 && Sources <= 8);
        __syncthreads();
        if (warp < Sources) {
            float2 v = cuda_engines::warp_sum_pair(
                lane < 8 ? partial[warp][lane] : make_float2(0.f, 0.f));
            if (!lane) totals_by_source[warp] = v;
        }
        __syncthreads();
        #pragma unroll
        for (int n = 0; n < Sources; ++n) {
            auto totals = totals_by_source[n];
            inv_rms[n] = rsqrt_approx(totals.x / static_cast<float>(H) + eps);
            logits[n] = totals.y * inv_rms[n];
        }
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

// One reduction per controller block. Leave the partials read-only after
// the barrier and let each warp finish the same XOR tree independently.
template<class T>
__device__ __forceinline__ T controller_sum(T v) {
    __shared__ T partial[8];
    auto sum = [](T x) {
        if constexpr (std::is_same_v<T, float>) return warp_reduce_sum(x);
        else return cuda_engines::warp_sum_pair(x);
    };
    const int lane = threadIdx.x & 31;
    v = sum(v);
    if (lane == 0) partial[threadIdx.x >> 5] = v;
    __syncthreads();
    return sum(lane < 8 ? partial[lane] : T{});
}

// At native width each thread owns exactly nine columns. Keep the inputs
// and the blended values live through the reduction, including both tanhs.
constexpr int CONTROLLER_COLS = InklingConfig::HIDDEN / 256;
static_assert(CONTROLLER_COLS * 256 == InklingConfig::HIDDEN);

template<bool Cache>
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

    float saved_d[CONTROLLER_COLS], saved_m[CONTROLLER_COLS];
    float sq_d = 0.0f, sq_m = 0.0f;
    #pragma unroll
    for (int j = 0, d = tid; Cache ? j < CONTROLLER_COLS : d < H; ++j, d += 256) {
        float dv = d_ptr[d];
        float mv = m_ptr[d];
        if constexpr (Cache) {
            saved_d[j] = dv;
            saved_m[j] = mv;
        }
        sq_d = fmaf(dv, dv, sq_d);
        sq_m = fmaf(mv, mv, sq_m);
    }
    auto totals = controller_sum(make_float2(sq_d, sq_m));
    float rstd_d = rsqrt_approx(totals.x / static_cast<float>(H) + eps);
    float rstd_m = rsqrt_approx(totals.y / static_cast<float>(H) + eps);
    #pragma unroll
    for (int j = 0, d = tid; Cache ? j < CONTROLLER_COLS : d < H; ++j, d += 256) {
        o_ptr[d] = __float2bfloat16_rn((Cache ? saved_d[j] : d_ptr[d]) * rstd_d);
        o_ptr[H + d] = __float2bfloat16_rn((Cache ? saved_m[j] : m_ptr[d]) * rstd_m);
    }
}

template<bool Cache>
__global__ void blend_rms_norm_kernel(const float* __restrict__ dest, int dest_streams,
                                      const float* __restrict__ msg,
                                      const float* __restrict__ gf,
                                      const __nv_bfloat16* __restrict__ norm_w, int norm_w_streams,
                                      __nv_bfloat16* __restrict__ out,
                                      int T, int H, float eps) {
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

    auto mix = [&](int d) {
        float gain = tanhf(gf_ptr[d]);
        float forget = tanhf(gf_ptr[H + d]);
        return (1.0f - forget) * d_ptr[d] + gain * m_ptr[d];
    };
    float saved[CONTROLLER_COLS], weight[CONTROLLER_COLS];
    float sq = 0.0f;
    #pragma unroll
    for (int j = 0, d = tid; Cache ? j < CONTROLLER_COLS : d < H; ++j, d += 256) {
        if constexpr (Cache) weight[j] = __bfloat162float(w_ptr[d]);
        float x = mix(d);
        if constexpr (Cache) saved[j] = x;
        sq = fmaf(x, x, sq);
    }
    float rstd = rsqrt_approx(controller_sum(sq) / static_cast<float>(H) + eps);
    #pragma unroll
    for (int j = 0, d = tid; Cache ? j < CONTROLLER_COLS : d < H; ++j, d += 256) {
        float x = Cache ? saved[j] : mix(d);
        float w = Cache ? weight[j] : __bfloat162float(w_ptr[d]);
        o_ptr[d] = __float2bfloat16_rn(x * rstd * w);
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
__global__ void qr_clip_kernel(const __nv_bfloat16* __restrict__ qkvr,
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
    const __nv_bfloat16* q_src = qkvr + static_cast<size_t>(t) * InklingConfig::QKVR_DIM + h * 128 + lane * 4;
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
        const __nv_bfloat16* r_src = qkvr + static_cast<size_t>(t) * InklingConfig::QKVR_DIM + InklingConfig::Q_DIM + h * 16;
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
    const __nv_bfloat16* __restrict__ qkvr,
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

    const __nv_bfloat16* src_base = qkvr + InklingConfig::Q_SIDE_DIM + (is_v ? InklingConfig::KV_DIM : 0);
    constexpr int ld = InklingConfig::QKVR_DIM;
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
    const __nv_bfloat16* __restrict__ qkvr,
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

    const __nv_bfloat16* src_base = qkvr + InklingConfig::Q_SIDE_DIM + (is_v ? InklingConfig::KV_DIM : 0);
    constexpr int ld = InklingConfig::QKVR_DIM;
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
    const __nv_bfloat16* __restrict__ qkvr,
    __nv_bfloat16* __restrict__ kv_conv_state, int T) {
    int h = blockIdx.x;
    int is_v = blockIdx.y;
    int d = threadIdx.x;
    int c = h * 128 + d;
    const __nv_bfloat16* src = qkvr + InklingConfig::Q_SIDE_DIM + (is_v ? InklingConfig::KV_DIM : 0);
    constexpr int ld = InklingConfig::QKVR_DIM;
    __nv_bfloat16* st = kv_conv_state + static_cast<size_t>(is_v) * 3 * 1024;
    st[0 * 1024 + c] = src[static_cast<size_t>(T - 3) * ld + c];
    st[1 * 1024 + c] = src[static_cast<size_t>(T - 2) * ld + c];
    st[2 * 1024 + c] = src[static_cast<size_t>(T - 1) * ld + c];
}

// Global NoPE K/V dynamic short conv + K L2-clip / V RMSNorm + Rademacher-WHT128 + WHT-KV4 store
// Grid: (NUM_KV_HEADS=8, 2 [0=K, 1=V]), Block: 32 (1 warp, 4 dims per lane)
__global__ void kv_sconv_store_global_wht4_kernel(
    const __nv_bfloat16* __restrict__ qkvr,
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

    const __nv_bfloat16* src_base = qkvr + InklingConfig::Q_SIDE_DIM + (is_v ? InklingConfig::KV_DIM : 0);
    constexpr int ld = InklingConfig::QKVR_DIM;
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

        size_t vec_idx = global_slot(pos, page_table, page_size) * 8 + h;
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
    const __nv_bfloat16* __restrict__ qkvr,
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

    const __nv_bfloat16* src_base = qkvr + InklingConfig::Q_SIDE_DIM + (is_v ? InklingConfig::KV_DIM : 0);
    constexpr int ld = InklingConfig::QKVR_DIM;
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
    size_t vec_idx = global_slot(pos, page_table, page_size) * 8 + h;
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
            size_t vec_idx = global_slot(kp, page_table, page_size) * 8 + kv_h;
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
// (32 KiB of shared Q/K/V storage, reused for the global WHT epilogue).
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
    using cuda_engines::bf16_gemm::copy8;
    using cuda_engines::bf16_gemm::matrix4;
    using cuda_engines::bf16_gemm::mma;

    union SharedBuf {
        struct {
            __nv_bfloat16 smQ[BQ * D];
            __nv_bfloat16 smK[BKV * D];
            __nv_bfloat16 smV[BKV * D];
        } qkv;
        float smO[BQ * D];
    };
    alignas(16) __shared__ SharedBuf smem;
    auto* smQ = smem.qkv.smQ;
    auto* smK = smem.qkv.smK;
    auto* smV = smem.qkv.smV;
    // Permute the 16-byte groups so each eight-row ldmatrix spans all banks.
    auto offset = [](int r, int d) { return r * D + (d ^ ((r & 7) * 8)); };

    int q_base = blockIdx.x * BQ;
    int h = blockIdx.y;
    int kv_h = h / InklingConfig::GQA_GROUP;
    int tid = threadIdx.x;
    int warp = tid >> 5;       // 0..3
    int lane = tid & 31;       // 0..31
    int group = lane >> 2;     // 0..7
    int tid4 = lane & 3;       // 0..3

    // The first KV barrier also waits for Q. Clamp tail reads for inactive
    // rows throughout the kernel and suppress their stores in the epilogue.
    #pragma unroll
    for (int iter = 0; iter < 8; ++iter) {
        const int r = (tid >> 4) + iter * 8, d = (tid & 15) * 8;
        const int qr = min(q_base + r, T - 1);
        const auto* src = q + (size_t(qr) * InklingConfig::NUM_HEADS + h) * D + d;
        copy8(smQ + offset(r, d), src, true);
    }

    int r0 = warp * 16 + group;
    int r1 = r0 + 8;
    int t0 = q_base + r0;
    int t1 = q_base + r1;
    int pos0 = start_pos + t0;
    int pos1 = start_pos + t1;
    bool act0 = (t0 < T);
    bool act1 = (t1 < T);
    constexpr unsigned extent = InklingConfig::REL_EXTENT;
    auto bias_row = [&](int t) {
        return rel_bias + (size_t(min(t, T - 1)) * InklingConfig::NUM_HEADS + h) * extent;
    };
    const auto* rb0 = bias_row(t0);
    const auto* rb1 = bias_row(t1);

    int pos_lo = start_pos + q_base;
    int pos_hi = start_pos + min(T - 1, q_base + BQ - 1);
    int k_lo = IS_LOCAL ? max(0, pos_lo - (InklingConfig::SLIDING_WINDOW - 1)) : 0;
    int k_hi = pos_hi;

    const float qk_scale = rsqrt_approx(128.0f);

    float m_i0 = -INFINITY, m_i1 = -INFINITY;
    float l_i0 = 0.0f, l_i1 = 0.0f;
    float acc[16][4] = {};
    const float wht4_lut_reg = IS_LOCAL ? 0.0f : wht4_load_lut_reg(tid & 31);

    // Local cache slots advance eight rows per copy. Wrap explicitly
    // instead of dividing at every tile.
    int slot = IS_LOCAL ? (k_lo + (tid >> 4)) % swa_cap : 0;
    for (int kp_base = k_lo; kp_base <= k_hi; kp_base += BKV) {
        int tile_len = min(BKV, k_hi - kp_base + 1);
        if constexpr (IS_LOCAL) {
            const auto* keys = static_cast<const __nv_bfloat16*>(k_cache_raw);
            const auto* values = static_cast<const __nv_bfloat16*>(v_cache_raw);
            const int d = (tid & 15) * 8;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = (tid >> 4) + i * 8;
                const size_t src = (static_cast<size_t>(slot) * InklingConfig::NUM_KV_HEADS + kv_h) * D + d;
                copy8(smK + offset(r, d), keys + src, r < tile_len);
                copy8(smV + offset(r, d), values + src, r < tile_len);
                slot += 8;
                if (slot >= swa_cap) slot -= swa_cap;
            }
        } else {
            // Each group of four threads unpacks one 128-element row.
            const int ld_row = tid >> 2;
            const int ld_d0 = (tid & 3) * 32;
            uint4 k16 = make_uint4(0, 0, 0, 0);
            uint4 v16 = make_uint4(0, 0, 0, 0);
            float ks = 0.0f;
            float vs = 0.0f;
            if (ld_row < tile_len) {
                int kp = kp_base + ld_row;
                const uint8_t* k_data = static_cast<const uint8_t*>(k_cache_raw);
                const uint8_t* v_data = static_cast<const uint8_t*>(v_cache_raw);
                size_t vec_idx = global_slot(kp, page_table, page_size) * InklingConfig::NUM_KV_HEADS + kv_h;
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
                const int dst = offset(ld_row, ld_d0 + u * 8);
                uint4 packed_k, packed_v;
                auto* ke = reinterpret_cast<__nv_bfloat16*>(&packed_k);
                auto* ve = reinterpret_cast<__nv_bfloat16*>(&packed_v);
                #pragma unroll
                for (int n = 0; n < 8; ++n) {
                    float kf = wht4_dequant_nibble(wht4_lut_reg, kword >> (n * 4));
                    float vf = wht4_dequant_nibble(wht4_lut_reg, vword >> (n * 4));
                    ke[n] = __float2bfloat16_rn(kf * ks);
                    ve[n] = __float2bfloat16_rn(vf * vs);
                }
                *reinterpret_cast<uint4*>(smK + dst) = packed_k;
                *reinterpret_cast<uint4*>(smV + dst) = packed_v;
            }
        }
        asm volatile("cp.async.wait_all;" ::: "memory");
        __syncthreads();

        // 1. S[16, 32] = Q[16, 128] @ K[32, 128]^T using 8 K-steps x 4 N-tiles of m16n8k16
        float s[4][4] = {};
        #pragma unroll
        for (int kk = 0; kk < D; kk += 16) {
            uint32_t a[4];
            const int addr = offset(lane & 15, kk + (lane >> 4) * 8);
            matrix4(a, smQ + warp * 16 * D + addr);
            #pragma unroll
            for (int g = 0; g < 2; ++g) {
                uint32_t b[4];
                matrix4(b, smK + g * 16 * D + addr);
                mma(s[2 * g], a, b[0], b[2]);
                mma(s[2 * g + 1], a, b[1], b[3]);
            }
        }

        // 2. Scale, add relative bias, causal/SWA mask, online softmax in registers
        float m_tile0 = -INFINITY;
        float m_tile1 = -INFINITY;
        // Every active query is at or before k_hi, so a nonnegative
        // distance also excludes key padding. Use in-range bias addresses
        // for masked scores and preserve the original separate FP32 round.
        static_assert(InklingConfig::SLIDING_WINDOW == extent && (extent & (extent - 1)) == 0);
        const bool far = !IS_LOCAL && pos_lo - (kp_base + BKV - 1) >= int(extent);
        auto scores = [&](bool bias) __attribute__((always_inline)) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                #pragma unroll
                for (int row = 0; row < 2; ++row) {
                    const int pos = row ? pos1 : pos0;
                    const auto* rb = row ? rb1 : rb0;
                    #pragma unroll
                    for (int k = 0; k < 2; ++k) {
                        const int dist = pos - (kp_base + j * 8 + tid4 * 2 + k);
                        float v = __fmul_rn(s[j][2 * row + k], qk_scale);
                        if (bias) {
                            const float bias_value = __bfloat162float(rb[unsigned(dist) & (extent - 1)]);
                            if constexpr (IS_LOCAL)
                                v = unsigned(dist) < extent ? v + bias_value : -INFINITY;
                            else
                                v = dist < 0 ? -INFINITY : unsigned(dist) < extent ? v + bias_value : v;
                        }
                        s[j][2 * row + k] = v;
                        if (row) m_tile1 = fmaxf(m_tile1, v);
                        else m_tile0 = fmaxf(m_tile0, v);
                    }
                }
            }
        };
        if (far) scores(false);
        else scores(true);

        // Reduce row max across 4 threads in same group (tid4 = 0..3)
        m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xFFFFFFFFu, m_tile0, 1));
        m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xFFFFFFFFu, m_tile0, 2));
        m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xFFFFFFFFu, m_tile1, 1));
        m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xFFFFFFFFu, m_tile1, 2));

        // If a maximum stays fixed, its running values are unchanged by
        // rescaling. A fully masked row has zero tile mass and keeps its
        // previous maximum and scale.
        const float m_new0 = fmaxf(m_i0, m_tile0);
        const float m_new1 = fmaxf(m_i1, m_tile1);
        float alpha0 = 1.0f, alpha1 = 1.0f;
        if (__any_sync(0xffffffffu, m_new0 != m_i0 || m_new1 != m_i1 ||
                       !isfinite(m_i0) || !isfinite(m_i1))) {
            if (m_tile0 > -INFINITY) alpha0 = m_i0 == -INFINITY ? 0.0f : expf(m_i0 - m_new0);
            if (m_tile1 > -INFINITY) alpha1 = m_i1 == -INFINITY ? 0.0f : expf(m_i1 - m_new1);
            #pragma unroll
            for (int nj = 0; nj < 16; ++nj) {
                acc[nj][0] *= alpha0;
                acc[nj][1] *= alpha0;
                acc[nj][2] *= alpha1;
                acc[nj][3] *= alpha1;
            }
        }
        // Pack row pairs directly in the A fragment order of m16n8k16.
        uint32_t pa[2][4];
        float l_tile0 = 0.0f, l_tile1 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int row = 0; row < 2; ++row) {
                const float m = row ? m_new1 : m_new0;
                float p0 = s[j][2 * row] > -INFINITY ? expf(s[j][2 * row] - m) : 0.0f;
                float p1 = s[j][2 * row + 1] > -INFINITY ? expf(s[j][2 * row+1] - m) : 0.0f;
                if (row) l_tile1 += p0 + p1;
                else l_tile0 += p0 + p1;
                __nv_bfloat162 pair = __floats2bfloat162_rn(p0, p1);
                pa[j >> 1][(j & 1) * 2 + row] = *reinterpret_cast<const uint32_t*>(&pair);
            }
        }
        l_tile0 += __shfl_xor_sync(0xFFFFFFFFu, l_tile0, 1);
        l_tile0 += __shfl_xor_sync(0xFFFFFFFFu, l_tile0, 2);
        l_tile1 += __shfl_xor_sync(0xFFFFFFFFu, l_tile1, 1);
        l_tile1 += __shfl_xor_sync(0xFFFFFFFFu, l_tile1, 2);
        l_i0 = l_i0 * alpha0 + l_tile0;
        l_i1 = l_i1 * alpha1 + l_tile1;
        m_i0 = m_new0;
        m_i1 = m_new1;

        // 3. Read V as transposed fragments for the two 16-key MMAs.
        #pragma unroll
        for (int nj = 0; nj < 16; ++nj) {
            uint32_t b[4];
            const auto addr = static_cast<unsigned>(__cvta_generic_to_shared(smV + offset(lane, nj * 8)));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(addr));
            mma(acc[nj], pa[0], b[0], b[1]);
            mma(acc[nj], pa[1], b[2], b[3]);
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
                *reinterpret_cast<float2*>(smem.smO + offset(r0, c0)) =
                    make_float2(acc[nj][0] * inv_l, acc[nj][1] * inv_l);
            }
        }
        if (act1) {
            float inv_l = (l_i1 > 0.0f) ? (1.0f / l_i1) : 0.0f;
            if (tid4 == 0) sm_lse[r1] = (l_i1 > 0.0f) ? (m_i1 + logf(l_i1)) : -INFINITY;
            #pragma unroll
            for (int nj = 0; nj < 16; ++nj) {
                int c0 = nj * 8 + tid4 * 2;
                *reinterpret_cast<float2*>(smem.smO + offset(r1, c0)) =
                    make_float2(acc[nj][2] * inv_l, acc[nj][3] * inv_l);
            }
        }
        __syncwarp();

        #pragma unroll 2
        for (int dr = 0; dr < 16; ++dr) {
            int r = warp * 16 + dr;
            int tr = q_base + r;
            if (tr >= T) break;
            float4 acc4 = *reinterpret_cast<const float4*>(smem.smO + offset(r, lane * 4));
            float o0 = acc4.x, o1 = acc4.y, o2 = acc4.z, o3 = acc4.w;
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
                size_t vec_idx = global_slot(kp, page_table, page_size) * 8 + kv_h;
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

// At each finite score the larger term gets weight exp(0) = 1.
// Evaluate only the other exponential. Initially m = -inf gives alpha = 0.
struct AttentionFactors { float alpha, p; };
__device__ __forceinline__ AttentionFactors attention_factors(float m, float score) {
    const float decay = expf(-fabsf(score - m));
    return {score > m ? decay : 1.f, score >= m ? 1.f : decay};
}

__device__ __forceinline__ float4 unpack_attention4(uint2 b) {
    return make_float4(__uint_as_float(b.x << 16), __uint_as_float(b.x & 0xffff0000u),
                       __uint_as_float(b.y << 16), __uint_as_float(b.y & 0xffff0000u));
}

// Graph replay always uses 16 splits and a flat or ring cache. A single
// query has just 128 (KV head, split) jobs. Give each Q head a warp for
// that case. Eight-row verification has enough jobs to share K/V reads
// across the three heads. Keep the split boundaries and key order intact.
template<int Heads, int Tile, bool Local = false>
__global__ void rel_attention_flat_kernel(
        const __nv_bfloat16* __restrict__ q,
        const void* __restrict__ k,
        const __half* __restrict__ ks,
        const void* __restrict__ v,
        const __half* __restrict__ vs,
        const __nv_bfloat16* __restrict__ bias,
        const int32_t* __restrict__ position,
        float* __restrict__ parts, float* __restrict__ lse, int ring = 0) {
    static_assert(Heads == 1 || Heads == 3);
    static_assert(InklingConfig::GQA_GROUP == 3 && InklingConfig::NUM_HEADS == 24 &&
                  InklingConfig::NUM_KV_HEADS == 8);
    constexpr int Groups = 3 / Heads;
    constexpr int Splits = 16;
    const int lane = threadIdx.x;
    const int split = blockIdx.y;
    const int kv_head = blockIdx.z;
    const int head = kv_head * 3 + (blockIdx.x % Groups) * Heads;
    const int t = blockIdx.x / Groups;
    const int th = t * 24 + head;
    const int pos = *position + t;
    const int n = pos + 1;
    const int window = Local ? max(0, n - InklingConfig::SLIDING_WINDOW) : 0;
    const int chunk = (n - window + Splits - 1) / Splits;
    const int lo = window + split * chunk, end = min(n, lo + chunk);
    float m[Heads], l[Heads] = {}, acc[Heads][4] = {};
    #pragma unroll
    for (int h = 0; h < Heads; ++h) m[h] = -INFINITY;

    if (lo < end) {
        const float scale = rsqrt_approx(128.f);
        const float lut = Local ? 0.f : wht4_load_lut_reg(lane);
        float qv[Heads][4];
        #pragma unroll
        for (int h = 0; h < Heads; ++h) {
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                qv[h][i] = __bfloat162float(q[(th+h)*128 + lane*4 + i]);
        }
        struct GlobalPair { uint16_t key, val; __half key_scale, val_scale; };
        struct LocalPair { uint2 key, val; };
        using Pair = std::conditional_t<Local, LocalPair, GlobalPair>;
        // Each split covers at most 64 keys, so its ring span wraps at most once.
        const int first = Local ? lo % ring : 0;
        auto load = [&](int at) __attribute__((always_inline)) {
            if constexpr (Local) {
                int slot = first + (at - lo);
                if (slot >= ring) slot -= ring;
                const int j = (slot * 8 + kv_head) * 32 + lane;
                return Pair{static_cast<const uint2*>(k)[j], static_cast<const uint2*>(v)[j]};
            } else {
                const int row = at * 8 + kv_head;
                const int j = row * 32 + lane;
                return Pair{static_cast<const uint16_t*>(k)[j], static_cast<const uint16_t*>(v)[j], ks[row], vs[row]};
            }
        };
        auto consume = [&](int at, Pair packed) __attribute__((always_inline)) {
            const int distance = pos - at;
            float kscale = scale, vscale = 1.f;
            float key[4], val[4];
            if constexpr (Local) {
                const float4 a = unpack_attention4(packed.key);
                const float4 b = unpack_attention4(packed.val);
                key[0] = a.x; key[1] = a.y; key[2] = a.z; key[3] = a.w;
                val[0] = b.x; val[1] = b.y; val[2] = b.z; val[3] = b.w;
            } else {
                kscale = __half2float(packed.key_scale) * scale;
                vscale = __half2float(packed.val_scale);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    key[i] = wht4_dequant_nibble(lut, packed.key >> (4*i));
                    val[i] = wht4_dequant_nibble(lut, packed.val >> (4*i));
                }
            }
            #pragma unroll
            for (int h = 0; h < Heads; ++h) {
                float dot = qv[h][0] * key[0] + qv[h][1] * key[1] +
                            qv[h][2] * key[2] + qv[h][3] * key[3];
                dot = warp_reduce_sum(dot);
                // The reference contracts the relative bias with the scaled
                // dot. A rounded multiply followed by add changes split LSE.
                static_assert(InklingConfig::REL_EXTENT >= InklingConfig::SLIDING_WINDOW);
                dot = Local || distance < InklingConfig::REL_EXTENT
                          ? __fmaf_rn(dot, kscale, __bfloat162float(bias[(th+h)*InklingConfig::REL_EXTENT + distance]))
                          : dot * kscale;
                const float mx = fmaxf(m[h], dot);
                float alpha, p;
                if constexpr (Local) {
                    // Match the general BF16 path even for NaN and infinite scores.
                    alpha = m[h] == -INFINITY ? 0.f : expf(m[h] - mx);
                    p = expf(dot - mx);
                } else {
                    const auto factors = attention_factors(m[h], dot);
                    alpha = factors.alpha;
                    p = factors.p;
                }
                l[h] = l[h] * alpha + p;
                m[h] = mx;
                const float pv = p * vscale;
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    acc[h][i] = __fmaf_rn(pv, val[i], acc[h][i] * alpha);
            }
        };
        int at = lo;
        if (at + Tile <= end) {
            Pair next[Tile];
            #pragma unroll
            for (int j = 0; j < Tile; ++j) next[j] = load(at+j);
            #pragma unroll 1
            for (; at + 2*Tile <= end; at += Tile) {
                Pair current[Tile];
                #pragma unroll
                for (int j = 0; j < Tile; ++j) {
                    current[j] = next[j];
                    next[j] = load(at+Tile+j);
                }
                #pragma unroll
                for (int j = 0; j < Tile; ++j) consume(at+j, current[j]);
            }
            #pragma unroll
            for (int j = 0; j < Tile; ++j) consume(at+j, next[j]);
            at += Tile;
        }
        #pragma unroll 1
        for (; at < end; ++at) consume(at, load(at));
    }
    #pragma unroll
    for (int h = 0; h < Heads; ++h) {
        int idx = (th+h)*Splits + split;
        const float inv = (l[h] > 0.f) ? 1.f / l[h] : 0.f;
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            parts[idx*128 + lane*4 + j] = acc[h][j] * inv;
        if (lane == 0)
            lse[idx] = (l[h] > 0.f) ? m[h] + logf(l[h]) : -INFINITY;
    }
}

// Grid: T * NUM_HEADS, Block: 32 (1 warp, 4 dims per lane -> in-warp inverse WHT for global!)
template <bool IS_LOCAL, int Splits = 0>
__global__ void rel_attention_splitk_reduce_kernel(
    const float* __restrict__ split_out,
    const float* __restrict__ split_lse,
    const __nv_bfloat16* __restrict__ gate, int ld_gate,
    const __nv_bfloat16* __restrict__ sink, int ld_sink,
    int split_count,
    __nv_bfloat16* __restrict__ out) {
    const int num_splits = Splits ? Splits : split_count;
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
        #pragma unroll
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

// At most 15 * 8 routes for GEMV. Split each expert into independent jobs
// of up to ROUTES_PER_LOAD routes, so one CTA only stages activations once.
// Each job takes one word and at least one route, fitting the 128 entries.
// MMA keeps CSR offsets and packs tile jobs into the sorted slot words.
constexpr int ROUTES_PER_LOAD = 4;
constexpr int MOE_SLOT_MASK = 0xffff;

template<bool MX>
constexpr int MOE_TILE_ROWS = MX ? 64 : 32;

// Cover a full 512-token chunk in one pass for unique top-k IDs. Repeated
// IDs within a token can require more tiles, handled by the stride below.
constexpr int MOE_TILES_PER_EXPERT = 16;

template<bool MX>
dim3 moe_prefill_grid(int T) {
    // The first tile of each expert needs at least one route. Each extra
    // tile needs MOE_TILE_ROWS more, so this also bounds skewed routing.
    constexpr int E = InklingConfig::NUM_EXPERTS;
    const int routes = T * InklingConfig::TOPK;
    // The engine caps chunks at 512 rows. For larger standalone calls,
    // keep full-width slot indices and assign tiles directly via grid.z.
    if (routes > MOE_SLOT_MASK)
        return dim3(InklingConfig::HIDDEN / 64, E, MOE_TILES_PER_EXPERT);
    const int jobs = E + (routes - E) / MOE_TILE_ROWS<MX>;
    return dim3(InklingConfig::HIDDEN / 64, jobs);
}

template<bool Compact, bool MX = false>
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

    // Pack the job count above the route count only when both fit.
    __shared__ int sums[4];
    const int count = counts[e];
    const int lane = e & 31, warp = e >> 5;
    constexpr int Width = Compact ? ROUTES_PER_LOAD : MOE_TILE_ROWS<MX>;
    const int tiles = (count + Width - 1) / Width;
    const bool packed = Compact || total_ts <= MOE_SLOT_MASK;
    const int jobs = Compact ? tiles : (packed ? min(MOE_TILES_PER_EXPERT, tiles) : 0);
    int scan = count + (jobs << 16);
    #pragma unroll
    for (int step = 1; step < 32; step *= 2) {
        const int x = __shfl_up_sync(0xffffffffu, scan, step);
        if (lane >= step) scan += x;
    }
    if (lane == 31) sums[warp] = scan;
    __syncthreads();
    #pragma unroll
    for (int w = 0; w < 3; ++w)
        if (warp > w) scan += sums[w];
    const int end = packed ? scan & MOE_SLOT_MASK : scan;
    const int live = packed ? (sums[0] + sums[1] + sums[2] + sums[3]) >> 16 : 0;
    const int first_job = (scan >> 16) - jobs;
    extern __shared__ int prefill_jobs[];
    cursor[e] = end - count;
    if constexpr (Compact) {
        if (e >= live) exp_offsets[e] = 0;
        for (int j = 0; j < jobs; ++j) {
            const int begin = end - count + j * ROUTES_PER_LOAD;
            const int size = min(end - begin, ROUTES_PER_LOAD);
            exp_offsets[first_job + j] = ((e + 1) << 16) | (begin << 8) | (size - 1);
        }
    } else {
        // Prefill keeps the CSR offsets and uses the spare 16 high bits
        // of each sorted slot for an independent (expert, tile) job.
        for (int j = 0; j < jobs; ++j)
            prefill_jobs[first_job + j] = (e << 8) | (j + 1);
        exp_offsets[e] = end - count;
        if (e == 127) exp_offsets[128] = end;
    }
    __syncthreads();

    for (int i = e; i < total_ts; i += 128) {
        int exp_id = topk_ids[i];
        int pos = atomicAdd(&cursor[exp_id], 1);
        int slot = i;
        if constexpr (!Compact) {
            if (pos < live) slot |= prefill_jobs[pos] << 16;
        }
        exp_sorted_ts[pos] = slot;
    }
}

// Decode one group at a time, preserving the original serial FMA chain.
// For MX the even/odd half conversion restores the original byte order.
template<bool MX>
struct MoeGemvWeights {
    static constexpr int Width = MX ? 32 : 16;
    float scale;
    float values[Width];

    __device__ __forceinline__ void load(const uint8_t* weights, const uint8_t* scales, int group) {
        if constexpr (MX) {
            scale = e8m0_to_f32(scales[group]);
            const auto* src = reinterpret_cast<const uint4*>(weights) + group * 2;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const uint4 pack = src[i];
                const auto* words = reinterpret_cast<const uint32_t*>(&pack);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float4 x = unpack_e4m3x4(words[j]);
                    const int k = i * 16 + j * 4;
                    values[k] = x.x;
                    values[k + 1] = x.y;
                    values[k + 2] = x.z;
                    values[k + 3] = x.w;
                }
            }
        } else {
            scale = e4m3_to_f32(scales[group]);
            nvfp4::unpack16(reinterpret_cast<const uint2*>(weights)[group], values);
        }
    }
};

// Each group of eight lanes computes one row. Reproduce the old 32-lane
// reduction with the two high XOR steps in registers and the rest in-warp.
__device__ __forceinline__ float moe_row_sum(float a, float b, float c, float d) {
    float sum = (a + c) + (b + d);
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        sum += __shfl_xor_sync(0xffffffffu, sum, off);
    }
    return sum;
}

// Zero marks padding. Encoding expert + 1 and count - 1 makes the first
// route unconditional in every unrolled loop, including for expert zero.
template<bool Grouped>
__device__ __forceinline__ bool moe_load_routes(
    int direct_slot, const int32_t* ids, const int32_t* jobs, const int32_t* sorted,
    int& expert, int& count, int* ts) {
    if constexpr (Grouped) {
        const int job = jobs[blockIdx.y];
        if (!job) return false;
        const int begin = (job >> 8) & 255;
        expert = (job >> 16) - 1;
        count = (job & 255) + 1;
        ts[0] = sorted[begin];
        #pragma unroll
        for (int b = 1; b < ROUTES_PER_LOAD; ++b)
            ts[b] = b < count ? sorted[begin + b] : 0;
    } else {
        ts[0] = direct_slot;
        expert = ids[direct_slot];
        count = 1;
    }
    return true;
}

// Each CTA handles one nonempty job. Stage its BF16 rows directly into
// transposed shared memory. W13 reads one row per token, W2 one per slot.
template<int Dim, int Packs, int Stride, int SlotsPerRow>
__device__ __forceinline__ void moe_stage_rows(
    uint4* tile, const __nv_bfloat16* input, const int* ts, int count) {
    #pragma unroll
    for (int b = 0; b < ROUTES_PER_LOAD; ++b) {
        if (b >= count) continue;
        const auto* src = reinterpret_cast<const uint4*>(input + (ts[b] / SlotsPerRow) * Dim);
        #pragma unroll
        for (int k = threadIdx.x; k < Dim / 8; k += 256) {
            auto* dst = tile + (b * Packs + k % Packs) * Stride + k / Packs;
            const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(dst));
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16;"
                         :: "r"(addr), "l"(src + k) : "memory");
        }
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
    __syncthreads();
}

// With sorted routes, a CTA shares BF16 activations across 32 adjacent
// output rows. Otherwise, each warp computes four rows of one slot, and
// the CTA combines the eight rounded results in the original slot order.
template<bool MX, bool Grouped>
__global__ void moe_w2_gemv_kernel(
    const __nv_bfloat16* __restrict__ inter,
    const uint8_t* __restrict__ weights,
    const uint8_t* __restrict__ scales,
    const float* __restrict__ global_scale,
    const int32_t* __restrict__ ids,
    const int32_t* __restrict__ jobs,
    const int32_t* __restrict__ sorted,
    __nv_bfloat16* __restrict__ output) {
    constexpr int H = InklingConfig::HIDDEN, I = InklingConfig::INTER_SIZE;
    constexpr int Width = MoeGemvWeights<MX>::Width;
    constexpr int Groups = I / Width, Packs = Width / 8;
    constexpr int Stride = Groups + 8 / Packs;  // Pad the transposed shared writes.
    constexpr int Routes = Grouped ? ROUTES_PER_LOAD : 1;
    static_assert(H % 32 == 0 && I == 1152 && InklingConfig::TOPK == 8);
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 8;
    const int row = Grouped ? blockIdx.x * 32 + tid / 8 : blockIdx.x * 4 + (tid % 32) / 8;
    int expert, count, ts[Routes];
    if (!moe_load_routes<Grouped>(blockIdx.y * 8 + warp, ids, jobs, sorted, expert, count, ts)) return;
    const int weight_base = (expert * H + row) * Groups;
    const float gs = MX ? 1.f : global_scale[expert];
    __shared__ uint4 tile[Grouped ? Routes * Packs * Stride : 1];
    __shared__ float partial[Grouped ? 1 : 8][4];
    if constexpr (Grouped)
        moe_stage_rows<I, Packs, Stride, 1>(tile, inter, ts, count);

    float sums[4][Routes] = {};
    auto accumulate = [&](int part, int g) __attribute__((always_inline)) {
        MoeGemvWeights<MX> w;
        w.load(weights, scales, weight_base + g);
        #pragma unroll
        for (int b = 0; b < Routes; ++b) {
            if (b >= count) continue;
            float dot = 0.f;
            #pragma unroll
            for (int p = 0; p < Packs; ++p) {
                uint4 v;
                if constexpr (Grouped) v = tile[(b * Packs + p) * Stride + g];
                else v = reinterpret_cast<const uint4*>(inter + ts[b] * I)[g * Packs + p];
                const auto* x = reinterpret_cast<const __nv_bfloat162*>(&v);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f = __bfloat1622float2(x[j]);
                    dot = fmaf(f.x, w.values[8 * p + 2 * j], dot);
                    dot = fmaf(f.y, w.values[8 * p + 2 * j + 1], dot);
                }
            }
            sums[part][b] = fmaf(dot, w.scale, sums[part][b]);
        }
    };

    // Four partials represent original lanes l, l+8, l+16, l+24.
    // The trailing 8 NVFP4 or 4 MXFP8 groups belong to the first one.
    #pragma unroll
    for (int part = 0; part < 4; ++part) {
        constexpr int Steps = Grouped ? Groups / 32 : 1;
        #pragma unroll Steps
        for (int i = part * 8; i < Groups - Groups % 32; i += 32)
            accumulate(part, i + lane);
    }
    if (lane < Groups % 32) accumulate(0, Groups - Groups % 32 + lane);
    #pragma unroll
    for (int b = 0; b < Routes; ++b) {
        if (b >= count) continue;
        float val = moe_row_sum(sums[0][b], sums[1][b], sums[2][b], sums[3][b]) * gs;
        if (lane == 0) {
            if constexpr (Grouped) output[ts[b] * H + row] = __float2bfloat16_rn(val);
            else partial[warp][(tid % 32) / 8] = round_bf16_f32(val);
        }
    }
    if constexpr (!Grouped) {
        __syncthreads();
        if (tid < 4) {
            float sum = 0.f;
            #pragma unroll
            for (int s = 0; s < 8; ++s) sum += partial[s][tid];
            output[blockIdx.y * H + blockIdx.x * 4 + tid] = __float2bfloat16_rn(sum);
        }
    }
}

// Each half-warp accumulates both halves of the old 32-lane reduction.
// Grouped warps share four input rows and compute gate/up together.
// Direct warps put gate and up on separate half-warps and exchange them.
template<bool MX, bool Grouped>
__global__ void moe_w13_gemv_kernel(
    const __nv_bfloat16* __restrict__ input,
    const uint8_t* __restrict__ weights,
    const uint8_t* __restrict__ scales,
    const float* __restrict__ global_scale,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ ids,
    const int32_t* __restrict__ jobs,
    const int32_t* __restrict__ sorted,
    __nv_bfloat16* __restrict__ output) {
    constexpr int H = InklingConfig::HIDDEN, I = InklingConfig::INTER_SIZE;
    constexpr int Width = MoeGemvWeights<MX>::Width;
    constexpr int Groups = H / Width, Packs = Width / 8;
    constexpr int Stride = Groups + 8 / Packs;
    constexpr int Routes = Grouped ? ROUTES_PER_LOAD : 1;
    constexpr int Rows = Grouped ? 2 : 1;
    static_assert(H == 2 * I && H % 32 == 0 && InklingConfig::TOPK == 8);
    const int tid = threadIdx.x, lane = tid % 16;
    const int row = (blockIdx.x * 16 + tid / 16) * Rows;
    int expert, count, ts[Routes];
    if (!moe_load_routes<Grouped>(blockIdx.y, ids, jobs, sorted, expert, count, ts)) return;
    const float gs = MX ? 1.f : global_scale[expert];
    __shared__ uint4 tile[Grouped ? Routes * Packs * Stride : 1];
    if constexpr (Grouped)
        moe_stage_rows<H, Packs, Stride, InklingConfig::TOPK>(tile, input, ts, count);

    // Load route weights ahead of the dot products. Inactive slots alias slot 0.
    float gamma[Routes];
    #pragma unroll
    for (int b = 0; b < Routes; ++b) gamma[b] = topk_weights[ts[b]];
    float sums[2][Routes][Rows] = {};
    #pragma unroll
    for (int part = 0; part < 2; ++part) {
        #pragma unroll 1
        for (int g = lane + part * 16; g < Groups; g += 32) {
            MoeGemvWeights<MX> w[Rows];
            #pragma unroll
            for (int r = 0; r < Rows; ++r)
                w[r].load(weights, scales, (expert * H + row + r) * Groups + g);
            #pragma unroll
            for (int b = 0; b < Routes; ++b) {
                if (b >= count) continue;
                float dot[Rows] = {};
                #pragma unroll
                for (int p = 0; p < Packs; ++p) {
                    uint4 v;
                    if constexpr (Grouped) v = tile[(b * Packs + p) * Stride + g];
                    else v = reinterpret_cast<const uint4*>(input + (ts[b] >> 3) * H)[g * Packs + p];
                    const auto* x = reinterpret_cast<const __nv_bfloat162*>(&v);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 f = __bfloat1622float2(x[j]);
                        #pragma unroll
                        for (int r = 0; r < Rows; ++r) {
                            dot[r] = fmaf(f.x, w[r].values[8 * p + 2 * j], dot[r]);
                            dot[r] = fmaf(f.y, w[r].values[8 * p + 2 * j + 1], dot[r]);
                        }
                    }
                }
                #pragma unroll
                for (int r = 0; r < Rows; ++r)
                    sums[part][b][r] = fmaf(dot[r], w[r].scale, sums[part][b][r]);
            }
        }
    }
    #pragma unroll
    for (int b = 0; b < Routes; ++b) {
        if (b >= count) continue;
        float values[Rows];
        #pragma unroll
        for (int r = 0; r < Rows; ++r) {
            float sum = sums[0][b][r] + sums[1][b][r];
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1)
                sum += __shfl_xor_sync(0xffffffffu, sum, off);
            values[r] = round_bf16_f32(sum * gs);
        }
        const float gv = values[0];
        float uv;
        if constexpr (Grouped) uv = values[1];
        else uv = __shfl_xor_sync(0xffffffffu, gv, 16);
        if (lane == 0 && !(row & 1)) {
            const float sig = sigmoid_f32(gv);
            const float gate = softcap_f32(gv, InklingConfig::MLP_GATE_CAP);
            const float up = softcap_f32(uv, InklingConfig::MLP_UP_CAP);
            output[ts[b] * I + row / 2] =
                __float2bfloat16_rn(((gate * sig) * up) * gamma[b]);
        }
    }
}

// ============================================================================
// SM86 Tensor Core (mma.sync.m16n8k16) Grouped MoE Prefill Kernels (T >= 16)
// Tiles are 32x64x64 for NVFP4 and 64x64x64 for MXFP8. The smaller
// NVFP4 tile lets one 16-byte activation pack per thread cover all rows.
// Finite E2M1 * E4M3 fits BF16. For E4M3 * E8M0, scale codes 3..246
// suffice for every finite weight. Outside that range, check the group
// (proofs/Experts.lean and check_pack.py). MMA accumulation can still differ.
// ============================================================================
// Each half of the block handles independent rows of A against the same
// decoded B. Every four threads load one packed weight row. Pad A and B
// by eight BF16s to rotate the ldmatrix banks and retain the exact
// m16n8k16 order in K.
template<bool MX, bool Gate>
__global__ void __launch_bounds__(256, MX ? 3 : 2) moe_prefill_kernel(
    const __nv_bfloat16* __restrict__ input,
    const uint8_t* __restrict__ weights,
    const uint8_t* __restrict__ scales,
    const float* __restrict__ global_scale,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ sorted,
    __nv_bfloat16* __restrict__ output) {
    constexpr int H = InklingConfig::HIDDEN, I = InklingConfig::INTER_SIZE;
    static_assert(H == 2 * I && H % 64 == 0 && InklingConfig::TOPK == 8);
    constexpr int K = Gate ? H : I;
    constexpr int BM = MOE_TILE_ROWS<MX>, BK = 64, stride = BK + 8;
    constexpr int Frags = BM / 32;  // Activation packs per thread and M fragments per warp.
    constexpr int Readers = BK / (8 * Frags);
    static_assert(K % BK == 0);
    const bool packed = gridDim.z == 1;
    int e = blockIdx.y, tile = blockIdx.z;
    if (packed) {
        const int job = sorted[blockIdx.y] >> 16;
        if (!job) return;
        e = job >> 8;
        tile = (job & 255) - 1;
    }
    const int begin = offsets[e] + tile * BM;
    const int end = offsets[e + 1];

    alignas(16) __shared__ __nv_bfloat16 smA[BM * stride], smB[64 * stride];
    __shared__ int slot[BM];
    __shared__ float route[Gate ? BM : 1];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int row = tid >> 2, reader = tid & 3;
    const int column = blockIdx.x * 64;
    const int weight_row = e * H + column + row;
    using Vector = std::conditional_t<MX, uint4, uint2>;
    const auto* w = reinterpret_cast<const Vector*>(weights + size_t(weight_row) * (MX ? K : K/2));
    const auto* scale = scales + size_t(weight_row) * (MX ? K/32 : K/16);
    const float gs = MX ? 1.f : global_scale[e];
    const int warp_col = (warp & 3) * 16, warp_row = (warp >> 2) * (BM / 2);
    const int matrix_index = (lane & 15) * stride + (lane >> 4) * 8;
    struct Packed { Vector data; uint8_t scale; };
    auto fetch = [&](int k) __attribute__((always_inline)) {
        // Prefetch adjacent K tiles into L2 while bypassing L1 for weights.
        const auto* src = w + 4*k + reader;
        if constexpr (MX) {
            uint4 data;
            asm("ld.global.cg.L2::128B.v4.u32 {%0, %1, %2, %3}, [%4];"
                : "=r"(data.x), "=r"(data.y), "=r"(data.z), "=r"(data.w) : "l"(src));
            return Packed{data, scale[2*k + reader / 2]};
        } else {
            // Four adjacent lanes read 32 bytes of a row at a time.
            uint2 data;
            asm("ld.global.cg.L2::128B.v2.u32 {%0, %1}, [%2];"
                : "=r"(data.x), "=r"(data.y) : "l"(src));
            return Packed{data, scale[4*k + reader]};
        }
    };
    auto decode = [&](Packed p) __attribute__((always_inline)) {
        auto* dst = reinterpret_cast<uint4*>(smB + row * stride + reader * (BK/4));
        if constexpr (MX) {
            // Two neighboring readers share each group-32 exponent.
            const float sc = e8m0_to_f32(p.scale);
            const auto* words = reinterpret_cast<const uint32_t*>(&p.data);
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                alignas(16) __nv_bfloat162 out[4];
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const float4 f = unpack_e4m3x4(words[2*i+j]);
                    out[2*j] = __floats2bfloat162_rn(f.x * sc, f.y * sc);
                    out[2*j+1] = __floats2bfloat162_rn(f.z * sc, f.w * sc);
                }
                dst[i] = *reinterpret_cast<const uint4*>(out);
            }
        } else {
            const float sc = e4m3_to_f32(p.scale);
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint32_t word = j ? p.data.y : p.data.x;
                alignas(16) __nv_bfloat162 out[4];
                nvfp4::scale4(word, sc, out);
                nvfp4::scale4(word >> 16, sc, out + 2);
                dst[j] = *reinterpret_cast<const uint4*>(out);
            }
        }
    };
    for (int base = begin; base < end; base += MOE_TILES_PER_EXPERT * BM) {
        const int n = min(BM, end - base);
        if (tid < BM) {
            const int id = tid < n ? (sorted[base + tid] & (packed ? MOE_SLOT_MASK : -1)) : 0;
            slot[tid] = id;
            if constexpr (Gate) route[tid] = tid < n ? topk_weights[id] : 0.f;
        }
        __syncthreads();
        const int a_row = tid / Readers, a_col = (tid % Readers) * 8;
        const int id = slot[a_row];
        const auto* x = input + size_t(Gate ? id >> 3 : id) * K + a_col;
        // Overlap reads of the next tile with dequantization and MMA.
        struct Activation { uint4 x[Frags]; };
        auto read_a = [&](int k) __attribute__((always_inline)) {
            Activation data = {};
            if (a_row < n) {
                #pragma unroll
                for (int j = 0; j < Frags; ++j)
                    data.x[j] = *reinterpret_cast<const uint4*>(x + k * BK + j * 32);
            }
            return data;
        };
        float c[Frags][2][4] = {};
        Packed next = fetch(0);
        Activation ahead = read_a(0);
        #pragma unroll 1
        for (int k = 0; k < K / BK; ++k) {
            const Packed current = next;
            const Activation data = ahead;
            if (k + 1 < K / BK) {
                next = fetch(k + 1);
                ahead = read_a(k + 1);
            }
            #pragma unroll
            for (int j = 0; j < Frags; ++j)
                *reinterpret_cast<uint4*>(smA + a_row * stride + a_col + j * 32) = data.x[j];
            decode(current);
            __syncthreads();
            if (warp_row < n) {
                #pragma unroll
                for (int kk = 0; kk < BK; kk += 16) {
                    uint32_t b[4];
                    bf16_gemm::matrix4(b, smB + warp_col * stride + matrix_index + kk);
                    #pragma unroll
                    for (int mi = 0; mi < Frags; ++mi) {
                        uint32_t a[4];
                        bf16_gemm::matrix4(a, smA + (warp_row + mi*16) * stride + matrix_index + kk);
                        #pragma unroll
                        for (int nj = 0; nj < 2; ++nj) {
                            bf16_gemm::mma(c[mi][nj], a, b[nj], b[2+nj]);
                        }
                    }
                }
            }
            __syncthreads();
        }
        #pragma unroll
        for (int mi = 0; mi < Frags; ++mi) {
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int r = warp_row + 16*mi + 8*half + (lane >> 2);
                if (r >= n) continue;
                #pragma unroll
                for (int nj = 0; nj < 2; ++nj) {
                    const int col = column + warp_col + 8*nj + (lane & 3)*2;
                    float x0 = c[mi][nj][2*half] * gs;
                    float x1 = c[mi][nj][2*half+1] * gs;
                    if constexpr (Gate) {
                        float gv = round_bf16_f32(x0), uv = round_bf16_f32(x1);
                        float g_cap = softcap_f32(gv, InklingConfig::MLP_GATE_CAP);
                        float u_cap = softcap_f32(uv, InklingConfig::MLP_UP_CAP);
                        output[size_t(slot[r])*I + col/2] =
                            __float2bfloat16_rn(((g_cap * sigmoid_f32(gv)) * u_cap) * route[r]);
                    } else {
                        *reinterpret_cast<__nv_bfloat162*>(output + size_t(slot[r])*H + col) =
                            __floats2bfloat162_rn(x0, x1);
                    }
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
        size_t dst_off = (global_slot(pos, page_table, page_size) * 8 + h) * 128;
        k_cache[dst_off + i]      = f32_to_e4m3(k1);
        k_cache[dst_off + i + 64] = f32_to_e4m3(k2);
        v_cache[dst_off + i]      = f32_to_e4m3(__bfloat162float(v_src[i]));
        v_cache[dst_off + i + 64] = f32_to_e4m3(__bfloat162float(v_src[i + 64]));
    }
}

__device__ __forceinline__ float4 unpack_attention4(uint32_t b) {
    return unpack_e4m3x4(b);
}

// DSpark attends bidirectionally over one 8-token block. Read the
// following K/V tile while handling this one. The scores are independent,
// but the online softmax must see the keys in their original order.
template<bool Local, int Depth>
__global__ void draft_flat_attention_kernel(
    const __nv_bfloat16* __restrict__ q, const void* __restrict__ k_cache,
    const void* __restrict__ v_cache, int swa_cap, int seq_len_imm,
    const int32_t* __restrict__ d_anchor_pos, __nv_bfloat16* __restrict__ out) {
    using C = InklingConfig;
    using Pack = std::conditional_t<Local, uint2, uint32_t>;
    constexpr int stride = C::KV_DIM / 4, window = C::SLIDING_WINDOW + C::DRAFT_BLOCK_SIZE;
    const int id = blockIdx.x;
    const int lane = threadIdx.x, t = id / C::NUM_HEADS, h = id % C::NUM_HEADS;
    const int len = d_anchor_pos ? *d_anchor_pos + C::DRAFT_BLOCK_SIZE : seq_len_imm;
    const int col = h / C::GQA_GROUP * 32 + lane;
    const auto* query = q + t*(C::Q_DIM + 2*C::KV_DIM) + h*128 + lane*4;
    const float scale = rsqrt_approx(128.f);
    float qv[4], acc[4] = {}, m = -INFINITY, l = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) qv[i] = __bfloat162float(query[i]);
    auto dot = [&](Pack bits) {
        float4 k = unpack_attention4(bits);
        return qv[0]*k.x + qv[1]*k.y + qv[2]*k.z + qv[3]*k.w;
    };
    auto step = [&](float score, Pack bits) {
        float4 v = unpack_attention4(bits);
        const auto [alpha, p] = attention_factors(m, score);
        l = l * alpha + p;
        m = fmaxf(m, score);
        acc[0] = acc[0] * alpha + p * v.x;
        acc[1] = acc[1] * alpha + p * v.y;
        acc[2] = acc[2] * alpha + p * v.z;
        acc[3] = acc[3] * alpha + p * v.w;
    };

    // Carry online softmax across contiguous runs. At most two for the 1536 ring.
    // No division inside the KV loop. Every read, including lookahead, stays in its run.
    const int lo = Local ? max(0, len - window) : 0;
    int first = Local ? lo % swa_cap : 0;
    int left = len - lo;
#pragma unroll 1
    do {
        const int n = Local ? min(left, swa_cap - first) : left;
        const auto* keys = static_cast<const Pack*>(k_cache) + first*stride + col;
        const auto* vals = static_cast<const Pack*>(v_cache) + first*stride + col;
        struct Tile { Pack k[Depth], v[Depth]; };
        auto read = [&](int base) {
            Tile b{};
#pragma unroll
            for (int j = 0; j < Depth; ++j) {
                b.k[j] = keys[(base+j)*stride];
                b.v[j] = vals[(base+j)*stride];
            }
            return b;
        };
        const int full = n / Depth * Depth;
        if (full) {
            Tile pending = read(0);
#pragma unroll 1
            for (int base = 0; base < full; base += Depth) {
                const Tile cur = pending;
                if (base + Depth < full) pending = read(base + Depth);
                float scores[Depth];
#pragma unroll
                for (int j = 0; j < Depth; ++j) {
                    scores[j] = dot(cur.k[j]);
                }
#pragma unroll
                for (int d = 16; d > 0; d >>= 1) {
#pragma unroll
                    for (int j = 0; j < Depth; ++j)
                        scores[j] += __shfl_xor_sync(0xffffffffu, scores[j], d);
                }
#pragma unroll
                for (int j = 0; j < Depth; ++j) step(scores[j] * scale, cur.v[j]);
            }
        }
        // Handle short sequences and both sides of a wrap without a long scalar tail.
        int pos = full;
        {
#pragma unroll 1
            for (; pos + 8 <= n; pos += 8) {
                float dots[8];
                Pack values[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    values[j] = vals[(pos+j)*stride];
                    dots[j] = warp_reduce_sum(dot(keys[(pos+j)*stride])) * scale;
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) step(dots[j], values[j]);
            }
        }
#pragma unroll 1
        for (; pos < n; ++pos)
            step(warp_reduce_sum(dot(keys[pos*stride])) * scale, vals[pos*stride]);
        if constexpr (!Local) break;
        left -= n;
        first = 0;
    } while (left > 0);

    const float inv = (l > 0.f) ? 1.f / l : 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) out[id*128 + lane*4 + j] = __float2bfloat16_rn(acc[j] * inv);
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
            size_t kv_base = (global_slot(kp, page_table, page_size) * 8 + kv_h) * 128 + lane * 4;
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

// The ibin stays row-major. Transpose groups of eight BF16 values once at load
// so adjacent Markov projection threads can issue contiguous 16-byte loads.
static __global__ void tile_markov_step_kernel(const uint4* __restrict__ rows,
                                               uint4* __restrict__ tiles) {
    constexpr int R = InklingConfig::MARKOV_RANK;
    const int row = blockIdx.x;
    const int tile = threadIdx.x;
    tiles[tile * (3 * R) + row] = rows[row * (2 * R / 8) + tile];
}

// Three warps project the same 32 channels independently (gate, candidate, latent).
constexpr int MARKOV_STEP_THREADS = 3 * 32;

__global__ void markov_step_kernel(const __nv_bfloat16* __restrict__ state_in,
                                   int32_t prev_token_imm,
                                   const int32_t* __restrict__ prev_token_dev,
                                   const __nv_bfloat16* __restrict__ markov_w1_uva,
                                   const float* __restrict__ ctx_step,
                                   const uint4* __restrict__ step_tiles,
                                   __nv_bfloat16* __restrict__ state_out,
                                   __nv_bfloat16* __restrict__ latent_out) {
    constexpr int R = InklingConfig::MARKOV_RANK;  // 256
    static_assert(R % 32 == 0);
    __shared__ float s_in[2 * R];
    __shared__ float candidate[32];
    const int lane = threadIdx.x & 31;
    const int kind = threadIdx.x >> 5;
    const int c = blockIdx.x * 32 + lane;
    const int row = kind * R + c;
    const int32_t prev_token = prev_token_dev ? prev_token_dev[0] : prev_token_imm;
    const auto* embed = markov_w1_uva + static_cast<size_t>(prev_token) * R;
    #pragma unroll
    for (int base = 0; base < R; base += MARKOV_STEP_THREADS) {
        const int i = base + threadIdx.x;
        if (i < R) {
            s_in[i] = __bfloat162float(state_in[i]);
            s_in[R + i] = __bfloat162float(embed[i]);
        }
    }
    __syncthreads();

    // A warp loads 32 consecutive 16-byte tiles. Keep one ordered FMA chain per row.
    float acc = ctx_step[row];
    #pragma unroll 4
    for (int tile = 0; tile < 2 * R / 8; ++tile) {
        const uint4 packed = step_tiles[tile * (3 * R) + row];
        const auto* pairs = reinterpret_cast<const __nv_bfloat162*>(&packed);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 w = __bfloat1622float2(pairs[i]);
            acc = fmaf(s_in[tile * 8 + 2 * i], w.x, acc);
            acc = fmaf(s_in[tile * 8 + 2 * i + 1], w.y, acc);
        }
    }

    // Exact match to vllm/models/inkling2/nvidia/ops/dspark.py _markov_gate_kernel
    const float raw = round_bf16_f32(acc);
    float gate = 0.0f;
    if (kind == 0) gate = round_bf16_f32(1.0f / (1.0f + expf(-raw)));
    else if (kind == 1) candidate[lane] = round_bf16_f32(tanhf(raw));
    else latent_out[c] = __float2bfloat16_rn(tanhf(raw));
    __syncthreads();
    if (kind == 0) {
        const float keep = round_bf16_f32(gate * s_in[c]);
        const float upd = round_bf16_f32(round_bf16_f32(1.0f - gate) * candidate[lane]);
        state_out[c] = __float2bfloat16_rn(keep + upd);
    }
}

// Within a thread logits are visited in ascending token order. Across
// threads and blocks the reduction trees visit IDs out of order.
__device__ __forceinline__ bool better_f32(float value, int32_t id, float best, int32_t best_id) {
    return value > best || (value == best && id < best_id);
}

// Reduce the first Width lanes of a warp to lane zero. Each partial
// winner carries its original vocabulary ID through every reduction stage.
template<int Width>
__device__ __forceinline__ void warp_reduce_best(float& best, int32_t& id) {
    static_assert(Width == 16 || Width == 32);
    constexpr unsigned mask = Width == 16 ? 0xffffu : 0xffffffffu;
    #pragma unroll
    for (int step = Width / 2; step; step >>= 1) {
        const float value = __shfl_down_sync(mask, best, step, Width);
        const int32_t index = __shfl_down_sync(mask, id, step, Width);
        if (better_f32(value, index, best, id)) {
            best = value;
            id = index;
        }
    }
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
    // An odd vocabulary can leave the other half-warp outside the loop.
    const unsigned row_mask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;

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
            dot += __shfl_xor_sync(row_mask, dot, off, 16);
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
    if (tid < 16) {
        float value = s_val[tid];
        int32_t id = s_idx[tid];
        warp_reduce_best<16>(value, id);
        if (tid == 0) {
            block_max_val[blockIdx.x] = value;
            block_max_idx[blockIdx.x] = id;
        }
    }
}

__global__ void argmax_reduce_stage2_kernel(const float* __restrict__ bval,
                                            const int32_t* __restrict__ bidx,
                                            int n, int32_t* __restrict__ out) {
    float best_v = -INFINITY;
    int32_t best_i = 0;
    #pragma unroll 4
    for (int i = threadIdx.x; i < n; i += 32) {
        if (better_f32(bval[i], bidx[i], best_v, best_i)) {
            best_v = bval[i];
            best_i = bidx[i];
        }
    }
    warp_reduce_best<32>(best_v, best_i);
    if (threadIdx.x == 0) out[0] = best_i;
}

// One partial per warp in shared memory. Only thread zero consumes the result.
__device__ __forceinline__ void block_best_256(float& best, int32_t& id) {
    __shared__ LogitCandidate winners[8];
    warp_reduce_best<32>(best, id);
    if ((threadIdx.x & 31) == 0) winners[threadIdx.x >> 5] = {best, id};
    __syncthreads();
    if (threadIdx.x < 32) {
        if (threadIdx.x < 8) {
            const auto w = winners[threadIdx.x];
            best = w.score;
            id = w.id;
        } else {
            best = -INFINITY;
            id = 0;
        }
        warp_reduce_best<32>(best, id);
    }
}

template<bool Split>
__global__ void argmax_f32_kernel(const float* __restrict__ logits,
                                  int32_t* __restrict__ out_ids, int V, int ld,
                                  LogitWorkspace* __restrict__ scratch) {
    const int t = blockIdx.y;
    const float* row = logits + static_cast<size_t>(t) * ld;
    float best = -INFINITY;
    int32_t id = 0;
    for (int v = blockIdx.x * 256 + threadIdx.x; v < V; v += int(gridDim.x) * 256) {
        const float x = row[v];
        if (x > best) { best = x; id = v; }
    }
    block_best_256(best, id);
    if (threadIdx.x == 0) {
        if constexpr (Split) scratch[t].partials[blockIdx.x] = {best, id};
        else out_ids[t] = id;
    }
}

__global__ void finish_argmax_f32_kernel(const LogitWorkspace* __restrict__ scratch,
                                         int32_t* __restrict__ out_ids) {
    static_assert(LogitWorkspace::tiles == 256);
    auto best = scratch[blockIdx.x].partials[threadIdx.x];
    block_best_256(best.score, best.id);
    if (threadIdx.x == 0) out_ids[blockIdx.x] = best.id;
}

__global__ void top_logits_f32_kernel(const float* __restrict__ logits,
                                      const int32_t* __restrict__ argmax, float temperature,
                                      LogitList* __restrict__ lists, int V, int ld) {
    const int t = blockIdx.y;
    const int v = blockIdx.x * 256 + threadIdx.x;
    if (v >= V) return;
    const float* row = logits + static_cast<size_t>(t) * ld;
    const float cutoff = fmaxf(-1e30f, row[argmax[t]]) - 16.0f * temperature;
    const float score = row[v];
    if (score >= cutoff) {
        // Order is irrelevant until the deterministic (score, ID) host sort.
        const int slot = atomicAdd(&lists[t].count, 1);
        if (slot < LogitList::capacity) lists[t].items[slot] = {score, v};
    }
}

}  // namespace

// ============================================================================
// Host launch wrappers
// ============================================================================

void launch_qkvr(const __nv_bfloat16* x, const __nv_bfloat16* weight, __nv_bfloat16* out,
                 const __nv_bfloat16* k_weight, const __nv_bfloat16* v_weight,
                 __nv_bfloat16* k_out, __nv_bfloat16* v_out, int rows, cudaStream_t stream) {
    if (rows <= 0) return;
    bf16_gemm::Qkvr p{x, weight, out, k_weight, v_weight, k_out, v_out, rows};
    const int blocks = bf16_gemm::Partition<4>::blocks(k_weight != nullptr);
    if (rows == 1)      qkvr_gemv_kernel<1, true><<<blocks, 128, 0, stream>>>(p);
    else if (rows <= 4) qkvr_gemv_kernel<4, false><<<blocks, 128, 0, stream>>>(p);
    else if (rows == 8) qkvr_gemv_kernel<8, true><<<blocks, 128, 0, stream>>>(p);
    else if (rows < 8)  qkvr_gemv_kernel<8, false><<<blocks, 128, 0, stream>>>(p);
    else bf16_gemm::attention<InklingConfig::HIDDEN, InklingConfig::QKVR_DIM>(p, stream);
}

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
        int8_linear_small_m_kernel<1, true><<<gx, 128, 0, stream>>>(
            X, W_i8, W_scale, bias_f32, Y_bf16, Y_f32, M, N, K, softcap);
    } else if (M <= 4) {
        int8_linear_small_m_kernel<4><<<gx, 128, 0, stream>>>(
            X, W_i8, W_scale, bias_f32, Y_bf16, Y_f32, M, N, K, softcap);
    } else if (M <= 8 && softcap == 0.0f && N % 64 == 0 && K > 0 && K % 128 == 0 &&
               int64_t(N) * K <= INT32_MAX) {
        int8_linear_mma_m8_kernel<<<N / 64, 128, 0, stream>>>(
            X, W_i8, W_scale, bias_f32, Y_bf16, Y_f32, M, N, K);
    } else if ((K & 31) == 0 && (M > 8 || softcap == 0.0f)) {
        // Keep the single-token reduction order for softcapped DSpark verification.
        dim3 grid((N + 63) / 64, (M + 15) / 16);
        int8_linear_mma_m16_kernel<<<grid, 128, 0, stream>>>(
            X, W_i8, W_scale, bias_f32, Y_bf16, Y_f32, M, N, K, softcap);
    } else if (M == InklingConfig::DRAFT_BLOCK_SIZE && K == InklingConfig::HIDDEN &&
               N % 4 == 0 && int64_t(N) * K <= INT32_MAX && Y_f32 && !Y_bf16) {
        int8_verify_head_kernel<<<(N + 7) / 8, 64, 0, stream>>>(
            X, W_i8, W_scale, bias_f32, Y_f32, N, softcap);
    } else if (M <= 8) {
        if (M == 8)
            int8_linear_small_m_kernel<8, true><<<gx, 128, 0, stream>>>(
                X, W_i8, W_scale, bias_f32, Y_bf16, Y_f32, M, N, K, softcap);
        else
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

template<class Launch>
static void dispatch_attn_res(int H, int n_stack, Launch launch) {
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
        attn_res_kernel<Sources, (Sources != 0)><<<grid, 256, 0, stream>>>(
            stack, stack_stride_elems, n_stack, last, addend, queries,
            norm_w, out_bf16, out_f32, T, H, eps);
    };
    dispatch_attn_res(H, n_stack, launch);
}

void launch_pair_rms_norm(const float* dest, int dest_streams,
                          const float* msg, __nv_bfloat16* out,
                          int S, int T, int H, float eps,
                          cudaStream_t stream) {
    if (S <= 0 || T <= 0) return;
    dim3 grid(S, T);
    if (H == InklingConfig::HIDDEN)
        pair_rms_norm_kernel<true><<<grid, 256, 0, stream>>>(dest, dest_streams, msg, out, T, H, eps);
    else
        pair_rms_norm_kernel<false><<<grid, 256, 0, stream>>>(dest, dest_streams, msg, out, T, H, eps);
}

void launch_blend_rms_norm(const float* dest, int dest_streams,
                           const float* msg, const float* gain_forget,
                           const __nv_bfloat16* norm_w, int norm_w_streams,
                           __nv_bfloat16* out,
                           int S, int T, int H, float eps,
                           cudaStream_t stream) {
    if (S <= 0 || T <= 0) return;
    dim3 grid(S, T);
    if (H == InklingConfig::HIDDEN)
        blend_rms_norm_kernel<true><<<grid, 256, 0, stream>>>(
            dest, dest_streams, msg, gain_forget, norm_w, norm_w_streams, out, T, H, eps);
    else
        blend_rms_norm_kernel<false><<<grid, 256, 0, stream>>>(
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
        qkvr, q_scale, r_scale, q_out, r_out, !is_local, start_pos, d_start_pos);

    if (T >= 16 && kv_verify_hist == nullptr && (!is_local || T <= swa_cap)) {
        dim3 kv_pgrid(InklingConfig::NUM_KV_HEADS, 2, T);
        if (is_local) {
            kv_sconv_store_local_bf16_parallel_kernel<<<kv_pgrid, 128, 0, stream>>>(
                qkvr, k_sconv_w, v_sconv_w,
                kv_conv_state,
                static_cast<__nv_bfloat16*>(k_cache), static_cast<__nv_bfloat16*>(v_cache),
                swa_cap, T, start_pos, d_start_pos);
        } else {
            kv_sconv_store_global_wht4_parallel_kernel<<<kv_pgrid, 32, 0, stream>>>(
                qkvr, k_sconv_w, v_sconv_w, k_dyn, v_dyn,
                kv_conv_state,
                static_cast<uint8_t*>(k_cache), k_scale,
                static_cast<uint8_t*>(v_cache), v_scale,
                page_table, page_size, T, start_pos, d_start_pos);
        }
        kv_sconv_state_tail_kernel<<<dim3(InklingConfig::NUM_KV_HEADS, 2), 128, 0, stream>>>(
            qkvr, kv_conv_state, T);
        return;
    }
    dim3 kv_grid(InklingConfig::NUM_KV_HEADS, 2);
    if (is_local) {
        kv_sconv_store_local_bf16_kernel<<<kv_grid, 128, 0, stream>>>(
            qkvr, k_sconv_w, v_sconv_w,
            kv_conv_state, kv_verify_hist,
            static_cast<__nv_bfloat16*>(k_cache), static_cast<__nv_bfloat16*>(v_cache),
            swa_cap, T, start_pos, d_start_pos);
    } else {
        kv_sconv_store_global_wht4_kernel<<<kv_grid, 32, 0, stream>>>(
            qkvr, k_sconv_w, v_sconv_w, k_dyn, v_dyn,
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
            if (d_start_pos && !page_table && swa_cap >= InklingConfig::SLIDING_WINDOW &&
                ((reinterpret_cast<uintptr_t>(k_cache) | reinterpret_cast<uintptr_t>(v_cache)) & 7u) == 0) {
                if (T == 1) {
                    rel_attention_flat_kernel<1, 8, true><<<dim3(3, num_splits, InklingConfig::NUM_KV_HEADS), 32, 0, stream>>>(
                        q, k_cache, nullptr, v_cache, nullptr, rel_bias, d_start_pos, split_out_buf, split_lse_buf, swa_cap);
                } else {
                    rel_attention_flat_kernel<3, 8, true><<<dim3(T, num_splits, InklingConfig::NUM_KV_HEADS), 32, 0, stream>>>(
                        q, k_cache, nullptr, v_cache, nullptr, rel_bias, d_start_pos, split_out_buf, split_lse_buf, swa_cap);
                }
                rel_attention_splitk_reduce_kernel<true, 16><<<th, 32, 0, stream>>>(
                    split_out_buf, split_lse_buf, gate, ld_gate, sink, ld_sink, num_splits, out);
            } else {
                rel_attention_splitk_kernel<true><<<g1, 32, 0, stream>>>(
                    q, k_cache, k_scale, v_cache, v_scale, rel_bias, page_table, page_size, swa_cap,
                    num_splits, T, start_pos, d_start_pos, split_out_buf, split_lse_buf);
                rel_attention_splitk_reduce_kernel<true><<<th, 32, 0, stream>>>(
                    split_out_buf, split_lse_buf, gate, ld_gate, sink, ld_sink, num_splits, out);
            }
        } else {
            if (d_start_pos && !page_table) {
                const auto* keys = static_cast<const uint16_t*>(k_cache);
                const auto* values = static_cast<const uint16_t*>(v_cache);
                if (T == 1) {
                    rel_attention_flat_kernel<1, 8><<<dim3(3, num_splits, InklingConfig::NUM_KV_HEADS), 32, 0, stream>>>(
                        q, keys, k_scale, values, v_scale, rel_bias, d_start_pos, split_out_buf, split_lse_buf);
                } else {
                    rel_attention_flat_kernel<3, 4><<<dim3(T, num_splits, InklingConfig::NUM_KV_HEADS), 32, 0, stream>>>(
                        q, keys, k_scale, values, v_scale, rel_bias, d_start_pos, split_out_buf, split_lse_buf);
                }
            } else {
                rel_attention_splitk_kernel<false><<<g1, 32, 0, stream>>>(
                    q, k_cache, k_scale, v_cache, v_scale, rel_bias, page_table, page_size, swa_cap,
                    num_splits, T, start_pos, d_start_pos, split_out_buf, split_lse_buf);
            }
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
        dim3 grid(InklingConfig::INTER_SIZE / 8, T * InklingConfig::TOPK);
        moe_w13_gemv_kernel<false, false><<<grid, 256, 0, stream>>>(
            X, w13_weight, w13_scale, w13_global_scale, topk_weights, topk_ids, nullptr, nullptr, inter_out);
    } else if (T >= 16) {
        const dim3 grid = moe_prefill_grid<false>(T);
        moe_group_experts_kernel<false, false><<<1, 128, grid.y * sizeof(int), stream>>>(
            topk_ids, exp_offsets, exp_sorted_ts, T * InklingConfig::TOPK);
        moe_prefill_kernel<false, true><<<grid, 256, 0, stream>>>(
            X, w13_weight, w13_scale, w13_global_scale, topk_weights,
            exp_offsets, exp_sorted_ts, inter_out);
    } else {
        moe_group_experts_kernel<true><<<1, 128, 0, stream>>>(
            topk_ids, exp_offsets, exp_sorted_ts, T * InklingConfig::TOPK);
        dim3 grid(InklingConfig::INTER_SIZE / 16, T * InklingConfig::TOPK);
        moe_w13_gemv_kernel<false, true><<<grid, 256, 0, stream>>>(
            X, w13_weight, w13_scale, w13_global_scale, topk_weights, nullptr,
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
        moe_w2_gemv_kernel<false, false><<<grid, 256, 0, stream>>>(
            inter, w2_weight, w2_scale, w2_global_scale, topk_ids, nullptr, nullptr, out);
    } else {
        if (T >= 16) {
            const dim3 grid = moe_prefill_grid<false>(T);
            moe_prefill_kernel<false, false><<<grid, 256, 0, stream>>>(
                inter, w2_weight, w2_scale, w2_global_scale, nullptr, exp_offsets, exp_sorted_ts, w2_slots);
        } else {
            dim3 grid(InklingConfig::HIDDEN / 32, T * InklingConfig::TOPK);
            moe_w2_gemv_kernel<false, true><<<grid, 256, 0, stream>>>(
                inter, w2_weight, w2_scale, w2_global_scale, nullptr, exp_offsets, exp_sorted_ts, w2_slots);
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
        dim3 grid(InklingConfig::INTER_SIZE / 8, T * InklingConfig::TOPK);
        moe_w13_gemv_kernel<true, false><<<grid, 256, 0, stream>>>(
            X, w13_weight, w13_scale, nullptr, topk_weights, topk_ids, nullptr, nullptr, inter_out);
    } else if (T >= 16) {
        const dim3 grid = moe_prefill_grid<true>(T);
        moe_group_experts_kernel<false, true><<<1, 128, grid.y * sizeof(int), stream>>>(
            topk_ids, exp_offsets, exp_sorted_ts, T * InklingConfig::TOPK);
        moe_prefill_kernel<true, true><<<grid, 256, 0, stream>>>(
            X, w13_weight, w13_scale, nullptr, topk_weights,
            exp_offsets, exp_sorted_ts, inter_out);
    } else {
        moe_group_experts_kernel<true><<<1, 128, 0, stream>>>(
            topk_ids, exp_offsets, exp_sorted_ts, T * InklingConfig::TOPK);
        dim3 grid(InklingConfig::INTER_SIZE / 16, T * InklingConfig::TOPK);
        moe_w13_gemv_kernel<true, true><<<grid, 256, 0, stream>>>(
            X, w13_weight, w13_scale, nullptr, topk_weights, nullptr,
            exp_offsets, exp_sorted_ts, inter_out);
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
        moe_w2_gemv_kernel<true, false><<<grid, 256, 0, stream>>>(
            inter, w2_weight, w2_scale, nullptr, topk_ids, nullptr, nullptr, out);
    } else {
        if (T >= 16) {
            const dim3 grid = moe_prefill_grid<true>(T);
            moe_prefill_kernel<true, false><<<grid, 256, 0, stream>>>(
                inter, w2_weight, w2_scale, nullptr, nullptr, exp_offsets, exp_sorted_ts, w2_slots);
        } else {
            dim3 grid(InklingConfig::HIDDEN / 32, T * InklingConfig::TOPK);
            moe_w2_gemv_kernel<true, true><<<grid, 256, 0, stream>>>(
                inter, w2_weight, w2_scale, nullptr, nullptr, exp_offsets, exp_sorted_ts, w2_slots);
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
    if (!page_table) {
        // 192 independent warps. One per CTA keeps all 82 SMs busy even
        // with the larger lookahead afforded by the half-size FP8 rows.
        if (is_local) {
            draft_flat_attention_kernel<true, 16><<<total_warps, 32, 0, stream>>>(
                q, k_cache, v_cache, swa_cap, seq_len, d_anchor_pos, out);
        } else {
            draft_flat_attention_kernel<false, 40><<<total_warps, 32, 0, stream>>>(
                q, k_cache, v_cache, swa_cap, seq_len, d_anchor_pos, out);
        }
    } else if (is_local) {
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

void launch_tile_markov_step(const __nv_bfloat16* rows, __nv_bfloat16* tiles,
                             cudaStream_t stream) {
    constexpr int R = InklingConfig::MARKOV_RANK;
    tile_markov_step_kernel<<<3 * R, 2 * R / 8, 0, stream>>>(
        reinterpret_cast<const uint4*>(rows), reinterpret_cast<uint4*>(tiles));
}

void launch_markov_step(const __nv_bfloat16* state_in,
                        int32_t prev_token_imm,
                        const int32_t* prev_token_dev,
                        const __nv_bfloat16* markov_w1_uva,
                        const float* ctx_step,
                        const __nv_bfloat16* rnn_proj_step_tiles,
                        __nv_bfloat16* state_out,
                        __nv_bfloat16* latent_out,
                        cudaStream_t stream) {
    markov_step_kernel<<<InklingConfig::MARKOV_RANK / 32, MARKOV_STEP_THREADS, 0, stream>>>(
        state_in, prev_token_imm, prev_token_dev, markov_w1_uva, ctx_step,
        reinterpret_cast<const uint4*>(rnn_proj_step_tiles), state_out, latent_out);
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
    argmax_reduce_stage2_kernel<<<1, 32, 0, stream>>>(g_markov_bval, g_markov_bidx, MARKOV_NBLOCKS, argmax_out);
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
                       cudaStream_t stream, LogitWorkspace* scratch) {
    if (T <= 0) return;
    if (scratch) {
        argmax_f32_kernel<true><<<dim3(LogitWorkspace::tiles, T), 256, 0, stream>>>(
            logits, out_ids, V, ld, scratch);
        finish_argmax_f32_kernel<<<T, 256, 0, stream>>>(scratch, out_ids);
    } else {
        argmax_f32_kernel<false><<<dim3(1, T), 256, 0, stream>>>(logits, out_ids, V, ld, nullptr);
    }
}

cudaError_t launch_top_logits_f32(const float* logits, const int32_t* argmax, float temperature,
                                  LogitList* lists, int T, int V, int ld, cudaStream_t stream) {
    if (T <= 0) return cudaSuccess;
    const auto status = cudaMemsetAsync(lists, 0, T * sizeof(LogitList), stream);
    if (status != cudaSuccess || V <= 0) return status;
    top_logits_f32_kernel<<<dim3((V + 255) / 256, T), 256, 0, stream>>>(
        logits, argmax, temperature, lists, V, ld);
    return cudaGetLastError();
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
