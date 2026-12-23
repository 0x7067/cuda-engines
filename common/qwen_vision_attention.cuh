#pragma once

#include "bf16_tile.cuh"

#include <algorithm>
#include <cmath>

namespace cuda_engines::qwen_vision {

using B = __nv_bfloat16;
constexpr int HEADS = 16, DIM = 72, HIDDEN = HEADS * DIM;
constexpr int STRIDE = 80;  // K16 tensor cores need eight zeros per head.
constexpr int CHUNK = 512;

// The input patches, norm and packed heads never overlap in time. Likewise,
// the QKV projection is dead after packing, before scores and output go live.
// Reserve the last region for the larger of those two phases. The MLP and
// merger use norm and the immediately following space in their own phase.
struct Workspace {
    int pitch;
    size_t padded, attn_offset, scores_offset, count;

    explicit Workspace(int rows)
        : pitch((rows + 15) / 16 * 16),
          padded((rows + 63) / 64 * 64),  // merger reads 16 groups of four
          attn_offset(padded * (HIDDEN + 3 * HEADS * STRIDE)),
          scores_offset(attn_offset + padded * HIDDEN),
          count(scores_offset + std::max(2 * padded * HIDDEN,
                                        size_t(HEADS) * std::min(CHUNK, pitch) * pitch)) {}
};

__device__ inline void patch_coords(int patch, int cols, int& r, int& c) {
    r = patch / (4 * cols) * 2 + patch % 4 / 2;
    c = patch / 4 % cols * 2 + patch % 2;
}

// Compute 36 angles once per patch. Store directly in the head-major
// layout, including the padding consumed by the final MMA in each dot.
static __global__ void pack_rotary(const B* qkv, B* heads, int cols, int rows, int pitch) {
    const int patch = blockIdx.x, tid = threadIdx.x;
    __shared__ float sn[36], cs[36];
    if (tid < 36) {
        int r, c;
        patch_coords(patch, cols, r, c);
        float angle = (tid < 18 ? r : c) * powf(10000.f, -(tid % 18) / 18.f);
        sincosf(angle, &sn[tid], &cs[tid]);
    }
    __syncthreads();
    #pragma unroll
    for (int i = tid; i < 2 * HEADS * 40; i += 256) {
        int h = i / 40, d = i % 40;
        B* dst = heads + (size_t(h) * pitch + patch) * STRIDE;
        if (d >= 36) {
            *reinterpret_cast<uint32_t*>(dst + 2 * d) = 0;
        } else if (patch >= rows) {
            dst[d] = dst[d + 36] = __float2bfloat16(0.f);
        } else {
            const B* src = qkv + patch * 3 * HIDDEN + h * DIM;
            float a = src[d], b = src[d + 36];
            dst[d] = __float2bfloat16(a * cs[d] - b * sn[d]);
            // NVCC otherwise contracts b*cos instead of a*sin after the
            // angles move to shared memory, changing BF16 ties.
            dst[d + 36] = __float2bfloat16(__fmaf_rn(a, sn[d], __fmul_rn(b, cs[d])));
        }
    }
    if (tid < HEADS * 10) {
        int h = tid / 10, d = tid % 10 * 8;
        B* dst = heads + (size_t(2 * HEADS + h) * pitch + patch) * STRIDE + d;
        uint4 value{};
        if (patch < rows && d < DIM)
            value = *reinterpret_cast<const uint4*>(qkv + patch * 3 * HIDDEN + (2 * HEADS + h) * DIM + d);
        *reinterpret_cast<uint4*>(dst) = value;
    }
}

// One CTA stages 64 queries and 128 keys. Each warp owns a 32x32 tile.
// Eager attention rounds BOTH the dot and the scaled result to BF16.
static __global__ void scores_kernel(const B* heads, B* scores, int start, int pitch, int chunk) {
    constexpr int M = 64, N = 128;
    const int h = blockIdx.z, q = blockIdx.y * M, k = blockIdx.x * N;
    const B* base = heads + size_t(h) * pitch * STRIDE;
    const B* keys = base + size_t(HEADS) * pitch * STRIDE;
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int qm = warp / 4 * 32, kn = warp % 4 * 32;
    alignas(16) __shared__ B data[M + N][STRIDE + 8];
    #pragma unroll
    for (int i = tid; i < (M + N) * 10; i += 256) {
        int r = i / 10, c = i % 10 * 8;
        int row = r < M ? start + q + r : k + r - M;
        bf16_gemm::copy8(&data[r][c], (r < M ? base : keys) + (row < pitch ? row * STRIDE + c : 0),
                         row < pitch);
    }
    asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    float acc[2][4][4] = {};
    #pragma unroll
    for (int d = 0; d < STRIDE; d += 16) {
        uint32_t a[2][4], b[2][4];
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            bf16_gemm::matrix4(a[i], &data[qm + i * 16 + lane % 16][d + lane / 16 * 8]);
            bf16_gemm::matrix4(b[i], &data[M + kn + i * 16 + lane % 16][d + lane / 16 * 8]);
        }
        #pragma unroll
        for (int m = 0; m < 2; ++m) {
            #pragma unroll
            for (int n = 0; n < 4; ++n)
                bf16_gemm::mma(acc[m][n], a[m], b[n/2][n%2], b[n/2][n%2 + 2]);
        }
    }
    #pragma unroll
    for (int m = 0; m < 2; ++m) {
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            int row = q + qm + m * 16 + lane / 4 + r * 8;
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                int col = k + kn + n * 8 + lane % 4 * 2;
                if (start + row < pitch && col < pitch) {
                    auto c = acc[m][n] + r * 2;
                    B* p = scores + (size_t(h) * chunk + row) * pitch + col;
                    *reinterpret_cast<__nv_bfloat162*>(p) = __floats2bfloat162_rn(
                        float(__float2bfloat16(c[0])) * rsqrtf(72.f),
                        float(__float2bfloat16(c[1])) * rsqrtf(72.f));
                }
            }
        }
    }
}

// Up to 4096 patches, keep each lane's scores and then exponentials in
// registers. Larger custom pixel budgets use the same tree with rereads.
template<int Groups>
static __global__ void softmax_kernel(B* scores, int rows, int pitch, int chunk) {
    B* row = scores + (size_t(blockIdx.y) * chunk + blockIdx.x) * pitch;
    __shared__ float partial[128], maxima[4], total;
    const int tid = threadIdx.x;
    float vals[Groups ? Groups : 1], peak = -INFINITY;
    #pragma unroll
    for (int j = 0, k = tid; Groups ? j < Groups : k < rows; ++j, k += 128) {
        float x = k < rows ? float(row[k]) : -INFINITY;
        if constexpr (Groups) vals[j] = x;
        peak = fmaxf(peak, x);
    }
    #pragma unroll
    for (int i = 16; i; i >>= 1)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, i));
    if (tid % 32 == 0) maxima[tid / 32] = peak;
    __syncthreads();
    peak = fmaxf(fmaxf(maxima[0], maxima[1]), fmaxf(maxima[2], maxima[3]));
    float sum = 0;
    #pragma unroll
    for (int j = 0, k = tid; Groups ? j < Groups : k < rows; ++j, k += 128) {
        float e = expf((Groups ? vals[j] : float(row[k])) - peak);
        if constexpr (Groups) vals[j] = e;
        sum += e;
    }
    partial[tid] = sum;
    __syncthreads();
    if (tid < 32) {
        // Preserve the original 64, 32, 16, ... reduction order.
        sum = (partial[tid] + partial[tid + 64]) + (partial[tid + 32] + partial[tid + 96]);
        #pragma unroll
        for (int i = 16; i; i >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, i);
        if (!tid) total = sum;
    }
    __syncthreads();
    #pragma unroll
    for (int j = 0, k = tid; Groups ? j < Groups : k < pitch; ++j, k += 128) {
        if (k < pitch) {
            float e = Groups ? vals[j] : expf(float(row[k]) - peak);
            row[k] = __float2bfloat16(k < rows ? e / total : 0.f);
        }
    }
}

// Double-buffer P[64,32] and V[32,80]. Four warps each compute 32x40.
// K16 instructions remain in increasing key order for every output.
static __global__ void values_kernel(const B* scores, const B* values, B* out,
                                     int start, int rows, int pitch, int chunk) {
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, h = blockIdx.y;
    const int q = blockIdx.x * 64, wm = warp / 2 * 32, wn = warp % 2 * 40;
    scores += (size_t(h) * chunk + q) * pitch;
    values += size_t(h) * pitch * STRIDE;
    alignas(16) __shared__ B prob[2][64][40], val[2][32][STRIDE + 8];
    auto stage = [&](int base, int slot) {
        #pragma unroll
        for (int t = tid; t < 64 * 4; t += 128) {
            int m = t / 4, k = t % 4 * 8;
            bool ok = start + q + m < pitch && base + k < pitch;
            bf16_gemm::copy8(&prob[slot][m][k], scores + (ok ? m * pitch + base + k : 0), ok);
        }
        #pragma unroll
        for (int t = tid; t < 32 * 10; t += 128) {
            int k = t / 10, n = t % 10 * 8;
            bool ok = base + k < pitch;
            bf16_gemm::copy8(&val[slot][k][n], values + (ok ? (base + k) * STRIDE + n : 0), ok);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    stage(0, 0);
    float acc[2][5][4] = {};
    for (int base = 0, slot = 0; base < pitch; base += 32, slot ^= 1) {
        stage(base + 32, slot ^ 1);
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < 32; j += 16) {
            if (base + j >= pitch) break;
            uint32_t a[2][4], b[5][2];
            #pragma unroll
            for (int m = 0; m < 2; ++m)
                bf16_gemm::matrix4(a[m], &prob[slot][wm + m * 16 + lane % 16][j + lane / 16 * 8]);
            #pragma unroll
            for (int n = 0; n < 5; ++n) {
                auto p = &val[slot][j + lane % 16][wn + n * 8];
                auto addr = static_cast<unsigned>(__cvta_generic_to_shared(p));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                             : "=r"(b[n][0]), "=r"(b[n][1]) : "r"(addr));
            }
            #pragma unroll
            for (int m = 0; m < 2; ++m) {
                #pragma unroll
                for (int n = 0; n < 5; ++n)
                    bf16_gemm::mma(acc[m][n], a[m], b[n][0], b[n][1]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int m = 0; m < 2; ++m) {
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            int row = start + q + wm + m * 16 + lane / 4 + r * 8;
            #pragma unroll
            for (int n = 0; n < 5; ++n) {
                int col = wn + n * 8 + lane % 4 * 2;
                if (row < rows && col < DIM) {
                    auto c = acc[m][n] + r * 2;
                    auto p = out + row * HIDDEN + h * DIM + col;
                    *reinterpret_cast<__nv_bfloat162*>(p) = __floats2bfloat162_rn(c[0], c[1]);
                }
            }
        }
    }
}

static inline void launch(const B* qkv, B* heads, B* scores, B* out,
                             int cols, int rows, int pitch, cudaStream_t stream) {
    int chunk = std::min(CHUNK, pitch);
    pack_rotary<<<pitch, 256, 0, stream>>>(qkv, heads, cols, rows, pitch);
    const B* v = heads + size_t(2 * HEADS) * pitch * STRIDE;
    for (int start = 0; start < rows; start += chunk) {
        int q = std::min(chunk, pitch - start);
        dim3 grid((pitch + 127) / 128, (q + 63) / 64, HEADS);
        scores_kernel<<<grid, 256, 0, stream>>>(heads, scores, start, pitch, chunk);
        auto softmax = [&]<int Groups>() {
            softmax_kernel<Groups><<<dim3(q, HEADS), 128, 0, stream>>>(scores, rows, pitch, chunk);
        };
        if (rows <= 256) softmax.template operator()<2>();
        else if (rows <= 512) softmax.template operator()<4>();
        else if (rows <= 1024) softmax.template operator()<8>();
        else if (rows <= 2048) softmax.template operator()<16>();
        else if (rows <= 4096) softmax.template operator()<32>();
        else softmax.template operator()<0>();
        values_kernel<<<dim3(grid.y, HEADS), 128, 0, stream>>>(scores, v, out, start, rows, pitch, chunk);
    }
}

}  // namespace cuda_engines::qwen_vision
