#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace qwen_vision {
using BF = __nv_bfloat16;

__device__ __forceinline__ void mma_m16n8k16_bf16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// SM86 SMEM-tiled BF16 Tensor Core GEMM with fused bias:
// BM=64, BN=64, BK=32, 4 warps (128 threads, each warp computes 32x32).
// Handles arbitrary N/K multiples of 16 (including INTER=4304) and arbitrary M.
__global__ void __launch_bounds__(128, 4) vision_linear(
    const BF* __restrict__ x, const BF* __restrict__ weight,
    const BF* __restrict__ bias, BF* __restrict__ out,
    int rows, int cols, int inner) {
    const int row0 = blockIdx.y * 64;
    const int col0 = blockIdx.x * 64;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tp = lane & 3;
    const int wm = (warp >> 1) * 32;  // 0 or 32
    const int wn = (warp & 1) * 32;   // 0 or 32

    alignas(16) __shared__ BF s_A[64][40];
    alignas(16) __shared__ BF s_B[64][40];

    float acc[2][4][4] = {};
    for (int k0 = 0; k0 < inner; k0 += 32) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            int idx = tid + i * 128;
            int r = idx >> 2;        // 0..63
            int c8 = (idx & 3) * 8;  // 0, 8, 16, 24
            int gr = row0 + r;
            int gc = col0 + r;
            int gk = k0 + c8;
            uint4 va = (gr < rows && gk < inner)
                ? *reinterpret_cast<const uint4*>(x + static_cast<int64_t>(gr) * inner + gk)
                : make_uint4(0u, 0u, 0u, 0u);
            uint4 vb = (gc < cols && gk < inner)
                ? *reinterpret_cast<const uint4*>(weight + static_cast<int64_t>(gc) * inner + gk)
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&s_A[r][c8]) = va;
            *reinterpret_cast<uint4*>(&s_B[r][c8]) = vb;
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int kk = ks * 16;
            uint32_t a[2][4];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                int mr = wm + mt * 16;
                a[mt][0] = *reinterpret_cast<const uint32_t*>(&s_A[mr + gid][kk + tp * 2]);
                a[mt][1] = *reinterpret_cast<const uint32_t*>(&s_A[mr + gid + 8][kk + tp * 2]);
                a[mt][2] = *reinterpret_cast<const uint32_t*>(&s_A[mr + gid][kk + 8 + tp * 2]);
                a[mt][3] = *reinterpret_cast<const uint32_t*>(&s_A[mr + gid + 8][kk + 8 + tp * 2]);
            }
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int nr = wn + nt * 8 + gid;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_B[nr][kk + tp * 2]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_B[nr][kk + 8 + tp * 2]);
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    mma_m16n8k16_bf16_f32(acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3],
                                          a[mt][0], a[mt][1], a[mt][2], a[mt][3], b0, b1);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        int c0 = col0 + wn + nt * 8 + tp * 2;
        if (c0 >= cols) continue;
        float b0 = float(bias[c0]);
        float b1 = float(bias[c0 + 1]);
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            int r0 = row0 + wm + mt * 16 + gid;
            int r1 = r0 + 8;
            if (r0 < rows) {
                __nv_bfloat162 p0 = __floats2bfloat162_rn(acc[mt][nt][0] + b0, acc[mt][nt][1] + b1);
                *reinterpret_cast<uint32_t*>(out + static_cast<int64_t>(r0) * cols + c0) =
                    *reinterpret_cast<const uint32_t*>(&p0);
            }
            if (r1 < rows) {
                __nv_bfloat162 p1 = __floats2bfloat162_rn(acc[mt][nt][2] + b0, acc[mt][nt][3] + b1);
                *reinterpret_cast<uint32_t*>(out + static_cast<int64_t>(r1) * cols + c0) =
                    *reinterpret_cast<const uint32_t*>(&p1);
            }
        }
    }
}

}  // namespace qwen_vision
