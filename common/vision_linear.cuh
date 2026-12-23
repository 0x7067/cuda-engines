#pragma once

#include "bf16_tile.cuh"

#include <cmath>

namespace cuda_engines::vision {

using B = __nv_bfloat16;

struct Projection {
    const B* x;
    const B* w;
    const B* bias;
    B* y;
    int rows, cols, inner, ldx;
};

// The first MLP projection has different rounding and activation rules.
// The merger retains its own exact GELU as a separate stage.
template<bool Qwen>
__device__ __forceinline__ B mlp_gelu(float acc, float bias) {
    if constexpr (Qwen) {
        const float v = float(__float2bfloat16_rn(acc + bias));
        const float g = tanhf(0.7978845608f * (v + 0.044715f * v * v * v));
        return __float2bfloat16_rn(0.5f * v * (1.f + g));
    } else {
        const float v = float(__float2bfloat16_rn(acc)) + bias;
        return __float2bfloat16_rn(0.5f * v * (1.f + erff(v * 0.7071067811865475244f)));
    }
}

template<bool Qwen, int BM, int BN, int WN, bool Gelu>
__global__ void project(Projection p) {
    constexpr int WM = 32, threads = BM/WM * (BN/WN) * 32;
    const int m = blockIdx.x * BM, n = blockIdx.y * BN;
    // In Qwen the FP32 accumulator takes the bias directly. Inkling
    // instead rounds before the bias of the V or MLP projection.
    auto output = [&](const auto& c, int row0, int col0) {
        const int lane = threadIdx.x & 31;
        #pragma unroll
        for (int j = 0; j < WN/8; ++j) {
            const int col = col0 + 8*j + 2*(lane & 3);
            if (col >= p.cols) continue;
            float2 bias = {};
            if (Qwen || Gelu || p.bias)
                bias = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p.bias + col));
            #pragma unroll
            for (int i = 0; i < WM/16; ++i) {
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int row = row0 + i*16 + 8*h + (lane >> 2);
                    if (row >= p.rows) continue;
                    float a = c[i][j][2*h], b = c[i][j][2*h+1];
                    __nv_bfloat162 y;
                    if constexpr (Gelu) {
                        y.x = mlp_gelu<Qwen>(a, bias.x);
                        y.y = mlp_gelu<Qwen>(b, bias.y);
                    } else if constexpr (Qwen) {
                        y = __floats2bfloat162_rn(a + bias.x, b + bias.y);
                    } else {
                        y = __floats2bfloat162_rn(a, b);
                        if (p.bias) {
                            const auto v = __bfloat1622float2(y);
                            y = __floats2bfloat162_rn(v.x + bias.x, v.y + bias.y);
                        }
                    }
                    *reinterpret_cast<__nv_bfloat162*>(p.y + size_t(row)*p.cols + col) = y;
                }
            }
        }
    };
    // Three stages with K=32. Wide blocks use the XOR layout to fit
    // all three stages within the 48 KiB shared-memory limit.
    bf16_gemm::tile<BM, BN, 32, WM, WN, 3, threads, true, BN == 128>(p, m, n, output);
}

template<bool Qwen, int BM, int BN, int WN, bool Gelu>
inline void run(Projection p, cudaStream_t stream) {
    constexpr int WM = 32, threads = BM/WM * (BN/WN) * 32;
    const int mm = (p.rows + BM - 1)/BM, nn = (p.cols + BN - 1)/BN;
    project<Qwen, BM, BN, WN, Gelu><<<dim3(mm, nn), threads, 0, stream>>>(p);
}

// Both encoders use dense N and K multiples of 16. Input rows are 16-byte
// aligned. The bias and output are BF16 pairs. Inkling keeps GEMV for M<=8.
template<bool Qwen>
inline void linear(const B* x, const B* w, const B* bias, B* y,
                   int rows, int cols, int inner, cudaStream_t stream, bool gelu = false) {
    const Projection p{x, w, bias, y, rows, cols, inner, inner};
    // Expose more CTAs for small images, then favor wider per-warp output
    // tiles once there are enough independent blocks to keep the SMs busy.
    const int blocks = ((rows + 127) / 128) * ((cols + 127) / 128);
    if (gelu) {
        if (blocks < 48) return run<Qwen, 64, 64, 16, true>(p, stream);
        return run<Qwen, 128, 128, 64, true>(p, stream);
    }
    if (blocks < 48)
        return run<Qwen, 64, 64, 16, false>(p, stream);
    if constexpr (Qwen) {
        if (cols <= 3456 && blocks < 384)
            return run<true, 96, 128, 32, false>(p, stream);
    }
    run<Qwen, 128, 128, 64, false>(p, stream);
}

}  // namespace cuda_engines::vision
