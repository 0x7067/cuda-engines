#pragma once

#include "weights.hpp"
#include "../../common/bf16_tile.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <type_traits>

namespace inkling::bf16_gemm {

using B = __nv_bfloat16;

// Contiguous independent batches. The caller checks alignment and pitches.
struct Matrix {
    const B* x;
    const B* w;
    B* bf;
    float* fp;
    int rows, cols, inner, ldx, ldy;
};

struct Qkvr {
    const B* x;
    const B* w;
    B* y;
    const B* k_weight;
    const B* v_weight;
    B* k_out;
    B* v_out;
    int rows;
};

// The three streams share a weight bank but use different input matrices.
// Only the grid pads Q's partial tile. The packed row has exactly 8600
// columns. Global layers append the two dynamic convolution projections.
template<int Width>
struct Partition {
    static constexpr int H = InklingConfig::HIDDEN;
    static constexpr int Q = InklingConfig::Q_SIDE_DIM;
    static constexpr int V = InklingConfig::KV_DIM;
    static constexpr int N = InklingConfig::QKVR_DIM;
    static constexpr int D = 32;
    static constexpr int q = (Q + Width - 1) / Width;
    static constexpr int v = V / Width;
    static constexpr int d = (D + Width - 1) / Width;
    static_assert(V % Width == 0 && N == Q + 2 * V);

    static constexpr int blocks(bool dynamic) { return q + 2 * v + (dynamic ? 2 * d : 0); }

    __device__ static __forceinline__ Matrix get(Qkvr p, int tile) {
        if (tile >= q + 2 * v) {
            const int dyn = tile - q - 2 * v;
            const int col = dyn % d * Width;
            const bool is_v = dyn >= d;
            return {p.x + (is_v ? 2 : 1) * p.rows * H,
                    (is_v ? p.v_weight : p.k_weight) + col * H,
                    (is_v ? p.v_out : p.k_out) + col, nullptr, p.rows, D - col, H, H, D};
        }
        const int stream = (tile >= q) + (tile >= q + v);
        const int col = tile * Width - (tile >= q ? q * Width - Q : 0);
        return {p.x + stream * p.rows * H, p.w + col * H, p.y + col, nullptr,
                p.rows, (tile < q ? Q : N) - col, H, H, N};
    }
};

using cuda_engines::bf16_gemm::matrix4;
using cuda_engines::bf16_gemm::mma;

template<int WM, int WN>
__device__ __forceinline__ void store(Matrix p, const float (&c)[WM/16][WN/8][4], int m, int n) {
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int i = 0; i < WM/16; ++i) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int row = m + 16*i + 8*h + (lane >> 2);
            #pragma unroll
            for (int j = 0; j < WN/8; ++j) {
                const int col = n + 8*j + (lane & 3)*2;
                if (row >= p.rows || col >= p.cols) continue;
                const size_t off = (size_t(blockIdx.z)*p.rows + row)*p.ldy + col;
                const float a = c[i][j][2*h], b = c[i][j][2*h+1];
                if (p.bf) *reinterpret_cast<__nv_bfloat162*>(p.bf + off) = __floats2bfloat162_rn(a, b);
                if (p.fp) *reinterpret_cast<float2*>(p.fp + off) = make_float2(a, b);
            }
        }
    }
}

// Relative bias is [24*T, 16] x [1024, 16]. The operands fit directly in
// registers. Keep the second zero MMA from the original padded 32-wide tile.
static __global__ void relative(Matrix p) {
    const int lane = threadIdx.x & 31;
    const int m = blockIdx.y * 16, n = (blockIdx.x * 4 + threadIdx.x / 32) * 32;
    const int k = (lane & 3) * 2;
    uint32_t a[4];
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        int row = m + h * 8 + (lane >> 2);
        const B* x = p.x + (row < p.rows ? row * 16 : 0) + k;
        a[h] = *reinterpret_cast<const uint32_t*>(x);
        a[h+2] = *reinterpret_cast<const uint32_t*>(x + 8);
    }
    float c[1][4][4] = {};
    const uint32_t zeros[4] = {};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const B* w = p.w + (n + j * 8 + (lane >> 2)) * 16 + k;
        mma(c[0][j], a, *reinterpret_cast<const uint32_t*>(w),
            *reinterpret_cast<const uint32_t*>(w + 8));
        mma(c[0][j], zeros, 0, 0);
    }
    store<16, 32>(p, c, m, n);
}

// Each block computes BM x BN with warp tiles WM x WN. For wide tiles
// group all rows of a weight column together to favor reuse in L2.
template<int BM, int BN, int BK, int WM, int WN, int Stages, int Threads,
         int FixedK, int FixedN, bool RowsFirst, class Projection>
__global__ void staged(Projection input) {
    const int m = (RowsFirst ? blockIdx.x : blockIdx.y) * BM;
    const int col_tile = RowsFirst ? blockIdx.y : blockIdx.x;
    int n = col_tile * BN;
    Matrix p;
    if constexpr (std::is_same_v<Projection, Qkvr>) {
        p = Partition<BN>::get(input, col_tile);
        n = 0;
    } else if constexpr (FixedK > 0) {
        p = {input.x, input.w, input.bf, nullptr, input.rows, FixedN, FixedK, FixedK, FixedN};
    } else {
        p = input;
    }
    auto output = [&](const auto& c, int row, int col) { store<WM, WN>(p, c, row, col); };
    cuda_engines::bf16_gemm::tile<BM, BN, BK, WM, WN, Stages, Threads>(p, m, n, output);
}

template<int BM, int BN, int BK, int WM, int WN, int Stages,
         int FixedK = 0, int FixedN = 0, int Threads = BM/WM * (BN/WN) * 32, class Projection>
inline void run(Projection p, int batches, cudaStream_t stream) {
    constexpr bool rows_first = BM >= 64;
    const int mm = (p.rows + BM - 1) / BM;
    int nn;
    if constexpr (std::is_same_v<Projection, Qkvr>)
        nn = Partition<BN>::blocks(p.k_weight != nullptr);
    else
        nn = (p.cols + BN - 1) / BN;
    const dim3 grid(rows_first ? mm : nn, rows_first ? nn : mm, batches);
    staged<BM, BN, BK, WM, WN, Stages, Threads, FixedK, FixedN, rows_first>
        <<<grid, Threads, 0, stream>>>(p);
}

template<int K, int N, class Projection>
inline void attention(Projection p, cudaStream_t stream) {
    // WO has fewer columns and needs smaller tiles for longer.
    constexpr int small = N == InklingConfig::HIDDEN ? 192 : 64;
    if (p.rows <= small)
        run<64, 64, 64, 32, 16, 2, K, N>(p, 1, stream);
    else if (N == InklingConfig::HIDDEN ? p.rows <= 384 : (p.rows > 128 && p.rows <= 192))
        run<96, 128, 32, 32, 32, 2, K, N>(p, 1, stream);
    else
        run<128, 128, 32, 32, 32, 2, K, N>(p, 1, stream);
}

// Measured text shapes only. Leave arbitrary pitches and tail K on the
// general implementation. The vision encoder dispatches its own matrices.
inline bool project(Matrix p, int batches, cudaStream_t stream) {
    using C = InklingConfig;
    if (p.ldx != p.inner || p.ldy != p.cols) return false;
    const auto bases = reinterpret_cast<uintptr_t>(p.x) | reinterpret_cast<uintptr_t>(p.w) |
                       reinterpret_cast<uintptr_t>(p.bf) | reinterpret_cast<uintptr_t>(p.fp);
    if (bases & 15u) return false;
    if (p.inner == C::D_REL && p.cols == C::REL_EXTENT && batches == 1) {
        static_assert(C::D_REL == 16 && C::REL_EXTENT % 128 == 0);
        relative<<<dim3(p.cols / 128, (p.rows + 15) / 16), 128, 0, stream>>>(p);
    } else if (p.inner == C::HIDDEN && p.cols == C::QKVR_DIM && !p.fp && batches == 1) {
        attention<C::HIDDEN, C::QKVR_DIM>(p, stream);
    } else if (p.inner == C::Q_DIM && p.cols == C::HIDDEN && !p.fp && batches == 1) {
        attention<C::Q_DIM, C::HIDDEN>(p, stream);
    } else if ((p.inner == 2*C::HIDDEN && p.cols == C::GATE_RANK) ||
               (p.inner == C::HIDDEN && p.cols == C::NUM_EXPERTS)) {
        // On a small controller/router grid, use one compute warp and
        // three extra loader warps. 12288 outputs give 96 of these CTAs.
        if (size_t(batches)*p.rows*p.cols <= 12288)
            run<16, 8, 128, 16, 8, 4, 0, 0, 128>(p, batches, stream);
        else
            run<32, 32, 64, 16, 16, 4>(p, batches, stream);
    } else if (p.inner == C::GATE_RANK && p.cols == 2*C::HIDDEN) {
        run<64, 64, 64, 32, 16, 2>(p, batches, stream);
    } else {
        return false;
    }
    return true;
}

}  // namespace inkling::bf16_gemm
