#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace cuda_engines::bf16_gemm {
using B = __nv_bfloat16;

__device__ __forceinline__ void copy8(B* dst, const B* src, bool valid) {
    const auto addr = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :: "r"(addr), "l"(src), "r"(valid ? 16 : 0) : "memory");
}

__device__ __forceinline__ void matrix4(uint32_t (&reg)[4], const B* p) {
    const auto addr = static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(reg[0]), "=r"(reg[1]), "=r"(reg[2]), "=r"(reg[3]) : "r"(addr));
}

__device__ __forceinline__ void mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}


// The caller supplies the matrix view and stores the accumulator fragments.
// A checked final BK tile is zero padded, including the second K16 MMA.
template<int BM, int BN, int BK, int WM, int WN, int Stages, int Threads,
         bool CheckK = false, bool Xor = false, class Matrix, class Store>
__device__ __forceinline__ void tile(Matrix p, int m, int n, Store store) {
    constexpr int stride = Xor ? BK : BK + 8, columns = BK / 8;
    constexpr int compute = (BM/WM) * (BN/WN) * 32;
    static_assert(BM % WM == 0 && BN % WN == 0 && BK % 16 == 0 && Threads % columns == 0);
    static_assert(WM % 16 == 0 && (WN == 8 || WN % 16 == 0) && Stages >= 2 && Stages <= 8);
    static_assert(Threads >= compute && Threads % 32 == 0);
    static_assert(Stages * (BM + BN) * stride * sizeof(B) <= 48 * 1024);
    static_assert((BM*columns + Threads-1)/Threads + (BN*columns + Threads-1)/Threads <= 16);

    alignas(16) __shared__ B sa[Stages][BM*stride], sb[Stages][BN*stride];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    static_assert(!Xor || (BK == 32 || BK == 64));
    static_assert(!CheckK || BK == 32);
    auto address = [](int r, int c) {
        if constexpr (Xor)
            c ^= (BK == 32 ? ((r >> 1) & 3) : (r & 7)) * 8;
        return r * stride + c;
    };
    const int wm = warp / (BN/WN) * WM, wn = warp % (BN/WN) * WN;
    const B* x = p.x + (size_t(blockIdx.z)*p.rows + m)*p.ldx;
    const B* w = p.w + (size_t(blockIdx.z)*p.cols + n)*p.inner;
    auto stage = [&](int tile, int slot) __attribute__((always_inline)) {
        const int c = tid % columns * 8;
        const int k = tile*BK + c;
        const bool present = !CheckK || k < p.inner;
        const int src_offset = present ? k : 0;
        #pragma unroll
        for (int base = 0; base < BM * columns; base += Threads) {
            const int r = (tid + base) / columns;
            if (r < BM) {
                const bool valid = m + r < p.rows;
                copy8(sa[slot] + address(r, c), x + (valid ? r*p.ldx : 0) + src_offset, valid && present);
            }
        }
        #pragma unroll
        for (int base = 0; base < BN * columns; base += Threads) {
            const int r = (tid + base) / columns;
            if (r < BN) {
                const bool valid = n + r < p.cols;
                copy8(sb[slot] + address(r, c), w + (valid ? r*p.inner : 0) + src_offset, valid && present);
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    const int tiles = CheckK ? (p.inner + BK-1) / BK : p.inner / BK;
    int slot = 0, next = Stages - 1;
    #pragma unroll
    for (int j = 0; j < Stages - 1; ++j) if (j < tiles) stage(j, j);
    float c[WM/16][WN/8][4] = {};
    #pragma unroll 1
    for (int tile = 0; tile < tiles; ++tile) {
        // Wait for this tile. Drain the tail once fewer groups are pending.
        // The same barrier retires all readers of the slot being refilled.
        if constexpr (Stages == 2)
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        else if (tile + Stages - 2 < tiles)
            asm volatile("cp.async.wait_group %0;" :: "n"(Stages - 2) : "memory");
        else
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (tile + Stages - 1 < tiles) stage(tile + Stages - 1, next);
        if (tid < compute) {
            #pragma unroll
            for (int kk = 0; kk < BK; kk += 16) {
                const int index = address(lane & 15, (lane >> 4)*8 + kk);
                uint32_t a[WM/16][4];
                #pragma unroll
                for (int i = 0; i < WM/16; ++i)
                    matrix4(a[i], sa[slot] + (wm + i*16)*stride + index);
                if constexpr (WN == 8) {
                    uint32_t b[2];
                    int at = address(lane & 7, ((lane >> 3) & 1)*8 + kk);
                    auto addr = static_cast<unsigned>(__cvta_generic_to_shared(
                        sb[slot] + wn*stride + at));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                                 : "=r"(b[0]), "=r"(b[1]) : "r"(addr));
                    #pragma unroll
                    for (int i = 0; i < WM/16; ++i) mma(c[i][0], a[i], b[0], b[1]);
                } else {
                    #pragma unroll
                    for (int j = 0; j < WN/16; ++j) {
                        uint32_t b[4];
                        matrix4(b, sb[slot] + (wn + j*16)*stride + index);
                        #pragma unroll
                        for (int i = 0; i < WM/16; ++i) {
                            mma(c[i][2*j], a[i], b[0], b[2]);
                            mma(c[i][2*j+1], a[i], b[1], b[3]);
                        }
                    }
                }
            }
        }
        next = slot;
        if (++slot == Stages) slot = 0;
    }
    if (tid < compute) store(c, m + wm, n + wn);
}

}  // namespace cuda_engines::bf16_gemm
