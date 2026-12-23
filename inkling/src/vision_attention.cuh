#pragma once

#include "vision.hpp"
#include "../../common/bf16_tile.cuh"

#include <cmath>

namespace inkling::vision_attention {

// Each warp keeps 16 queries resident. Keep the original 32-key tile,
// K=16 MMA order and FP32 online softmax to preserve exact BF16 outputs.
constexpr int ATTN_THREADS = 128;
constexpr int ATTN_ROWS = ATTN_THREADS / 32 * 16;
static __global__ void __launch_bounds__(ATTN_THREADS, 4) vision_bidir_attn_kernel(
    const __nv_bfloat16* __restrict__ Q,  // [S, 16, 64]
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    __nv_bfloat16* __restrict__ O,
    int S) {
    using cuda_engines::bf16_gemm::copy8;
    using cuda_engines::bf16_gemm::matrix4;
    using cuda_engines::bf16_gemm::mma;
    constexpr int D = VisionConfig::HIDDEN, HD = VisionConfig::HEAD_DIM;
    static_assert(HD == 64 && D == HD * VisionConfig::NUM_HEADS);
    constexpr float SCALE = 0.125f;
    const int q0 = blockIdx.x * ATTN_ROWS, head = blockIdx.y;
    const int tid = threadIdx.x, lane = tid & 31;
    const int m0 = (tid >> 5) * 16, gid = lane >> 2, tp = lane & 3;

    // Stage row-major K and V in alternate buffers. Each lane moves
    // 8 BF16 elements per copy and zero-fills short tiles.
    alignas(16) __shared__ __nv_bfloat16 sm[2][2][32 * 64];
    // Rotate 16-byte groups so the eight rows of each ldmatrix use distinct banks.
    auto offset = [](int r, int d) { return r * 64 + (d ^ ((r & 7) * 8)); };
    auto stage = [&](int k0, int slot) __attribute__((always_inline)) {
        #pragma unroll
        for (int i = 0; i < 32 * 8; i += ATTN_THREADS) {
            const int r = (i + tid) >> 3, d = (tid & 7) * 8;
            const bool valid = k0 + r < S;
            const size_t src = size_t(valid ? k0 + r : 0) * D + head * HD + d;
            copy8(sm[slot][0] + offset(r, d), K + src, valid);
            copy8(sm[slot][1] + offset(r, d), V + src, valid);
        }
    };
    stage(0, 0);

    // Load the MMA fragments once. Invalid queries reuse the last row
    // and participate in all warp operations, but never store a result.
    uint32_t qa[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int row = min(q0 + m0 + gid + (i & 1) * 8, S - 1);
        const auto* q = Q + size_t(row) * D + head * HD + tp * 2 + (i / 2) * 8;
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) qa[kt][i] = *reinterpret_cast<const uint32_t*>(q + kt * 16);
    }

    float o_acc[8][4] = {};
    float m_row0 = -INFINITY, m_row1 = -INFINITY;
    float l_row0 = 0.0f, l_row1 = 0.0f;
    for (int k0 = 0; k0 < S; k0 += 32) {
        const int slot = (k0 >> 5) & 1;
        // Wait for this tile and for every warp to finish reading the
        // previous one before reusing its slot for the next async copy.
        asm volatile("cp.async.wait_all;" ::: "memory");
        __syncthreads();
        if (k0 + 32 < S) stage(k0 + 32, slot ^ 1);
        float sc[4][4] = {};
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            #pragma unroll
            for (int g = 0; g < 2; ++g) {
                uint32_t b[4];
                const int i = offset(16 * g + (lane & 15), 16 * kt + (lane >> 4) * 8);
                matrix4(b, sm[slot][0] + i);
                mma(sc[2 * g], qa[kt], b[0], b[2]);
                mma(sc[2 * g + 1], qa[kt], b[1], b[3]);
            }
        }

        uint32_t p_lo[4], p_hi[4];
        // Specialize the common full tile so only the last tile masks keys.
        auto softmax = [&](bool partial) __attribute__((always_inline)) {
            float rm0 = -INFINITY, rm1 = -INFINITY;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int c0 = k0 + nt * 8 + tp * 2;
                int c1 = c0 + 1;
                sc[nt][0] = (!partial || c0 < S) ? (sc[nt][0] * SCALE) : -INFINITY;
                sc[nt][1] = (!partial || c1 < S) ? (sc[nt][1] * SCALE) : -INFINITY;
                sc[nt][2] = (!partial || c0 < S) ? (sc[nt][2] * SCALE) : -INFINITY;
                sc[nt][3] = (!partial || c1 < S) ? (sc[nt][3] * SCALE) : -INFINITY;
                rm0 = fmaxf(rm0, fmaxf(sc[nt][0], sc[nt][1]));
                rm1 = fmaxf(rm1, fmaxf(sc[nt][2], sc[nt][3]));
            }
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 1));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 2));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 1));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 2));

            float m_new0 = fmaxf(m_row0, rm0);
            float m_new1 = fmaxf(m_row1, rm1);
            // If both maxima stay fixed for every row, alpha is exactly 1.
            float alpha0 = 1.0f, alpha1 = 1.0f;
            if (__any_sync(0xffffffffu, m_new0 != m_row0 || m_new1 != m_row1 ||
                           !isfinite(m_row0) || !isfinite(m_row1))) {
                alpha0 = (m_row0 == -INFINITY) ? 0.0f : expf(m_row0 - m_new0);
                alpha1 = (m_row1 == -INFINITY) ? 0.0f : expf(m_row1 - m_new1);
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    o_acc[nt][0] *= alpha0;
                    o_acc[nt][1] *= alpha0;
                    o_acc[nt][2] *= alpha1;
                    o_acc[nt][3] *= alpha1;
                }
            }

            float rs0 = 0.0f, rs1 = 0.0f;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int c0 = k0 + nt * 8 + tp * 2;
                int c1 = c0 + 1;
                float p00 = (!partial || c0 < S) ? expf(sc[nt][0] - m_new0) : 0.0f;
                float p01 = (!partial || c1 < S) ? expf(sc[nt][1] - m_new0) : 0.0f;
                float p10 = (!partial || c0 < S) ? expf(sc[nt][2] - m_new1) : 0.0f;
                float p11 = (!partial || c1 < S) ? expf(sc[nt][3] - m_new1) : 0.0f;
                rs0 += p00 + p01;
                rs1 += p10 + p11;
                __nv_bfloat162 b0 = __floats2bfloat162_rn(p00, p01);
                __nv_bfloat162 b1 = __floats2bfloat162_rn(p10, p11);
                uint32_t u0 = *reinterpret_cast<const uint32_t*>(&b0);
                uint32_t u1 = *reinterpret_cast<const uint32_t*>(&b1);
                if (nt == 0) { p_lo[0] = u0; p_lo[1] = u1; }
                else if (nt == 1) { p_lo[2] = u0; p_lo[3] = u1; }
                else if (nt == 2) { p_hi[0] = u0; p_hi[1] = u1; }
                else { p_hi[2] = u0; p_hi[3] = u1; }
            }
            rs0 += __shfl_xor_sync(0xFFFFFFFFu, rs0, 1);
            rs0 += __shfl_xor_sync(0xFFFFFFFFu, rs0, 2);
            rs1 += __shfl_xor_sync(0xFFFFFFFFu, rs1, 1);
            rs1 += __shfl_xor_sync(0xFFFFFFFFu, rs1, 2);
            l_row0 = l_row0 * alpha0 + rs0;
            l_row1 = l_row1 * alpha1 + rs1;
            m_row0 = m_new0;
            m_row1 = m_new1;
        };
        if (k0 + 32 <= S) softmax(false);
        else softmax(true);

        // ldmatrix transposes the four 8x8 V fragments as it reads them.
        // The first pair covers keys 0..15 and the second covers 16..31.
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            uint32_t b[4];
            const auto addr = static_cast<unsigned>(__cvta_generic_to_shared(
                sm[slot][1] + offset(lane, nt * 8)));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(addr));
            mma(o_acc[nt], p_lo, b[0], b[1]);
            mma(o_acc[nt], p_hi, b[2], b[3]);
        }
    }

    const float inv_l0 = (l_row0 > 0.0f) ? (1.0f / l_row0) : 0.0f;
    const float inv_l1 = (l_row1 > 0.0f) ? (1.0f / l_row1) : 0.0f;
    const int r0 = q0 + m0 + gid;
    const int r1 = r0 + 8;
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        int d0 = nt * 8 + tp * 2;
        if (r0 < S) {
            __nv_bfloat162 p0 = __floats2bfloat162_rn(o_acc[nt][0] * inv_l0, o_acc[nt][1] * inv_l0);
            *reinterpret_cast<uint32_t*>(O + static_cast<size_t>(r0) * D + head * HD + d0) =
                *reinterpret_cast<const uint32_t*>(&p0);
        }
        if (r1 < S) {
            __nv_bfloat162 p1 = __floats2bfloat162_rn(o_acc[nt][2] * inv_l1, o_acc[nt][3] * inv_l1);
            *reinterpret_cast<uint32_t*>(O + static_cast<size_t>(r1) * D + head * HD + d0) =
                *reinterpret_cast<const uint32_t*>(&p1);
        }
    }
}

static inline void launch(const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                          __nv_bfloat16* out, int rows, cudaStream_t stream) {
    const dim3 grid((rows + ATTN_ROWS - 1) / ATTN_ROWS, VisionConfig::NUM_HEADS);
    vision_bidir_attn_kernel<<<grid, ATTN_THREADS, 0, stream>>>(q, k, v, out, rows);
}

}  // namespace inkling::vision_attention
