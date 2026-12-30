// nemo-trunk-tc.cuh - SM86 coalesced-load cp.async INT8 Tensor Core trunk kernels (M=1..16)
// for R4 (all 6 modes) and Q8_0 matrices, plus fused 6-way R4 GDP input with BF16 decay/beta.
// Included inside namespace ncx::iqtrunk from ncx_iq_trunk.cuh.
//
// Invariants:
// - Every warp cooperatively prefetches 16 weight rows x 1 superblock into double-buffered smem
//   via cp.async.cg (128B coalesced cache-line loads) while reading L1-resident xq via __ldg.
// - (WR, WK) depends ONLY on (N, K), never on M, so every row m in M=1..16 executes the exact same
//   mma.sync.m16n8k32 / m16n8k16 instructions and K-reduction order as serial M=1 (100% bit-exact!).
// - Zero register spills on SM86.
#pragma once

__device__ __forceinline__ void tc_mma_s8_m16n8k32(
    int (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)c; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void tc_mma_s8_m16n8k16(
    int (&c)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a0), "r"(a1), "r"(b0));
#else
    (void)c; (void)a0; (void)a1; (void)b0;
#endif
}

__device__ __forceinline__ void tc_mma_bf16_m16n8k16(
    float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)c; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void tc_cp_async_16(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    unsigned smem_addr = static_cast<unsigned>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_src));
#else
    *reinterpret_cast<uint4*>(smem_dst) = __ldg(reinterpret_cast<const uint4*>(gmem_src));
#endif
}

__device__ __forceinline__ void tc_cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n");
#endif
}

template <int N>
__device__ __forceinline__ void tc_cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
}

template <int CODE>
__device__ __forceinline__ void tc_load_16rows_sb_async(
    const uint8_t* __restrict__ raw, size_t row_bytes, size_t sb_off,
    int row_base, int N, int lane, uint8_t* sw) {
    constexpr int SBB = (CODE == DC_Q8_0) ? 272 : 144;
    if constexpr (CODE != DC_Q8_0) {
        if (lane < 16) {
            const int r = row_base + lane;
            if (r < N) tc_cp_async_16(sw + lane * SBB, raw + (size_t)r * row_bytes + sb_off);
        }
        const int r_in4 = lane >> 3, c16 = lane & 7;
        #pragma unroll
        for (int r4 = 0; r4 < 16; r4 += 4) {
            const int r = row_base + r4 + r_in4;
            if (r < N) tc_cp_async_16(sw + (r4 + r_in4) * SBB + 16 + c16 * 16,
                                      raw + (size_t)r * row_bytes + sb_off + 16 + c16 * 16);
        }
    } else {
        const int r_in2 = lane >> 4, c16 = lane & 15;
        #pragma unroll
        for (int r2 = 0; r2 < 16; r2 += 2) {
            const int r = row_base + r2 + r_in2;
            if (r < N) tc_cp_async_16(sw + (r2 + r_in2) * SBB + c16 * 16,
                                      raw + (size_t)r * row_bytes + sb_off + c16 * 16);
        }
        if (lane < 16) {
            const int r = row_base + lane;
            if (r < N) tc_cp_async_16(sw + lane * SBB + 256, raw + (size_t)r * row_bytes + sb_off + 256);
        }
    }
    tc_cp_async_commit();
}

// Compute 16 weight rows x (8*NT) activation rows for 1 superblock (256 elems), reading
// L1-resident xq and xd directly via __ldg (zero shared memory spent on activations!).
template <int CODE, int NT, bool Broadcast = false>
__device__ __forceinline__ void tc_mma_sb_ldg(
    const uint8_t* sw, int g, int tig,
    const int8_t* __restrict__ xq, const float2* __restrict__ xd,
    int M, int K, int nb32, int sbi,
    float (&acc)[NT][4]) {
    constexpr int SBB = (CODE == DC_Q8_0) ? 272 : 144;
    constexpr bool IS_R4_32 = (CODE == DC_R4_IQ3S_32 || CODE == DC_R4_IQ3XXS_32 ||
                               CODE == DC_R4_IQ2_32 || CODE == DC_R4_IQ1_32);
    constexpr bool IS_R4_16 = (CODE == DC_R4_IQ2_16 || CODE == DC_R4_IQ1_16);
    const uint8_t* sbA = sw + g * SBB;
    const uint8_t* sbB = sw + (g + 8) * SBB;
    const int k_base = sbi * 256;
    const int d_base = sbi * 8;

    // For a single GDP tile, group g owns the two scales for subblock g.
    // The eight subblocks share those registers across the warp.
    float x0 = 0.f, x1 = 0.f;
    if constexpr (Broadcast) {
        static_assert(NT == 1 && (IS_R4_32 || IS_R4_16));
        const int m = 2 * tig;
        if (m < M) x0 = __ldg(&xd[(size_t)m * nb32 + d_base + g].x);
        if (m + 1 < M) x1 = __ldg(&xd[(size_t)(m + 1) * nb32 + d_base + g].x);
    }
    auto scales = [&](int nt, int ib) {
        if constexpr (Broadcast) {
            const int src = 4 * ib + tig;
            return make_float2(__shfl_sync(0xffffffffu, x0, src), __shfl_sync(0xffffffffu, x1, src));
        } else {
            const int m = nt * 8 + 2 * tig;
            return make_float2(m < M ? __ldg(&xd[(size_t)m * nb32 + d_base + ib].x) : 0.f,
                               m + 1 < M ? __ldg(&xd[(size_t)(m + 1) * nb32 + d_base + ib].x) : 0.f);
        }
    };
    if constexpr (IS_R4_32) {
        const float dA = *reinterpret_cast<const float*>(sbA);
        const float dB = *reinterpret_cast<const float*>(sbB);
        const uint32_t scA0 = *reinterpret_cast<const uint32_t*>(sbA + 4);
        const uint32_t scA1 = *reinterpret_cast<const uint32_t*>(sbA + 8);
        const uint32_t scB0 = *reinterpret_cast<const uint32_t*>(sbB + 4);
        const uint32_t scB1 = *reinterpret_cast<const uint32_t*>(sbB + 8);
        #pragma unroll (Broadcast ? 4 : 2)
        for (int ib = 0; ib < 8; ++ib) {
            const float dsA = dA * static_cast<float>(((ib < 4 ? scA0 : scA1) >> (8 * (ib & 3))) & 0xFFu);
            const float dsB = dB * static_cast<float>(((ib < 4 ? scB0 : scB1) >> (8 * (ib & 3))) & 0xFFu);
            const uint32_t rawA = *reinterpret_cast<const uint32_t*>(sbA + 16 + ib * 16 + tig * 4);
            const uint32_t rawB = *reinterpret_cast<const uint32_t*>(sbB + 16 + ib * 16 + tig * 4);
            const uint32_t a0 = iq_decode_r4_nib4<CODE>(rawA);
            const uint32_t a2 = iq_decode_r4_nib4<CODE>(rawA >> 16);
            const uint32_t a1 = iq_decode_r4_nib4<CODE>(rawB);
            const uint32_t a3 = iq_decode_r4_nib4<CODE>(rawB >> 16);
            const int kb = k_base + ib * 32 + tig * 4;
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int mg = nt * 8 + g;
                const uint32_t b0 = (mg < M) ? __ldg(reinterpret_cast<const uint32_t*>(xq + (size_t)mg * K + kb)) : 0u;
                const uint32_t b1 = (mg < M) ? __ldg(reinterpret_cast<const uint32_t*>(xq + (size_t)mg * K + kb + 16)) : 0u;
                int c[4] = {0, 0, 0, 0};
                tc_mma_s8_m16n8k32(c, a0, a1, a2, a3, b0, b1);
                const auto [dx0, dx1] = scales(nt, ib);
                acc[nt][0] = fmaf(dsA * dx0, iq_i2f_fast(c[0]), acc[nt][0]);
                acc[nt][1] = fmaf(dsA * dx1, iq_i2f_fast(c[1]), acc[nt][1]);
                acc[nt][2] = fmaf(dsB * dx0, iq_i2f_fast(c[2]), acc[nt][2]);
                acc[nt][3] = fmaf(dsB * dx1, iq_i2f_fast(c[3]), acc[nt][3]);
            }
        }
    } else if constexpr (IS_R4_16) {
        const float dA = *reinterpret_cast<const float*>(sbA);
        const float dB = *reinterpret_cast<const float*>(sbB);
        const uint32_t scA0 = *reinterpret_cast<const uint32_t*>(sbA + 4);
        const uint32_t scA1 = *reinterpret_cast<const uint32_t*>(sbA + 8);
        const uint32_t scB0 = *reinterpret_cast<const uint32_t*>(sbB + 4);
        const uint32_t scB1 = *reinterpret_cast<const uint32_t*>(sbB + 8);
        #pragma unroll (Broadcast ? 4 : 2)
        for (int ib = 0; ib < 8; ++ib) {
            const uint32_t scAb = ((ib < 4 ? scA0 : scA1) >> (8 * (ib & 3))) & 0xFFu;
            const uint32_t scBb = ((ib < 4 ? scB0 : scB1) >> (8 * (ib & 3))) & 0xFFu;
            const int sAlo = 1 + 2 * static_cast<int>(scAb & 0xFu), sAhi = 1 + 2 * static_cast<int>(scAb >> 4);
            const int sBlo = 1 + 2 * static_cast<int>(scBb & 0xFu), sBhi = 1 + 2 * static_cast<int>(scBb >> 4);
            const uint32_t rawA = *reinterpret_cast<const uint32_t*>(sbA + 16 + ib * 16 + tig * 4);
            const uint32_t rawB = *reinterpret_cast<const uint32_t*>(sbB + 16 + ib * 16 + tig * 4);
            const uint32_t a0 = iq_decode_r4_nib4<CODE>(rawA);
            const uint32_t a2 = iq_decode_r4_nib4<CODE>(rawA >> 16);
            const uint32_t a1 = iq_decode_r4_nib4<CODE>(rawB);
            const uint32_t a3 = iq_decode_r4_nib4<CODE>(rawB >> 16);
            const int kb = k_base + ib * 32 + tig * 4;
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int mg = nt * 8 + g;
                const uint32_t b0 = (mg < M) ? __ldg(reinterpret_cast<const uint32_t*>(xq + (size_t)mg * K + kb)) : 0u;
                const uint32_t b1 = (mg < M) ? __ldg(reinterpret_cast<const uint32_t*>(xq + (size_t)mg * K + kb + 16)) : 0u;
                int cl[4] = {0, 0, 0, 0}, ch[4] = {0, 0, 0, 0};
                tc_mma_s8_m16n8k16(cl, a0, a1, b0);
                tc_mma_s8_m16n8k16(ch, a2, a3, b1);
                const auto [dx0, dx1] = scales(nt, ib);
                acc[nt][0] = fmaf(dA * dx0, iq_i2f_fast(sAlo * cl[0] + sAhi * ch[0]), acc[nt][0]);
                acc[nt][1] = fmaf(dA * dx1, iq_i2f_fast(sAlo * cl[1] + sAhi * ch[1]), acc[nt][1]);
                acc[nt][2] = fmaf(dB * dx0, iq_i2f_fast(sBlo * cl[2] + sBhi * ch[2]), acc[nt][2]);
                acc[nt][3] = fmaf(dB * dx1, iq_i2f_fast(sBlo * cl[3] + sBhi * ch[3]), acc[nt][3]);
            }
        }
    } else { // DC_Q8_0
        #pragma unroll 2
        for (int ib = 0; ib < 8; ++ib) {
            const uint8_t* blkA = sbA + ib * 34;
            const uint8_t* blkB = sbB + ib * 34;
            const float dsA = iq_fp16(iq_rd16(blkA));
            const float dsB = iq_fp16(iq_rd16(blkB));
            const uint32_t a0 = iq_rd32(blkA + 2 + tig * 4);
            const uint32_t a2 = iq_rd32(blkA + 2 + 16 + tig * 4);
            const uint32_t a1 = iq_rd32(blkB + 2 + tig * 4);
            const uint32_t a3 = iq_rd32(blkB + 2 + 16 + tig * 4);
            const int kb = k_base + ib * 32 + tig * 4;
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int mg = nt * 8 + g;
                const uint32_t b0 = (mg < M) ? __ldg(reinterpret_cast<const uint32_t*>(xq + (size_t)mg * K + kb)) : 0u;
                const uint32_t b1 = (mg < M) ? __ldg(reinterpret_cast<const uint32_t*>(xq + (size_t)mg * K + kb + 16)) : 0u;
                int c[4] = {0, 0, 0, 0};
                tc_mma_s8_m16n8k32(c, a0, a1, a2, a3, b0, b1);
                const auto [dx0, dx1] = scales(nt, ib);
                acc[nt][0] = fmaf(dsA * dx0, iq_i2f_fast(c[0]), acc[nt][0]);
                acc[nt][1] = fmaf(dsA * dx1, iq_i2f_fast(c[1]), acc[nt][1]);
                acc[nt][2] = fmaf(dsB * dx0, iq_i2f_fast(c[2]), acc[nt][2]);
                acc[nt][3] = fmaf(dsB * dx1, iq_i2f_fast(c[3]), acc[nt][3]);
            }
        }
    }
}

// Huge-N kernel (lm_head, N > 24576): WR=4 warps/CTA, 4-sb shared xq tile + single-buffered coalesced s_w
// (26.7 KB smem -> higher occupancy on N=262144, ~840 GB/s = 0.53 ms on RTX 3090).
template <int CODE, int NT, typename OutT>
__global__ void __launch_bounds__(128) k_trunk_tc_w4(
    const uint8_t* __restrict__ raw, const int8_t* __restrict__ xq, const float2* __restrict__ xd,
    int M, int N, int K, int ld_y, int col_off, OutT* __restrict__ y) {
    ncpdl::trigger();
    ncpdl::wait();
    constexpr int SBB = (CODE == DC_Q8_0) ? 272 : 144;
    constexpr int X_STRIDE = 1024 + 16;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int tig  = lane & 3;
    const int row_base = (blockIdx.x * 4 + warp) * 16;
    if (row_base >= N) return;
    const int rowA = row_base + g, rowB = rowA + 8;
    const int nsb  = K >> 8;
    const int nb32 = K >> 5;
    const size_t row_bytes = (size_t)nsb * (size_t)SBB;

    __shared__ __align__(16) uint8_t s_w[4][16 * SBB];
    __shared__ __align__(16) int8_t  s_xq[8 * NT][X_STRIDE];
    __shared__ __align__(16) float   s_xd[8 * NT][32];
    uint8_t* sw = s_w[warp];

    float acc[NT][4];
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt)
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[nt][j] = 0.0f;

    #pragma unroll 1
    for (int sb0 = 0; sb0 < nsb; sb0 += 4) {
        const int n_tile = (nsb - sb0 < 4) ? (nsb - sb0) : 4;
        const int k0 = sb0 * 256, d0 = sb0 * 8;
        const int n_u16 = n_tile * 16;
        const int n_d   = n_tile * 8;
        for (int i = tid; i < 8 * NT * n_u16; i += 128) {
            const int q = i / n_u16, c16 = i - q * n_u16;
            *reinterpret_cast<uint4*>(&s_xq[q][c16 * 16]) = (q < M) ?
                __ldg(reinterpret_cast<const uint4*>(xq + (size_t)q * K + k0 + c16 * 16)) : make_uint4(0, 0, 0, 0);
        }
        for (int i = tid; i < 8 * NT * n_d; i += 128) {
            const int q = i / n_d, j = i - q * n_d;
            s_xd[q][j] = (q < M) ? __ldg(&xd[(size_t)q * nb32 + d0 + j].x) : 0.0f;
        }
        __syncthreads();

        #pragma unroll 1
        for (int u = 0; u < 4; ++u) {
            if (u < n_tile) {
                tc_load_16rows_sb_async<CODE>(raw, row_bytes, (size_t)(sb0 + u) * (size_t)SBB, row_base, N, lane, sw);
                tc_cp_async_wait<0>();
                __syncwarp();
                const uint8_t* sbA = sw + g * SBB;
                const uint8_t* sbB = sw + (g + 8) * SBB;
                constexpr bool IS_R4_32 = (CODE == DC_R4_IQ3S_32 || CODE == DC_R4_IQ3XXS_32 ||
                                           CODE == DC_R4_IQ2_32 || CODE == DC_R4_IQ1_32);
                constexpr bool IS_R4_16 = (CODE == DC_R4_IQ2_16 || CODE == DC_R4_IQ1_16);
                if constexpr (IS_R4_32) {
                    const float dA = *reinterpret_cast<const float*>(sbA);
                    const float dB = *reinterpret_cast<const float*>(sbB);
                    const uint32_t scA0 = *reinterpret_cast<const uint32_t*>(sbA + 4);
                    const uint32_t scA1 = *reinterpret_cast<const uint32_t*>(sbA + 8);
                    const uint32_t scB0 = *reinterpret_cast<const uint32_t*>(sbB + 4);
                    const uint32_t scB1 = *reinterpret_cast<const uint32_t*>(sbB + 8);
                    #pragma unroll 2
                    for (int ib = 0; ib < 8; ++ib) {
                        const float dsA = dA * static_cast<float>(((ib < 4 ? scA0 : scA1) >> (8 * (ib & 3))) & 0xFFu);
                        const float dsB = dB * static_cast<float>(((ib < 4 ? scB0 : scB1) >> (8 * (ib & 3))) & 0xFFu);
                        const uint32_t rawA = *reinterpret_cast<const uint32_t*>(sbA + 16 + ib * 16 + tig * 4);
                        const uint32_t rawB = *reinterpret_cast<const uint32_t*>(sbB + 16 + ib * 16 + tig * 4);
                        const uint32_t a0 = iq_decode_r4_nib4<CODE>(rawA), a2 = iq_decode_r4_nib4<CODE>(rawA >> 16);
                        const uint32_t a1 = iq_decode_r4_nib4<CODE>(rawB), a3 = iq_decode_r4_nib4<CODE>(rawB >> 16);
                        #pragma unroll
                        for (int nt = 0; nt < NT; ++nt) {
                            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_xq[nt * 8 + g][u * 256 + ib * 32 + tig * 4]);
                            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_xq[nt * 8 + g][u * 256 + ib * 32 + 16 + tig * 4]);
                            int c[4] = {0, 0, 0, 0};
                            tc_mma_s8_m16n8k32(c, a0, a1, a2, a3, b0, b1);
                            const float dx0 = s_xd[nt * 8 + 2 * tig + 0][u * 8 + ib];
                            const float dx1 = s_xd[nt * 8 + 2 * tig + 1][u * 8 + ib];
                            acc[nt][0] = fmaf(dsA * dx0, iq_i2f_fast(c[0]), acc[nt][0]);
                            acc[nt][1] = fmaf(dsA * dx1, iq_i2f_fast(c[1]), acc[nt][1]);
                            acc[nt][2] = fmaf(dsB * dx0, iq_i2f_fast(c[2]), acc[nt][2]);
                            acc[nt][3] = fmaf(dsB * dx1, iq_i2f_fast(c[3]), acc[nt][3]);
                        }
                    }
                } else if constexpr (IS_R4_16) {
                    const float dA = *reinterpret_cast<const float*>(sbA);
                    const float dB = *reinterpret_cast<const float*>(sbB);
                    const uint32_t scA0 = *reinterpret_cast<const uint32_t*>(sbA + 4);
                    const uint32_t scA1 = *reinterpret_cast<const uint32_t*>(sbA + 8);
                    const uint32_t scB0 = *reinterpret_cast<const uint32_t*>(sbB + 4);
                    const uint32_t scB1 = *reinterpret_cast<const uint32_t*>(sbB + 8);
                    #pragma unroll 2
                    for (int ib = 0; ib < 8; ++ib) {
                        const uint32_t scAb = ((ib < 4 ? scA0 : scA1) >> (8 * (ib & 3))) & 0xFFu;
                        const uint32_t scBb = ((ib < 4 ? scB0 : scB1) >> (8 * (ib & 3))) & 0xFFu;
                        const int sAlo = 1 + 2 * static_cast<int>(scAb & 0xFu), sAhi = 1 + 2 * static_cast<int>(scAb >> 4);
                        const int sBlo = 1 + 2 * static_cast<int>(scBb & 0xFu), sBhi = 1 + 2 * static_cast<int>(scBb >> 4);
                        const uint32_t rawA = *reinterpret_cast<const uint32_t*>(sbA + 16 + ib * 16 + tig * 4);
                        const uint32_t rawB = *reinterpret_cast<const uint32_t*>(sbB + 16 + ib * 16 + tig * 4);
                        const uint32_t a0 = iq_decode_r4_nib4<CODE>(rawA), a2 = iq_decode_r4_nib4<CODE>(rawA >> 16);
                        const uint32_t a1 = iq_decode_r4_nib4<CODE>(rawB), a3 = iq_decode_r4_nib4<CODE>(rawB >> 16);
                        #pragma unroll
                        for (int nt = 0; nt < NT; ++nt) {
                            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_xq[nt * 8 + g][u * 256 + ib * 32 + tig * 4]);
                            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_xq[nt * 8 + g][u * 256 + ib * 32 + 16 + tig * 4]);
                            int cl[4] = {0, 0, 0, 0}, ch[4] = {0, 0, 0, 0};
                            tc_mma_s8_m16n8k16(cl, a0, a1, b0);
                            tc_mma_s8_m16n8k16(ch, a2, a3, b1);
                            const float dx0 = s_xd[nt * 8 + 2 * tig + 0][u * 8 + ib];
                            const float dx1 = s_xd[nt * 8 + 2 * tig + 1][u * 8 + ib];
                            acc[nt][0] = fmaf(dA * dx0, iq_i2f_fast(sAlo * cl[0] + sAhi * ch[0]), acc[nt][0]);
                            acc[nt][1] = fmaf(dA * dx1, iq_i2f_fast(sAlo * cl[1] + sAhi * ch[1]), acc[nt][1]);
                            acc[nt][2] = fmaf(dB * dx0, iq_i2f_fast(sBlo * cl[2] + sBhi * ch[2]), acc[nt][2]);
                            acc[nt][3] = fmaf(dB * dx1, iq_i2f_fast(sBlo * cl[3] + sBhi * ch[3]), acc[nt][3]);
                        }
                    }
                } else {
                    #pragma unroll 2
                    for (int ib = 0; ib < 8; ++ib) {
                        const uint8_t* blkA = sbA + ib * 34;
                        const uint8_t* blkB = sbB + ib * 34;
                        const float dsA = iq_fp16(iq_rd16(blkA));
                        const float dsB = iq_fp16(iq_rd16(blkB));
                        const uint32_t a0 = iq_rd32(blkA + 2 + tig * 4), a2 = iq_rd32(blkA + 2 + 16 + tig * 4);
                        const uint32_t a1 = iq_rd32(blkB + 2 + tig * 4), a3 = iq_rd32(blkB + 2 + 16 + tig * 4);
                        #pragma unroll
                        for (int nt = 0; nt < NT; ++nt) {
                            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_xq[nt * 8 + g][u * 256 + ib * 32 + tig * 4]);
                            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_xq[nt * 8 + g][u * 256 + ib * 32 + 16 + tig * 4]);
                            int c[4] = {0, 0, 0, 0};
                            tc_mma_s8_m16n8k32(c, a0, a1, a2, a3, b0, b1);
                            const float dx0 = s_xd[nt * 8 + 2 * tig + 0][u * 8 + ib];
                            const float dx1 = s_xd[nt * 8 + 2 * tig + 1][u * 8 + ib];
                            acc[nt][0] = fmaf(dsA * dx0, iq_i2f_fast(c[0]), acc[nt][0]);
                            acc[nt][1] = fmaf(dsA * dx1, iq_i2f_fast(c[1]), acc[nt][1]);
                            acc[nt][2] = fmaf(dsB * dx0, iq_i2f_fast(c[2]), acc[nt][2]);
                            acc[nt][3] = fmaf(dsB * dx1, iq_i2f_fast(c[3]), acc[nt][3]);
                        }
                    }
                }
                __syncwarp();
            }
        }
        __syncthreads();
    }

    const bool validA = (rowA < N), validB = (rowB < N);
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int m0 = nt * 8 + 2 * tig, m1 = m0 + 1;
        if (validA) {
            if (m0 < M) y[(size_t)m0 * ld_y + col_off + rowA] = cvt_out<OutT>(acc[nt][0]);
            if (m1 < M) y[(size_t)m1 * ld_y + col_off + rowA] = cvt_out<OutT>(acc[nt][1]);
        }
        if (validB) {
            if (m0 < M) y[(size_t)m0 * ld_y + col_off + rowB] = cvt_out<OutT>(acc[nt][2]);
            if (m1 < M) y[(size_t)m1 * ld_y + col_off + rowB] = cvt_out<OutT>(acc[nt][3]);
        }
    }
}

// Split-K kernel (WR=1, WK=2 or 4, 16 rows/CTA): double-buffered cp.async weights + L1 xq + union s_red.
// Optimal across N=1536..18432 (sh_w1, sh_w2, wq, wo, d_w1, d_w2, GDP Q/K/V/Gate).
template <int CODE, int NT, int WK, typename OutT>
__global__ void __launch_bounds__(32 * WK) k_trunk_tc_sk(
    const uint8_t* __restrict__ raw, const int8_t* __restrict__ xq, const float2* __restrict__ xd,
    int M, int N, int K, int ld_y, int col_off, OutT* __restrict__ y) {
    ncpdl::trigger();
    ncpdl::wait();
    constexpr int SBB = (CODE == DC_Q8_0) ? 272 : 144;

    const int tid  = threadIdx.x;
    const int wk   = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int tig  = lane & 3;
    const int row_base = blockIdx.x * 16;
    if (row_base >= N) return;
    const int rowA = row_base + g, rowB = rowA + 8;
    const int nsb  = K >> 8;
    const int nb32 = K >> 5;
    const size_t row_bytes = (size_t)nsb * (size_t)SBB;

    constexpr int ST = (CODE == DC_Q8_0) ? 1 : 2;
    __shared__ __align__(16) union {
        uint8_t s_w[WK][ST][16 * SBB];
        float   s_red[WK][NT][16][8];
    } sm;

    float acc[NT][4];
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt)
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[nt][j] = 0.0f;

    if constexpr (ST == 2) {
        if (wk < nsb) tc_load_16rows_sb_async<CODE>(raw, row_bytes, (size_t)wk * (size_t)SBB, row_base, N, lane, sm.s_w[wk][0]);
        int step = 0;
        #pragma unroll 1
        for (int sbi = wk; sbi < nsb; sbi += WK, ++step) {
            const int nxt = sbi + WK;
            if (nxt < nsb)
                tc_load_16rows_sb_async<CODE>(raw, row_bytes, (size_t)nxt * (size_t)SBB, row_base, N, lane, sm.s_w[wk][(step + 1) & 1]);
            if (nxt < nsb) tc_cp_async_wait<1>(); else tc_cp_async_wait<0>();
            __syncwarp();
            tc_mma_sb_ldg<CODE, NT>(sm.s_w[wk][step & 1], g, tig, xq, xd, M, K, nb32, sbi, acc);
            __syncwarp();
        }
    } else {
        #pragma unroll 1
        for (int sbi = wk; sbi < nsb; sbi += WK) {
            tc_load_16rows_sb_async<CODE>(raw, row_bytes, (size_t)sbi * (size_t)SBB, row_base, N, lane, sm.s_w[wk][0]);
            tc_cp_async_wait<0>();
            __syncwarp();
            tc_mma_sb_ldg<CODE, NT>(sm.s_w[wk][0], g, tig, xq, xd, M, K, nb32, sbi, acc);
            __syncwarp();
        }
    }
    __syncthreads();

    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        sm.s_red[wk][nt][g][2 * tig + 0]     = acc[nt][0];
        sm.s_red[wk][nt][g][2 * tig + 1]     = acc[nt][1];
        sm.s_red[wk][nt][g + 8][2 * tig + 0] = acc[nt][2];
        sm.s_red[wk][nt][g + 8][2 * tig + 1] = acc[nt][3];
    }
    __syncthreads();
    if (wk == 0) {
        const bool validA = (rowA < N), validB = (rowB < N);
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            float v0 = 0.f, v1 = 0.f, v2 = 0.f, v3 = 0.f;
            #pragma unroll
            for (int k = 0; k < WK; ++k) {
                v0 += sm.s_red[k][nt][g][2 * tig + 0];
                v1 += sm.s_red[k][nt][g][2 * tig + 1];
                v2 += sm.s_red[k][nt][g + 8][2 * tig + 0];
                v3 += sm.s_red[k][nt][g + 8][2 * tig + 1];
            }
            const int m0 = nt * 8 + 2 * tig, m1 = m0 + 1;
            if (validA) {
                if (m0 < M) y[(size_t)m0 * ld_y + col_off + rowA] = cvt_out<OutT>(v0);
                if (m1 < M) y[(size_t)m1 * ld_y + col_off + rowA] = cvt_out<OutT>(v1);
            }
            if (validB) {
                if (m0 < M) y[(size_t)m0 * ld_y + col_off + rowB] = cvt_out<OutT>(v2);
                if (m1 < M) y[(size_t)m1 * ld_y + col_off + rowB] = cvt_out<OutT>(v3);
            }
        }
    }
}

// Per-codec body helper for k_gdp_in_r4_tc_sk so switch(code) is lifted OUTSIDE the K loop!
template <int CODE, int NT, int WK>
__device__ __forceinline__ void gdp_r4_sk_loop(
    const uint8_t* __restrict__ base, size_t row_bytes, int lrow_base, int lN,
    int nsb, int nb32, int M, int K, int wk, int lane, int g, int tig,
    const int8_t* __restrict__ xq, const float2* __restrict__ xd,
    uint8_t (&s_w)[WK][2][16 * 144], float (&acc)[NT][4]) {
    if (wk < nsb) tc_load_16rows_sb_async<CODE>(base, row_bytes, (size_t)wk * 144u, lrow_base, lN, lane, s_w[wk][0]);
    int step = 0;
    #pragma unroll 1
    for (int sbi = wk; sbi < nsb; sbi += WK, ++step) {
        const int nxt = sbi + WK;
        if (nxt < nsb)
            tc_load_16rows_sb_async<CODE>(base, row_bytes, (size_t)nxt * 144u, lrow_base, lN, lane, s_w[wk][(step + 1) & 1]);
        if (nxt < nsb) tc_cp_async_wait<1>(); else tc_cp_async_wait<0>();
        __syncwarp();
        tc_mma_sb_ldg<CODE, NT, NT == 1>(s_w[wk][step & 1], g, tig, xq, xd, M, K, nb32, sbi, acc);
        __syncwarp();
    }
}

// Each warp computes one BF16 decay or beta row in the original FFMA order.
__device__ __forceinline__ void gdp_db_strided(
    const __nv_bfloat16* __restrict__ wd, int nd,
    const __nv_bfloat16* __restrict__ wb, int nb,
    const __nv_bfloat16* __restrict__ x,
    int M, int K, int col_off, int ld_y, __nv_bfloat16* __restrict__ dst) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int idx = blockIdx.x * 4 + warp;
    if (idx >= nd + nb) return;
    const bool is_b = (idx >= nd);
    const int r = is_b ? (idx - nd) : idx;
    const __nv_bfloat16* wr = (is_b ? wb : wd) + (size_t)r * K;
    const int g_row = col_off + idx;
    for (int m_base = 0; m_base < M; m_base += 4) {
        float acc_t[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int c = lane * 4; c < K; c += 128) {
            const uint2 wb4 = *reinterpret_cast<const uint2*>(wr + c);
            const __nv_bfloat16* wp = reinterpret_cast<const __nv_bfloat16*>(&wb4);
            const float wv0 = __bfloat162float(wp[0]), wv1 = __bfloat162float(wp[1]);
            const float wv2 = __bfloat162float(wp[2]), wv3 = __bfloat162float(wp[3]);
            #pragma unroll
            for (int dm = 0; dm < 4; ++dm) {
                const int m = m_base + dm;
                if (m < M) {
                    const uint2 xb = *reinterpret_cast<const uint2*>(x + (size_t)m * K + c);
                    const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(&xb);
                    acc_t[dm] = fmaf(wv0, __bfloat162float(xp[0]), acc_t[dm]);
                    acc_t[dm] = fmaf(wv1, __bfloat162float(xp[1]), acc_t[dm]);
                    acc_t[dm] = fmaf(wv2, __bfloat162float(xp[2]), acc_t[dm]);
                    acc_t[dm] = fmaf(wv3, __bfloat162float(xp[3]), acc_t[dm]);
                }
            }
        }
        #pragma unroll
        for (int dm = 0; dm < 4; ++dm) {
            const int m = m_base + dm;
            if (m < M) {
                float v = acc_t[dm];
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                if (lane == 0) dst[(size_t)m * ld_y + g_row] = __float2bfloat16_rn(v);
            }
        }
    }
}

// GDP input projection, four warps per CTA for all six matrices.
template <int NT>
__global__ void __launch_bounds__(128, 5) k_gdp_in_r4_tc(
    int c0, const uint8_t* __restrict__ r0, int n0,
    int c1, const uint8_t* __restrict__ r1, int n1,
    int c2, const uint8_t* __restrict__ r2, int n2,
    int c3, const uint8_t* __restrict__ r3, int n3,
    const __nv_bfloat16* __restrict__ wd, int nd,
    const __nv_bfloat16* __restrict__ wb, int nb,
    const __nv_bfloat16* __restrict__ x, int ld_y,
    const int8_t* __restrict__ xq, const float2* __restrict__ xd,
    int M, int K, __nv_bfloat16* __restrict__ dst) {
    ncpdl::trigger();
    ncpdl::wait();
    constexpr int WK = 4;
    const int tid  = threadIdx.x;
    const int wk   = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int tig  = lane & 3;
    // Put the small BF16 projection first so it can overlap the R4 tiles.
    const int db_blocks = (nd + nb + WK - 1) / WK;
    if (blockIdx.x < db_blocks) {
        gdp_db_strided(wd, nd, wb, nb, x, M, K, n0 + n1 + n2 + n3, ld_y, dst);
        return;
    }
    const int row_base = (blockIdx.x - db_blocks) * 16;
    const int n01   = n0 + n1;
    const int n012  = n01 + n2;

    int code;
    const uint8_t* base;
    int lrow_base, lN;
    if (row_base < n0)        { code = c0; base = r0; lrow_base = row_base;        lN = n0; }
    else if (row_base < n01)  { code = c1; base = r1; lrow_base = row_base - n0;   lN = n1; }
    else if (row_base < n012) { code = c2; base = r2; lrow_base = row_base - n01;  lN = n2; }
    else                      { code = c3; base = r3; lrow_base = row_base - n012; lN = n3; }

    const int nsb = K >> 8, nb32 = K >> 5;
    const size_t row_bytes = (size_t)nsb * 144u;

    __shared__ __align__(16) union {
        uint8_t s_w[WK][2][16 * 144];
        float   s_red[WK][NT][16][8];
    } sm;

    float acc[NT][4];
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt)
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[nt][j] = 0.0f;

    switch (code) {
        case DC_R4_IQ3S_32:   gdp_r4_sk_loop<DC_R4_IQ3S_32,   NT, WK>(base, row_bytes, lrow_base, lN, nsb, nb32, M, K, wk, lane, g, tig, xq, xd, sm.s_w, acc); break;
        case DC_R4_IQ3XXS_32: gdp_r4_sk_loop<DC_R4_IQ3XXS_32, NT, WK>(base, row_bytes, lrow_base, lN, nsb, nb32, M, K, wk, lane, g, tig, xq, xd, sm.s_w, acc); break;
        case DC_R4_IQ2_32:    gdp_r4_sk_loop<DC_R4_IQ2_32,    NT, WK>(base, row_bytes, lrow_base, lN, nsb, nb32, M, K, wk, lane, g, tig, xq, xd, sm.s_w, acc); break;
        case DC_R4_IQ1_32:    gdp_r4_sk_loop<DC_R4_IQ1_32,    NT, WK>(base, row_bytes, lrow_base, lN, nsb, nb32, M, K, wk, lane, g, tig, xq, xd, sm.s_w, acc); break;
        case DC_R4_IQ2_16:    gdp_r4_sk_loop<DC_R4_IQ2_16,    NT, WK>(base, row_bytes, lrow_base, lN, nsb, nb32, M, K, wk, lane, g, tig, xq, xd, sm.s_w, acc); break;
        case DC_R4_IQ1_16:    gdp_r4_sk_loop<DC_R4_IQ1_16,    NT, WK>(base, row_bytes, lrow_base, lN, nsb, nb32, M, K, wk, lane, g, tig, xq, xd, sm.s_w, acc); break;
        default: break;
    }
    __syncthreads();

    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        sm.s_red[wk][nt][g][2 * tig + 0]     = acc[nt][0];
        sm.s_red[wk][nt][g][2 * tig + 1]     = acc[nt][1];
        sm.s_red[wk][nt][g + 8][2 * tig + 0] = acc[nt][2];
        sm.s_red[wk][nt][g + 8][2 * tig + 1] = acc[nt][3];
    }
    __syncthreads();

    if (wk == 0) {
        const int rowA = row_base + g, rowB = rowA + 8;
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            float v0 = 0.f, v1 = 0.f, v2 = 0.f, v3 = 0.f;
            #pragma unroll
            for (int k = 0; k < WK; ++k) {
                v0 += sm.s_red[k][nt][g][2 * tig + 0];
                v1 += sm.s_red[k][nt][g][2 * tig + 1];
                v2 += sm.s_red[k][nt][g + 8][2 * tig + 0];
                v3 += sm.s_red[k][nt][g + 8][2 * tig + 1];
            }
            const int m0 = nt * 8 + 2 * tig, m1 = m0 + 1;
            if (m0 < M) {
                dst[(size_t)m0 * ld_y + rowA] = __float2bfloat16_rn(v0);
                dst[(size_t)m0 * ld_y + rowB] = __float2bfloat16_rn(v2);
            }
            if (m1 < M) {
                dst[(size_t)m1 * ld_y + rowA] = __float2bfloat16_rn(v1);
                dst[(size_t)m1 * ld_y + rowB] = __float2bfloat16_rn(v3);
            }
        }
    }
}

inline bool trunk_tc_enabled() {
    static const int env = [] {
        const char* v = std::getenv("NCX_TRUNK_TC");
        if (v) return std::atoi(v) != 0 ? 1 : 0;
        int dev = 0, maj = 0, min = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return 0;
        if (cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) return 0;
        return (maj * 10 + min == 86) ? 1 : 0;
    }();
    return env != 0;
}

inline bool is_tc_trunk_code(int code) {
    return is_r4_iq_code(code) || code == DC_Q8_0;
}

template <int CODE, typename OutT>
inline void dispatch_tc_shape(const uint8_t* raw, const int8_t* xq, const float2* xd,
                              int M, int N, int K, int ld_y, int col_off, OutT* y, cudaStream_t st) {
    if (N > 24576) {
        const dim3 grid((N + 63) / 64);
        if (M <= 8) ncpdl::launch(k_trunk_tc_w4<CODE, 1, OutT>, grid, dim3(128), 0, st, raw, xq, xd, M, N, K, ld_y, col_off, y);
        else        ncpdl::launch(k_trunk_tc_w4<CODE, 2, OutT>, grid, dim3(128), 0, st, raw, xq, xd, M, N, K, ld_y, col_off, y);
    } else if (K >= 1536) {
        const dim3 grid((N + 15) / 16);
        if (M <= 8) ncpdl::launch(k_trunk_tc_sk<CODE, 1, 4, OutT>, grid, dim3(128), 0, st, raw, xq, xd, M, N, K, ld_y, col_off, y);
        else        ncpdl::launch(k_trunk_tc_sk<CODE, 2, 4, OutT>, grid, dim3(128), 0, st, raw, xq, xd, M, N, K, ld_y, col_off, y);
    } else {
        const dim3 grid((N + 15) / 16);
        if (M <= 8) ncpdl::launch(k_trunk_tc_sk<CODE, 1, 2, OutT>, grid, dim3(64), 0, st, raw, xq, xd, M, N, K, ld_y, col_off, y);
        else        ncpdl::launch(k_trunk_tc_sk<CODE, 2, 2, OutT>, grid, dim3(64), 0, st, raw, xq, xd, M, N, K, ld_y, col_off, y);
    }
}

template <typename OutT>
inline bool try_dispatch_tc(int code, const uint8_t* raw, const int8_t* xq, const float2* xd,
                            int M, int N, int K, int ld_y, int col_off, OutT* y, cudaStream_t st) {
    if (!trunk_tc_enabled() || M < 1 || M > 16 || (N & 15) != 0 || (K & 255) != 0 || !is_tc_trunk_code(code))
        return false;
    if constexpr (sizeof(OutT) == 4) {
        switch (code) {
            case DC_Q8_0:         dispatch_tc_shape<DC_Q8_0, float>(raw, xq, xd, M, N, K, ld_y, col_off, y, st); return true;
            case DC_R4_IQ3S_32:   dispatch_tc_shape<DC_R4_IQ3S_32, float>(raw, xq, xd, M, N, K, ld_y, col_off, y, st); return true;
            default: return false;
        }
    } else {
        switch (code) {
            case DC_Q8_0:         dispatch_tc_shape<DC_Q8_0, OutT>(raw, xq, xd, M, N, K, ld_y, col_off, y, st); return true;
            case DC_R4_IQ3S_32:   dispatch_tc_shape<DC_R4_IQ3S_32, OutT>(raw, xq, xd, M, N, K, ld_y, col_off, y, st); return true;
            case DC_R4_IQ3XXS_32: dispatch_tc_shape<DC_R4_IQ3XXS_32, OutT>(raw, xq, xd, M, N, K, ld_y, col_off, y, st); return true;
            case DC_R4_IQ2_32:    dispatch_tc_shape<DC_R4_IQ2_32, OutT>(raw, xq, xd, M, N, K, ld_y, col_off, y, st); return true;
            case DC_R4_IQ1_32:    dispatch_tc_shape<DC_R4_IQ1_32, OutT>(raw, xq, xd, M, N, K, ld_y, col_off, y, st); return true;
            case DC_R4_IQ2_16:    dispatch_tc_shape<DC_R4_IQ2_16, OutT>(raw, xq, xd, M, N, K, ld_y, col_off, y, st); return true;
            case DC_R4_IQ1_16:    dispatch_tc_shape<DC_R4_IQ1_16, OutT>(raw, xq, xd, M, N, K, ld_y, col_off, y, st); return true;
            default: return false;
        }
    }
}

inline bool try_launch_gdp_in_r4_tc(
    const int codes[4], const uint8_t* const raws[4], const int ns[4],
    const __nv_bfloat16* w_decay, int n_decay, const __nv_bfloat16* w_beta, int n_beta,
    const __nv_bfloat16* x, const int8_t* xq, const float2* xd,
    int M, int K, __nv_bfloat16* dst, cudaStream_t st) {
    if (!trunk_tc_enabled() || M < 1 || M > 16 || (K & 1023) != 0) return false;
    if (((ns[0] | ns[1] | ns[2] | ns[3]) & 15) != 0) return false;
    const int n0123 = ns[0] + ns[1] + ns[2] + ns[3];
    const int ld_y = n0123 + n_decay + n_beta;
    const dim3 grid(n0123 / 16 + (n_decay + n_beta + 3) / 4);
    if (M <= 8)
        ncpdl::launch(k_gdp_in_r4_tc<1>, grid, dim3(128), 0, st,
                      codes[0], raws[0], ns[0], codes[1], raws[1], ns[1],
                      codes[2], raws[2], ns[2], codes[3], raws[3], ns[3],
                      w_decay, n_decay, w_beta, n_beta, x, ld_y, xq, xd, M, K, dst);
    else
        ncpdl::launch(k_gdp_in_r4_tc<2>, grid, dim3(128), 0, st,
                      codes[0], raws[0], ns[0], codes[1], raws[1], ns[1],
                      codes[2], raws[2], ns[2], codes[3], raws[3], ns[3],
                      w_decay, n_decay, w_beta, n_beta, x, ld_y, xq, xd, M, K, dst);
    return true;
}
