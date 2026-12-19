#pragma once

// Dense Glimmer Q4_K, one 16-row warp tile per CTA with four K partitions.
// The prepacked y fragments serve 9–24 output columns. One 256-value unit
// per cp.async stage leaves room for the extra columns in registers.
template<int ncg>
__launch_bounds__(128, ncg == 3 ? 3 : 1)
static __global__ void glimmer_mmq_dense(
        const int4 * __restrict__ x, const int4 * __restrict__ y, float * __restrict__ dst,
        int nunits, int cols, int stride_dst) {
#if defined(CP_ASYNC_AVAILABLE)
    static_assert(ncg == 2 || ncg == 3);
    constexpr int chunks = sizeof(block_q4_K)/sizeof(int4);
    static_assert(chunks == 9);
    constexpr int stage_size = 16*chunks;
    extern __shared__ char data_mmq_few[];
    const int warp = threadIdx.y, lane = threadIdx.x;
    const int row0 = blockIdx.x*16;
    int4 * const ring = (int4 *) data_mmq_few + 2*stage_size*warp;
    x += row0*nunits*chunks;

    auto load_stage = [&](int stage, int iu) {
        const unsigned int base = ggml_cuda_cvta_generic_to_shared(ring + stage*stage_size);
        const int4 * src = x + iu*chunks;
#pragma unroll
        for (int c0 = 0; c0 < stage_size; c0 += 32) {
            const int c = c0 + lane;
            const int row = c/chunks;
            if (c < stage_size) {
                cp_async_cg_16<0>(base + 16*c, src + row*nunits*chunks + c%chunks);
            }
        }
    };

    mmq_few_y_frag yf[ncg];
    auto load_y = [&](int iu) {
#pragma unroll
        for (int c = 0; c < ncg; ++c) {
            mmq_few_load_y(yf[c], y + (iu*ncg + c)*MMQ_FEW_Q8_1_INT4);
        }
    };

    const int iu_begin = 2*warp;
    if (iu_begin < nunits) {
        load_stage(0, iu_begin);
    }
    cp_async_commit_group();
    ggml_cuda_pdl_sync();
    if (iu_begin < nunits) {
        load_y(iu_begin);
    }

    float sums[ncg][4] = {};
    // Step by one and then seven to preserve the paired serial K order.
    for (int it = 0, iu = iu_begin; iu < nunits; ++it) {
        const int next = iu + ((it & 1) ? 7 : 1);
        if (next < nunits) {
            load_stage(1 - (it & 1), next);
        }
        cp_async_commit_group();
        cp_async_wait_group<1>();
        ggml_cuda_syncwarp();
        const int4 * tile_x = ring + (it & 1)*stage_size + (lane/4)*chunks;
        const char * const xr[2] = {(const char *) tile_x, (const char *) (tile_x + 8*chunks)};
        mmq_few_vec_dot_q45_K<GGML_TYPE_Q4_K, ncg, true>(xr, yf, sums);
        if (next < nunits) {
            load_y(next);
        }
        ggml_cuda_syncwarp();
        iu = next;
    }
    cp_async_wait_all();
    ggml_cuda_pdl_lc();

    // Reuse the ring after all warps have finished their final copy.
    float * mem = (float *) data_mmq_few;
    __syncthreads();
    if (warp > 0) {
#pragma unroll
        for (int e = 0; e < ncg*4; ++e) {
            mem[((warp - 1)*ncg*4 + e)*32 + lane] = sums[e/4][e%4];
        }
    }
    __syncthreads();
    if (warp > 0) {
        return;
    }
#pragma unroll
    for (int w = 0; w < 3; ++w) {
#pragma unroll
        for (int e = 0; e < ncg*4; ++e) {
            sums[e/4][e%4] += mem[(w*ncg*4 + e)*32 + lane];
        }
    }
#pragma unroll
    for (int c = 0; c < ncg; ++c) {
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int row = row0 + tile<16, 8, int>::get_i(l);
            const int col = 8*c + tile<16, 8, int>::get_j(l);
            if (col < cols) {
                dst[col*stride_dst + row] = sums[c][l];
            }
        }
    }
#else
    GGML_UNUSED_VARS(x, y, dst, nunits, cols, stride_dst);
    NO_DEVICE_CODE;
#endif
}
