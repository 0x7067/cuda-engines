#pragma once

// The SM86 Glimmer verifier uses four warps per output row even with many
// tokens. The lane-to-K mapping and each output's addition order match
// single-token Q4_K MMVQ. Reuse each weight across every token in the CTA,
// then distribute independent output reductions over all four warps.
template<int cols, int rows>
__launch_bounds__(128, 1)
static __global__ void glimmer_mmvq_q4_k(const block_q4_K * __restrict__ x,
        const block_q8_1 * __restrict__ y, float * __restrict__ dst, const int blocks,
        const int stride_x, const int stride_y, const int stride_dst) {
    constexpr int vdr = VDR_Q4_K_Q8_1_MMVQ;
    constexpr int lanes = ggml_cuda_type_traits<GGML_TYPE_Q4_K>::qi / vdr;
    static_assert(lanes == 16 && QK_K / QK8_1 == 8);
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid = warp * 32 + lane;
    const int row = blockIdx.x * rows;
    const int kqs = vdr * (tid % lanes);
    ggml_cuda_pdl_sync();
    float sums[cols][rows] = {};
    for (int k = tid / lanes; k < blocks; k += 128 / lanes) {
#pragma unroll
        for (int j = 0; j < cols; ++j) {
#pragma unroll
            for (int i = 0; i < rows; ++i) {
                sums[j][i] += vec_dot_q4_K_q8_1(x, y + j*stride_y + 8*k, (row+i)*stride_x + k, kqs);
            }
        }
    }
    __shared__ float tmp[cols*rows][4][32];
#pragma unroll
    for (int j = 0; j < cols; ++j) {
#pragma unroll
        for (int i = 0; i < rows; ++i) {
            tmp[j*rows+i][warp][lane] = sums[j][i];
        }
    }
    __syncthreads();
#pragma unroll
    for (int out = warp; out < cols*rows; out += 4) {
        float v = tmp[out][0][lane];
#pragma unroll
        for (int w = 1; w < 4; ++w) {
            v += tmp[out][w][lane];
        }
        v = warp_reduce_sum<32, true>(v);
        if (lane == 0) {
            dst[(out/rows)*stride_dst + row + out%rows] = v;
        }
    }
}

// Glimmer's QAT export stores eight unit subscales and eight copies of one
// minimum index per Q4_K block. GLIMMER_UNIFORM makes the model loader
// validate this on every block before upload. Never infer this layout from GGML_TYPE_Q4_K.
struct glimmer_uniform_weight {
    int4 v;
    float2 dm;
    float m;
};

static __device__ __forceinline__ glimmer_uniform_weight glimmer_uniform_load(const block_q4_K * b, int lane) {
    const int * q = (const int *) b->qs + 8*((lane%16)/4) + lane%4;
    const int v0 = q[0];
    const int v1 = q[4];
    constexpr int mask = 0x0f0f0f0f;
    return {make_int4(v0 & mask, v1 & mask, (v0 >> 4) & mask, (v1 >> 4) & mask),
            __half22float2(b->dm), float(b->scales[4] & 63)};
}

struct glimmer_uniform_input {
    int4 u;
    float4 d;
};

static __device__ __forceinline__ glimmer_uniform_input glimmer_uniform_load(const block_q8_1 * b, int lane) {
    const int * lo = (const int *) b[0].qs + lane%4;
    const int * hi = (const int *) b[1].qs + lane%4;
    const int4 u = make_int4(lo[0], lo[4], hi[0], hi[4]);
    const int sum0 = ggml_cuda_dp4a(0x01010101, u.y, ggml_cuda_dp4a(0x01010101, u.x, 0));
    const int sum1 = ggml_cuda_dp4a(0x01010101, u.w, ggml_cuda_dp4a(0x01010101, u.z, 0));
    const float d0 = __low2float(b[0].ds);
    const float d1 = __low2float(b[1].ds);
    // An eight-byte signed sum has magnitude <= 1024. Multiplication by
    // a finite FP16 scale is exact in FP32, so reuse it across weight rows.
    return {u, make_float4(d0, d1, d0*sum0, d1*sum1)};
}

static __device__ __forceinline__ float glimmer_uniform_reduce(float4 a, const int lane) {
    // Same XOR tree as MMVQ. After 16, each half-warp owns two
    // outputs. After 8, each group of eight lanes owns one output.
    float lo0 = lane & 16 ? a.z : a.x;
    float lo1 = lane & 16 ? a.w : a.y;
    const float hi0 = lane & 16 ? a.x : a.z;
    const float hi1 = lane & 16 ? a.y : a.w;
    lo0 += __shfl_xor_sync(0xffffffffu, hi0, 16);
    lo1 += __shfl_xor_sync(0xffffffffu, hi1, 16);
    float v = lane & 8 ? lo1 : lo0;
    const float b = lane & 8 ? lo0 : lo1;
    v += __shfl_xor_sync(0xffffffffu, b, 8);
#pragma unroll
    for (int i = 4; i > 0; i >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, i);
    }
    return v;
}

static __device__ __forceinline__ float glimmer_uniform_finish(int dot0, int dot1, float4 a, float2 dm, float minimum) {
    const float d = __fmaf_rn(a.y, dot1, __fmul_rn(a.x, dot0));
    const float m = __fmaf_rn(a.w, minimum, __fmul_rn(a.z, minimum));
    return __fmaf_rn(dm.x, d, -__fmul_rn(dm.y, m));
}

static __device__ __forceinline__ float glimmer_uniform_dot(
        const glimmer_uniform_weight & b, const glimmer_uniform_input & y) {
    const int4 v = b.v;
    const int4 u = y.u;
    const int dot0 = ggml_cuda_dp4a(v.y, u.y, ggml_cuda_dp4a(v.x, u.x, 0));
    const int dot1 = ggml_cuda_dp4a(v.w, u.w, ggml_cuda_dp4a(v.z, u.z, 0));
    return glimmer_uniform_finish(dot0, dot1, y.d, b.dm, b.m);
}

template<int cols, int rows>
__launch_bounds__(128, 4)
static __global__ void glimmer_uniform_mmvq(const block_q4_K * __restrict__ x, const block_q8_1 * __restrict__ y,
        float * __restrict__ dst, const int blocks, const int stride_x, const int stride_y, const int stride_dst) {
    static_assert(ggml_cuda_type_traits<GGML_TYPE_Q4_K>::qi / VDR_Q4_K_Q8_1_MMVQ == 16 && QK_K / QK8_1 == 8);
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid = warp*32 + lane;
    const int row = blockIdx.x*rows;
    ggml_cuda_pdl_sync();
    float sums[cols][rows] = {};
    for (int chunk = tid; chunk < blocks*16; chunk += 128) {
        glimmer_uniform_weight b[rows];
#pragma unroll
        for (int i = 0; i < rows; ++i) {
            b[i] = glimmer_uniform_load(x + (row+i)*stride_x + chunk/16, lane);
        }
#pragma unroll
        for (int j = 0; j < cols; ++j) {
            const auto a = glimmer_uniform_load(y + j*stride_y + 2*(chunk/4), lane);
#pragma unroll
            for (int i = 0; i < rows; ++i) {
                sums[j][i] += glimmer_uniform_dot(b[i], a);
            }
        }
    }

    // Four consecutive outputs use one vector shared-memory transfer.
    // Keep MMVQ's exact warp order (0 + 1, then 2, then 3) for every lane.
    static_assert((cols*rows)%4 == 0);
    constexpr int packs = cols*rows/4;
    __shared__ float4 tmp[packs][4][32];
#pragma unroll
    for (int p = 0; p < packs; ++p) {
        tmp[p][warp][lane] = make_float4(sums[(4*p+0)/rows][(4*p+0)%rows], sums[(4*p+1)/rows][(4*p+1)%rows],
                                         sums[(4*p+2)/rows][(4*p+2)%rows], sums[(4*p+3)/rows][(4*p+3)%rows]);
    }
    __syncthreads();
#pragma unroll
    for (int step = 0; step < (packs+3)/4; ++step) {
        const unsigned p = step*4 + warp;
        if (p >= packs) {
            continue;
        }
        float4 a = tmp[p][0][lane];
#pragma unroll
        for (int w = 1; w < 4; ++w) {
            const float4 b = tmp[p][w][lane];
            a.x += b.x;
            a.y += b.y;
            a.z += b.z;
            a.w += b.w;
        }
        const float v = glimmer_uniform_reduce(a, lane);
        if ((lane & 7) == 0) {
            const unsigned out = 4*p + lane/8;
            dst[(out/rows)*stride_dst + row + out%rows] = v;
        }
    }
}

// A 16x8x16 signed-byte tensor op gives the same two eight-byte dot
// products as the serial lane if the unused halves of B are zero. Store
// four adjacent K chunks together. One vector load supplies all four MMAs.
struct glimmer_imma_input {
    int4 q[32];
    float4 d[4];
    float4 m[4][4];
};

static __global__ void glimmer_imma_pack(const block_q8_1 * __restrict__ y, glimmer_imma_input * __restrict__ dst,
        const int blocks, const int stride, const int cols) {
    const int g = blockIdx.x*4 + threadIdx.x/32;
    const int lane = threadIdx.x%32;
    const int l = lane%4;
    const bool tail = cols == 12 && blockIdx.y != 0;
    // Pad an incomplete 13..15-token tile with column zero. The wide
    // kernel masks those stores, and no extra input column is read.
    const int j = 8*blockIdx.y + (tail ? (lane/4)%4 : lane/4);
    glimmer_imma_input & a = dst[g + 4*blocks*blockIdx.y];
    const block_q8_1 * b = y + (j < cols ? j : 0)*stride + 2*g;
    ggml_cuda_pdl_sync();
    if (!tail) {
        const int * q = (const int *) b[l/2].qs + 4*(l%2);
        a.q[lane] = make_int4(q[0], q[1], q[2], q[3]);
    } else {
        // Four remaining tokens use both halves of K. Each group of
        // four output columns sees just its own eight-byte chunk.
        const int * lo = (const int *) b[0].qs + 4*(l%2) + lane/16;
        const int * hi = (const int *) b[1].qs + 4*(l%2) + lane/16;
        a.q[lane] = l/2 == lane/16 ? make_int4(lo[0], hi[0], lo[2], hi[2]) : make_int4(0, 0, 0, 0);
        if (lane >= 16) {
            return;
        }
    }
    const int p = lane/8;
    const int k = (lane/4)%2;
    const auto u = glimmer_uniform_load(b, l);
    if (!tail) {
        ((float *) &a.m[p][2*k+0])[l] = u.d.z;
        ((float *) &a.m[p][2*k+1])[l] = u.d.w;
    } else {
        ((float *) &a.m[p+2*(l%2)][l/2])[2*k+0] = u.d.z;
        ((float *) &a.m[p+2*(l%2)][l/2])[2*k+1] = u.d.w;
    }
    if (l == 0) {
        ((float *) &a.d[p])[2*k+0] = u.d.x;
        ((float *) &a.d[p])[2*k+1] = u.d.y;
    }
}

static __device__ __forceinline__ int4 glimmer_imma(int a, int b, int u) {
    int4 d;
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %7, %7, %7};"
        : "=r"(d.x), "=r"(d.y), "=r"(d.z), "=r"(d.w)
        : "r"(a), "r"(b), "r"(u), "r"(0));
    return d;
}

static __device__ __forceinline__ void glimmer_imma_apply(float4 & s, int4 lo, int4 hi, float4 d, float4 m,
        float2 dm0, float m0, float2 dm1, float m1) {
    const float4 a = make_float4(d.x, d.y, m.x, m.y);
    const float4 b = make_float4(d.z, d.w, m.z, m.w);
    s.x += glimmer_uniform_finish(lo.x, hi.x, a, dm0, m0);
    s.y += glimmer_uniform_finish(lo.y, hi.y, b, dm0, m0);
    s.z += glimmer_uniform_finish(lo.z, hi.z, a, dm1, m1);
    s.w += glimmer_uniform_finish(lo.w, hi.w, b, dm1, m1);
}

template<int cols>
__launch_bounds__(256, 2)
static __global__ void glimmer_imma_mmvq(const block_q4_K * __restrict__ x, const glimmer_imma_input * __restrict__ y,
        float * __restrict__ dst, const int blocks, const int stride_dst) {
    static_assert(cols == 8 || cols == 12);
    constexpr int span = cols/2;
    constexpr int mask = 0x0f0f0f0f;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int row = blockIdx.x*16;
    const int i = lane/4;
    const int p = lane%4;
    const int shift = (p & 2)*2;
    const int j0 = warp%4;

    // Physical warp w owns serial lanes 4*w..4*w+3. Accumulate the
    // four logical MMVQ warps in order, including the short last tile.
    ggml_cuda_pdl_sync();
    float4 sums[span] = {};
#pragma unroll 1
    for (int w = 0; w < 4; ++w) {
        float4 sub[span] = {};
        for (int k = warp/4 + 2*w; k < blocks; k += 8) {
            const block_q4_K * b = x + (row+i)*blocks + k;
            const float2 dm0 = __half22float2(b[0].dm);
            const float2 dm1 = __half22float2(b[8*blocks].dm);
            const float m0 = float(b[0].scales[4] & 63);
            const float m1 = float(b[8*blocks].scales[4] & 63);
            const int offset = 2*j0 + (lane & 1);
            const uint4 q0 = ((const uint4 *) b[0].qs)[offset];
            const uint4 q1 = ((const uint4 *) b[8*blocks].qs)[offset];
            const uint2 q[4] = {make_uint2(q0.x, q1.x), make_uint2(q0.y, q1.y),
                                make_uint2(q0.z, q1.z), make_uint2(q0.w, q1.w)};
            const auto & a = y[k*4+j0];
            const int4 u = a.q[lane];
            const float4 d = a.d[p];
            const float4 ma = a.m[p][0], mb = a.m[p][1], mc = a.m[p][2], md = a.m[p][3];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int x0 = (q[j].x >> shift) & mask;
                const int x1 = (q[j].y >> shift) & mask;
                const int v = ((const int *) &u)[j];
                const int4 lo = glimmer_imma(x0, x1, p & 2 ? 0 : v);
                const int4 hi = glimmer_imma(x0, x1, p & 2 ? v : 0);
                const float4 m = make_float4(((const float *) &ma)[j], ((const float *) &mb)[j],
                                             ((const float *) &mc)[j], ((const float *) &md)[j]);
                glimmer_imma_apply(sub[j], lo, hi, d, m, dm0, m0, dm1, m1);
            }
            if constexpr (cols == 12) {
                const auto & a2 = y[4*blocks + k*4+j0];
                const int4 u2 = a2.q[lane];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const uint2 v = p & 2 ? q[2*j+1] : q[2*j];
                    const int4 lo = glimmer_imma(v.x & mask, v.y & mask, j ? u2.z : u2.x);
                    const int4 hi = glimmer_imma((v.x >> 4) & mask, (v.y >> 4) & mask, j ? u2.w : u2.y);
                    glimmer_imma_apply(sub[j+4], lo, hi, a2.d[p%2], a2.m[p][j], dm0, m0, dm1, m1);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < span; ++j) {
            sums[j].x += sub[j].x;
            sums[j].y += sub[j].y;
            sums[j].z += sub[j].z;
            sums[j].w += sub[j].w;
        }
    }

    // Transpose back to the original logical lanes for the XOR tree.
    __shared__ float4 tmp[32][33];
    __shared__ float4 tail[cols == 12 ? 32 : 1][17];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        tmp[4*warp+j][lane] = sums[j];
    }
    if constexpr (cols == 12) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            tail[4*warp+2*j+p/2][2*i+p%2] = sums[4+j];
        }
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float v = glimmer_uniform_reduce(tmp[lane][4*warp+j], lane);
        if ((lane & 7) == 0) {
            dst[(2*j+(lane/8)%2)*stride_dst + row + warp + (lane/16)*8] = v;
        }
    }
    if constexpr (cols == 12) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float v = glimmer_uniform_reduce(tail[lane][2*warp+j], lane);
            if ((lane & 7) == 0) {
                dst[(8+2*j+(lane/8)%2)*stride_dst + row + warp + (lane/16)*8] = v;
            }
        }
    }
}

// Two complete groups of eight tokens share the Q4_K words and metadata.
// The four per-warp sums live in shared memory between virtual warps so
// SM86 can keep two CTAs resident without spilling the 16-column tile.
template<int blocks>
__launch_bounds__(256, 2)
static __global__ void glimmer_imma_wide(const block_q4_K * __restrict__ x, const glimmer_imma_input * __restrict__ y,
        float * __restrict__ dst, const int cols, const int stride_dst) {
    constexpr int mask = 0x0f0f0f0f;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int row = blockIdx.x*16;
    const int i = lane/4;
    const int p = lane%4;
    const int j0 = warp%4;
    const int mask0 = p & 2 ? 0 : mask;
    const int mask1 = p & 2 ? mask : 0;
    __shared__ float4 tmp[2][32][33];

    ggml_cuda_pdl_sync();
#pragma unroll 1
    for (int w = 0; w < 4; ++w) {
        float4 sub[2][4] = {};
#pragma unroll 1
        for (int k = warp/4 + 2*w; k < blocks; k += 8) {
            const block_q4_K * b = x + (row+i)*blocks + k;
            const float2 dm0 = __half22float2(b[0].dm);
            const float2 dm1 = __half22float2(b[8*blocks].dm);
            const float m0 = float(b[0].scales[4] & 63);
            const float m1 = float(b[8*blocks].scales[4] & 63);
            const int offset = 2*j0 + (lane & 1);
            const uint4 q0 = ((const uint4 *) b[0].qs)[offset];
            const uint4 q1 = ((const uint4 *) b[8*blocks].qs)[offset];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const auto & a = y[4*k+j0 + 4*h*blocks];
                const int4 u = a.q[lane];
                const float4 d = a.d[p];
                const float4 ma = a.m[p][0], mb = a.m[p][1], mc = a.m[p][2], md = a.m[p][3];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    // Mask A once for both groups. The active K halves are
                    // identical to the two eight-byte serial dot products.
                    const unsigned x0 = ((const unsigned *) &q0)[j];
                    const unsigned x1 = ((const unsigned *) &q1)[j];
                    const int v = ((const int *) &u)[j];
                    const int4 lo = glimmer_imma(x0 & mask0, x1 & mask0, v);
                    const int4 hi = glimmer_imma((x0 >> 4) & mask1, (x1 >> 4) & mask1, v);
                    const float4 m = make_float4(((const float *) &ma)[j], ((const float *) &mb)[j],
                                                 ((const float *) &mc)[j], ((const float *) &md)[j]);
                    glimmer_imma_apply(sub[h][j], lo, hi, d, m, dm0, m0, dm1, m1);
                }
            }
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float4 & total = tmp[h][4*warp+j][lane];
                if (w == 0) {
                    total = sub[h][j];
                } else {
                    total.x += sub[h][j].x;
                    total.y += sub[h][j].y;
                    total.z += sub[h][j].z;
                    total.w += sub[h][j].w;
                }
            }
        }
        __syncwarp();
    }
    __syncthreads();
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float v = glimmer_uniform_reduce(tmp[h][lane][4*warp+j], lane);
            const int col = 8*h + 2*j + (lane/8)%2;
            if ((lane & 7) == 0 && col < cols) {
                dst[col*stride_dst + row + warp + (lane/16)*8] = v;
            }
        }
    }
}
