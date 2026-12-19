#pragma once
#include <cuda_runtime.h>

// IEEE binary32 ordering as unsigned keys avoids fast-math flush-to-zero.
// ±0 share a key. Nonfinite input outranks all values and forces fallback.
static __device__ __forceinline__ unsigned glimmer_key(float value) {
    const unsigned u = __float_as_uint(value);
    const unsigned a = u & 0x7fffffffu;
    if (a >= 0x7f800000u) return ~0u;
    if (a == 0) return 0x80000000u;
    return u ^ ((u >> 31) ? ~0u : 0x80000000u);
}

// A repeated maximum has no unambiguous ID in the original top-k chain.
struct glimmer_peak {
    unsigned key;
    int id;
};

static __device__ __forceinline__ glimmer_peak glimmer_warp_peak(glimmer_peak local) {
    const unsigned best = __reduce_max_sync(~0u, local.key);
    const unsigned mask = __ballot_sync(~0u, local.key == best);
    const int id = __shfl_sync(~0u, local.id, __ffs(mask) - 1);
    return { best, mask & (mask - 1) ? -1 : id };
}

constexpr int GLIMMER_TILE = 4096;
template<bool finish>
static __global__ void glimmer_reduce(const float * logits, int ncols, glimmer_peak * parts, int ntiles, int * ids) {
    const int row = blockIdx.y;
    glimmer_peak p = { 0, -1 };
    if constexpr (finish) {
        if (threadIdx.x < unsigned(ntiles)) p = parts[row * ntiles + threadIdx.x];
    } else {
        const int begin = GLIMMER_TILE * blockIdx.x;
        const int end = min(begin + GLIMMER_TILE, ncols);
        for (int i = begin + threadIdx.x; i < end; i += blockDim.x) {
            const unsigned key = glimmer_key(logits[row * ncols + i]);
            if (key >= p.key) {
                p.id = key == p.key ? -1 : i;
                p.key = key;
            }
        }
    }
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    p = glimmer_warp_peak(p);
    __shared__ glimmer_peak buf[8];
    if (lane == 0) buf[warp] = p;
    __syncthreads();
    if (warp == 0) {
        p = glimmer_warp_peak(lane < int(blockDim.x) / 32 ? buf[lane] : glimmer_peak{0,-1});
        if (lane == 0) {
            if constexpr (finish) ids[row] = p.key == ~0u ? -1 : p.id;
            else parts[row * ntiles + blockIdx.x] = p;
        }
    }
}

static inline void glimmer_launch(cudaStream_t stream, const float * logits, int ncols, int nrows, glimmer_peak * parts, int * ids) {
    const int ntiles = (ncols + GLIMMER_TILE - 1) / GLIMMER_TILE;
    glimmer_reduce<false><<<dim3(ntiles, nrows),256,0,stream>>>(logits,ncols,parts,ntiles,ids);
    glimmer_reduce<true><<<dim3(1, nrows),64,0,stream>>>(logits,ncols,parts,ntiles,ids);
}
