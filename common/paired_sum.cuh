#pragma once

#include <cuda_runtime.h>

namespace cuda_engines {

// The two components take the same XOR partners as two scalar reductions.
// Keep results disjoint from partials until every warp has crossed the
// next partials barrier. See proofs/Reduction.lean.
__device__ __forceinline__ float2 warp_sum_pair(float2 v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v.x += __shfl_xor_sync(0xffffffffu, v.x, off);
        v.y += __shfl_xor_sync(0xffffffffu, v.y, off);
    }
    return v;
}

// All threads in a one-dimensional block of Threads must participate.
template<int Threads>
__device__ __forceinline__ float2 block_sum_pair(float a, float b) {
    static_assert(Threads > 0 && Threads <= 1024 && Threads % 32 == 0);
    constexpr int warps = Threads / 32;
    __shared__ float2 partial[warps];
    __shared__ float2 result;
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    float2 v = warp_sum_pair(make_float2(a, b));
    if (lane == 0) partial[warp] = v;
    __syncthreads();
    if (warp == 0) {
        auto totals = warp_sum_pair(lane < warps ? partial[lane] : make_float2(0.f, 0.f));
        if (lane == 0) result = totals;
    }
    __syncthreads();
    return result;
}

}  // namespace cuda_engines
