#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <type_traits>

namespace glimmer {
constexpr int width = 6656, threads = 256, items = width / threads, writers = 104;
static_assert(items * threads == width);

// One block per token. Each warp publishes one subtotal. The barrier at
// entry also protects readers of the previous reduction's shared scratch.
__device__ inline float sum(float x) {
    __shared__ float partial[8];
    __syncthreads();
    for (int d = 16; d; d >>= 1) x += __shfl_xor_sync(0xffffffff, x, d);
    if (!(threadIdx.x % 32)) partial[threadIdx.x / 32] = x;
    __syncthreads();
    x = partial[threadIdx.x % 8];
    for (int d = 4; d; d >>= 1) x += __shfl_xor_sync(0xffffffff, x, d);
    return x;
}

template<bool project, bool normalize, bool residual = false, class Out = float>
__global__ void writer(const float * input, const float * v, const float * gain, Out * output) {
    static_assert(residual ? (project && normalize && std::is_same_v<Out, __nv_bfloat16>)
                           : std::is_same_v<Out, float>);
    const int lane = threadIdx.x;
    const int base = blockIdx.x * width + lane;
    float x[items], vec[items], dot = 0;
    #pragma unroll
    for (int i = 0; i < items; ++i) {
        x[i] = input[base + i * threads];
        if (project) {
            vec[i] = v[lane + i * threads];
            dot = __fmaf_rn(x[i], vec[i], dot);
        }
    }
    if (project) {
        dot = sum(dot);
        #pragma unroll
        for (int i = 0; i < items; ++i) x[i] = __fmaf_rn(-dot, vec[i], x[i]);
    }
    if (normalize) {
        float ss = 0;
        #pragma unroll
        for (int i = 0; i < items; ++i) ss = __fmaf_rn(x[i], x[i], ss);
        const float scale = rsqrtf(__fadd_rn(__fdiv_rn(sum(ss), float(width)), 1e-8f));
        #pragma unroll
        for (int i = 0; i < items; ++i)
            x[i] = __fmul_rn(__fmul_rn(x[i], scale), gain[lane + i * threads]);
    }
    #pragma unroll
    for (int i = 0; i < items; ++i) {
        const int j = base + i * threads;
        if constexpr (residual) {
            // Strata rounds twice: post-norm to BF16, then the residual sum.
            output[j] = Out(float(output[j]) + float(Out(x[i])));
        } else {
            output[j] = x[i];
        }
    }
}

inline void launch(bool split, int rows, cudaStream_t stream, const float * x,
                   const float * v, const float * gain, float * out) {
    if (split) {
        writer<true, false><<<rows, threads, 0, stream>>>(x, v, nullptr, out);
        writer<false, true><<<rows, threads, 0, stream>>>(out, nullptr, gain, out);
    } else {
        writer<true, true><<<rows, threads, 0, stream>>>(x, v, gain, out);
    }
}
}
