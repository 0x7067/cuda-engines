#pragma once

#include <cuda_runtime.h>

// ggml-cuda builds with -use_fast_math. Keep subnormals as cuBLAS does.
static __device__ __forceinline__ float nemo_hc_fma(float a, float b, float c) {
    float result;
    asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(result) : "f"(a), "f"(b), "f"(c));
    return result;
}

// A single decode token has 3072 columns, each with one or three floats.
// One thread owns the full column so a 3x3 mix reuses the stream values.
template<int K, int M>
static __global__ void nemo_hc(const float * weights, const float * streams, float * dst) {
    const int col = blockIdx.x*blockDim.x + threadIdx.x;
    if constexpr (K == 3 && M == 1) {
        // This small SGEMV rounds the last product independently on CUDA 13.2.
        float first = nemo_hc_fma(weights[0], streams[col*3], 0.0f);
        float pair = nemo_hc_fma(weights[1], streams[col*3+1], first);
        float third = nemo_hc_fma(weights[2], streams[col*3+2], 0.0f);
        dst[col] = nemo_hc_fma(1.0f, pair, third);
    } else {
        #pragma unroll
        for (int row = 0; row < M; ++row) {
            float sum = K == 1 ? -0.0f : 0.0f;  // SGEMM uses a multiply for K=1.
            #pragma unroll
            for (int k = 0; k < K; ++k) {
                sum = nemo_hc_fma(weights[row*K + k], streams[col*K + k], sum);
            }
            dst[col*M + row] = sum;
        }
    }
}

template<int K, int M>
static void nemo_hc_launch(cudaStream_t stream, const float * weights, const float * streams, float * dst) {
    nemo_hc<K, M><<<3072 / 64, 64, 0, stream>>>(weights, streams, dst);
}
