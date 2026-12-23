#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace cuda_engines {

// Depthwise four-tap convolution. Each tile reads its three predecessors
// from the original projection. Only tile zero reads or replaces the
// persistent history, so CTAs can run in any order. The two engines use
// different SiLU arithmetic and must keep their original rounding.
template<int Channels, bool FastSilu>
__global__ void causal_conv_prefill_kernel(
    const __nv_bfloat16* __restrict__ input, int stride,
    __nv_bfloat16* __restrict__ state, const uint16_t* __restrict__ weights,
    __nv_bfloat16* __restrict__ output, int tokens) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int first = blockIdx.y * 4;
    const auto* x = input + c;
    auto* history = state + c * 3;
    float s[3], w[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
        w[j] = __uint_as_float(uint32_t(weights[c * 4 + j]) << 16);
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        if (first == 0) {
            s[j] = __bfloat162float(history[j]);
            history[j] = __float2bfloat16(__bfloat162float(x[(tokens - 3 + j) * stride]));
        } else {
            s[j] = __bfloat162float(x[(first - 3 + j) * stride]);
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int t = first + j;
        if (t >= tokens) return;
        const float v = __bfloat162float(x[t * stride]);
        const float y = s[0] * w[0] + s[1] * w[1] + s[2] * w[2] + v * w[3];
        const float z = FastSilu ? y * __frcp_rn(1.f + __expf(-y)) : y / (1.f + expf(-y));
        output[t * Channels + c] = __float2bfloat16(z);
        s[0] = s[1];
        s[1] = s[2];
        s[2] = v;
    }
}

// The input, [tokens, Channels] output and state must be disjoint.
// Use for prefill with at least three tokens and no speculative rollback.
template<int Channels, bool FastSilu>
inline void launch_causal_conv_prefill(
    const __nv_bfloat16* input, int stride, __nv_bfloat16* state,
    const uint16_t* weights, __nv_bfloat16* output, int tokens, cudaStream_t stream) {
    static_assert(Channels % 128 == 0);
    dim3 grid(Channels / 128, (tokens + 3) / 4);
    causal_conv_prefill_kernel<Channels, FastSilu><<<grid, 128, 0, stream>>>(
        input, stride, state, weights, output, tokens);
}

}  // namespace cuda_engines
