#pragma once

#include "causal_conv.cuh"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace cuda_engines::conv_test {

inline void check(cudaError_t status) {
    if (status == cudaSuccess) return;
    std::fprintf(stderr, "causal convolution: %s\n", cudaGetErrorString(status));
    std::exit(1);
}

using BF = __nv_bfloat16;

struct Buffer {
    BF* data;
    explicit Buffer(size_t n) { check(cudaMalloc(&data, n * sizeof(BF))); }
    Buffer(const Buffer&) = delete;
    ~Buffer() { cudaFree(data); }
};

// Compare with the original in-place serial convolution. Include its
// three saved rows, the untouched Z projection, and an incomplete tile.
template<int Channels, bool FastSilu, class Serial>
void run(int stride, Serial serial, bool bench) {
    constexpr int pad = 16, max_rows = 1024;
    std::mt19937 rng(7605);
    auto fill = [&](Buffer& buffer, size_t n) {
        std::vector<BF> host(n);
        for (BF& v : host) v = __float2bfloat16((int(rng() % 20001) - 10000) / 4096.f);
        check(cudaMemcpy(buffer.data, host.data(), n * sizeof(BF), cudaMemcpyHostToDevice));
    };
    auto read = [](const Buffer& buffer, size_t n) {
        std::vector<BF> result(n);
        check(cudaMemcpy(result.data(), buffer.data, n * sizeof(BF), cudaMemcpyDeviceToHost));
        return result;
    };
    Buffer input(max_rows * stride), original(max_rows * stride);
    Buffer state(3 * Channels), initial(3 * Channels), weights(4 * Channels);
    Buffer output(max_rows * Channels + 2 * pad);
    fill(input, max_rows * stride);
    fill(initial, 3 * Channels);
    fill(weights, 4 * Channels);
    const auto raw = read(input, max_rows * stride);
    const auto* w = reinterpret_cast<const uint16_t*>(weights.data);
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));
    for (int t : {32, 33, 64, 127, 128, 129, 512, 1023, 1024}) {
        const int count = t * Channels;
        auto launch = [&](bool tiled) {
            check(cudaMemcpyAsync(original.data, input.data, t * stride * sizeof(BF), cudaMemcpyDeviceToDevice));
            check(cudaMemcpyAsync(state.data, initial.data, 3 * Channels * sizeof(BF), cudaMemcpyDeviceToDevice));
            check(cudaEventRecord(start));
            if (tiled) {
                launch_causal_conv_prefill<Channels, FastSilu>(
                    input.data, stride, state.data, w, output.data + pad, t, nullptr);
            } else {
                serial(original.data, state.data, w, t);
            }
            check(cudaEventRecord(stop));
            check(cudaEventSynchronize(stop));
        };
        launch(false);
        const auto ref = read(original, t * stride);
        const auto history = read(state, 3 * Channels);
        check(cudaMemset(output.data, 0xc5, (count + 2 * pad) * sizeof(BF)));
        launch(true);
        const auto actual = read(output, count + 2 * pad);
        bool ok = !std::memcmp(history.data(), read(state, 3 * Channels).data(), 3 * Channels * sizeof(BF));
        for (int i = 0; i < t; ++i)
            ok &= !std::memcmp(&ref[i * stride], &actual[pad + i * Channels], Channels * sizeof(BF));
        for (int i = 0; i < pad; ++i)
            ok &= __bfloat16_as_ushort(actual[i]) == 0xc5c5 &&
                  __bfloat16_as_ushort(actual[pad + count + i]) == 0xc5c5;
        if (!ok) {
            std::fprintf(stderr, "Convolution output, history or guard changed T=%d stride=%d\n", t, stride);
            std::exit(1);
        }
        if (!bench) continue;
        for (int pair = 0; pair < 16; ++pair) {
            for (int order = 0; order < 2; ++order) {
                bool tiled = (pair & 1) ^ order;
                launch(tiled);
                float ms;
                check(cudaEventElapsedTime(&ms, start, stop));
                std::printf("conv T=%d stride=%d pair=%d order=%d tiled=%d us=%.6f\n",
                            t, stride, pair, order, tiled, ms * 1000.);
            }
        }
    }
    if (std::memcmp(raw.data(), read(input, max_rows * stride).data(), raw.size() * sizeof(BF))) {
        std::fprintf(stderr, "Convolution changed its input, stride=%d\n", stride);
        std::exit(1);
    }
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(stop));
    std::printf("Convolution stride=%d values, history, source and guards EXACT\n", stride);
}

}  // namespace cuda_engines::conv_test
