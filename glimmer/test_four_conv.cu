#include <cuda_runtime.h>
#include "conv.cuh"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CHECK(call) do { \
    const cudaError_t status = (call); \
    if (status != cudaSuccess) { \
        std::fprintf(stderr, "%s failed with %s\n", #call, cudaGetErrorString(status)); \
        std::exit(1); \
    } \
} while (0)

namespace {

constexpr int channels = 6656;
constexpr int group_size = 16;
constexpr int groups = channels / group_size;
constexpr int max_sessions = 4;
constexpr int max_width = 6;
constexpr int max_rows = max_sessions * max_width;

float * upload(const std::vector<float> & values) {
    float * device;
    const size_t bytes = values.size() * sizeof(float);
    CHECK(cudaMalloc(&device, bytes));
    CHECK(cudaMemcpy(device, values.data(), bytes, cudaMemcpyHostToDevice));
    return device;
}

// Reproduce the separate FP32 add, multiply and sum from the unfused graph.
// A sequence starts with a zero-padded tap even when another sequence precedes it.
float reference(const std::vector<float> & hidden, const std::vector<float> & dynamic,
                const std::vector<float> & base, int row, int pos, int channel, int side) {
    volatile float terms[2];
    for (int tap = 0; tap < 2; ++tap) {
        const int plane = side * 2 + tap;
        const int coeff = (row * 4 + plane) * groups + channel / group_size;
        const volatile float weight = dynamic[coeff] + base[plane * channels + channel];
        const float value = pos >= tap ? hidden[(row - tap) * channels + channel] : 0.0f;
        terms[tap] = weight * value;
    }
    return terms[0] + terms[1];
}

} // namespace

int main() {
    std::vector<float> hidden(max_rows * channels), dynamic(max_rows * 4 * groups);
    std::vector<float> base(4 * channels), output(max_rows * channels);
    std::mt19937 rng(0x6d);
    std::uniform_real_distribution<float> dist(-5.0f, 5.0f);
    for (auto * values : {&hidden, &base, &dynamic}) {
        for (size_t i = 0; i < values->size(); ++i) {
            (*values)[i] = i % 39 == 0 ? -0.0f : i % 27 == 0 ? 0.0f : dist(rng);
        }
    }

    // Force both signs of zero at the boundary and cancellation on the next
    // row. Contracting either product into an FMA would leave a nonzero bit.
    dynamic[0] = dynamic[groups] = dynamic[4 * groups] = dynamic[5 * groups] = 0.0f;
    hidden[0] = -0.0f;
    hidden[1] = 0.0f;
    base[0] = base[1] = 1.0f;
    base[channels] = base[channels + 1] = -1.0f;
    constexpr float delta = 0x1p-23f;
    hidden[channels + 2] = hidden[3] = 1.0f + delta;
    base[2] = base[channels + 3] = 1.0f - delta;
    hidden[2] = hidden[channels + 3] = 1.0f;
    base[channels + 2] = base[3] = -1.0f;

    auto * d_hidden = upload(hidden);
    auto * d_dynamic = upload(dynamic);
    auto * d_base = upload(base);
    float * d_output;
    CHECK(cudaMalloc(&d_output, output.size() * sizeof(float)));

    int checked = 0;
    for (int sessions = 1; sessions <= max_sessions; ++sessions) {
        for (int width = 2; width <= max_width; ++width) {
            const int rows = sessions * width;
            const size_t bytes = rows * channels * sizeof(float);
            for (int side = 0; side < 2; ++side) {
                // Poison the output so a missing write cannot pass on stale data.
                CHECK(cudaMemset(d_output, 0xff, bytes));
                glimmer_df2_conv<<<dim3(channels / 256, rows), 256>>>(
                        d_hidden, d_dynamic, d_base, d_output, width, side);
                CHECK(cudaGetLastError());
                CHECK(cudaMemcpy(output.data(), d_output, bytes, cudaMemcpyDeviceToHost));

                for (int row = 0; row < rows; ++row) {
                    for (int i = 0; i < channels; ++i) {
                        const float expected = reference(hidden, dynamic, base, row, row % width, i, side);
                        const float actual = output[row * channels + i];
                        if (std::memcmp(&expected, &actual, sizeof(float)) != 0) {
                            std::fprintf(stderr, "DF2 conv mismatch sessions=%d width=%d side=%d "
                                    "row=%d channel=%d expected=%a actual=%a\n",
                                    sessions, width, side, row, i, expected, actual);
                            return 1;
                        }
                        ++checked;
                    }
                }
            }
        }
    }
    CHECK(cudaFree(d_output));
    CHECK(cudaFree(d_base));
    CHECK(cudaFree(d_dynamic));
    CHECK(cudaFree(d_hidden));
    std::printf("DF2 convolution EXACT for %d FP32 values including signed zero\n", checked);
}
