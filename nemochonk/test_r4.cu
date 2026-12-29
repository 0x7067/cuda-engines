#include "r4.cuh"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>

static void check(cudaError_t rc) {
    if (rc != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(rc));
        std::exit(1);
    }
}

// Independent scalar reference from signed odd IQ3_S values before repacking.
static constexpr int blocks = 1536;
static __global__ void score(const uint8_t * packed, const float * input, float * scores) {
    const int lane = threadIdx.x;
    const int i = 32 * blockIdx.x + lane;
    float x[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) x[j] = input[8 * i + j];
    scores[i] = nemo_r4_iq3s_dot(packed + 144 * blockIdx.x, x, lane);
}

int main() {
    uint8_t *packed;
    float *input, *scores;
    check(cudaMallocManaged(&packed, blocks * 144));
    check(cudaMallocManaged(&input, blocks * 256 * sizeof(float)));
    check(cudaMallocManaged(&scores, blocks * 32 * sizeof(float)));
    std::array<float, blocks * 32> expected{};
    std::mt19937 rng(5683);
    std::uniform_real_distribution<float> activation(-2.0f, 2.0f);
    for (int b = 0; b < blocks; ++b) {
        auto * p = packed + 144 * b;
        const float scale = (rng() % 1024) / 65536.0f;
        std::memcpy(p, &scale, sizeof(scale));
        for (int g = 0; g < 8; ++g) {
            p[4 + g] = 1 + 2 * (rng() % 16);
            for (int j = 0; j < 32; ++j) {
                // Four pairs per word, lower 16 values in the low halves.
                const int pos = 32 * g + j;
                const int code = rng() % 16;
                const int value = (code & 8 ? -1 : 1) * (1 + 2 * (code & 7));
                const int byte = 16 + 16*g + (j%16)/4*4 + (j/16)*2 + (j%4)/2;
                if (j % 2) p[byte] |= code << 4;
                else p[byte] = code;
                const float x = input[256*b + pos] = activation(rng);
                float &dot = expected[32*b + pos/8];
                dot = std::fma(float(value), x, dot);
                if (j%8 == 7) dot *= scale * p[4 + g];
            }
        }
    }
    score<<<blocks,32>>>(packed, input, scores);
    check(cudaDeviceSynchronize());
    for (int i = 0; i < blocks * 32; ++i) {
        if (std::memcmp(&expected[i], &scores[i], sizeof(float))) {
            std::fprintf(stderr, "R4 block %d lane %d: expected %a got %a\n",
                         i/32, i%32, expected[i], scores[i]);
            return 1;
        }
    }
    check(cudaFree(scores));
    check(cudaFree(input));
    check(cudaFree(packed));
    std::puts("DMTP5 R4 IQ3_S candidate scores, 49152 lane dots EXACT");
}
