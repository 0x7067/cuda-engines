// Include the implementation to exercise its private kernel under racecheck.
#include "vision.cu"
#include <cstdlib>

static void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "CUDA error %s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

int main() {
    using B = __nv_bfloat16;
    using V = inkling::VisionConfig;
    constexpr int d = V::HIDDEN;
    // A constant row and a row with mean 2 and variance 1. With unit
    // weights and zero bias the BF16 results are exactly 0 and ±1.
    std::vector<B> data(4 * d, B(0.f));
    for (int i = 0; i < d; ++i) {
        data[i] = B(3.f);
        data[d + i] = B(i % 2 ? 3.f : 1.f);
        data[2 * d + i] = B(1.f);
    }
    B* x = nullptr;
    check(cudaMalloc(&x, 6 * d * sizeof(B)));
    check(cudaMemcpy(x, data.data(), data.size() * sizeof(B), cudaMemcpyHostToDevice));
    B* out = x + 4 * d;
    check(cudaMemset(out, 0xff, 2 * d * sizeof(B)));
    inkling::vision_layernorm_kernel<<<2, 256>>>(
        x, x + 2 * d, x + 3 * d, out, 2, d, V::LN_EPS);
    check(cudaGetLastError());
    check(cudaMemcpy(data.data(), out, 2 * d * sizeof(B), cudaMemcpyDeviceToHost));
    check(cudaFree(x));
    for (int i = 0; i < 2 * d; ++i) {
        float expected = i < d ? 0.f : (i % 2 ? 1.f : -1.f);
        if (float(data[i]) != expected) {
            std::fprintf(stderr, "At %d expected %g, observed %g\n", i, expected, float(data[i]));
            return 1;
        }
    }
    std::printf("Inkling vision LayerNorm: %d values EXACT\n", 2 * d);
}
