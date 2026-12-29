#include "hc.cuh"

#include <cublas_v2.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CHECK(expr) do { if (int rc = (expr)) { std::fprintf(stderr, "%s failed (%d)\n", #expr, rc); std::exit(1); } } while (0)

template<int K, int M>
static bool check(cublasHandle_t handle, std::mt19937 & rng) {
    constexpr int n = 3072;
    std::vector<float> a(K*M), b(K*n), baseline(M*n), actual(M*n);
    float *wa, *wb, *reference, *candidate;
    CHECK(cudaMalloc(&wa, a.size()*sizeof(float)));
    CHECK(cudaMalloc(&wb, b.size()*sizeof(float)));
    CHECK(cudaMalloc(&reference, baseline.size()*sizeof(float)));
    CHECK(cudaMalloc(&candidate, actual.size()*sizeof(float)));
    const float one = 1.0f, zero = 0.0f;
    std::uniform_real_distribution<float> value(-3.0f, 3.0f);
    for (int i = 0; i < 32; ++i) {
        for (auto & x : a) x = value(rng);
        for (auto & x : b) x = value(rng);
        // Include signed zero and subnormals under the backend fast-math flags.
        for (int t = 0; t < K*24; ++t) b[t] = t < K*8 ? 0.0f : (t < K*16 ? -0.0f : 0x1p-135f);
        CHECK(cudaMemcpy(wa, a.data(), a.size()*sizeof(float), cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(wb, b.data(), b.size()*sizeof(float), cudaMemcpyHostToDevice));
        CHECK(cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, M, n, K, &one, wa, K, wb, K, &zero, reference, M));
        nemo_hc_launch<K, M>(nullptr, wa, wb, candidate);
        CHECK(cudaGetLastError());
        CHECK(cudaMemcpy(baseline.data(), reference, baseline.size()*sizeof(float), cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(actual.data(), candidate, actual.size()*sizeof(float), cudaMemcpyDeviceToHost));
        for (size_t j = 0; j < actual.size(); ++j) {
            if (std::memcmp(&baseline[j], &actual[j], sizeof(float))) {
                std::fprintf(stderr, "K=%d M=%d i=%d j=%zu expected %a got %a\n", K, M, i, j, baseline[j], actual[j]);
                return false;
            }
        }
    }
    CHECK(cudaFree(wa));
    CHECK(cudaFree(wb));
    CHECK(cudaFree(reference));
    CHECK(cudaFree(candidate));
    std::printf("HC K=%d M=%d N=%d: %zu values EXACT\n", K, M, n, 32*actual.size());
    return true;
}

int main() {
    cublasHandle_t handle;
    CHECK(cublasCreate(&handle));
    CHECK(cublasSetMathMode(handle, CUBLAS_TF32_TENSOR_OP_MATH));
    std::mt19937 rng(131);
    bool ok = check<3, 1>(handle, rng);
    ok &= check<3, 3>(handle, rng);
    ok &= check<1, 3>(handle, rng);
    CHECK(cublasDestroy(handle));
    return !ok;
}
