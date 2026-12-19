// Synthetic SM86 Q4_K verifier. Compile against the pinned diagnostic checkout.
// Include the actual file so the benchmark and the server instantiate the same kernels.
#define GLIMMER_TENSOR_TEST
#include "ggml-cuda/mmq-few.cu"
#include <cmath>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK(x) do { auto err = (x); if (err != cudaSuccess) { \
    fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(err)); exit(2); } } while (0)

static_assert(MMQ_FEW_Q8_1_INT4 == 144 && sizeof(block_q4_K) == 144);

template<class T>
static T * allocate(int count) {
    T * data;
    CHECK(cudaMalloc(&data, size_t(count)*sizeof(T)));
    return data;
}

static __device__ uint32_t advance(uint32_t & s) {
    s = 1664525u*s + 1013904223u;
    return s ^ (s >> 9);
}

static __global__ void fill_weights(block_q4_K * x, int n) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t s = i + 47;
    auto & b = x[i];
    const unsigned m = i % 64;
    for (int j = 0; j < 4; ++j) {
        b.scales[j] = 1;
        b.scales[j+4] = m | ((m >> 4) << 6);
        b.scales[j+8] = 1 | ((m & 15) << 4);
    }
    for (int j = 0; j < 128; ++j) b.qs[j] = uint8_t(advance(s) >> 20);
    const float d = (advance(s) % 8192)*0.00000021f;
    b.dm = make_half2(d, (advance(s) % 8192)*0.0000019f);
}

// Exercise the packed activation layout directly. Independent, finite scales
// and sums of different magnitudes stress rounding in the minimum correction.
static __global__ void fill_activations(int4 * y, int n) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t s = i*13 + 17;
    if (i % MMQ_FEW_Q8_1_INT4 < 128) {
        for (int j = 0; j < 16; ++j) ((int8_t *)(y+i))[j] = int(advance(s) % 255) - 127;
    } else {
        for (int j = 0; j < 4; ++j) {
            const float d = (advance(s) % 8192)*0.0000023f;
            const int sum = int(advance(s) % 8192) - 4096;
            ((half2 *)(y+i))[j] = make_half2(d, ldexpf(sum*0.00005f, int(advance(s) % 12) - 8));
        }
    }
}

// Repack just column c into column zero, zeroing all padding. The reference
// always runs one column with the normal two-unit, 16-row tensor kernel.
static __global__ void isolate(const int4 * y, int4 * single, int groups, int c) {
    const int j = threadIdx.x;
    const int slot = c % 8;
    y += (blockIdx.x*groups + c/8)*MMQ_FEW_Q8_1_INT4;
    int4 v = {};
    if (j < 128 && j % 32 < 4) {
        v = y[j + slot*4];
    } else if (128 <= j && j < 132) {
        const int4 ds = y[j + 4*(slot/2)];
        v.x = (slot & 1) ? ds.y : ds.x;
        v.z = (slot & 1) ? ds.w : ds.z;
    }
    single[blockIdx.x*MMQ_FEW_Q8_1_INT4 + j] = v;
}

template<int groups, int height = 1, bool uniform = false>
static void tensor(const block_q4_K * x, const int4 * y, float * out, int units, int rows, int cols) {
    constexpr int shared = mmq_few_nbytes_shared(GGML_TYPE_Q4_K, groups, height, false);
    constexpr bool paired = height == 2 || groups == 3;
    mul_mat_q_few<GGML_TYPE_Q4_K, groups, height, false, false, paired, uniform>
        <<<rows/(16*height), dim3(32, 4), shared>>>((const char *) x, y, nullptr, nullptr, out,
            units, rows, cols, units*sizeof(block_q4_K), rows, 1, 0, 0, 1, 0, 0, true, nullptr, GGML_TYPE_F32);
}

template<int groups>
static bool compare(int k, int rows, int cols, int iterations) {
    const int units = k/256;
    const int ny = units*groups*MMQ_FEW_Q8_1_INT4;
    auto x = allocate<block_q4_K>(rows*units);
    auto y = allocate<int4>(ny);
    auto single = allocate<int4>(ny/groups);
    // Guard the entire padded group and an extra column beyond it.
    auto out = allocate<float>((8*groups+1)*rows);
    std::vector<float> expected((8*groups+1)*rows), actual(expected.size());
    const size_t bytes = actual.size()*sizeof(float);
    fill_weights<<<(rows*units+255)/256, 256>>>(x, rows*units);
    fill_activations<<<(ny+255)/256, 256>>>(y, ny);
    CHECK(cudaMemset(out, 0xff, bytes));
    for (int c = 0; c < cols; ++c) {
        isolate<<<units, MMQ_FEW_Q8_1_INT4>>>(y, single, groups, c);
        tensor<1>(x, single, out+c*rows, units, rows, 1);
    }
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(expected.data(), out, bytes, cudaMemcpyDeviceToHost));
    if (!std::all_of(expected.begin(), expected.begin() + cols*rows, [](float f){ return std::isfinite(f); })) {
        fprintf(stderr, "invalid serial result\n");
        exit(2);
    }
    cudaEvent_t start, end;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&end));
    bool passed = true;
    auto run = [&](const char * name, auto launch) {
        CHECK(cudaMemset(out, 0xff, bytes));
        launch();
        CHECK(cudaGetLastError());
        CHECK(cudaMemcpy(actual.data(), out, bytes, cudaMemcpyDeviceToHost));
        if (memcmp(actual.data(), expected.data(), bytes) != 0) {
            size_t i = 0;
            while (!memcmp(&actual[i], &expected[i], sizeof(float))) ++i;
            fprintf(stderr, "%dx%d cols=%d %s DIFF row=%zu col=%zu %.9g vs %.9g\n",
                    k, rows, cols, name, i%rows, i/rows, actual[i], expected[i]);
            passed = false;
            return;
        }
        float ms[5];
        for (auto & time : ms) {
            CHECK(cudaEventRecord(start));
            for (int i = 0; i < iterations; ++i) launch();
            CHECK(cudaEventRecord(end));
            CHECK(cudaEventSynchronize(end));
            CHECK(cudaEventElapsedTime(&time, start, end));
        }
        std::sort(ms, ms+5);
        printf("%dx%d cols=%d %s EXACT %.2f us\n", k, rows, cols, name, 1000*ms[2]/iterations);
    };
    if constexpr (groups == 2) {
        run("paired", [&]{ tensor<2, 2>(x, y, out, units, rows, cols); });
        run("uniform-tall", [&]{ tensor<2, 2, true>(x, y, out, units, rows, cols); });
    } else {
        run("paired", [&]{ tensor<groups>(x, y, out, units, rows, cols); });
    }
    if constexpr (groups == 1) {
        run("uniform", [&]{ tensor<1, 1, true>(x, y, out, units, rows, cols); });
    } else {
        run("uniform-dense", [&]{
            glimmer_mmq_dense<groups><<<rows/16, dim3(32, 4), 4*2*16*sizeof(block_q4_K)>>>(
                (const int4 *) x, y, out, units, cols, rows);
        });
    }
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(end));
    CHECK(cudaFree(x));
    CHECK(cudaFree(y));
    CHECK(cudaFree(single));
    CHECK(cudaFree(out));
    return passed;
}

int main(int argc, char ** argv) {
    const int iterations = argc > 1 ? atoi(argv[1]) : 20;
    const bool all = argc == 3 && !strcmp(argv[2], "--all");
    if (iterations < 1 || (argc > 2 && !all)) return 2;
    bool passed = true;
    for (auto shape : {std::pair{6656, 19968}, {19968, 6656}, {6656, 4096}, {4096, 6656}}) {
        for (int c = all ? 1 : 4; c <= 24; c += all ? 1 : 4) {
            const int k = shape.first, rows = shape.second;
            if (c <= 8) passed &= compare<1>(k, rows, c, iterations);
            else if (c <= 16) passed &= compare<2>(k, rows, c, iterations);
            else passed &= compare<3>(k, rows, c, iterations);
        }
    }
    return passed ? 0 : 1;
}
