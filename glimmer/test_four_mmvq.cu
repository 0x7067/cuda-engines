// Run the real single-column and multi-column kernels on the same inputs.
// Link with --gc-sections so no server or ggml runtime is needed.
#define GLIMMER_MMVQ_TEST
#include "ggml-cuda/mmvq.cu"
#include <cstdio>
#include <cstdlib>
#include <vector>

#define TEST_CUDA(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
    fprintf(stderr, "%s failed: %s\n", #call, cudaGetErrorString(e)); std::exit(1); } } while (0)

template<class T> static T * device(size_t count) {
    T * p;
    TEST_CUDA(cudaMalloc(&p, count*sizeof(T)));
    return p;
}

static __device__ unsigned next_bits(unsigned & state) {
    state = state*1664525u + 1013904223u;
    return state >> 16;
}

static __global__ void synthesize(block_q4_K * x, int nx, block_q8_1 * y, int ny) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    unsigned state = i + 73;
    if (i < nx) {
        const unsigned m = i%64;
        for (int j = 0; j < 4; ++j) {
            x[i].scales[j] = 1;
            x[i].scales[j+4] = m | ((m >> 4) << 6);
            x[i].scales[j+8] = 1 | (m << 4);
        }
        for (auto & q : x[i].qs) q = next_bits(state);
        const float d = next_bits(state)*0.00000013f;
        x[i].dm = make_half2(d, next_bits(state)*0.00000019f);
    }
    if (i < ny) {
        for (auto & q : y[i].qs) q = int(next_bits(state)%255)-127;
        y[i].ds = make_half2(next_bits(state)*0.00000023f, 0.f);
    }
}

static void compare(int k, int n) {
    const int blocks = k/QK_K;
    const int sy = GGML_PAD(k, MATRIX_ROW_PADDING)/QK8_1;
    auto * x = device<block_q4_K>(n*blocks);
    auto * y = device<block_q8_1>(16*sy);
    auto * d = device<float>(16*n);
    auto * packed = device<glimmer_imma_input>(8*blocks);
    const int count = std::max(n*blocks, 16*sy);
    synthesize<<<(count+255)/256, 256>>>(x, n*blocks, y, 16*sy);
    TEST_CUDA(cudaGetLastError());

    std::vector<uint32_t> ref(n*16), out(n*16);
    constexpr int rows = calc_rows_per_block(GGML_TYPE_Q4_K, 1, MMVQ_PARAMETERS_GENERIC);
    const uint3 one = make_uint3(1, 0, 1);
    for (int j = 0; j < 16; ++j) {
        mul_mat_vec_q<GGML_TYPE_Q4_K, 1, false><<<n/rows, dim3(32, 4)>>>(x, y+j*sy, nullptr,
            ggml_cuda_mm_fusion_args_device{}, d+j*n, GGML_TYPE_F32, k, n, one, blocks, sy, n, one, 0, 0, 0, one, 0, 0, 0, 0);
    }
    TEST_CUDA(cudaGetLastError());
    TEST_CUDA(cudaMemcpy(ref.data(), d, ref.size()*sizeof(float), cudaMemcpyDeviceToHost));

    auto check = [&](const char * name, int cols, auto launch) {
        TEST_CUDA(cudaMemset(d, 0xff, 16*n*sizeof(float)));
        launch();
        TEST_CUDA(cudaGetLastError());
        TEST_CUDA(cudaMemcpy(out.data(), d, n*16*sizeof(float), cudaMemcpyDeviceToHost));
        for (int i = 0; i < n*16; ++i) {
            const uint32_t expected = i < n*cols ? ref[i] : 0xffffffffu;
            if (expected == out[i]) continue;
            fprintf(stderr, "%s K=%d N=%d cols=%d mismatch at %d: %08x vs %08x\n",
                name, k, n, cols, i, expected, out[i]);
            std::exit(2);
        }
    };
    auto test = [&](auto tag) {
        constexpr int cols = decltype(tag)::value;
        check("uniform", cols, [&] {
            glimmer_uniform_mmvq<cols, 4><<<n/4, dim3(32, 4)>>>(x, y, d, blocks, blocks, sy, n);
        });
        if constexpr (cols == 8) {
            check("uniform2", cols, [&] {
                glimmer_uniform_mmvq<cols, 2><<<n/2, dim3(32, 4)>>>(x, y, d, blocks, blocks, sy, n);
            });
        }
        if constexpr (cols == 8 || cols == 12) {
            check("imma", cols, [&] {
                glimmer_imma_pack<<<dim3(blocks, cols == 8 ? 1 : 2), 128>>>(y, packed, blocks, sy, cols);
                TEST_CUDA(cudaGetLastError());
                glimmer_imma_mmvq<cols><<<n/16, dim3(32, 8)>>>(x, packed, d, blocks, n);
            });
        }
    };
    test(std::integral_constant<int, 4>{});
    test(std::integral_constant<int, 5>{});
    test(std::integral_constant<int, 6>{});
    test(std::integral_constant<int, 7>{});
    test(std::integral_constant<int, 8>{});
    test(std::integral_constant<int, 9>{});
    test(std::integral_constant<int, 10>{});
    test(std::integral_constant<int, 11>{});
    test(std::integral_constant<int, 12>{});
    for (int cols = 13; cols <= 16; ++cols) {
        check("imma-wide", cols, [&] {
            glimmer_imma_pack<<<dim3(blocks, 2), 128>>>(y, packed, blocks, sy, cols);
            TEST_CUDA(cudaGetLastError());
            const auto kernel = blocks == 26 ? glimmer_imma_wide<26> :
                                blocks == 78 ? glimmer_imma_wide<78> : glimmer_imma_wide<16>;
            kernel<<<n/16, dim3(32, 8)>>>(x, packed, d, cols, n);
        });
    }
    TEST_CUDA(cudaFree(packed));
    TEST_CUDA(cudaFree(d));
    TEST_CUDA(cudaFree(y));
    TEST_CUDA(cudaFree(x));
    printf("K=%d N=%d MMVQ 4..12 and IMMA 8/12..16 EXACT\n", k, n);
}

int main() {
    compare(6656, 19968);
    compare(19968, 6656);
    compare(6656, 4096);
    compare(4096, 6656);
    compare(6656, 256);
}
