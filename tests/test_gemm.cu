#include "kernels.cuh"
#include "weights.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <vector>

namespace {

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err__ = (call);                                             \
        if (err__ != cudaSuccess) {                                             \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,  \
                         cudaGetErrorString(err__));                            \
            std::exit(1);                                                       \
        }                                                                       \
    } while (0)

uint32_t xorshift32(uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

float rand_sym(uint32_t& s, float amp) {
    uint32_t u = xorshift32(s);
    float f = (static_cast<int32_t>(u) / 2147483648.0f);
    return f * amp;
}

struct ErrStats {
    double max_abs = 0.0;
    double mean_abs = 0.0;
    double cos_sim = 0.0;
};

ErrStats compare_bf16(const std::vector<__nv_bfloat16>& ref,
                      const std::vector<__nv_bfloat16>& got) {
    double max_abs = 0.0;
    double sum_abs = 0.0;
    double dot = 0.0, n_ref = 0.0, n_got = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double a = __bfloat162float(ref[i]);
        double b = __bfloat162float(got[i]);
        double d = std::fabs(a - b);
        if (d > max_abs) max_abs = d;
        sum_abs += d;
        dot += a * b;
        n_ref += a * a;
        n_got += b * b;
    }
    ErrStats st;
    st.max_abs = max_abs;
    st.mean_abs = sum_abs / static_cast<double>(ref.size());
    st.cos_sim = dot / (std::sqrt(n_ref) * std::sqrt(n_got) + 1e-12);
    return st;
}

void make_test_inputs(int M_max, int K, uint32_t& rng, std::vector<__nv_bfloat16>& h_x) {
    h_x.resize(static_cast<size_t>(M_max) * K);
    for (size_t i = 0; i < h_x.size(); ++i) {
        h_x[i] = __float2bfloat16(rand_sym(rng, 1.5f));
    }
}

void make_w4_weights(int N, int K, uint32_t& rng,
                     std::vector<uint8_t>& raw_w, std::vector<uint8_t>& raw_s) {
    raw_w.resize(static_cast<size_t>(N) * (K / 2));
    raw_s.resize(static_cast<size_t>(N) * (K / 128) * 2);
    for (size_t i = 0; i + 4 <= raw_w.size(); i += 4) {
        uint32_t r = xorshift32(rng);
        std::memcpy(raw_w.data() + i, &r, 4);
    }
    for (size_t i = 0; i < raw_s.size(); i += 2) {
        __half h = __float2half(rand_sym(rng, 0.02f));
        std::memcpy(raw_s.data() + i, &h, 2);
    }
}

void make_w8_weights(int N, int K, uint32_t& rng,
                     std::vector<uint8_t>& raw_w, std::vector<uint8_t>& raw_s) {
    raw_w.resize(static_cast<size_t>(N) * K);
    raw_s.resize(static_cast<size_t>(N) * (K / 128) * 2);
    for (size_t i = 0; i + 4 <= raw_w.size(); i += 4) {
        uint32_t r = xorshift32(rng);
        std::memcpy(raw_w.data() + i, &r, 4);
    }
    for (size_t i = 0; i < raw_s.size(); i += 2) {
        __half h = __float2half(rand_sym(rng, 0.002f));
        std::memcpy(raw_s.data() + i, &h, 2);
    }
}

}  // namespace

int main() {
    qwen::init_kernel_attributes();
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    uint32_t rng = 0x12345678u;
    const int Ms[] = {1, 2, 5, 8, 13, 16, 17, 32, 128, 512};

    struct Shape {
        const char* name;
        int N;
        int K;
        bool is_w8;
        int count_per_step;
    };

    const Shape shapes[] = {
        {"in_proj_qkvz", 16384, 5120, false, 48},
        {"out_proj",     5120,  6144, false, 48},
        {"qkv_proj",     14336, 5120, false, 16},
        {"o_proj",       5120,  6144, false, 16},
        {"gate_up_proj", 34816, 5120, false, 64},
        {"down_proj",    5120, 17408, false, 64},
        {"draft_lm_head",40960, 5120, true,   0},
        {"lm_head",     248320, 5120, true,   1},
    };

    const int correctness_idx[] = {1, 4, 5, 6, 7};
    int failures = 0;

    std::printf("=== GEMM Correctness Tests ===\n");
    for (int si : correctness_idx) {
        const Shape& sh = shapes[si];
        // For lm_head correctness use M up to 32 to keep host validation fast; benchmark tests full M
        std::vector<__nv_bfloat16> h_x;
        make_test_inputs(512, sh.K, rng, h_x);

        std::vector<uint8_t> raw_w, raw_s;
        if (sh.is_w8) make_w8_weights(sh.N, sh.K, rng, raw_w, raw_s);
        else          make_w4_weights(sh.N, sh.K, rng, raw_w, raw_s);

        auto marlin_w = sh.is_w8
            ? qwen::repack_w8_to_marlin(raw_w.data(), sh.N, sh.K)
            : qwen::repack_w4_to_marlin(raw_w.data(), sh.N, sh.K);
        auto marlin_s = qwen::repack_scales_to_marlin(raw_s.data(), sh.N, sh.K);

        __nv_bfloat16 *d_x = nullptr, *d_ref = nullptr, *d_got = nullptr;
        uint32_t *d_rw = nullptr, *d_mw = nullptr;
        uint16_t *d_rs = nullptr, *d_ms = nullptr;

        CUDA_CHECK(cudaMalloc(&d_x, static_cast<size_t>(512) * sh.K * 2));
        CUDA_CHECK(cudaMalloc(&d_ref, static_cast<size_t>(512) * sh.N * 2));
        CUDA_CHECK(cudaMalloc(&d_got, static_cast<size_t>(512) * sh.N * 2));
        CUDA_CHECK(cudaMalloc(&d_rw, raw_w.size()));
        CUDA_CHECK(cudaMalloc(&d_mw, marlin_w.size()));
        CUDA_CHECK(cudaMalloc(&d_rs, raw_s.size()));
        CUDA_CHECK(cudaMalloc(&d_ms, marlin_s.size()));

        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_rw, raw_w.data(), raw_w.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_mw, marlin_w.data(), marlin_w.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_rs, raw_s.data(), raw_s.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ms, marlin_s.data(), marlin_s.size(), cudaMemcpyHostToDevice));

        for (int M : Ms) {
            if (sh.N > 50000 && M > 32) continue;
            if (sh.is_w8) {
                qwen::launch_w8a16_linear(d_x, d_rw, d_rs, d_ref, M, sh.N, sh.K, stream);
                qwen::launch_w8a16_marlin(d_x, d_mw, d_ms, d_got, M, sh.N, sh.K, stream);
            } else {
                qwen::launch_w4a16_linear(d_x, d_rw, d_rs, d_ref, M, sh.N, sh.K, stream);
                qwen::launch_w4a16_marlin(d_x, d_mw, d_ms, d_got, M, sh.N, sh.K, stream);
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));

            size_t elems = static_cast<size_t>(M) * sh.N;
            std::vector<__nv_bfloat16> h_ref(elems), h_got(elems);
            CUDA_CHECK(cudaMemcpy(h_ref.data(), d_ref, elems * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_got.data(), d_got, elems * 2, cudaMemcpyDeviceToHost));

            ErrStats st = compare_bf16(h_ref, h_got);
            bool ok = (st.cos_sim > 0.99995) && (st.mean_abs < 0.02);
            if (!ok) ++failures;
            std::printf("%-4s %-13s [%6d,%5d] M=%3d: max_abs=%.4f mean_abs=%.5f cos=%.6f %s\n",
                        sh.is_w8 ? "W8" : "W4", sh.name, sh.N, sh.K, M,
                        st.max_abs, st.mean_abs, st.cos_sim, ok ? "PASS" : "FAIL");
        }

        cudaFree(d_x); cudaFree(d_ref); cudaFree(d_got);
        cudaFree(d_rw); cudaFree(d_mw); cudaFree(d_rs); cudaFree(d_ms);
    }

    if (failures > 0) {
        std::fprintf(stderr, "GEMM correctness FAILED (%d cases)\n", failures);
        return 1;
    }

    std::printf("\n=== GEMM Microbenchmark (qwen3.8-pi shapes, RTX 3090) ===\n");
    const int bench_Ms[] = {1, 5, 128, 512};
    double model_ms[4] = {0.0, 0.0, 0.0, 0.0};

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    for (const Shape& sh : shapes) {
        std::vector<__nv_bfloat16> h_x;
        make_test_inputs(512, sh.K, rng, h_x);
        std::vector<uint8_t> raw_w, raw_s;
        if (sh.is_w8) make_w8_weights(sh.N, sh.K, rng, raw_w, raw_s);
        else          make_w4_weights(sh.N, sh.K, rng, raw_w, raw_s);

        auto marlin_w = sh.is_w8
            ? qwen::repack_w8_to_marlin(raw_w.data(), sh.N, sh.K)
            : qwen::repack_w4_to_marlin(raw_w.data(), sh.N, sh.K);
        auto marlin_s = qwen::repack_scales_to_marlin(raw_s.data(), sh.N, sh.K);

        __nv_bfloat16 *d_x = nullptr, *d_out = nullptr;
        uint32_t *d_mw = nullptr;
        uint16_t *d_ms = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x, static_cast<size_t>(512) * sh.K * 2));
        CUDA_CHECK(cudaMalloc(&d_out, static_cast<size_t>(512) * sh.N * 2));
        CUDA_CHECK(cudaMalloc(&d_mw, marlin_w.size()));
        CUDA_CHECK(cudaMalloc(&d_ms, marlin_s.size()));
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_mw, marlin_w.data(), marlin_w.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ms, marlin_s.data(), marlin_s.size(), cudaMemcpyHostToDevice));

        double weight_bytes = static_cast<double>(marlin_w.size() + marlin_s.size());

        for (int mi = 0; mi < 4; ++mi) {
            int M = bench_Ms[mi];
            int warmup = (M <= 16) ? 10 : 5;
            int iters = (M <= 16) ? 50 : 20;
            for (int w = 0; w < warmup; ++w) {
                if (sh.is_w8) qwen::launch_w8a16_marlin(d_x, d_mw, d_ms, d_out, M, sh.N, sh.K, stream);
                else          qwen::launch_w4a16_marlin(d_x, d_mw, d_ms, d_out, M, sh.N, sh.K, stream);
            }
            CUDA_CHECK(cudaEventRecord(ev0, stream));
            for (int it = 0; it < iters; ++it) {
                if (sh.is_w8) qwen::launch_w8a16_marlin(d_x, d_mw, d_ms, d_out, M, sh.N, sh.K, stream);
                else          qwen::launch_w4a16_marlin(d_x, d_mw, d_ms, d_out, M, sh.N, sh.K, stream);
            }
            CUDA_CHECK(cudaEventRecord(ev1, stream));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float total_ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&total_ms, ev0, ev1));
            double ms = total_ms / iters;
            double gbps = weight_bytes / (ms * 1e6);
            double tflops = (2.0 * M * sh.N * sh.K) / (ms * 1e9);
            std::printf("%-4s %-13s [%6d,%5d] M=%3d: %6.3f ms | %6.1f GB/s | %5.2f TFLOP/s\n",
                        sh.is_w8 ? "W8" : "W4", sh.name, sh.N, sh.K, M, ms, gbps, tflops);
            model_ms[mi] += ms * sh.count_per_step;
        }

        cudaFree(d_x); cudaFree(d_out); cudaFree(d_mw); cudaFree(d_ms);
    }

    std::printf("\nProjected total model linear GEMM time:\n");
    for (int mi = 0; mi < 4; ++mi) {
        std::printf("  M=%3d: %.2f ms\n", bench_Ms[mi], model_ms[mi]);
    }

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaStreamDestroy(stream));
    return 0;
}
