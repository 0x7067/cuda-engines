#include "kernels.cuh"
#include "weights.hpp"

#include <cmath>
#include <cstdio>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <random>
#include <vector>

namespace {

inline __nv_bfloat16 to_bf16(float f) { return __float2bfloat16(f); }
inline float to_f32(__nv_bfloat16 b) { return __bfloat162float(b); }

float e4m3_cpu(uint8_t b) {
    int sign = (b & 0x80) ? -1 : 1;
    int exp = (b >> 3) & 0xF;
    int mant = b & 0x7;
    if (exp == 0) return sign * (mant / 512.0f);
    return sign * std::ldexp(1.0f + mant / 8.0f, exp - 7);
}

float e2m1_cpu(uint8_t nib) {
    static constexpr float LUT[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return LUT[nib & 0xFu];
}

bool test_bf16_gemm() {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    for (int M : {1, 4, 8, 37, 64}) {
        int N = 128, K = 256;
        std::vector<__nv_bfloat16> hX(M * K), hW(N * K);
        for (auto& v : hX) v = to_bf16(dist(rng));
        for (auto& v : hW) v = to_bf16(dist(rng));

        __nv_bfloat16 *dX, *dW, *dY;
        float* dYf;
        cudaMalloc(&dX, hX.size() * 2);
        cudaMalloc(&dW, hW.size() * 2);
        cudaMalloc(&dY, M * N * 2);
        cudaMalloc(&dYf, M * N * 4);
        cudaMemcpy(dX, hX.data(), hX.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dW, hW.data(), hW.size() * 2, cudaMemcpyHostToDevice);

        inkling::launch_bf16_gemm(dX, dW, dY, dYf, M, N, K, K, N, 0);
        cudaDeviceSynchronize();

        std::vector<float> hYf(M * N);
        cudaMemcpy(hYf.data(), dYf, M * N * 4, cudaMemcpyDeviceToHost);

        float max_err = 0.0f;
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                float ref = 0.0f;
                for (int k = 0; k < K; ++k) ref += to_f32(hX[m * K + k]) * to_f32(hW[n * K + k]);
                max_err = std::max(max_err, std::fabs(ref - hYf[m * N + n]));
            }
        }
        cudaFree(dX); cudaFree(dW); cudaFree(dY); cudaFree(dYf);
        if (max_err > 1e-3f) {
            std::fprintf(stderr, "BF16 GEMM FAIL M=%d max_err=%g\n", M, max_err);
            return false;
        }
    }
    std::printf("test_bf16_gemm PASS\n");
    return true;
}

bool test_nvfp4_moe() {
    constexpr int T = 2, H = inkling::InklingConfig::HIDDEN, INTER = inkling::InklingConfig::INTER_SIZE;
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(-0.2f, 0.2f);
    std::uniform_int_distribution<int> byte_d(0, 255);
    std::uniform_int_distribution<int> sc_d(0x28, 0x48);  // positive small E4M3 scales

    std::vector<__nv_bfloat16> hX(T * H);
    for (auto& v : hX) v = to_bf16(dist(rng));

    // Only populate experts 0..15 for fast test (kernel indexes topk_ids < 16)
    int E = 16;
    std::vector<uint8_t> hW13(E * 2304 * 1152), hS13(E * 2304 * 144);
    std::vector<float> hG13(E, 0.01f);
    for (auto& b : hW13) b = static_cast<uint8_t>(byte_d(rng));
    for (auto& b : hS13) b = static_cast<uint8_t>(sc_d(rng));

    std::vector<int32_t> hIds(T * 8);
    std::vector<float> hWts(T * 8, 1.0f);
    for (int i = 0; i < T * 8; ++i) hIds[i] = i % E;

    __nv_bfloat16 *dX, *dInter;
    uint8_t *dW13, *dS13;
    float *dG13, *dWts;
    int32_t* dIds;
    cudaMalloc(&dX, hX.size() * 2);
    cudaMalloc(&dInter, T * 8 * INTER * 2);
    cudaMalloc(&dW13, hW13.size());
    cudaMalloc(&dS13, hS13.size());
    cudaMalloc(&dG13, hG13.size() * 4);
    cudaMalloc(&dIds, hIds.size() * 4);
    cudaMalloc(&dWts, hWts.size() * 4);

    cudaMemcpy(dX, hX.data(), hX.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dW13, hW13.data(), hW13.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dS13, hS13.data(), hS13.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dG13, hG13.data(), hG13.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dIds, hIds.data(), hIds.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dWts, hWts.data(), hWts.size() * 4, cudaMemcpyHostToDevice);

    inkling::launch_moe_nvfp4_w13_situ(dX, dW13, dS13, dG13, dIds, dWts, nullptr, nullptr, dInter, T, 0);
    cudaDeviceSynchronize();

    std::vector<__nv_bfloat16> hInter(T * 8 * INTER);
    cudaMemcpy(hInter.data(), dInter, hInter.size() * 2, cudaMemcpyDeviceToHost);

    // Check first 32 features of (t=0, slot=0)
    float max_err = 0.0f;
    int exp_id = hIds[0];
    for (int j = 0; j < 32; ++j) {
        float acc_g = 0.0f, acc_u = 0.0f;
        for (int g = 0; g < H / 16; ++g) {
            float sg = e4m3_cpu(hS13[(exp_id * 2304 + 2 * j) * 144 + g]);
            float su = e4m3_cpu(hS13[(exp_id * 2304 + 2 * j + 1) * 144 + g]);
            float dg = 0.0f, du = 0.0f;
            for (int u = 0; u < 8; ++u) {
                uint8_t bg = hW13[(exp_id * 2304 + 2 * j) * 1152 + g * 8 + u];
                uint8_t bu = hW13[(exp_id * 2304 + 2 * j + 1) * 1152 + g * 8 + u];
                float x0 = to_f32(hX[g * 16 + 2 * u]);
                float x1 = to_f32(hX[g * 16 + 2 * u + 1]);
                dg += x0 * e2m1_cpu(bg & 0xF) + x1 * e2m1_cpu((bg >> 4) & 0xF);
                du += x0 * e2m1_cpu(bu & 0xF) + x1 * e2m1_cpu((bu >> 4) & 0xF);
            }
            acc_g += dg * sg;
            acc_u += du * su;
        }
        float gv = to_f32(to_bf16(acc_g * hG13[exp_id]));
        float uv = to_f32(to_bf16(acc_u * hG13[exp_id]));
        float sig = 1.0f / (1.0f + std::exp(-gv));
        float ref = to_f32(to_bf16(((4.0f * std::tanh(gv / 4.0f)) * sig) * (25.0f * std::tanh(uv / 25.0f)) * hWts[0]));
        max_err = std::max(max_err, std::fabs(ref - to_f32(hInter[j])));
    }
    cudaFree(dX); cudaFree(dInter); cudaFree(dW13); cudaFree(dS13); cudaFree(dG13); cudaFree(dIds); cudaFree(dWts);
    if (max_err > 5e-2f) {
        std::fprintf(stderr, "NVFP4 MoE FAIL max_err=%g\n", max_err);
        return false;
    }
    std::printf("test_nvfp4_moe PASS (max_err=%g)\n", max_err);
    return true;
}

bool test_moe_mma_grouped() {
    constexpr int T = 40;
    constexpr int H = inkling::InklingConfig::HIDDEN;
    constexpr int INTER = inkling::InklingConfig::INTER_SIZE;
    constexpr int E = 8;  // 40*8 / 8 = 40 tokens per expert (> BM=32, tests multi-batch loop!)
    std::mt19937 rng(19);
    std::uniform_real_distribution<float> dist(-0.2f, 0.2f);
    std::uniform_int_distribution<int> byte_d(0, 255);
    std::uniform_int_distribution<int> sc_d(0x28, 0x48);

    std::vector<__nv_bfloat16> hX(T * H);
    for (auto& v : hX) v = to_bf16(dist(rng));

    std::vector<uint8_t> hW13(E * 2304 * 1152), hS13(E * 2304 * 144);
    std::vector<uint8_t> hW2(E * 2304 * 576), hS2(E * 2304 * 72);
    std::vector<float> hG13(E, 0.01f), hG2(E, 0.01f);
    for (auto& b : hW13) b = static_cast<uint8_t>(byte_d(rng));
    for (auto& b : hS13) b = static_cast<uint8_t>(sc_d(rng));
    for (auto& b : hW2) b = static_cast<uint8_t>(byte_d(rng));
    for (auto& b : hS2) b = static_cast<uint8_t>(sc_d(rng));

    std::vector<int32_t> hIds(T * 8);
    std::vector<float> hWts(T * 8);
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < 8; ++k) {
            hIds[t * 8 + k] = (t + k) % E;
            hWts[t * 8 + k] = 0.1f * (1 + k);
        }
    }

    __nv_bfloat16 *dX, *dInter, *dW2Slots, *dOut;
    uint8_t *dW13, *dS13, *dW2, *dS2;
    float *dG13, *dG2, *dWts;
    int32_t *dIds, *dOff, *dSort;
    cudaMalloc(&dX, hX.size() * 2);
    cudaMalloc(&dInter, T * 8 * INTER * 2);
    cudaMalloc(&dW2Slots, T * 8 * H * 2);
    cudaMalloc(&dOut, T * H * 2);
    cudaMalloc(&dW13, hW13.size());
    cudaMalloc(&dS13, hS13.size());
    cudaMalloc(&dW2, hW2.size());
    cudaMalloc(&dS2, hS2.size());
    cudaMalloc(&dG13, hG13.size() * 4);
    cudaMalloc(&dG2, hG2.size() * 4);
    cudaMalloc(&dIds, hIds.size() * 4);
    cudaMalloc(&dWts, hWts.size() * 4);
    cudaMalloc(&dOff, 129 * 4);
    cudaMalloc(&dSort, T * 8 * 4);

    cudaMemcpy(dX, hX.data(), hX.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dW13, hW13.data(), hW13.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dS13, hS13.data(), hS13.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dW2, hW2.data(), hW2.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dS2, hS2.data(), hS2.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dG13, hG13.data(), hG13.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dG2, hG2.data(), hG2.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dIds, hIds.data(), hIds.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dWts, hWts.data(), hWts.size() * 4, cudaMemcpyHostToDevice);

    inkling::launch_moe_nvfp4_w13_situ(dX, dW13, dS13, dG13, dIds, dWts, dOff, dSort, dInter, T, 0);
    inkling::launch_moe_nvfp4_w2_combine(dInter, dW2, dS2, dG2, dIds, dOff, dSort, dW2Slots, dOut, T, 0);
    cudaDeviceSynchronize();

    std::vector<__nv_bfloat16> hInter(T * 8 * INTER), hOut(T * H);
    cudaMemcpy(hInter.data(), dInter, hInter.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(hOut.data(), dOut, hOut.size() * 2, cudaMemcpyDeviceToHost);

    // Check token 37 (second BM=32 batch!) across all 8 slots and 32 features
    float max_err_w13 = 0.0f;
    for (int t : {0, 37}) {
        for (int s = 0; s < 8; ++s) {
            int ts = t * 8 + s;
            int exp_id = hIds[ts];
            for (int j = 0; j < 32; ++j) {
                float acc_g = 0.0f, acc_u = 0.0f;
                for (int g = 0; g < H / 16; ++g) {
                    float sg = e4m3_cpu(hS13[(exp_id * 2304 + 2 * j) * 144 + g]);
                    float su = e4m3_cpu(hS13[(exp_id * 2304 + 2 * j + 1) * 144 + g]);
                    float dg = 0.0f, du = 0.0f;
                    for (int u = 0; u < 8; ++u) {
                        uint8_t bg = hW13[(exp_id * 2304 + 2 * j) * 1152 + g * 8 + u];
                        uint8_t bu = hW13[(exp_id * 2304 + 2 * j + 1) * 1152 + g * 8 + u];
                        float x0 = to_f32(hX[t * H + g * 16 + 2 * u]);
                        float x1 = to_f32(hX[t * H + g * 16 + 2 * u + 1]);
                        dg += x0 * e2m1_cpu(bg & 0xF) + x1 * e2m1_cpu((bg >> 4) & 0xF);
                        du += x0 * e2m1_cpu(bu & 0xF) + x1 * e2m1_cpu((bu >> 4) & 0xF);
                    }
                    acc_g += dg * sg;
                    acc_u += du * su;
                }
                float gv = to_f32(to_bf16(acc_g * hG13[exp_id]));
                float uv = to_f32(to_bf16(acc_u * hG13[exp_id]));
                float sig = 1.0f / (1.0f + std::exp(-gv));
                float ref = to_f32(to_bf16(((4.0f * std::tanh(gv / 4.0f)) * sig) * (25.0f * std::tanh(uv / 25.0f)) * hWts[ts]));
                max_err_w13 = std::max(max_err_w13, std::fabs(ref - to_f32(hInter[ts * INTER + j])));
            }
        }
    }

    float max_err_w2 = 0.0f;
    for (int t : {0, 37}) {
        for (int row = 0; row < 32; ++row) {
            float sum8 = 0.0f;
            for (int s = 0; s < 8; ++s) {
                int ts = t * 8 + s;
                int exp_id = hIds[ts];
                float acc = 0.0f;
                for (int g = 0; g < INTER / 16; ++g) {
                    float sc = e4m3_cpu(hS2[(exp_id * H + row) * 72 + g]);
                    float d = 0.0f;
                    for (int u = 0; u < 8; ++u) {
                        uint8_t b = hW2[(exp_id * H + row) * 576 + g * 8 + u];
                        float x0 = to_f32(hInter[ts * INTER + g * 16 + 2 * u]);
                        float x1 = to_f32(hInter[ts * INTER + g * 16 + 2 * u + 1]);
                        d += x0 * e2m1_cpu(b & 0xF) + x1 * e2m1_cpu((b >> 4) & 0xF);
                    }
                    acc += d * sc;
                }
                sum8 += to_f32(to_bf16(acc * hG2[exp_id]));
            }
            float ref = to_f32(to_bf16(sum8));
            max_err_w2 = std::max(max_err_w2, std::fabs(ref - to_f32(hOut[t * H + row])));
        }
    }

    cudaFree(dX); cudaFree(dInter); cudaFree(dW2Slots); cudaFree(dOut);
    cudaFree(dW13); cudaFree(dS13); cudaFree(dW2); cudaFree(dS2);
    cudaFree(dG13); cudaFree(dG2); cudaFree(dIds); cudaFree(dWts);
    cudaFree(dOff); cudaFree(dSort);
    if (max_err_w13 > 5e-2f || max_err_w2 > 5e-2f) {
        std::fprintf(stderr, "NVFP4 MoE MMA FAIL w13=%g w2=%g\n", max_err_w13, max_err_w2);
        return false;
    }
    std::printf("test_moe_mma_grouped PASS (w13=%g, w2=%g)\n", max_err_w13, max_err_w2);
    return true;
}

bool test_int8_linear_mma() {
    constexpr int M = 7, N = 130, K = 256;
    std::mt19937 rng(73);
    std::uniform_real_distribution<float> dist(-0.3f, 0.3f);
    std::uniform_int_distribution<int> i8d(-127, 127);

    std::vector<__nv_bfloat16> hX(M * K);
    std::vector<int8_t> hW(N * K);
    std::vector<float> hScale(N), hBias(N);
    for (auto& v : hX) v = to_bf16(dist(rng));
    for (auto& v : hW) v = static_cast<int8_t>(i8d(rng));
    for (auto& v : hScale) v = 0.005f + std::fabs(dist(rng)) * 0.02f;
    for (auto& v : hBias) v = dist(rng);

    __nv_bfloat16 *dX, *dYbf;
    int8_t* dW;
    float *dScale, *dBias, *dYf;
    cudaMalloc(&dX, hX.size() * 2);
    cudaMalloc(&dW, hW.size());
    cudaMalloc(&dScale, N * 4);
    cudaMalloc(&dBias, N * 4);
    cudaMalloc(&dYbf, M * N * 2);
    cudaMalloc(&dYf, M * N * 4);
    cudaMemcpy(dX, hX.data(), hX.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dW, hW.data(), hW.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dScale, hScale.data(), N * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dBias, hBias.data(), N * 4, cudaMemcpyHostToDevice);

    inkling::launch_int8_linear(dX, dW, dScale, dBias, dYbf, dYf, M, N, K, 30.0f, 0);
    cudaDeviceSynchronize();

    std::vector<float> hYf(M * N);
    cudaMemcpy(hYf.data(), dYf, M * N * 4, cudaMemcpyDeviceToHost);

    float max_err = 0.0f;
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) {
                acc += to_f32(hX[m * K + k]) * static_cast<float>(hW[n * K + k]);
            }
            float ref = acc * hScale[n] + hBias[n];
            ref = 30.0f * std::tanh(ref / 30.0f);
            max_err = std::max(max_err, std::fabs(ref - hYf[m * N + n]));
        }
    }
    cudaFree(dX); cudaFree(dW); cudaFree(dScale); cudaFree(dBias); cudaFree(dYbf); cudaFree(dYf);
    if (max_err > 1e-4f) {
        std::fprintf(stderr, "INT8 MMA FAIL max_err=%g\n", max_err);
        return false;
    }
    std::printf("test_int8_linear_mma PASS (max_err=%g)\n", max_err);
    return true;
}

bool test_spec_verify_sample() {
    constexpr int V = 2048;
    std::mt19937 rng(99);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

    std::vector<float> hLogits(8 * V);
    for (auto& v : hLogits) v = dist(rng);
    std::vector<int32_t> hSpec = {5, 17, 100, 512, 999, 1500, 2000};
    float temp = 0.6f;

    float *dLogits, *dProbs;
    int32_t *dSpec, *dSamples;
    cudaMalloc(&dLogits, hLogits.size() * 4);
    cudaMalloc(&dSpec, 7 * 4);
    cudaMalloc(&dProbs, 7 * 4);
    cudaMalloc(&dSamples, 8 * 4);
    cudaMemcpy(dLogits, hLogits.data(), hLogits.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dSpec, hSpec.data(), 7 * 4, cudaMemcpyHostToDevice);

    inkling::launch_spec_verify_sample_f32(dLogits, dSpec, temp, 0x123456789ABCDEF0ULL,
                                           dProbs, dSamples, V, V, 0);
    cudaDeviceSynchronize();

    std::vector<float> hProbs(7);
    std::vector<int32_t> hSamples(8);
    cudaMemcpy(hProbs.data(), dProbs, 7 * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(hSamples.data(), dSamples, 8 * 4, cudaMemcpyDeviceToHost);

    float max_err = 0.0f;
    for (int s = 0; s < 7; ++s) {
        const float* row = hLogits.data() + s * V;
        float mx = row[0];
        for (int i = 1; i < V; ++i) mx = std::max(mx, row[i]);
        double sum = 0.0;
        for (int i = 0; i < V; ++i) sum += std::exp((row[i] - mx) / temp);
        float p_ref = static_cast<float>(std::exp((row[hSpec[s]] - mx) / temp) / sum);
        max_err = std::max(max_err, std::fabs(p_ref - hProbs[s]));
        if (hSamples[s] == hSpec[s] || hSamples[s] < 0 || hSamples[s] >= V) {
            std::fprintf(stderr, "SPEC VERIFY FAIL row %d sample=%d spec=%d\n", s, hSamples[s], hSpec[s]);
            return false;
        }
    }
    if (hSamples[7] < 0 || hSamples[7] >= V) return false;
    cudaFree(dLogits); cudaFree(dSpec); cudaFree(dProbs); cudaFree(dSamples);
    if (max_err > 1e-5f) {
        std::fprintf(stderr, "SPEC VERIFY PROB FAIL max_err=%g\n", max_err);
        return false;
    }
    std::printf("test_spec_verify_sample PASS (max_err=%g)\n", max_err);
    return true;
}

}  // namespace

int main() {
    if (!test_bf16_gemm()) return 1;
    if (!test_nvfp4_moe()) return 1;
    if (!test_moe_mma_grouped()) return 1;
    if (!test_int8_linear_mma()) return 1;
    if (!test_spec_verify_sample()) return 1;
    std::printf("ALL GPU KERNEL TESTS PASS\n");
    return 0;
}
