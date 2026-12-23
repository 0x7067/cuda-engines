#include "kernels.cuh"
#include "nvfp4.cuh"
#include "weights.hpp"

#include <cmath>
#include <cstring>
#include <cstdio>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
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

// Every four-nibble word, including negative zero in every position, and
// every finite E4M3 scale. Use scalar IEEE arithmetic as an independent oracle.
__global__ void check_unpack(int* errors) {
    const uint32_t q = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t code = blockIdx.y;
    if ((code & 127) == 127) return;
    const float mag[8] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
    const int exp = (code >> 3) & 15, frac = code & 7;
    float scale = exp ? ldexpf(1.f + frac / 8.f, exp - 7) : frac / 512.f;
    if (code & 128) scale = -scale;
    float f[4];
    __nv_bfloat162 pairs[2];
    inkling::nvfp4::unpack4(q, f);
    inkling::nvfp4::scale4(q, scale, pairs);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        unsigned nib = q >> (k * 4);
        float x = mag[nib & 7];
        if (nib & 8) x = -x;
        const auto got = k & 1 ? pairs[k / 2].y : pairs[k / 2].x;
        if (__float_as_uint(f[k]) != __float_as_uint(x) ||
            __bfloat16_as_ushort(got) != __bfloat16_as_ushort(__float2bfloat16_rn(x * scale)))
            atomicAdd(errors, 1);
    }
}

bool test_nvfp4_unpack() {
    int* d = nullptr;
    if (cudaMalloc(&d, sizeof(int)) != cudaSuccess || cudaMemset(d, 0, sizeof(int)) != cudaSuccess)
        return false;
    check_unpack<<<dim3(256, 256), 256>>>(d);
    int errors = -1;
    bool ok = cudaMemcpy(&errors, d, sizeof(int), cudaMemcpyDeviceToHost) == cudaSuccess && !errors;
    cudaFree(d);
    std::printf("NVFP4 65536 words x 254 finite scales incl. signed zeros: %d bit mismatches\n", errors);
    return ok;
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

bool test_commit_conv_hist() {
    // Replay every accepted prefix one frame at a time. Arbitrary raw
    // BF16 encodings also catch any unintended floating-point conversions.
    constexpr int visits = 48, streams = 2*visits, h = 2304, kv = 1024;
    constexpr size_t history = streams*11*(h+kv), state = streams*3*(h+kv);
    std::mt19937 rng(1937);
    std::vector<uint16_t> input(history), expected(state), got(state);
    for (auto& bits : input) bits = uint16_t(rng());
    __nv_bfloat16* data;
    if (cudaMalloc(&data, (history+state)*sizeof(uint16_t)) != cudaSuccess) return false;
    bool ok = cudaMemcpy(data, input.data(), history*sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess;
    for (int keep = 1; ok && keep <= 8; ++keep) {
        for (int dim : {h, kv}) {
            const auto* src = input.data() + (dim == h ? 0 : streams*11*h);
            auto* dst = expected.data() + (dim == h ? 0 : streams*3*h);
            for (int s = 0; s < streams; ++s, src += 11*dim, dst += 3*dim) {
                if (keep == 1) std::memcpy(dst, src, 3*dim*sizeof(uint16_t));
                std::memmove(dst, dst+dim, 2*dim*sizeof(uint16_t));
                std::memcpy(dst+2*dim, src+(keep+2)*dim, dim*sizeof(uint16_t));
            }
        }
        inkling::launch_commit_conv_hist(data, data+history, data+streams*11*h,
                                         data+history+streams*3*h, visits, keep, nullptr);
        ok = cudaMemcpy(got.data(), data+history, state*sizeof(uint16_t), cudaMemcpyDeviceToHost)
             == cudaSuccess && got == expected;
        if (!ok) std::fprintf(stderr, "DSpark history commit mismatch keep=%d\n", keep);
    }
    cudaFree(data);
    if (ok) std::puts("DSpark hidden/KV history commit, 48 visits, 1..8 inputs EXACT");
    return ok;
}

bool test_hidden_sconv_prefill() {
    // Include a partial channel block and an in-place MLP residual.
    constexpr int H = 259, T = 17;
    using BF = __nv_bfloat16;
    std::vector<BF> initial((4 + T + 3 + T) * H);
    std::mt19937 rng(14);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    for (auto& v : initial) v = to_bf16(dist(rng));
    BF* w;
    if (cudaMalloc(&w, initial.size() * sizeof(BF)) != cudaSuccess) return false;
    BF* x = w + 4 * H;
    BF* state = x + T * H;
    BF* out = state + 3 * H;
    std::vector<BF> serial((3 + T) * H), batch(serial.size());
    auto run = [&](int start, int chunk, std::vector<BF>& result) {
        if (cudaMemcpy(w, initial.data(), initial.size() * sizeof(BF), cudaMemcpyHostToDevice)
            != cudaSuccess) return false;
        for (int t = 0; t < T; t += chunk) {
            BF* residual = out + t * H;
            inkling::launch_hidden_sconv(x + t * H, w, state, nullptr, nullptr, residual,
                                         residual, chunk, H, start + t, 0);
        }
        return cudaMemcpy(result.data(), state, result.size() * sizeof(BF), cudaMemcpyDeviceToHost)
               == cudaSuccess;
    };
    for (int start : {0, 1, 2, 19}) {
        if (!run(start, 1, serial) || !run(start, T, batch) ||
            std::memcmp(serial.data(), batch.data(), serial.size() * sizeof(BF))) {
            std::fprintf(stderr, "hidden convolution output or state mismatch at %d\n", start);
            cudaFree(w);
            return false;
        }
    }
    cudaFree(w);
    std::puts("test_hidden_sconv_prefill PASS (output and state EXACT)");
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

    // DSpark target verification must reproduce single-token softcapped logits.
    for (int m = 0; m < M; ++m)
        inkling::launch_int8_linear(dX + m * K, dW, dScale, dBias, nullptr, dYf + m * N,
                                    1, N, K, 30.0f, 0);
    std::vector<float> single(M * N);
    if (cudaMemcpy(single.data(), dYf, M * N * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
        single != hYf) {
        std::fprintf(stderr, "INT8 verify logits differ from single-token decode\n");
        return false;
    }

    // Uncapped draft projections use Tensor Cores even for partial tiles.
    inkling::launch_int8_linear(dX, dW, dScale, dBias, dYbf, dYf, M, N, K, 0.0f, 0);
    if (cudaMemcpy(hYf.data(), dYf, M * N * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
        return false;

    float max_err = 0.0f;
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) {
                acc += to_f32(hX[m * K + k]) * static_cast<float>(hW[n * K + k]);
            }
            float ref = acc * hScale[n] + hBias[n];
            if (!std::isfinite(hYf[m * N + n])) return false;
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

bool test_rel_attention_mma() {
    constexpr int T = 74;  // non-multiple of 64 to test tail masking too
    constexpr int START_POS = 1000;
    constexpr int TOTAL_KV = START_POS + T;
    constexpr int PAGE_SIZE = 16;
    constexpr int NUM_PAGES = (TOTAL_KV + PAGE_SIZE - 1) / PAGE_SIZE;
    constexpr int SWA_CAP = 1536;
    constexpr int H = 24;
    constexpr int KVH = 8;
    constexpr int D = 128;

    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    static constexpr float WHT4_LUT_CPU[16] = {
        -2.7326f, -2.0690f, -1.6180f, -1.2562f,
        -0.9424f, -0.6568f, -0.3881f, -0.1284f,
         0.1284f,  0.3881f,  0.6568f,  0.9424f,
         1.2562f,  1.6180f,  2.0690f,  2.7326f,
    };
    auto wht128_rademacher_cpu = [](float x[128]) {
        constexpr uint64_t SIGN_LO = 0xd53a14921020e1cdull;
        constexpr uint64_t SIGN_HI = 0x9327923f37b82f9bull;
        auto sign_bit = [&](int i) -> float {
            uint64_t w = (i < 64) ? SIGN_LO : SIGN_HI;
            return ((w >> (i & 63)) & 1ull) ? -1.0f : 1.0f;
        };
        for (int i = 0; i < 128; ++i) x[i] *= sign_bit(i);
        for (int len = 1; len < 128; len <<= 1) {
            for (int i = 0; i < 128; i += len * 2) {
                for (int j = 0; j < len; ++j) {
                    float u = x[i + j];
                    float v = x[i + j + len];
                    x[i + j] = u + v;
                    x[i + j + len] = u - v;
                }
            }
        }
        constexpr float inv_sqrt128 = 0.08838834764831845f;
        for (int i = 0; i < 128; ++i) x[i] *= inv_sqrt128 * sign_bit(i);
    };

    std::vector<__nv_bfloat16> hQ(T * H * D);
    std::vector<__nv_bfloat16> hRB(T * H * 1024);
    std::vector<__nv_bfloat16> hGate(T * H * D);
    std::vector<__nv_bfloat16> hSink(T * H);
    for (auto& v : hQ) v = __float2bfloat16_rn(dist(rng));
    for (auto& v : hRB) v = __float2bfloat16_rn(dist(rng) * 0.25f);
    for (auto& v : hGate) v = __float2bfloat16_rn(dist(rng));
    for (auto& v : hSink) v = __float2bfloat16_rn(dist(rng));

    // Local BF16 cache
    std::vector<__nv_bfloat16> hK_bf16(SWA_CAP * KVH * D), hV_bf16(SWA_CAP * KVH * D);
    for (auto& v : hK_bf16) v = __float2bfloat16_rn(dist(rng));
    for (auto& v : hV_bf16) v = __float2bfloat16_rn(dist(rng));

    // Global WHT-KV4 cache (64 B nibbles + 2 B FP16 scale per vector)
    size_t total_vecs = static_cast<size_t>(NUM_PAGES) * PAGE_SIZE * KVH;
    std::vector<uint8_t> hK_wht4(total_vecs * 64), hV_wht4(total_vecs * 64);
    std::vector<__half> hK_scale(total_vecs), hV_scale(total_vecs);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_real_distribution<float> sc_dist(0.05f, 0.4f);
    for (auto& b : hK_wht4) b = static_cast<uint8_t>(byte_dist(rng));
    for (auto& b : hV_wht4) b = static_cast<uint8_t>(byte_dist(rng));
    for (auto& s : hK_scale) s = __float2half_rn(sc_dist(rng));
    for (auto& s : hV_scale) s = __float2half_rn(sc_dist(rng));

    std::vector<int32_t> hPT(NUM_PAGES);
    for (int i = 0; i < NUM_PAGES; ++i) hPT[i] = NUM_PAGES - 1 - i;

    __nv_bfloat16 *dQ, *dRB, *dGate, *dSink, *dOut, *dK_bf16, *dV_bf16;
    uint8_t *dK_wht4, *dV_wht4;
    __half *dK_scale, *dV_scale;
    float *dSplitOut, *dSplitLse;
    int32_t *dPT;
    cudaMalloc(&dQ, hQ.size() * 2);
    cudaMalloc(&dRB, hRB.size() * 2);
    cudaMalloc(&dGate, hGate.size() * 2);
    cudaMalloc(&dSink, hSink.size() * 2);
    cudaMalloc(&dOut, hQ.size() * 2);
    cudaMalloc(&dK_bf16, hK_bf16.size() * 2);
    cudaMalloc(&dV_bf16, hV_bf16.size() * 2);
    cudaMalloc(&dK_wht4, hK_wht4.size());
    cudaMalloc(&dV_wht4, hV_wht4.size());
    cudaMalloc(&dK_scale, hK_scale.size() * sizeof(__half));
    cudaMalloc(&dV_scale, hV_scale.size() * sizeof(__half));
    cudaMalloc(&dSplitOut, 8ull * H * 32 * D * sizeof(float));
    cudaMalloc(&dSplitLse, 8ull * H * 32 * sizeof(float));
    cudaMalloc(&dPT, hPT.size() * 4);
    cudaMemcpy(dQ, hQ.data(), hQ.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dRB, hRB.data(), hRB.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dGate, hGate.data(), hGate.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dSink, hSink.data(), hSink.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dK_bf16, hK_bf16.data(), hK_bf16.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dV_bf16, hV_bf16.data(), hV_bf16.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dK_wht4, hK_wht4.data(), hK_wht4.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dV_wht4, hV_wht4.data(), hV_wht4.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dK_scale, hK_scale.data(), hK_scale.size() * sizeof(__half), cudaMemcpyHostToDevice);
    cudaMemcpy(dV_scale, hV_scale.data(), hV_scale.size() * sizeof(__half), cudaMemcpyHostToDevice);
    cudaMemcpy(dPT, hPT.data(), hPT.size() * 4, cudaMemcpyHostToDevice);

    float max_err = 0.0f;
    for (int is_local = 0; is_local <= 1; ++is_local) {
        // Test MMA prefill (T=74)
        inkling::launch_rel_attention(dQ,
                                      is_local ? static_cast<void*>(dK_bf16) : static_cast<void*>(dK_wht4),
                                      is_local ? nullptr : dK_scale,
                                      is_local ? static_cast<void*>(dV_bf16) : static_cast<void*>(dV_wht4),
                                      is_local ? nullptr : dV_scale,
                                      dRB, dGate, H * D, dSink, H,
                                      dPT, PAGE_SIZE, SWA_CAP, is_local != 0,
                                      T, START_POS, dOut, nullptr, nullptr, 0);
        cudaDeviceSynchronize();
        std::vector<__nv_bfloat16> hOut(hQ.size());
        cudaMemcpy(hOut.data(), dOut, hOut.size() * 2, cudaMemcpyDeviceToHost);

        // Also test split-K decode (T=1 at START_POS) and warp decode (T=1, split_out=nullptr)
        inkling::launch_rel_attention(dQ,
                                      is_local ? static_cast<void*>(dK_bf16) : static_cast<void*>(dK_wht4),
                                      is_local ? nullptr : dK_scale,
                                      is_local ? static_cast<void*>(dV_bf16) : static_cast<void*>(dV_wht4),
                                      is_local ? nullptr : dV_scale,
                                      dRB, dGate, H * D, dSink, H,
                                      dPT, PAGE_SIZE, SWA_CAP, is_local != 0,
                                      1, START_POS, dOut, dSplitOut, dSplitLse, 0);
        cudaDeviceSynchronize();
        std::vector<__nv_bfloat16> hOutSplit(H * D);
        cudaMemcpy(hOutSplit.data(), dOut, hOutSplit.size() * 2, cudaMemcpyDeviceToHost);

        inkling::launch_rel_attention(dQ,
                                      is_local ? static_cast<void*>(dK_bf16) : static_cast<void*>(dK_wht4),
                                      is_local ? nullptr : dK_scale,
                                      is_local ? static_cast<void*>(dV_bf16) : static_cast<void*>(dV_wht4),
                                      is_local ? nullptr : dV_scale,
                                      dRB, dGate, H * D, dSink, H,
                                      dPT, PAGE_SIZE, SWA_CAP, is_local != 0,
                                      1, START_POS, dOut, nullptr, nullptr, 0);
        cudaDeviceSynchronize();
        std::vector<__nv_bfloat16> hOutWarp(H * D);
        cudaMemcpy(hOutWarp.data(), dOut, hOutWarp.size() * 2, cudaMemcpyDeviceToHost);

        // Exercise the actual device-position dispatch used by the decode
        // graphs. An FP32 tolerance can hide a change in a BF16 bit here.
        int32_t* dPosition = nullptr;
        if (cudaMalloc(&dPosition, sizeof(int32_t)) != cudaSuccess) return false;
        auto decode = [&](int first, int offset, int rows, __nv_bfloat16* output, const int32_t* table) {
            int32_t position = first + offset;
            if (cudaMemcpy(dPosition, &position, sizeof(position), cudaMemcpyHostToDevice) != cudaSuccess)
                return false;
            inkling::launch_rel_attention(dQ + offset * H * D,
                is_local ? static_cast<void*>(dK_bf16) : static_cast<void*>(dK_wht4),
                is_local ? nullptr : dK_scale,
                is_local ? static_cast<void*>(dV_bf16) : static_cast<void*>(dV_wht4),
                is_local ? nullptr : dV_scale, dRB + offset * H * 1024,
                dGate + offset * H * D, H * D, dSink + offset * H, H, table,
                PAGE_SIZE, SWA_CAP, is_local != 0, rows, 0, dOut, dSplitOut, dSplitLse, 0, dPosition);
            return cudaGetLastError() == cudaSuccess &&
                cudaMemcpy(output, dOut, rows * H * D * 2, cudaMemcpyDeviceToHost) == cudaSuccess;
        };
        std::vector<__nv_bfloat16> serial(8 * H * D), verify(serial.size());
        for (int first : {0, 18, 49, 127, 251, 511, 1000, 1020, TOTAL_KV - 8}) {
            if (!decode(first, 0, 8, verify.data(), dPT)) return false;
            for (int i = 0; i < 8; ++i)
                if (!decode(first, i, 1, serial.data() + i * H * D, dPT)) return false;
            if (std::memcmp(serial.data(), verify.data(), serial.size() * 2)) {
                for (size_t i = 0; i < serial.size(); ++i) {
                    if (!std::memcmp(&serial[i], &verify[i], 2)) continue;
                    std::fprintf(stderr, "Attention parity failed: local=%d pos=%zu element=%zu "
                                 "serial=%.9g verify=%.9g\n", is_local, first + i / (H * D),
                                 i % (H * D), to_f32(serial[i]), to_f32(verify[i]));
                    break;
                }
                cudaFree(dPosition);
                return false;
            }
        }
        if (!is_local) {
            std::vector<int32_t> identity(NUM_PAGES);
            for (int i = 0; i < NUM_PAGES; ++i) identity[i] = i;
            const size_t bytes = identity.size() * sizeof(int32_t);
            if (cudaMemcpy(dPT, identity.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess)
                return false;
            for (int first : {0, 15, 251, 1020, TOTAL_KV - 8}) {
                if (!decode(first, 0, 8, verify.data(), dPT) ||
                    !decode(first, 0, 8, serial.data(), nullptr) ||
                    std::memcmp(serial.data(), verify.data(), serial.size() * 2)) {
                    std::fprintf(stderr, "Linear global KV differs from identity map at %d\n", first);
                    return false;
                }
            }
            if (cudaMemcpy(dPT, hPT.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess)
                return false;
        }
        cudaFree(dPosition);

        // Spot-check several (t, h) pairs against exact FP32 reference
        const float qk_scale = 1.0f / std::sqrt(128.0f);
        for (int t : {0, 15, 31, 63, 64, 73}) {
            int pos = START_POS + t;
            int k_lo = is_local ? std::max(0, pos - 1023) : 0;
            for (int h : {0, 2, 11, 23}) {
                int kvh = h / 3;
                std::vector<float> scores(pos - k_lo + 1);
                float mx = -1e30f;
                for (int kp = k_lo; kp <= pos; ++kp) {
                    float dot = 0.0f;
                    if (is_local) {
                        size_t kv_base = (static_cast<size_t>(kp % SWA_CAP) * KVH + kvh) * D;
                        for (int d = 0; d < D; ++d) {
                            dot += __bfloat162float(hQ[(t * H + h) * D + d]) * __bfloat162float(hK_bf16[kv_base + d]);
                        }
                    } else {
                        size_t vec_idx = (static_cast<size_t>(hPT[kp / PAGE_SIZE]) * PAGE_SIZE + (kp % PAGE_SIZE)) * KVH + kvh;
                        float ks = __half2float(hK_scale[vec_idx]);
                        for (int d = 0; d < D; ++d) {
                            uint8_t byte = hK_wht4[vec_idx * 64 + (d >> 1)];
                            uint8_t nib = (d & 1) ? (byte >> 4) : (byte & 0xFu);
                            dot += __bfloat162float(hQ[(t * H + h) * D + d]) * (WHT4_LUT_CPU[nib] * ks);
                        }
                    }
                    dot *= qk_scale;
                    if (pos - kp < 1024) dot += __bfloat162float(hRB[(t * H + h) * 1024 + (pos - kp)]);
                    scores[kp - k_lo] = dot;
                    mx = std::max(mx, dot);
                }
                float lsum = 0.0f;
                float acc[D] = {};
                for (int kp = k_lo; kp <= pos; ++kp) {
                    float p = std::exp(scores[kp - k_lo] - mx);
                    lsum += p;
                    if (is_local) {
                        size_t kv_base = (static_cast<size_t>(kp % SWA_CAP) * KVH + kvh) * D;
                        for (int d = 0; d < D; ++d) acc[d] += p * __bfloat162float(hV_bf16[kv_base + d]);
                    } else {
                        size_t vec_idx = (static_cast<size_t>(hPT[kp / PAGE_SIZE]) * PAGE_SIZE + (kp % PAGE_SIZE)) * KVH + kvh;
                        float vs = __half2float(hV_scale[vec_idx]);
                        for (int d = 0; d < D; ++d) {
                            uint8_t byte = hV_wht4[vec_idx * 64 + (d >> 1)];
                            uint8_t nib = (d & 1) ? (byte >> 4) : (byte & 0xFu);
                            acc[d] += p * (WHT4_LUT_CPU[nib] * vs);
                        }
                    }
                }
                for (int d = 0; d < D; ++d) acc[d] /= lsum;
                if (!is_local) wht128_rademacher_cpu(acc);
                float lse = mx + std::log(lsum);
                float sgate = 1.0f / (1.0f + std::exp(-(lse - __bfloat162float(hSink[t * H + h]))));
                for (int d = 0; d < D; ++d) {
                    float gv = 1.0f / (1.0f + std::exp(-__bfloat162float(hGate[(t * H + h) * D + d])));
                    float ref = acc[d] * gv * sgate;
                    float got = __bfloat162float(hOut[(t * H + h) * D + d]);
                    max_err = std::max(max_err, std::fabs(ref - got));
                    if (t == 0) {
                        max_err = std::max(max_err, std::fabs(ref - __bfloat162float(hOutSplit[h * D + d])));
                        max_err = std::max(max_err, std::fabs(ref - __bfloat162float(hOutWarp[h * D + d])));
                    }
                }
            }
        }
    }
    cudaFree(dQ); cudaFree(dRB); cudaFree(dGate); cudaFree(dSink); cudaFree(dOut);
    cudaFree(dK_bf16); cudaFree(dV_bf16);
    cudaFree(dK_wht4); cudaFree(dV_wht4);
    cudaFree(dK_scale); cudaFree(dV_scale);
    cudaFree(dSplitOut); cudaFree(dSplitLse);
    cudaFree(dPT);
    if (max_err > 1.5e-2f) {
        std::fprintf(stderr, "REL ATTN MMA FAIL max_err=%g\n", max_err);
        return false;
    }
    std::printf("test_rel_attention_mma (BF16 local + WHT-KV4 global, MMA+SplitK+Warp) PASS (max_err=%g)\n", max_err);
    return true;
}

bool test_wht4_16k_decode_perf() {
    constexpr int KV16K = 16384;
    constexpr int PAGE_SIZE = 16;
    constexpr int NUM_PAGES = KV16K / PAGE_SIZE;
    constexpr int H = 24, KVH = 8, D = 128;
    constexpr int SPLIT_MAX = 64;

    __nv_bfloat16 *dQ, *dRB, *dGate, *dSink, *dOut;
    uint8_t *dK, *dV;
    __half *dKs, *dVs;
    float *dSplitOut, *dSplitLse;
    int32_t *dPT;
    cudaMalloc(&dQ, H * D * 2);
    cudaMalloc(&dRB, H * 1024 * 2);
    cudaMalloc(&dGate, H * D * 2);
    cudaMalloc(&dSink, H * 2);
    cudaMalloc(&dOut, H * D * 2);
    cudaMalloc(&dK, static_cast<size_t>(KV16K) * KVH * 64);
    cudaMalloc(&dV, static_cast<size_t>(KV16K) * KVH * 64);
    cudaMalloc(&dKs, static_cast<size_t>(KV16K) * KVH * 2);
    cudaMalloc(&dVs, static_cast<size_t>(KV16K) * KVH * 2);
    cudaMalloc(&dSplitOut, static_cast<size_t>(SPLIT_MAX) * H * D * sizeof(float));
    cudaMalloc(&dSplitLse, static_cast<size_t>(SPLIT_MAX) * H * sizeof(float));
    cudaMalloc(&dPT, NUM_PAGES * sizeof(int32_t));
    std::vector<int32_t> hPT(NUM_PAGES);
    for (int i = 0; i < NUM_PAGES; ++i) hPT[i] = i;
    cudaMemcpy(dPT, hPT.data(), NUM_PAGES * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemset(dK, 0x5A, static_cast<size_t>(KV16K) * KVH * 64);
    cudaMemset(dV, 0xA5, static_cast<size_t>(KV16K) * KVH * 64);
    cudaMemset(dKs, 0x3C, static_cast<size_t>(KV16K) * KVH * 2);
    cudaMemset(dVs, 0x3C, static_cast<size_t>(KV16K) * KVH * 2);
    cudaMemset(dQ, 0x3F, H * D * 2);
    cudaMemset(dRB, 0, H * 1024 * 2);
    cudaMemset(dGate, 0x3F, H * D * 2);
    cudaMemset(dSink, 0, H * 2);

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    for (int i = 0; i < 10; ++i) {
        inkling::launch_rel_attention(dQ, dK, dKs, dV, dVs, dRB, dGate, H * D, dSink, H,
                                      dPT, PAGE_SIZE, 1024, false, 1, KV16K - 1, dOut,
                                      dSplitOut, dSplitLse, 0);
    }
    cudaDeviceSynchronize();
    constexpr int ITERS = 40;
    cudaEventRecord(ev0);
    for (int i = 0; i < ITERS; ++i) {
        inkling::launch_rel_attention(dQ, dK, dKs, dV, dVs, dRB, dGate, H * D, dSink, H,
                                      dPT, PAGE_SIZE, 1024, false, 1, KV16K - 1, dOut,
                                      dSplitOut, dSplitLse, 0);
    }
    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ev0, ev1);
    ms /= ITERS;

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(dQ); cudaFree(dRB); cudaFree(dGate); cudaFree(dSink); cudaFree(dOut);
    cudaFree(dK); cudaFree(dV); cudaFree(dKs); cudaFree(dVs);
    cudaFree(dSplitOut); cudaFree(dSplitLse); cudaFree(dPT);

    // Guards against __constant__ WHT4_LUT warp serialization (~0.45 ms expected on RTX 3090).
    if (ms > 0.75f) {
        std::fprintf(stderr, "WHT4 16K DECODE PERF FAIL: %.3f ms (> 0.75 ms)\n", ms);
        return false;
    }
    std::printf("test_wht4_16k_decode_perf PASS (%.3f ms / layer @ 16K)\n", ms);
    return true;
}

}  // namespace

int main() {
    if (!test_nvfp4_unpack()) return 1;
    if (!test_bf16_gemm()) return 1;
    if (!test_nvfp4_moe()) return 1;
    if (!test_moe_mma_grouped()) return 1;
    if (!test_commit_conv_hist()) return 1;
    if (!test_hidden_sconv_prefill()) return 1;
    if (!test_int8_linear_mma()) return 1;
    if (!test_spec_verify_sample()) return 1;
    if (!test_rel_attention_mma()) return 1;
    if (!test_wht4_16k_decode_perf()) return 1;
    std::printf("ALL GPU KERNEL TESTS PASS\n");
    return 0;
}
