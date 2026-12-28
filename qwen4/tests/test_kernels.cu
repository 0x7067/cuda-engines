#include "../src/kernels.cuh"
#include "../src/config.hpp"
#include "../../common/test_causal_conv.cuh"
// Exercise the private draft kernels without exporting test hooks.
#include "../src/dflash2.cu"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mma.h>
#include <random>
#include <vector>

#define CUDA_CHECK(expr)                                                               \
    do {                                                                               \
        cudaError_t err = (expr);                                                      \
        if (err != cudaSuccess) {                                                      \
            fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err),       \
                    __FILE__, __LINE__);                                               \
            exit(1);                                                                   \
        }                                                                              \
    } while (0)

using namespace qwen4;

static uint16_t f32_to_bf16(float f) {
    __nv_bfloat16 b = __float2bfloat16(f);
    uint16_t bits;
    memcpy(&bits, &b, sizeof(bits));
    return bits;
}

static float bf16_to_f32_host(uint16_t bits) {
    __nv_bfloat16 b = __ushort_as_bfloat16(bits);
    return __bfloat162float(b);
}

static uint16_t f32_to_f16(float f) {
    return __half_as_ushort(__float2half(f));
}

static float f16_to_f32_host(uint16_t bits) {
    return __half2float(__ushort_as_half(bits));
}

static float sigmoid_h(float x) { return 1.0f / (1.0f + std::exp(-x)); }
static float silu_h(float x) { return x / (1.0f + std::exp(-x)); }

static void fill_rand_bf16(std::vector<uint16_t>& v, std::mt19937& rng, float scale = 0.5f) {
    std::normal_distribution<float> dist(0.0f, scale);
    for (auto& x : v) x = f32_to_bf16(dist(rng));
}

// Quantize FP32 [N, K] -> W4 packed [N, K/8] + F16 scale [N, K/128]
static void quantize_w4_g128(
    const std::vector<float>& src, int N, int K,
    std::vector<uint32_t>& packed, std::vector<uint16_t>& scales,
    std::vector<float>& dequant) {
    packed.assign(static_cast<size_t>(N) * (K / 8), 0u);
    scales.assign(static_cast<size_t>(N) * (K / 128), 0u);
    dequant.assign(static_cast<size_t>(N) * K, 0.0f);
    for (int n = 0; n < N; ++n) {
        for (int g = 0; g < K / 128; ++g) {
            float amax = 0.0f;
            for (int i = 0; i < 128; ++i) {
                amax = std::max(amax, std::fabs(src[static_cast<size_t>(n) * K + g * 128 + i]));
            }
            float sc = std::max(amax / 7.0f, 1e-6f);
            uint16_t sc_h = f32_to_f16(sc);
            scales[static_cast<size_t>(n) * (K / 128) + g] = sc_h;
            float sc_f = f16_to_f32_host(sc_h);
            for (int w = 0; w < 16; ++w) {
                uint32_t pw = 0;
                for (int b = 0; b < 8; ++b) {
                    int col = g * 128 + w * 8 + b;
                    float v = src[static_cast<size_t>(n) * K + col];
                    int q = std::max(-8, std::min(7, static_cast<int>(std::lround(v / sc_f))));
                    pw |= static_cast<uint32_t>(q + 8) << (b * 4);
                    dequant[static_cast<size_t>(n) * K + col] = static_cast<float>(q) * sc_f;
                }
                packed[static_cast<size_t>(n) * (K / 8) + g * 16 + w] = pw;
            }
        }
    }
}

// ============================================================================
// 1. Test Hyper-Connections (GatedResidual)
// ============================================================================
static void test_hyper_connections() {
    printf("[1/6] Testing Hyper-Connections (GatedResidual)... ");
    std::mt19937 rng(42);
    const int T = 5, HC = 4, H = 2048, LR = 256, HCH = HC * H;
    const float eps = 1e-6f;

    std::vector<uint16_t> h_x(T * H), h_hc_norm_w(HCH), h_W_down(LR * HCH), h_W_up(HCH * LR), h_W_inj(HC * HCH), h_blk(T * H);
    fill_rand_bf16(h_x, rng, 0.5f);
    fill_rand_bf16(h_hc_norm_w, rng, 0.1f);
    fill_rand_bf16(h_W_down, rng, 0.02f);
    fill_rand_bf16(h_W_up, rng, 0.02f);
    fill_rand_bf16(h_W_inj, rng, 0.02f);
    fill_rand_bf16(h_blk, rng, 0.3f);

    // CPU reference
    std::vector<float> ref_H(T * HCH);
    for (int t = 0; t < T; ++t)
        for (int s = 0; s < HC; ++s)
            for (int d = 0; d < H; ++d)
                ref_H[(t * HC + s) * H + d] = bf16_to_f32_host(h_x[t * H + d]);

    std::vector<float> ref_Hnorm(T * HCH);
    for (int t = 0; t < T; ++t) {
        for (int s = 0; s < HC; ++s) {
            double sq = 0.0;
            for (int d = 0; d < H; ++d) {
                double v = ref_H[(t * HC + s) * H + d];
                sq += v * v;
            }
            float inv = 1.0f / std::sqrt(static_cast<float>(sq / H) + eps);
            for (int d = 0; d < H; ++d) {
                int idx = (t * HC + s) * H + d;
                ref_Hnorm[idx] = bf16_to_f32_host(f32_to_bf16(ref_H[idx] * inv * (1.0f + bf16_to_f32_host(h_hc_norm_w[s * H + d]))));
            }
        }
    }

    std::vector<float> ref_mixed(T * H), ref_inj(T * HC);
    for (int t = 0; t < T; ++t) {
        std::vector<float> mid(LR, 0.0f);
        for (int r = 0; r < LR; ++r) {
            double acc = 0.0;
            for (int i = 0; i < HCH; ++i) acc += ref_Hnorm[t * HCH + i] * bf16_to_f32_host(h_W_down[r * HCH + i]);
            mid[r] = silu_h(static_cast<float>(acc) / HC);
        }
        std::vector<float> up(HCH, 0.0f);
        for (int i = 0; i < HCH; ++i) {
            double acc = 0.0;
            for (int r = 0; r < LR; ++r) acc += mid[r] * bf16_to_f32_host(h_W_up[i * LR + r]);
            up[i] = sigmoid_h(static_cast<float>(acc));
        }
        for (int d = 0; d < H; ++d) {
            float sum = 0.0f;
            for (int s = 0; s < HC; ++s) sum += up[s * H + d] * ref_Hnorm[(t * HC + s) * H + d];
            ref_mixed[t * H + d] = sum / HC;
        }
        for (int s = 0; s < HC; ++s) {
            double acc = 0.0;
            for (int i = 0; i < HCH; ++i) acc += ref_Hnorm[t * HCH + i] * bf16_to_f32_host(h_W_inj[s * HCH + i]);
            ref_inj[t * HC + s] = 2.0f * sigmoid_h(static_cast<float>(acc) / HC);
        }
        for (int s = 0; s < HC; ++s)
            for (int d = 0; d < H; ++d)
                ref_H[(t * HC + s) * H + d] += ref_inj[t * HC + s] * bf16_to_f32_host(h_blk[t * H + d]);
    }

    // GPU
    __nv_bfloat16 *d_x, *d_H, *d_Hnorm, *d_mid, *d_up, *d_mixed, *d_blk;
    uint16_t *d_nw, *d_Wd, *d_Wu, *d_Wi;
    float* d_inj;
    CUDA_CHECK(cudaMalloc(&d_x, T * H * 2));
    CUDA_CHECK(cudaMalloc(&d_H, T * HCH * 2));
    CUDA_CHECK(cudaMalloc(&d_Hnorm, T * HCH * 2));
    CUDA_CHECK(cudaMalloc(&d_mid, T * LR * 2));
    CUDA_CHECK(cudaMalloc(&d_up, T * HCH * 2));
    CUDA_CHECK(cudaMalloc(&d_mixed, T * H * 2));
    CUDA_CHECK(cudaMalloc(&d_blk, T * H * 2));
    CUDA_CHECK(cudaMalloc(&d_nw, HCH * 2));
    CUDA_CHECK(cudaMalloc(&d_Wd, LR * HCH * 2));
    CUDA_CHECK(cudaMalloc(&d_Wu, HCH * LR * 2));
    CUDA_CHECK(cudaMalloc(&d_Wi, HC * HCH * 2));
    CUDA_CHECK(cudaMalloc(&d_inj, T * HC * 4));

    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), T * H * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nw, h_hc_norm_w.data(), HCH * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Wd, h_W_down.data(), LR * HCH * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Wu, h_W_up.data(), HCH * LR * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Wi, h_W_inj.data(), HC * HCH * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_blk, h_blk.data(), T * H * 2, cudaMemcpyHostToDevice));

    launch_hc_expand(d_x, d_H, T, HC, H, 0);
    launch_grouped_gemma_rmsnorm(d_H, d_nw, d_Hnorm, T, HC, H, eps, 0);
    launch_hc_mix_and_inject_bf16(d_Hnorm, d_Wd, d_Wu, d_Wi, d_mid, d_up, d_mixed, d_inj, T, HC, H, LR, 0);
    launch_hc_inject_add(d_H, d_blk, d_inj, T, HC, H, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint16_t> g_mixed(T * H), g_H(T * HCH);
    std::vector<float> g_inj(T * HC);
    CUDA_CHECK(cudaMemcpy(g_mixed.data(), d_mixed, T * H * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(g_H.data(), d_H, T * HCH * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(g_inj.data(), d_inj, T * HC * 4, cudaMemcpyDeviceToHost));

    float max_err_m = 0.0f, max_err_i = 0.0f, max_err_h = 0.0f;
    for (int i = 0; i < T * H; ++i) max_err_m = std::max(max_err_m, std::fabs(bf16_to_f32_host(g_mixed[i]) - ref_mixed[i]));
    for (int i = 0; i < T * HC; ++i) max_err_i = std::max(max_err_i, std::fabs(g_inj[i] - ref_inj[i]));
    for (int i = 0; i < T * HCH; ++i) max_err_h = std::max(max_err_h, std::fabs(bf16_to_f32_host(g_H[i]) - ref_H[i]));

    printf("max_err mixed=%.5f inject=%.6f H=%.5f ", max_err_m, max_err_i, max_err_h);
    if (max_err_m > 0.02f || max_err_i > 1e-4f || max_err_h > 0.02f) {
        printf("FAIL\n"); exit(1);
    }
    printf("PASS\n");

    cudaFree(d_x); cudaFree(d_H); cudaFree(d_Hnorm); cudaFree(d_mid); cudaFree(d_up);
    cudaFree(d_mixed); cudaFree(d_blk); cudaFree(d_nw); cudaFree(d_Wd); cudaFree(d_Wu);
    cudaFree(d_Wi); cudaFree(d_inj);
}

// ============================================================================
// 2. Test PLE N-gram Hashing (with EOS reset), UVA Gather, Signed-Sqrt Gate, Dilated Conv1D
// ============================================================================
static void test_ple_ngram_and_conv() {
    printf("[2/6] Testing PLE N-gram Hash + UVA Gather + Gate + Dilated Conv1D... ");
    std::mt19937 rng(123);
    const int T = 7, EOS = ModelConfig::EOS_TOKEN_ID;
    const int NHEADS = 16, HDIM = 128, HC = 4, H = 2048, HCH = HC * H;

    // Sequence with an EOS token in the middle to test segment reset!
    std::vector<int32_t> h_ids = {101, 202, EOS, 303, 404, 505, 606};
    std::vector<int32_t> h_ctx = {EOS, EOS};
    std::vector<int64_t> h_mult = {1000003LL, 2000003LL, 3000017LL};
    std::vector<int64_t> h_vsizes(NHEADS), h_offs(NHEADS);
    int64_t total_rows = 0;
    for (int h = 0; h < NHEADS; ++h) {
        h_vsizes[h] = 101 + h * 6;
        h_offs[h] = total_rows;
        total_rows += h_vsizes[h];
    }

    // CPU reference for hash
    std::vector<int64_t> ref_rows(T * NHEADS);
    std::vector<int32_t> hist = {EOS, EOS};
    hist.insert(hist.end(), h_ids.begin(), h_ids.end());
    for (int t = 0; t < T; ++t) {
        int p = t + 2;
        int32_t s0 = hist[p];
        int32_t s1 = (hist[p - 1] == EOS) ? EOS : hist[p - 1];
        int32_t s2 = (hist[p - 1] == EOS || hist[p - 2] == EOS) ? EOS : hist[p - 2];
        int64_t m2 = (static_cast<int64_t>(s0) * h_mult[0]) ^ (static_cast<int64_t>(s1) * h_mult[1]);
        int64_t m3 = m2 ^ (static_cast<int64_t>(s2) * h_mult[2]);
        for (int h = 0; h < 8; ++h) ref_rows[t * NHEADS + h] = (m2 % h_vsizes[h]) + h_offs[h];
        for (int h = 0; h < 8; ++h) ref_rows[t * NHEADS + 8 + h] = (m3 % h_vsizes[8 + h]) + h_offs[8 + h];
    }

    int32_t *d_ids, *d_ctx;
    int64_t *d_mult, *d_vs, *d_off, *d_rows;
    CUDA_CHECK(cudaMalloc(&d_ids, T * 4));
    CUDA_CHECK(cudaMalloc(&d_ctx, 2 * 4));
    CUDA_CHECK(cudaMalloc(&d_mult, 3 * 8));
    CUDA_CHECK(cudaMalloc(&d_vs, NHEADS * 8));
    CUDA_CHECK(cudaMalloc(&d_off, NHEADS * 8));
    CUDA_CHECK(cudaMalloc(&d_rows, T * NHEADS * 8));

    CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), T * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ctx, h_ctx.data(), 2 * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_mult, h_mult.data(), 3 * 8, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vs, h_vsizes.data(), NHEADS * 8, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_off, h_offs.data(), NHEADS * 8, cudaMemcpyHostToDevice));

    // Test streaming split: first 3 tokens, then 4 tokens, verifying exact match to full batch!
    launch_ple_hash_ngrams(d_ids, d_ctx, d_mult, d_vs, d_off, d_rows, 3, EOS, true, 0);
    launch_ple_hash_ngrams(d_ids + 3, d_ctx, d_mult, d_vs, d_off, d_rows + 3 * NHEADS, 4, EOS, true, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<int64_t> g_rows(T * NHEADS);
    CUDA_CHECK(cudaMemcpy(g_rows.data(), d_rows, T * NHEADS * 8, cudaMemcpyDeviceToHost));
    for (int i = 0; i < T * NHEADS; ++i) {
        if (g_rows[i] != ref_rows[i]) {
            printf("FAIL hash mismatch at %d: got %lld ref %lld\n", i, (long long)g_rows[i], (long long)ref_rows[i]);
            exit(1);
        }
    }

    // Test host-pinned UVA W4 gather!
    std::vector<float> h_tbl_f(total_rows * HDIM);
    std::normal_distribution<float> nd(0.0f, 0.4f);
    for (auto& x : h_tbl_f) x = nd(rng);
    std::vector<uint32_t> h_tbl_p;
    std::vector<uint16_t> h_tbl_s;
    std::vector<float> h_tbl_dq;
    quantize_w4_g128(h_tbl_f, static_cast<int>(total_rows), HDIM, h_tbl_p, h_tbl_s, h_tbl_dq);

    uint32_t* uva_p = nullptr;
    uint16_t* uva_s = nullptr;
    CUDA_CHECK(cudaHostAlloc(&uva_p, h_tbl_p.size() * 4, cudaHostAllocMapped));
    CUDA_CHECK(cudaHostAlloc(&uva_s, h_tbl_s.size() * 2, cudaHostAllocMapped));
    memcpy(uva_p, h_tbl_p.data(), h_tbl_p.size() * 4);
    memcpy(uva_s, h_tbl_s.data(), h_tbl_s.size() * 2);
    uint32_t* dev_uva_p = nullptr;
    uint16_t* dev_uva_s = nullptr;
    CUDA_CHECK(cudaHostGetDevicePointer(&dev_uva_p, uva_p, 0));
    CUDA_CHECK(cudaHostGetDevicePointer(&dev_uva_s, uva_s, 0));

    __nv_bfloat16* d_emb;
    CUDA_CHECK(cudaMalloc(&d_emb, T * H * 2));
    launch_ple_gather_w4(d_rows, dev_uva_p, dev_uva_s, d_emb, T, NHEADS, HDIM, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint16_t> g_emb(T * H);
    CUDA_CHECK(cudaMemcpy(g_emb.data(), d_emb, T * H * 2, cudaMemcpyDeviceToHost));
    float max_err_g = 0.0f;
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < NHEADS; ++h)
            for (int d = 0; d < HDIM; ++d)
                max_err_g = std::max(max_err_g, std::fabs(bf16_to_f32_host(g_emb[t * H + h * HDIM + d]) - h_tbl_dq[ref_rows[t * NHEADS + h] * HDIM + d]));

    // Test PLE gate_and_norm + dilated conv1d (single-shot vs token-by-token streaming!)
    std::vector<uint16_t> h_H(T * HCH), h_kp(T * HCH), h_vp(T * H), h_nk(HCH), h_nq(HCH), h_nc(HCH), h_cw(HCH * 4);
    fill_rand_bf16(h_H, rng, 0.4f);
    fill_rand_bf16(h_kp, rng, 0.4f);
    fill_rand_bf16(h_vp, rng, 0.4f);
    fill_rand_bf16(h_nk, rng, 0.1f);
    fill_rand_bf16(h_nq, rng, 0.1f);
    fill_rand_bf16(h_nc, rng, 0.1f);
    fill_rand_bf16(h_cw, rng, 0.3f);

    __nv_bfloat16 *d_H1, *d_H2, *d_kp, *d_vp, *d_g, *d_gn, *d_st1, *d_st2;
    uint16_t *d_nk, *d_nq, *d_nc, *d_cw;
    CUDA_CHECK(cudaMalloc(&d_H1, T * HCH * 2));
    CUDA_CHECK(cudaMalloc(&d_H2, T * HCH * 2));
    CUDA_CHECK(cudaMalloc(&d_kp, T * HCH * 2));
    CUDA_CHECK(cudaMalloc(&d_vp, T * H * 2));
    CUDA_CHECK(cudaMalloc(&d_g, T * HCH * 2));
    CUDA_CHECK(cudaMalloc(&d_gn, T * HCH * 2));
    CUDA_CHECK(cudaMalloc(&d_st1, HCH * 9 * 2));
    CUDA_CHECK(cudaMalloc(&d_st2, HCH * 9 * 2));
    CUDA_CHECK(cudaMalloc(&d_nk, HCH * 2));
    CUDA_CHECK(cudaMalloc(&d_nq, HCH * 2));
    CUDA_CHECK(cudaMalloc(&d_nc, HCH * 2));
    CUDA_CHECK(cudaMalloc(&d_cw, HCH * 4 * 2));

    CUDA_CHECK(cudaMemcpy(d_H1, h_H.data(), T * HCH * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_H2, h_H.data(), T * HCH * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kp, h_kp.data(), T * HCH * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vp, h_vp.data(), T * H * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nk, h_nk.data(), HCH * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nq, h_nq.data(), HCH * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nc, h_nc.data(), HCH * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cw, h_cw.data(), HCH * 4 * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_st1, 0, HCH * 9 * 2));
    CUDA_CHECK(cudaMemset(d_st2, 0, HCH * 9 * 2));

    // Single-shot T=7
    launch_ple_gate_and_norm(d_H1, d_kp, d_vp, d_nk, d_nq, d_nc, d_g, d_gn, T, HC, H, 1e-6f, 0);
    launch_ple_dilated_conv_silu_add(d_H1, d_g, d_gn, d_st1, d_cw, T, HCH, 4, 3, true, 0);

    // Token-by-token streaming T=1 × 7
    for (int t = 0; t < T; ++t) {
        launch_ple_gate_and_norm(d_H2 + t * HCH, d_kp + t * HCH, d_vp + t * H, d_nk, d_nq, d_nc, d_g + t * HCH, d_gn + t * HCH, 1, HC, H, 1e-6f, 0);
        launch_ple_dilated_conv_silu_add(d_H2 + t * HCH, d_g + t * HCH, d_gn + t * HCH, d_st2, d_cw, 1, HCH, 4, 3, true, 0);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint16_t> out1(T * HCH), out2(T * HCH);
    CUDA_CHECK(cudaMemcpy(out1.data(), d_H1, T * HCH * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(out2.data(), d_H2, T * HCH * 2, cudaMemcpyDeviceToHost));
    float max_diff_stream = 0.0f;
    for (int i = 0; i < T * HCH; ++i) max_diff_stream = std::max(max_diff_stream, std::fabs(bf16_to_f32_host(out1[i]) - bf16_to_f32_host(out2[i])));

    printf("uva_gather_err=%.5f stream_diff=%.6f ", max_err_g, max_diff_stream);
    if (max_err_g > 0.01f || max_diff_stream > 1e-5f) {
        printf("FAIL\n"); exit(1);
    }
    printf("PASS\n");

    cudaFreeHost(uva_p); cudaFreeHost(uva_s);
    cudaFree(d_ids); cudaFree(d_ctx); cudaFree(d_mult); cudaFree(d_vs); cudaFree(d_off); cudaFree(d_rows); cudaFree(d_emb);
    cudaFree(d_H1); cudaFree(d_H2); cudaFree(d_kp); cudaFree(d_vp); cudaFree(d_g); cudaFree(d_gn);
    cudaFree(d_st1); cudaFree(d_st2); cudaFree(d_nk); cudaFree(d_nq); cudaFree(d_nc); cudaFree(d_cw);
}

// ============================================================================
// 3. Test GDN (16K/32V) + Sigmoid RMSNormGated
// ============================================================================

// Preserve the K2 reduction tree while giving each thread both halves of
// its state column. No shared memory or cross-warp handoff in this reference.
static __device__ float k2_inv_norm(const __nv_bfloat16* x) {
    const int lane = threadIdx.x & 31;
    float sum = 0.f;
    for (int half = 0; half < 2; ++half) {
        const int i = half * 32 + lane;
        float lo = __bfloat162float(x[i]), hi = __bfloat162float(x[i + 64]);
        float part = lo * lo + hi * hi;
        for (int offset = 16; offset; offset >>= 1)
            part += __shfl_xor_sync(0xffffffffu, part, offset);
        sum += part;
    }
    return rsqrtf(sum + 1e-6f);
}

static __global__ void k2_reference(const __nv_bfloat16* qkv, const __nv_bfloat16* a,
                                    const __nv_bfloat16* b, const float* log_a, const float* bias,
                                    float* state, __nv_bfloat16* out, int tokens, int nv) {
    const int hv = blockIdx.x, v = threadIdx.x;
    float* column = state + hv * 128 * 128 + v;
    for (int t = 0; t < tokens; ++t) {
        const int row = t * nv + hv;
        const auto* x = qkv + t * 2 * nv * 128;
        const auto* q = x + (hv / 2) * 128;
        const auto* k = q + (nv / 2) * 128;
        const float value = __bfloat162float(x[(nv + hv) * 128 + v]);
        const float q_scale = k2_inv_norm(q) * 0.08838834764831845f;
        const float k_scale = k2_inv_norm(k);
        const float dt = __bfloat162float(a[row]) + bias[hv];
        const float decay = expf(-expf(log_a[hv]) * (dt > 20.f ? dt : log1pf(expf(dt))));
        const float beta = __frcp_rn(1.f + __expf(-__bfloat162float(b[row])));
        float mem = 0.f, result = 0.f;
        for (int base = 0; base < 128; base += 64) {
            float dot = 0.f;
            for (int i = base; i < base + 64; ++i) {
                float& cell = column[i * 128];
                cell = __fmul_rn(cell, decay);
                dot = fmaf(cell, __bfloat162float(k[i]) * k_scale, dot);
            }
            mem += dot;
        }
        const float delta = (value - mem) * beta;
        for (int base = 0; base < 128; base += 64) {
            float dot = 0.f;
            for (int i = base; i < base + 64; ++i) {
                float& cell = column[i * 128];
                cell = fmaf(__bfloat162float(k[i]) * k_scale, delta, cell);
                dot = fmaf(cell, __bfloat162float(q[i]) * q_scale, dot);
            }
            result += dot;
        }
        out[row * 128 + v] = __float2bfloat16(result);
    }
}

static void test_gdn_k2(int tokens, int nk) {
    const int nv = 2 * nk, stride = (2 * nk + nv) * 128;
    std::mt19937 rng(983);
    std::vector<uint16_t> qkv(tokens * stride), a(tokens * nv), b(a.size()), ref_out(tokens * nv * 128);
    std::vector<float> log_a(nv, -1.f), bias(nv, 0.1f), initial(nv * 128 * 128);
    fill_rand_bf16(qkv, rng);
    fill_rand_bf16(a, rng);
    fill_rand_bf16(b, rng);
    std::uniform_real_distribution<float> dist(-0.1f, 0.1f);
    for (auto& s : initial) s = dist(rng);
    auto upload = [](auto*& ptr, const auto& src) {
        CUDA_CHECK(cudaMalloc(&ptr, src.size() * sizeof(*ptr)));
        CUDA_CHECK(cudaMemcpy(ptr, src.data(), src.size() * sizeof(*ptr), cudaMemcpyHostToDevice));
    };
    __nv_bfloat16 *dqkv, *da, *db, *out;
    float *dlog, *dbias, *state, *decay, *knorm, *delta;
    upload(dqkv, qkv); upload(da, a); upload(db, b);
    upload(dlog, log_a); upload(dbias, bias); upload(state, initial);
    const size_t state_bytes = initial.size() * sizeof(float), out_bytes = ref_out.size() * sizeof(uint16_t);
    CUDA_CHECK(cudaMalloc(&out, out_bytes));
    CUDA_CHECK(cudaMalloc(&decay, tokens * nv * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&knorm, tokens * nk * 128 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&delta, tokens * nv * 128 * sizeof(float)));
    k2_reference<<<nv, 128>>>(dqkv, da, db, dlog, dbias, state, out, tokens, nv);
    CUDA_CHECK(cudaGetLastError());
    std::vector<float> ref_state(initial.size()), got_state(initial.size());
    std::vector<uint16_t> got_out(ref_out.size());
    CUDA_CHECK(cudaMemcpy(ref_out.data(), out, out_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ref_state.data(), state, state_bytes, cudaMemcpyDeviceToHost));
    for (bool compact : {false, true}) {
        CUDA_CHECK(cudaMemcpy(state, initial.data(), state_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(out, 0xff, out_bytes));
        launch_gated_deltanet_recurrent(dqkv, da, db, dlog, dbias, state, out, tokens, nk, nv, 128,
                                       compact ? decay : nullptr, compact ? knorm : nullptr,
                                       compact ? delta : nullptr, 0, stride);
        CUDA_CHECK(cudaGetLastError());
        if (compact) {
            launch_commit_compact_gdn(state, decay, knorm, delta, state, nk, nv, 128, tokens, 0);
            CUDA_CHECK(cudaGetLastError());
        }
        CUDA_CHECK(cudaMemcpy(got_out.data(), out, out_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_state.data(), state, state_bytes, cudaMemcpyDeviceToHost));
        const bool bad_state = std::memcmp(got_state.data(), ref_state.data(), state_bytes) != 0;
        if (got_out != ref_out || bad_state) {
            std::fprintf(stderr, "GDN K2 mismatch T=%d K=%d compact=%d output=%d state=%d\n",
                         tokens, nk, compact, got_out != ref_out, bad_state);
            std::exit(1);
        }
    }
    for (auto* p : {dqkv, da, db, out}) CUDA_CHECK(cudaFree(p));
    for (auto* p : {dlog, dbias, state, decay, knorm, delta}) CUDA_CHECK(cudaFree(p));
    std::printf("GDN K2 T=%d K=%d V=%d direct and compact states and outputs EXACT\n", tokens, nk, nv);
}

static void test_gdn_sigmoid_gate() {
    printf("[3/6] Testing GDN (16K/32V) + Sigmoid RMSNormGated... ");
    std::mt19937 rng(7);
    const int T = 6, NK = 16, NV = 32, D = 128, QKV = 8192, VDIM = 4096;

    std::vector<uint16_t> h_qkv(T * QKV), h_z(T * VDIM), h_a(T * NV), h_b(T * NV), h_cw(QKV * 4), h_nw(D);
    fill_rand_bf16(h_qkv, rng, 0.3f);
    fill_rand_bf16(h_z, rng, 0.5f);
    fill_rand_bf16(h_a, rng, 0.2f);
    fill_rand_bf16(h_b, rng, 0.2f);
    fill_rand_bf16(h_cw, rng, 0.2f);
    fill_rand_bf16(h_nw, rng, 0.5f);
    std::vector<float> h_Alog(NV, -1.0f), h_dt(NV, 0.1f);

    __nv_bfloat16 *d_qkv1, *d_qkv2, *d_z, *d_a, *d_b, *d_st1, *d_st2, *d_core1, *d_core2, *d_out1, *d_out2;
    uint16_t *d_cw, *d_nw;
    float *d_Alog, *d_dt, *d_ssm1, *d_ssm2;

    CUDA_CHECK(cudaMalloc(&d_qkv1, T * QKV * 2));
    CUDA_CHECK(cudaMalloc(&d_qkv2, T * QKV * 2));
    CUDA_CHECK(cudaMalloc(&d_z, T * VDIM * 2));
    CUDA_CHECK(cudaMalloc(&d_a, T * NV * 2));
    CUDA_CHECK(cudaMalloc(&d_b, T * NV * 2));
    CUDA_CHECK(cudaMalloc(&d_st1, QKV * 3 * 2));
    CUDA_CHECK(cudaMalloc(&d_st2, QKV * 3 * 2));
    CUDA_CHECK(cudaMalloc(&d_core1, T * VDIM * 2));
    CUDA_CHECK(cudaMalloc(&d_core2, T * VDIM * 2));
    CUDA_CHECK(cudaMalloc(&d_out1, T * VDIM * 2));
    CUDA_CHECK(cudaMalloc(&d_out2, T * VDIM * 2));
    CUDA_CHECK(cudaMalloc(&d_cw, QKV * 4 * 2));
    CUDA_CHECK(cudaMalloc(&d_nw, D * 2));
    CUDA_CHECK(cudaMalloc(&d_Alog, NV * 4));
    CUDA_CHECK(cudaMalloc(&d_dt, NV * 4));
    CUDA_CHECK(cudaMalloc(&d_ssm1, NV * D * D * 4));
    CUDA_CHECK(cudaMalloc(&d_ssm2, NV * D * D * 4));

    CUDA_CHECK(cudaMemcpy(d_qkv1, h_qkv.data(), T * QKV * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_qkv2, h_qkv.data(), T * QKV * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_z, h_z.data(), T * VDIM * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), T * NV * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), T * NV * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cw, h_cw.data(), QKV * 4 * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nw, h_nw.data(), D * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Alog, h_Alog.data(), NV * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dt, h_dt.data(), NV * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_st1, 0, QKV * 3 * 2));
    CUDA_CHECK(cudaMemset(d_st2, 0, QKV * 3 * 2));
    CUDA_CHECK(cudaMemset(d_ssm1, 0, NV * D * D * 4));
    CUDA_CHECK(cudaMemset(d_ssm2, 0, NV * D * D * 4));

    // Single-shot T=6
    launch_causal_conv1d_silu(d_qkv1, d_st1, d_cw, T, QKV, nullptr, 0);
    launch_gated_deltanet_recurrent(d_qkv1, d_a, d_b, d_Alog, d_dt, d_ssm1, d_core1, T, NK, NV, D, nullptr, nullptr, nullptr, 0);
    launch_rmsnorm_gated_sigmoid(d_core1, d_z, d_nw, d_out1, T, NV, D, 1e-6f, 0);

    // Token-by-token streaming T=1 × 6
    for (int t = 0; t < T; ++t) {
        launch_causal_conv1d_silu(d_qkv2 + t * QKV, d_st2, d_cw, 1, QKV, nullptr, 0);
        launch_gated_deltanet_recurrent(d_qkv2 + t * QKV, d_a + t * NV, d_b + t * NV, d_Alog, d_dt, d_ssm2, d_core2 + t * VDIM, 1, NK, NV, D, nullptr, nullptr, nullptr, 0);
        launch_rmsnorm_gated_sigmoid(d_core2 + t * VDIM, d_z + t * VDIM, d_nw, d_out2 + t * VDIM, 1, NV, D, 1e-6f, 0);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint16_t> o1(T * VDIM), o2(T * VDIM), core1_h(T * VDIM);
    CUDA_CHECK(cudaMemcpy(o1.data(), d_out1, T * VDIM * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(o2.data(), d_out2, T * VDIM * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(core1_h.data(), d_core1, T * VDIM * 2, cudaMemcpyDeviceToHost));

    // Verify sigmoid gate vs CPU reference on core1_h
    float max_diff_stream = 0.0f, max_err_sig = 0.0f;
    for (int i = 0; i < T * VDIM; ++i) max_diff_stream = std::max(max_diff_stream, std::fabs(bf16_to_f32_host(o1[i]) - bf16_to_f32_host(o2[i])));
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < NV; ++h) {
            double sq = 0.0;
            for (int d = 0; d < D; ++d) {
                double v = bf16_to_f32_host(core1_h[(t * NV + h) * D + d]);
                sq += v * v;
            }
            float inv = 1.0f / std::sqrt(static_cast<float>(sq / D) + 1e-6f);
            for (int d = 0; d < D; ++d) {
                int idx = (t * NV + h) * D + d;
                float ref = bf16_to_f32_host(h_nw[d]) * bf16_to_f32_host(f32_to_bf16(bf16_to_f32_host(core1_h[idx]) * inv)) * sigmoid_h(bf16_to_f32_host(h_z[idx]));
                max_err_sig = std::max(max_err_sig, std::fabs(bf16_to_f32_host(o1[idx]) - ref));
            }
        }
    }

    printf("stream_diff=%.6f sigmoid_gate_err=%.5f ", max_diff_stream, max_err_sig);
    if (max_diff_stream > 1e-4f || max_err_sig > 0.01f) {
        printf("FAIL\n"); exit(1);
    }

    // Compare WY with FP32 recurrence, then require byte equality between
    // disjoint and reused QKV layouts. At 130 rows both layouts sub-batch
    // with a ragged tail. At 512 rows the split changes from 448+64 to 512.
    for (int TC : {130, 512}) {
        std::vector<uint16_t> hq(TC * QKV), ha(TC * NV), hb(TC * NV);
        std::vector<float> h_s0(NV * D * D);
        fill_rand_bf16(hq, rng, 0.4f);
        fill_rand_bf16(ha, rng, 0.3f);
        fill_rand_bf16(hb, rng, 0.5f);
        std::uniform_real_distribution<float> dist_s(-0.1f, 0.1f);
        for (auto& x : h_s0) x = dist_s(rng);

        __nv_bfloat16 *dq, *da, *db, *dc_rec;
        float *ds_rec, *ds_chk;
        // Same temporary arena as Qwen4Model, with a live Z row for each token.
        const size_t arena = size_t(TC) * ModelConfig::TOP_K * ModelConfig::HIDDEN_SIZE * sizeof(float);
        CUDA_CHECK(cudaMalloc(&dq, arena));
        auto* dz = dq + TC * QKV;
        auto* dc_chk = dz + TC * VDIM;
        auto* norm = dc_chk + TC * VDIM;
        auto available = [&](const __nv_bfloat16* p) { return arena - size_t(p - dq) * sizeof(*p); };
        CUDA_CHECK(cudaMemset(dz, 0x5a, TC * VDIM * 2));
        CUDA_CHECK(cudaMalloc(&da, TC * NV * 2));
        CUDA_CHECK(cudaMalloc(&db, TC * NV * 2));
        CUDA_CHECK(cudaMalloc(&dc_rec, TC * VDIM * 2));
        CUDA_CHECK(cudaMalloc(&ds_rec, NV * D * D * 4));
        CUDA_CHECK(cudaMalloc(&ds_chk, NV * D * D * 4));
        CUDA_CHECK(cudaMemcpy(dq, hq.data(), TC * QKV * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(da, ha.data(), TC * NV * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(db, hb.data(), TC * NV * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ds_rec, h_s0.data(), NV * D * D * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ds_chk, h_s0.data(), NV * D * D * 4, cudaMemcpyHostToDevice));

        launch_gated_deltanet_recurrent(dq, da, db, d_Alog, d_dt, ds_rec, dc_rec, TC, NK, NV, D, nullptr, nullptr, nullptr, 0);
        launch_gated_deltanet_chunkwise(dq, da, db, d_Alog, d_dt, ds_chk, dc_chk, TC, QKV, norm, available(norm), 0);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<uint16_t> out_rec(TC * VDIM), out_chk(TC * VDIM);
        std::vector<float> st_rec(NV * D * D), st_chk(NV * D * D);
        CUDA_CHECK(cudaMemcpy(out_rec.data(), dc_rec, TC * VDIM * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(out_chk.data(), dc_chk, TC * VDIM * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(st_rec.data(), ds_rec, NV * D * D * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(st_chk.data(), ds_chk, NV * D * D * 4, cudaMemcpyDeviceToHost));

        float max_out_err = 0.0f, max_st_err = 0.0f;
        double dot_o = 0, no_r = 0, no_c = 0, dot_s = 0, ns_r = 0, ns_c = 0;
        for (int i = 0; i < TC * VDIM; ++i) {
            float r = bf16_to_f32_host(out_rec[i]), c = bf16_to_f32_host(out_chk[i]);
            max_out_err = std::max(max_out_err, std::fabs(r - c));
            dot_o += r * c; no_r += r * r; no_c += c * c;
        }
        int worst_i = 0;
        for (int i = 0; i < NV * D * D; ++i) {
            float r = st_rec[i], c = st_chk[i];
            float e = std::fabs(r - c);
            if (e > max_st_err) { max_st_err = e; worst_i = i; }
            dot_s += r * c; ns_r += r * r; ns_c += c * c;
        }
        double cos_o = dot_o / (std::sqrt(no_r * no_c) + 1e-12);
        double cos_s = dot_s / (std::sqrt(ns_r * ns_c) + 1e-12);
        printf("chunk(out_cos=%.6f max=%.5f, st_cos=%.6f max=%.5f @%d rec=%.4f chk=%.4f) ",
               cos_o, max_out_err, cos_s, max_st_err, worst_i, st_rec[worst_i], st_chk[worst_i]);
        if (cos_o < 0.9995 || cos_s < 0.9995) {
            printf("FAIL\n"); exit(1);
        }
        CUDA_CHECK(cudaMemcpy(ds_chk, h_s0.data(), NV * D * D * 4, cudaMemcpyHostToDevice));
        launch_gated_deltanet_chunkwise(dq, da, db, d_Alog, d_dt, ds_chk, dq, TC, QKV, dc_chk, available(dc_chk), 0);
        CUDA_CHECK(cudaGetLastError());
        std::vector<uint16_t> reused(TC * VDIM), gate(TC * VDIM);
        std::vector<float> state(NV * D * D);
        CUDA_CHECK(cudaMemcpy(reused.data(), dq, TC * VDIM * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(gate.data(), dz, TC * VDIM * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(state.data(), ds_chk, NV * D * D * 4, cudaMemcpyDeviceToHost));
        if (reused != out_chk || std::memcmp(state.data(), st_chk.data(), state.size() * sizeof(float)) ||
            !std::all_of(gate.begin(), gate.end(), [](uint16_t x) { return x == 0x5a5a; })) {
            std::fprintf(stderr, "WY workspace reuse changed output, FP32 state or gate at T=%d\n", TC);
            std::exit(1);
        }
        std::printf("WY reuse T=%d EXACT ", TC);
        cudaFree(dq); cudaFree(da); cudaFree(db); cudaFree(dc_rec);
        cudaFree(ds_rec); cudaFree(ds_chk);
    }
    printf("PASS\n");

    cudaFree(d_qkv1); cudaFree(d_qkv2); cudaFree(d_z); cudaFree(d_a); cudaFree(d_b);
    cudaFree(d_st1); cudaFree(d_st2); cudaFree(d_core1); cudaFree(d_core2);
    cudaFree(d_out1); cudaFree(d_out2); cudaFree(d_cw); cudaFree(d_nw);
    cudaFree(d_Alog); cudaFree(d_dt); cudaFree(d_ssm1); cudaFree(d_ssm2);
}

// Compare every byte, including speculative blocks outside the accepted
// prefix, inherited image positions, dead tail slots and an extra MTP layer.
static void test_qsa_verifier_tail() {
    using C = ModelConfig;
    using B = __nv_bfloat16;
    constexpr int layers = 3, stride = 8, width = C::IDX_HEAD_DIM, ratio = C::IDX_COMPRESS_RATIO;
    constexpr int base = C::IDX_BUDGET_TOKENS, blocks = (base + stride) / ratio + 1;
    struct Cache {
        B tail[(layers + 1) * ratio * width];
        int3 pos[(layers + 1) * ratio];
        B keys[(layers + 1) * blocks * width];
    };
    std::mt19937 rng(426);
    std::vector<uint16_t> raw(layers * stride * C::IDX_QK_DIM), norm(width);
    fill_rand_bf16(raw, rng);
    fill_rand_bf16(norm, rng);
    B *qk, *query;
    uint16_t* ln;
    int32_t* delta;
    Cache *reference, *deferred;
    CUDA_CHECK(cudaMalloc(&qk, raw.size() * sizeof(B)));
    CUDA_CHECK(cudaMalloc(&query, stride * C::IDX_Q_HEADS * width * sizeof(B)));
    CUDA_CHECK(cudaMalloc(&ln, width * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&delta, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&reference, sizeof(Cache)));
    CUDA_CHECK(cudaMalloc(&deferred, sizeof(Cache)));
    CUDA_CHECK(cudaMemcpy(qk, raw.data(), raw.size() * sizeof(B), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ln, norm.data(), width * sizeof(uint16_t), cudaMemcpyHostToDevice));

    // A nonuniform pre-existing tail catches overwrites when the old and
    // accepted rows share a group. The delta applies only to new rows.
    std::vector<Cache> initial(1);
    for (auto& k : initial[0].keys) k = __float2bfloat16(0.375f);
    for (auto& k : initial[0].tail) k = __float2bfloat16(float(rng() % 251));
    int p = 0;
    for (auto& pos : initial[0].pos) {
        pos = make_int3(73 + p, 11 + p, 31 + p);
        ++p;
    }
    std::vector<uint8_t> expected(sizeof(Cache)), got(sizeof(Cache));
    for (int32_t d : {0, -24}) {
        CUDA_CHECK(cudaMemcpy(delta, &d, sizeof(d), cudaMemcpyHostToDevice));
        for (int start = base; start < base + ratio; ++start) {
            auto compress = [&](Cache* cache, int rows, bool commit) {
                for (int i = 0; i < layers; ++i)
                    launch_qsa_indexer_qk_and_compress(
                        qk + i * stride * C::IDX_QK_DIM, ln, ln, nullptr, start, rows,
                        query, cache->keys + i * blocks * width, cache->tail + i * ratio * width,
                        cache->pos + i * ratio, C::ROPE_THETA, C::RMS_EPS, commit, 0, nullptr, delta);
            };
            for (int tested = 2; tested <= stride; ++tested) {
                for (int n = 1; n <= tested; ++n) {
                    CUDA_CHECK(cudaMemcpy(reference, initial.data(), sizeof(Cache), cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(deferred, reference, sizeof(Cache), cudaMemcpyDeviceToDevice));
                    compress(reference, tested, true);
                    if (n < tested) {
                        CUDA_CHECK(cudaMemcpy(reference->tail, initial[0].tail,
                                              sizeof(reference->tail), cudaMemcpyHostToDevice));
                        CUDA_CHECK(cudaMemcpy(reference->pos, initial[0].pos,
                                              sizeof(reference->pos), cudaMemcpyHostToDevice));
                        compress(reference, n, true);
                    }
                    compress(deferred, tested, false);
                    launch_commit_qsa_indexer_tail(qk, deferred->tail, deferred->pos, layers,
                                                   stride, start, n, delta, 0);
                    CUDA_CHECK(cudaGetLastError());
                    CUDA_CHECK(cudaMemcpy(expected.data(), reference, sizeof(Cache), cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(got.data(), deferred, sizeof(Cache), cudaMemcpyDeviceToHost));
                    if (got != expected) {
                        fprintf(stderr, "QSA commit start=%d tested=%d accepted=%d delta=%d differs at byte %td\n",
                                start, tested, n, d,
                                std::mismatch(expected.begin(), expected.end(), got.begin()).first - expected.begin());
                        exit(1);
                    }
                }
            }
        }
    }
    CUDA_CHECK(cudaFree(reference));
    CUDA_CHECK(cudaFree(deferred));
    CUDA_CHECK(cudaFree(qk));
    CUDA_CHECK(cudaFree(query));
    CUDA_CHECK(cudaFree(ln));
    CUDA_CHECK(cudaFree(delta));
    puts("QSA deferred tail vs restore and replay, all verifier lengths and alignments EXACT");
}

// ============================================================================
// 4. Test QSA Indexer (>2048 budget!) + Sparse GQA (BF16, INT8, WHT-KV4)
// ============================================================================
static void test_qsa_indexer_and_sparse_gqa() {
    printf("[4/6] Testing QSA Indexer (2501 tok > 2048 budget) + Sparse GQA (BF16/INT8/WHT4)... ");
    std::mt19937 rng(99);
    const int SEQ = 2501;  // 625 complete blocks (> 512 budget) + 1 tail token!
    const int MAX_BLKS = (SEQ + 3) / 4;
    const int BUDGET_BLKS = ModelConfig::IDX_BUDGET_BLOCKS;  // 512

    std::vector<uint16_t> h_qk(SEQ * ModelConfig::IDX_QK_DIM);
    std::vector<uint16_t> h_qln(128), h_kln(128);
    fill_rand_bf16(h_qk, rng, 0.3f);
    fill_rand_bf16(h_qln, rng, 0.05f);
    fill_rand_bf16(h_kln, rng, 0.05f);

    __nv_bfloat16 *d_qk, *d_qidx, *d_ck, *d_tailk;
    uint16_t *d_qln, *d_kln;
    int3* d_tailpos;
    float* d_scores;
    int32_t *d_sel, *d_nsel;

    CUDA_CHECK(cudaMalloc(&d_qk, SEQ * ModelConfig::IDX_QK_DIM * 2));
    CUDA_CHECK(cudaMalloc(&d_qidx, SEQ * 4 * 128 * 2));
    CUDA_CHECK(cudaMalloc(&d_ck, MAX_BLKS * 128 * 2));
    CUDA_CHECK(cudaMalloc(&d_tailk, 4 * 128 * 2));
    CUDA_CHECK(cudaMalloc(&d_tailpos, 4 * sizeof(int3)));
    CUDA_CHECK(cudaMalloc(&d_qln, 128 * 2));
    CUDA_CHECK(cudaMalloc(&d_kln, 128 * 2));
    CUDA_CHECK(cudaMalloc(&d_scores, MAX_BLKS * 4));
    CUDA_CHECK(cudaMalloc(&d_sel, ModelConfig::IDX_MAX_SELECTED * 4));
    CUDA_CHECK(cudaMalloc(&d_nsel, 4));

    CUDA_CHECK(cudaMemcpy(d_qk, h_qk.data(), SEQ * ModelConfig::IDX_QK_DIM * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_qln, h_qln.data(), 128 * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kln, h_kln.data(), 128 * 2, cudaMemcpyHostToDevice));

    // Stream in 2 uneven chunks: 1003 tokens (tail=3) + 1498 tokens (total=2501, tail=1)!
    launch_qsa_indexer_qk_and_compress(d_qk, d_qln, d_kln, nullptr, 0, 1003, d_qidx, d_ck, d_tailk, d_tailpos, ModelConfig::ROPE_THETA, 1e-6f, true, 0);
    launch_qsa_indexer_qk_and_compress(d_qk + 1003 * ModelConfig::IDX_QK_DIM, d_qln, d_kln, nullptr, 1003, 1498, d_qidx + 1003 * 512, d_ck, d_tailk, d_tailpos, ModelConfig::ROPE_THETA, 1e-6f, true, 0);

    // Score & select for the last token (pos = 2500 -> 625 complete blocks + 1 tail token = 2049 selected!)
    launch_qsa_indexer_score_topk(d_qidx + (SEQ - 1) * 512, d_ck, nullptr, SEQ - 1, 1, BUDGET_BLKS, d_scores, d_sel, d_nsel, MAX_BLKS, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    int32_t nsel = 0;
    std::vector<int32_t> sel(ModelConfig::IDX_MAX_SELECTED);
    std::vector<float> scores(MAX_BLKS);
    CUDA_CHECK(cudaMemcpy(&nsel, d_nsel, 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(sel.data(), d_sel, ModelConfig::IDX_MAX_SELECTED * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(scores.data(), d_scores, MAX_BLKS * 4, cudaMemcpyDeviceToHost));

    if (nsel != BUDGET_BLKS * 4 + 1) {
        printf("FAIL expected nsel=%d got %d\n", BUDGET_BLKS * 4 + 1, nsel);
        exit(1);
    }
    if (sel[BUDGET_BLKS * 4] != 2500) {
        printf("FAIL expected tail token 2500 got %d\n", sel[BUDGET_BLKS * 4]);
        exit(1);
    }
    // Verify top-512 block threshold accuracy
    std::vector<float> sorted_sc(scores.begin(), scores.begin() + 625);
    std::sort(sorted_sc.begin(), sorted_sc.end(), std::greater<float>());
    float kth_score = sorted_sc[BUDGET_BLKS - 1];
    for (int i = 0; i < BUDGET_BLKS; ++i) {
        int b = sel[i * 4] / 4;
        if (scores[b] + 1e-6f < kth_score) {
            printf("FAIL selected block %d score %.6f < kth %.6f\n", b, scores[b], kth_score);
            exit(1);
        }
    }

    // Verify Tensor Core QSA indexer scoring (T=48 >= 16) matches T=1 scalar scores!
    {
        constexpr int TM = 48;
        int pos0 = SEQ - TM;
        float* d_sc_mma;
        int32_t *d_sel_mma, *d_nsel_mma;
        CUDA_CHECK(cudaMalloc(&d_sc_mma, size_t(TM) * MAX_BLKS * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sel_mma, size_t(TM) * ModelConfig::IDX_MAX_SELECTED * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_nsel_mma, TM * sizeof(int32_t)));
        CUDA_CHECK(cudaMemset(d_sc_mma, 0, size_t(TM) * MAX_BLKS * sizeof(float)));
        launch_qsa_indexer_score_topk(d_qidx + size_t(pos0) * 512, d_ck, nullptr, pos0, TM, BUDGET_BLKS,
                                      d_sc_mma, d_sel_mma, d_nsel_mma, MAX_BLKS, 0, true);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> mma_last(MAX_BLKS);
        CUDA_CHECK(cudaMemcpy(mma_last.data(), d_sc_mma + size_t(TM - 1) * MAX_BLKS, MAX_BLKS * sizeof(float), cudaMemcpyDeviceToHost));
        float max_sc_err = 0.0f;
        for (int b = 0; b < 625; ++b) {
            max_sc_err = std::max(max_sc_err, std::fabs(mma_last[b] - scores[b]));
        }
        printf("idx_mma_err=%.6f ", max_sc_err);
        if (max_sc_err > 1e-3f) { printf("FAIL\n"); exit(1); }
        cudaFree(d_sc_mma); cudaFree(d_sel_mma); cudaFree(d_nsel_mma);
    }

    // Now test Sparse GQA BF16, INT8, and WHT-KV4 on 64 tokens (with 32 selected indices!)
    const int GSEQ = 64, NSEL_TEST = 32;
    std::vector<uint16_t> h_qg(GSEQ * 8192), h_k(GSEQ * 512), h_v(GSEQ * 512), h_qn(256), h_kn(256);
    fill_rand_bf16(h_qg, rng, 0.3f);
    fill_rand_bf16(h_k, rng, 0.3f);
    fill_rand_bf16(h_v, rng, 0.3f);
    fill_rand_bf16(h_qn, rng, 0.05f);
    fill_rand_bf16(h_kn, rng, 0.05f);

    __nv_bfloat16 *d_qg, *d_ki, *d_vi, *d_q_bf, *d_q_w4, *d_gate, *d_kc_bf, *d_vc_bf, *d_o_bf, *d_o_i8, *d_o_w4;
    int8_t *d_kc_i8, *d_vc_i8;
    uint8_t *d_kc_w4, *d_vc_w4;
    uint16_t *d_qn, *d_kn, *d_ks8, *d_vs8, *d_ks4, *d_vs4;
    int32_t *d_gsel, *d_gnsel;

    CUDA_CHECK(cudaMalloc(&d_qg, GSEQ * 8192 * 2));
    CUDA_CHECK(cudaMalloc(&d_ki, GSEQ * 512 * 2));
    CUDA_CHECK(cudaMalloc(&d_vi, GSEQ * 512 * 2));
    CUDA_CHECK(cudaMalloc(&d_q_bf, GSEQ * 4096 * 2));
    CUDA_CHECK(cudaMalloc(&d_q_w4, GSEQ * 4096 * 2));
    CUDA_CHECK(cudaMalloc(&d_gate, GSEQ * 4096 * 2));
    CUDA_CHECK(cudaMalloc(&d_kc_bf, GSEQ * 512 * 2));
    CUDA_CHECK(cudaMalloc(&d_vc_bf, GSEQ * 512 * 2));
    CUDA_CHECK(cudaMalloc(&d_kc_i8, GSEQ * 512));
    CUDA_CHECK(cudaMalloc(&d_vc_i8, GSEQ * 512));
    CUDA_CHECK(cudaMalloc(&d_kc_w4, GSEQ * 256));
    CUDA_CHECK(cudaMalloc(&d_vc_w4, GSEQ * 256));
    CUDA_CHECK(cudaMalloc(&d_qn, 256 * 2));
    CUDA_CHECK(cudaMalloc(&d_kn, 256 * 2));
    CUDA_CHECK(cudaMalloc(&d_ks8, GSEQ * 2 * 2));
    CUDA_CHECK(cudaMalloc(&d_vs8, GSEQ * 2 * 2));
    CUDA_CHECK(cudaMalloc(&d_ks4, GSEQ * 2 * 2));
    CUDA_CHECK(cudaMalloc(&d_vs4, GSEQ * 2 * 2));
    CUDA_CHECK(cudaMalloc(&d_o_bf, 4096 * 2));
    CUDA_CHECK(cudaMalloc(&d_o_i8, 4096 * 2));
    CUDA_CHECK(cudaMalloc(&d_o_w4, 4096 * 2));
    CUDA_CHECK(cudaMalloc(&d_gsel, NSEL_TEST * 4));
    CUDA_CHECK(cudaMalloc(&d_gnsel, 4));

    CUDA_CHECK(cudaMemcpy(d_qg, h_qg.data(), GSEQ * 8192 * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ki, h_k.data(), GSEQ * 512 * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vi, h_v.data(), GSEQ * 512 * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_qn, h_qn.data(), 256 * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kn, h_kn.data(), 256 * 2, cudaMemcpyHostToDevice));

    std::vector<int32_t> h_gsel(NSEL_TEST);
    for (int i = 0; i < NSEL_TEST; ++i) h_gsel[i] = i * 2;
    int32_t h_gnsel = NSEL_TEST;
    CUDA_CHECK(cudaMemcpy(d_gsel, h_gsel.data(), NSEL_TEST * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gnsel, &h_gnsel, 4, cudaMemcpyHostToDevice));

    launch_qk_norm_rope_split_gate_bf16(d_qg, d_ki, d_vi, d_qn, d_kn, nullptr, 0, GSEQ, d_q_bf, d_gate, d_kc_bf, d_vc_bf, ModelConfig::ROPE_THETA, 1e-6f, 0);
    launch_qk_norm_rope_split_gate_kv8(d_qg, d_ki, d_vi, d_qn, d_kn, nullptr, 0, GSEQ, d_q_bf, d_gate, d_kc_i8, d_vc_i8, d_ks8, d_vs8, ModelConfig::ROPE_THETA, 1e-6f, 0);
    launch_qk_norm_rope_split_gate_wht4(d_qg, d_ki, d_vi, d_qn, d_kn, nullptr, 0, GSEQ, d_q_w4, d_gate, d_kc_w4, d_vc_w4, d_ks4, d_vs4, ModelConfig::ROPE_THETA, 1e-6f, 0);

    int last = GSEQ - 1;
    launch_qsa_sparse_gqa_bf16(d_q_bf + last * 4096, d_gate + last * 4096, d_kc_bf, d_vc_bf, d_gsel, d_gnsel, 1, NSEL_TEST, d_o_bf, 0);
    launch_qsa_sparse_gqa_kv8(d_q_bf + last * 4096, d_gate + last * 4096, d_kc_i8, d_vc_i8, d_ks8, d_vs8, d_gsel, d_gnsel, 1, NSEL_TEST, d_o_i8, 0);
    launch_qsa_sparse_gqa_wht4(d_q_w4 + last * 4096, d_gate + last * 4096, d_kc_w4, d_vc_w4, d_ks4, d_vs4, d_gsel, d_gnsel, 1, NSEL_TEST, d_o_w4, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint16_t> o_bf(4096), o_i8(4096), o_w4(4096);
    CUDA_CHECK(cudaMemcpy(o_bf.data(), d_o_bf, 4096 * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(o_i8.data(), d_o_i8, 4096 * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(o_w4.data(), d_o_w4, 4096 * 2, cudaMemcpyDeviceToHost));

    float err_i8 = 0.0f, err_w4 = 0.0f;
    for (int i = 0; i < 4096; ++i) {
        float b = bf16_to_f32_host(o_bf[i]);
        err_i8 = std::max(err_i8, std::fabs(bf16_to_f32_host(o_i8[i]) - b));
        err_w4 = std::max(err_w4, std::fabs(bf16_to_f32_host(o_w4[i]) - b));
    }
    printf("nsel=%d kv8_err=%.4f wht4_err=%.4f ", nsel, err_i8, err_w4);
    if (err_i8 > 0.02f || err_w4 > 0.10f) {
        printf("FAIL\n"); exit(1);
    }
    // The two mixed layouts have different layer strides for K and V.
    float* split;
    CUDA_CHECK(cudaMalloc(&split, 16 * 40 * 260 * sizeof(float)));
    for (auto mode : {KvCacheMode::K8V4, KvCacheMode::K8V5}) {
        auto* keys = reinterpret_cast<uint8_t*>(d_kc_i8);
        auto* values = reinterpret_cast<uint8_t*>(d_vc_i8);
        launch_qk_norm_rope_split_gate_wht4(d_qg, d_ki, d_vi, d_qn, d_kn, nullptr, 0, GSEQ,
            d_q_w4, d_gate, keys, values, d_ks4, d_vs4, ModelConfig::ROPE_THETA, 1e-6f,
            0, nullptr, nullptr, nullptr, mode);
        for (bool split_k : {false, true}) {
            launch_qsa_sparse_gqa_wht4(d_q_w4 + last * 4096, d_gate + last * 4096,
                keys, values, d_ks4, d_vs4, d_gsel, d_gnsel, 1, NSEL_TEST, d_o_w4,
                0, nullptr, split_k ? split : nullptr, mode);
            CUDA_CHECK(cudaMemcpy(o_w4.data(), d_o_w4, 4096 * 2, cudaMemcpyDeviceToHost));
            float err = 0;
            for (int i = 0; i < 4096; ++i) {
                float diff = fabsf(bf16_to_f32_host(o_w4[i]) - bf16_to_f32_host(o_bf[i]));
                if (!std::isfinite(diff)) exit(1);
                err = std::max(err, diff);
            }
            printf("k8v%d_%s=%.4f ", mode == KvCacheMode::K8V4 ? 4 : 5, split_k ? "split" : "serial", err);
            if (err > 0.10f) exit(1);
        }
    }
    cudaFree(split);
    printf("PASS\n");

    cudaFree(d_qk); cudaFree(d_qidx); cudaFree(d_ck); cudaFree(d_tailk); cudaFree(d_tailpos);
    cudaFree(d_qln); cudaFree(d_kln); cudaFree(d_scores); cudaFree(d_sel); cudaFree(d_nsel);
    cudaFree(d_qg); cudaFree(d_ki); cudaFree(d_vi); cudaFree(d_q_bf); cudaFree(d_q_w4); cudaFree(d_gate);
    cudaFree(d_kc_bf); cudaFree(d_vc_bf); cudaFree(d_kc_i8); cudaFree(d_vc_i8); cudaFree(d_kc_w4); cudaFree(d_vc_w4);
    cudaFree(d_qn); cudaFree(d_kn); cudaFree(d_ks8); cudaFree(d_vs8); cudaFree(d_ks4); cudaFree(d_vs4);
    cudaFree(d_o_bf); cudaFree(d_o_i8); cudaFree(d_o_w4); cudaFree(d_gsel); cudaFree(d_gnsel);
}

// ============================================================================
// 5. Test MoE Router + W4A16 Experts + Shared Expert Gate
// ============================================================================
// Independent 16x16 WMMA reference with padded rows. Load directly from
// global memory so neither the staging nor the MMA fragment mapping is shared.
static __global__ void router_prefill_reference(const __nv_bfloat16* x, const __nv_bfloat16* w,
                                                float* logits, int hidden, int experts) {
    using namespace nvcuda::wmma;
    const int row = blockIdx.y * 16, col = blockIdx.x * 16;
    fragment<accumulator, 16, 16, 16, float> acc;
    fill_fragment(acc, 0.f);
    for (int k = 0; k < hidden; k += 16) {
        fragment<matrix_a, 16, 16, 16, __nv_bfloat16, row_major> a;
        fragment<matrix_b, 16, 16, 16, __nv_bfloat16, col_major> b;
        load_matrix_sync(a, x + row * hidden + k, hidden);
        load_matrix_sync(b, w + col * hidden + k, hidden);
        mma_sync(acc, a, b, acc);
    }
    store_matrix_sync(logits + row * experts + col, acc, experts, mem_row_major);
}

static void test_router_prefill() {
    constexpr int T = 129, padded = 144, K = 8;
    std::mt19937 rng(314);
    for (int hidden : {64, 128, 2048}) {
        const int experts = hidden == 128 ? 240 : 256;
        std::vector<uint16_t> data((padded + experts) * hidden);
        fill_rand_bf16(data, rng, 0.2f);
        __nv_bfloat16* x;
        float *logits, *weights;
        int* ids;
        CUDA_CHECK(cudaMalloc(&x, data.size() * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&logits, 2 * padded * experts * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&weights, T * K * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&ids, T * K * sizeof(int)));
        CUDA_CHECK(cudaMemcpy(x, data.data(), data.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(logits, 0xa5, padded * experts * sizeof(float)));
        const auto* w = x + padded * hidden;
        router_prefill_reference<<<dim3(experts / 16, padded / 16), 32>>>(
            x, w, logits + padded * experts, hidden, experts);
        launch_moe_router_topk8(x, reinterpret_cast<const uint16_t*>(w), ids, weights,
                                T, hidden, experts, K, 0, logits);
        std::vector<uint32_t> bits(2 * padded * experts);
        CUDA_CHECK(cudaMemcpy(bits.data(), logits, bits.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        for (int i = 0; i < padded * experts; ++i) {
            const uint32_t expected = i < T * experts ? bits[padded * experts + i] : 0xa5a5a5a5u;
            if (bits[i] != expected) {
                fprintf(stderr, "Prefill router H=%d E=%d logit %d expected %08x got %08x\n",
                        hidden, experts, i, expected, bits[i]);
                exit(1);
            }
        }
        CUDA_CHECK(cudaFree(x)); CUDA_CHECK(cudaFree(logits));
        CUDA_CHECK(cudaFree(weights)); CUDA_CHECK(cudaFree(ids));
    }
    puts("Prefill router FP32 logits and row guards EXACT");
}

static void test_moe_router_and_experts() {
    printf("[5/6] Testing MoE Router (256->top8) + W4A16 Experts + Shared Gate... ");
    std::mt19937 rng(555);
    const int T = 3, H = 2048, INTERM = 512, NE = 32, TOPK = 8; // 32 experts in unit test to keep fast

    std::vector<uint16_t> h_x(T * H), h_Wg(NE * H), h_sh_out(T * H), h_sh_gate(H);
    fill_rand_bf16(h_x, rng, 0.3f);
    fill_rand_bf16(h_Wg, rng, 0.1f);
    fill_rand_bf16(h_sh_out, rng, 0.3f);
    fill_rand_bf16(h_sh_gate, rng, 0.1f);

    std::vector<float> h_gu_f(NE * 2 * INTERM * H), h_dn_f(NE * H * INTERM);
    std::normal_distribution<float> nd(0.0f, 0.05f);
    for (auto& v : h_gu_f) v = nd(rng);
    for (auto& v : h_dn_f) v = nd(rng);

    std::vector<uint32_t> h_gu_p, h_dn_p;
    std::vector<uint16_t> h_gu_s, h_dn_s;
    std::vector<float> h_gu_dq, h_dn_dq;
    quantize_w4_g128(h_gu_f, NE * 2 * INTERM, H, h_gu_p, h_gu_s, h_gu_dq);
    quantize_w4_g128(h_dn_f, NE * H, INTERM, h_dn_p, h_dn_s, h_dn_dq);

    // CPU reference
    std::vector<float> ref_out(T * H, 0.0f);
    for (int t = 0; t < T; ++t) {
        std::vector<float> logits(NE);
        float max_l = -1e30f;
        for (int e = 0; e < NE; ++e) {
            double acc = 0.0;
            for (int d = 0; d < H; ++d) acc += bf16_to_f32_host(h_x[t * H + d]) * bf16_to_f32_host(h_Wg[e * H + d]);
            logits[e] = static_cast<float>(acc);
            max_l = std::max(max_l, logits[e]);
        }
        float sum_e = 0.0f;
        for (int e = 0; e < NE; ++e) { logits[e] = std::exp(logits[e] - max_l); sum_e += logits[e]; }
        for (int e = 0; e < NE; ++e) logits[e] /= sum_e;
        std::vector<int> idx(NE);
        for (int e = 0; e < NE; ++e) idx[e] = e;
        std::partial_sort(idx.begin(), idx.begin() + TOPK, idx.end(), [&](int a, int b) { return logits[a] > logits[b]; });
        float wsum = 0.0f;
        for (int k = 0; k < TOPK; ++k) wsum += logits[idx[k]];

        for (int k = 0; k < TOPK; ++k) {
            int e = idx[k];
            float wt = logits[e] / wsum;
            std::vector<float> hid(INTERM);
            for (int m = 0; m < INTERM; ++m) {
                double g = 0.0, u = 0.0;
                for (int d = 0; d < H; ++d) {
                    float xv = bf16_to_f32_host(h_x[t * H + d]);
                    g += xv * h_gu_dq[(static_cast<size_t>(e) * 2 * INTERM + m) * H + d];
                    u += xv * h_gu_dq[(static_cast<size_t>(e) * 2 * INTERM + INTERM + m) * H + d];
                }
                hid[m] = bf16_to_f32_host(f32_to_bf16(silu_h(static_cast<float>(g)) * static_cast<float>(u)));
            }
            for (int d = 0; d < H; ++d) {
                double acc = 0.0;
                for (int m = 0; m < INTERM; ++m) acc += hid[m] * h_dn_dq[(static_cast<size_t>(e) * H + d) * INTERM + m];
                ref_out[t * H + d] += wt * static_cast<float>(acc);
            }
        }
        double sg_dot = 0.0;
        for (int d = 0; d < H; ++d) sg_dot += bf16_to_f32_host(h_x[t * H + d]) * bf16_to_f32_host(h_sh_gate[d]);
        float sg = sigmoid_h(static_cast<float>(sg_dot));
        for (int d = 0; d < H; ++d) ref_out[t * H + d] += sg * bf16_to_f32_host(h_sh_out[t * H + d]);
    }

    __nv_bfloat16 *d_x, *d_interm, *d_out, *d_sh_out;
    uint16_t *d_Wg, *d_gu_s, *d_dn_s, *d_sh_gate;
    uint32_t *d_gu_p, *d_dn_p;
    int32_t* d_ids;
    float* d_wts;

    CUDA_CHECK(cudaMalloc(&d_x, T * H * 2));
    CUDA_CHECK(cudaMalloc(&d_Wg, NE * H * 2));
    CUDA_CHECK(cudaMalloc(&d_ids, T * TOPK * 4));
    CUDA_CHECK(cudaMalloc(&d_wts, T * TOPK * 4));
    CUDA_CHECK(cudaMalloc(&d_gu_p, h_gu_p.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_gu_s, h_gu_s.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_dn_p, h_dn_p.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_dn_s, h_dn_s.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_interm, T * TOPK * INTERM * 2));
    CUDA_CHECK(cudaMalloc(&d_out, T * H * 2));
    CUDA_CHECK(cudaMalloc(&d_sh_out, T * H * 2));
    CUDA_CHECK(cudaMalloc(&d_sh_gate, H * 2));

    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), T * H * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Wg, h_Wg.data(), NE * H * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gu_p, h_gu_p.data(), h_gu_p.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gu_s, h_gu_s.data(), h_gu_s.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dn_p, h_dn_p.data(), h_dn_p.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dn_s, h_dn_s.data(), h_dn_s.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sh_out, h_sh_out.data(), T * H * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sh_gate, h_sh_gate.data(), H * 2, cudaMemcpyHostToDevice));

    launch_moe_router_topk8(d_x, d_Wg, d_ids, d_wts, T, H, NE, TOPK, 0);
    launch_moe_experts_w4a16(d_x, d_ids, d_wts, d_gu_p, d_gu_s, d_dn_p, d_dn_s, d_interm, d_out, T, H, INTERM, TOPK, 0);
    launch_moe_shared_gate_add(d_out, d_sh_out, d_x, d_sh_gate, T, H, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint16_t> g_out(T * H);
    CUDA_CHECK(cudaMemcpy(g_out.data(), d_out, T * H * 2, cudaMemcpyDeviceToHost));
    float max_err = 0.0f;
    for (int i = 0; i < T * H; ++i) max_err = std::max(max_err, std::fabs(bf16_to_f32_host(g_out[i]) - ref_out[i]));

    printf("max_err=%.5f ", max_err);
    if (max_err > 0.02f) { printf("FAIL\n"); exit(1); }

    // Verify grouped register-dequant MMA MoE (T=48 >= 32) vs scalar T=1 per-token reference!
    {
        constexpr int TM = 48;
        std::vector<uint16_t> hx(TM * H);
        fill_rand_bf16(hx, rng, 0.3f);
        __nv_bfloat16 *dx, *d_im, *d_o_mma, *d_o_ref;
        int32_t *d_id, *d_off, *d_stk;
        float *d_wt, *d_part;
        CUDA_CHECK(cudaMalloc(&dx, TM * H * 2));
        CUDA_CHECK(cudaMalloc(&d_im, TM * TOPK * INTERM * 2));
        CUDA_CHECK(cudaMalloc(&d_o_mma, TM * H * 2));
        CUDA_CHECK(cudaMalloc(&d_o_ref, TM * H * 2));
        CUDA_CHECK(cudaMalloc(&d_id, TM * TOPK * 4));
        CUDA_CHECK(cudaMalloc(&d_wt, TM * TOPK * 4));
        CUDA_CHECK(cudaMalloc(&d_off, (NE + 1) * 4));
        CUDA_CHECK(cudaMalloc(&d_stk, TM * TOPK * 4));
        CUDA_CHECK(cudaMalloc(&d_part, size_t(TM) * TOPK * H * 4));
        CUDA_CHECK(cudaMemcpy(dx, hx.data(), TM * H * 2, cudaMemcpyHostToDevice));

        launch_moe_router_topk8(dx, d_Wg, d_id, d_wt, TM, H, NE, TOPK, 0);
        // Scalar ungrouped reference (pass d_exp_offsets=nullptr)
        launch_moe_experts_w4a16(dx, d_id, d_wt, d_gu_p, d_gu_s, d_dn_p, d_dn_s, d_im, d_o_ref, TM, H, INTERM, TOPK, 0);
        // Grouped register-dequant MMA path (T=48 >= 32)
        launch_moe_experts_w4a16(dx, d_id, d_wt, d_gu_p, d_gu_s, d_dn_p, d_dn_s, d_im, d_o_mma, TM, H, INTERM, TOPK, 0,
                                 NE, d_off, d_stk, d_part, true);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<uint16_t> o_ref(TM * H), o_mma(TM * H);
        CUDA_CHECK(cudaMemcpy(o_ref.data(), d_o_ref, TM * H * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(o_mma.data(), d_o_mma, TM * H * 2, cudaMemcpyDeviceToHost));
        float moe_mma_err = 0.0f;
        for (int i = 0; i < TM * H; ++i)
            moe_mma_err = std::max(moe_mma_err, std::fabs(bf16_to_f32_host(o_ref[i]) - bf16_to_f32_host(o_mma[i])));
        printf("moe_mma_err=%.5f ", moe_mma_err);
        if (moe_mma_err > 0.02f) { printf("FAIL\n"); exit(1); }
        // Keep grouping and all inputs fixed. The policy must do nothing
        // below 32 and exercise two distinguishable paths on this fixture at 32.
        for (int n : {31, 32}) {
            for (bool mma : {false, true}) {
                auto& host = mma ? o_mma : o_ref;
                launch_moe_experts_w4a16(dx, d_id, d_wt, d_gu_p, d_gu_s, d_dn_p, d_dn_s, d_im,
                                         d_o_mma, n, H, INTERM, TOPK, 0, NE, d_off, d_stk, d_part, mma);
                CUDA_CHECK(cudaMemcpy(host.data(), d_o_mma, n * H * 2, cudaMemcpyDeviceToHost));
            }
            int changed = 0;
            for (int i = 0; i < n * H; ++i) {
                const float delta = bf16_to_f32_host(o_ref[i]) - bf16_to_f32_host(o_mma[i]);
                if (!std::isfinite(delta) || std::fabs(delta) > 0.02f) {
                    printf("Expert prefill control failed n=%d at %d\n", n, i); exit(1);
                }
                changed += o_ref[i] != o_mma[i];
            }
            printf("changed_%d=%d ", n, changed);
            if ((n == 31) != (changed == 0)) { printf("Dispatch threshold failed\n"); exit(1); }
        }
        cudaFree(dx); cudaFree(d_im); cudaFree(d_o_mma); cudaFree(d_o_ref);
        cudaFree(d_id); cudaFree(d_wt); cudaFree(d_off); cudaFree(d_stk); cudaFree(d_part);
    }
    printf("PASS\n");

    cudaFree(d_x); cudaFree(d_Wg); cudaFree(d_ids); cudaFree(d_wts);
    cudaFree(d_gu_p); cudaFree(d_gu_s); cudaFree(d_dn_p); cudaFree(d_dn_s);
    cudaFree(d_interm); cudaFree(d_out); cudaFree(d_sh_out); cudaFree(d_sh_gate);
}

// ============================================================================
// 6. Test MTP 4-Stream HC Fusion
// ============================================================================
static void test_mtp_hc_fuse() {
    printf("[6/6] Testing MTP 4-Stream HC Fusion... ");
    std::mt19937 rng(777);
    const int T = 2, HC = 4, H = 2048, HCH = HC * H;

    std::vector<uint16_t> h_emb(T * H), h_Ht(T * HCH), h_ne(H), h_nh(HCH), h_fe(H * H), h_fh(H * H);
    fill_rand_bf16(h_emb, rng, 0.4f);
    fill_rand_bf16(h_Ht, rng, 0.4f);
    fill_rand_bf16(h_ne, rng, 0.1f);
    fill_rand_bf16(h_nh, rng, 0.1f);
    fill_rand_bf16(h_fe, rng, 0.02f);
    fill_rand_bf16(h_fh, rng, 0.02f);

    // CPU reference
    std::vector<float> ref_out(T * HCH);
    for (int t = 0; t < T; ++t) {
        double sq_e = 0.0, sq_h = 0.0;
        for (int d = 0; d < H; ++d) { double v = bf16_to_f32_host(h_emb[t * H + d]); sq_e += v * v; }
        for (int d = 0; d < HCH; ++d) { double v = bf16_to_f32_host(h_Ht[t * HCH + d]); sq_h += v * v; }
        float inv_e = 1.0f / std::sqrt(static_cast<float>(sq_e / H) + 1e-6f);
        float inv_h = 1.0f / std::sqrt(static_cast<float>(sq_h / HCH) + 1e-6f);
        std::vector<float> en(H), hn(HCH);
        for (int d = 0; d < H; ++d) en[d] = bf16_to_f32_host(f32_to_bf16(bf16_to_f32_host(h_emb[t * H + d]) * inv_e * (1.0f + bf16_to_f32_host(h_ne[d]))));
        for (int d = 0; d < HCH; ++d) hn[d] = bf16_to_f32_host(f32_to_bf16(bf16_to_f32_host(h_Ht[t * HCH + d]) * inv_h * (1.0f + bf16_to_f32_host(h_nh[d]))));

        std::vector<float> ep(H);
        for (int r = 0; r < H; ++r) {
            double acc = 0.0;
            for (int c = 0; c < H; ++c) acc += en[c] * bf16_to_f32_host(h_fe[r * H + c]);
            ep[r] = bf16_to_f32_host(f32_to_bf16(static_cast<float>(acc)));
        }
        for (int s = 0; s < HC; ++s) {
            for (int r = 0; r < H; ++r) {
                double acc = 0.0;
                for (int c = 0; c < H; ++c) acc += hn[s * H + c] * bf16_to_f32_host(h_fh[r * H + c]);
                float hp = bf16_to_f32_host(f32_to_bf16(static_cast<float>(acc)));
                ref_out[(t * HC + s) * H + r] = bf16_to_f32_host(f32_to_bf16(ep[r] + hp));
            }
        }
    }

    __nv_bfloat16 *d_emb, *d_Ht, *d_se, *d_sh, *d_out;
    uint16_t *d_ne, *d_nh, *d_fe, *d_fh;
    CUDA_CHECK(cudaMalloc(&d_emb, T * H * 2));
    CUDA_CHECK(cudaMalloc(&d_Ht, T * HCH * 2));
    CUDA_CHECK(cudaMalloc(&d_se, T * H * 2));
    CUDA_CHECK(cudaMalloc(&d_sh, T * HCH * 2));
    CUDA_CHECK(cudaMalloc(&d_out, T * HCH * 2));
    CUDA_CHECK(cudaMalloc(&d_ne, H * 2));
    CUDA_CHECK(cudaMalloc(&d_nh, HCH * 2));
    CUDA_CHECK(cudaMalloc(&d_fe, H * H * 2));
    CUDA_CHECK(cudaMalloc(&d_fh, H * H * 2));

    CUDA_CHECK(cudaMemcpy(d_emb, h_emb.data(), T * H * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Ht, h_Ht.data(), T * HCH * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ne, h_ne.data(), H * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nh, h_nh.data(), HCH * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_fe, h_fe.data(), H * H * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_fh, h_fh.data(), H * H * 2, cudaMemcpyHostToDevice));

    launch_mtp_hc_fuse_bf16(d_emb, d_Ht, d_ne, d_nh, d_fe, d_fh, d_se, d_sh, d_out, T, HC, H, 1e-6f, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint16_t> g_out(T * HCH);
    CUDA_CHECK(cudaMemcpy(g_out.data(), d_out, T * HCH * 2, cudaMemcpyDeviceToHost));
    float max_err = 0.0f;
    for (int i = 0; i < T * HCH; ++i) max_err = std::max(max_err, std::fabs(bf16_to_f32_host(g_out[i]) - ref_out[i]));

    printf("max_err=%.5f ", max_err);
    if (max_err > 0.02f) { printf("FAIL\n"); exit(1); }
    printf("PASS\n");

    cudaFree(d_emb); cudaFree(d_Ht); cudaFree(d_se); cudaFree(d_sh); cudaFree(d_out);
    cudaFree(d_ne); cudaFree(d_nh); cudaFree(d_fe); cudaFree(d_fh);
}

// Exercise the W8 overlay without loading a checkpoint. Compare BF16 bits
// at the convolution state, projection and MoE boundaries used by decode.
static void test_swift_decode_fusion() {
    using B = __nv_bfloat16;
    constexpr int H = 2048, I = 512, E = 8, N = 128;
    std::mt19937 rng(315);
    std::vector<void*> allocations;
    auto upload = [&]<typename T>(std::vector<T> data) {
        T* p;
        CUDA_CHECK(cudaMalloc(&p, data.size() * sizeof(T)));
        allocations.push_back(p);
        CUDA_CHECK(cudaMemcpy(p, data.data(), data.size() * sizeof(T), cudaMemcpyHostToDevice));
        return p;
    };
    auto bf = [&](int n) {
        std::vector<uint16_t> v(n);
        fill_rand_bf16(v, rng, 0.1f);
        return upload(v);
    };
    auto buf = [&](int n) { return reinterpret_cast<B*>(bf(n)); };
    auto packed = [&](int n) {
        std::vector<uint32_t> v(n);
        for (auto& word : v) word = rng();
        return upload(v);
    };
    auto scales = [&](int n) {
        std::vector<uint16_t> v(n / 128);
        for (auto& f : v) f = f32_to_f16(0.001f * (1 + rng() % 5));
        return upload(v);
    };
    auto exact = [](B* a, B* b, int n, const char* what) {
        std::vector<uint16_t> ref(n), fused(n);
        CUDA_CHECK(cudaMemcpy(ref.data(), a, n * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(fused.data(), b, n * 2, cudaMemcpyDeviceToHost));
        if (ref != fused) {
            fprintf(stderr, "Decode fusion %s differs at %td\n", what,
                    std::mismatch(ref.begin(), ref.end(), fused.begin()).first - ref.begin());
            exit(1);
        }
    };
    B *x = buf(H), *ref = buf(H), *out = buf(H);
    auto *w = packed(2 * I * H / 4);
    auto *sc = scales(2 * I * H);
    auto projection = [&](int j) {
        launch_w8a16_linear(x, w + j*N*H/4, sc + j*N*H/128, ref + j*N, 1, N, H, 0);
    };
    for (int j = 0; j < 4; ++j) projection(j);
    launch_qsa_qkv_idx_fused(x, w, sc, out, N,
        w+N*H/4, sc+N*H/128, out+N, N, w+2*N*H/4, sc+2*N*H/128, out+2*N, N,
        w+3*N*H/4, sc+3*N*H/128, out+3*N, N, 1, H, 0, false, true);
    exact(ref, out, 4*N, "QSA");

    B *state = buf(3*N), *state2 = buf(3*N);
    CUDA_CHECK(cudaMemcpy(state2, state, 6*N, cudaMemcpyDeviceToDevice));
    auto *conv = bf(4*N), *a = bf(32*H), *b = bf(32*H);
    launch_bf16_linear(x, a, ref+2*N, 1, 32, H, 0);
    launch_bf16_linear(x, b, ref+2*N+32, 1, 32, H, 0);
    launch_causal_conv1d_silu(ref, state, conv, 1, N, nullptr, 0, N);
    CUDA_CHECK(cudaMemset(out, 0, H*2));
    launch_gdn_in_proj_fused(x, w, sc, out, N, w+N*H/4, sc+N*H/128, out+N, N,
        a, out+2*N, 32, b, out+2*N+32, 32, 1, H, 0, state2, conv, false, true);
    exact(ref, out, 2*N+64, "GDN");
    exact(state, state2, 3*N, "convolution state");

    // Reuse the final 640 W8 rows as the real [512 Q | 128 K] indexer.
    // Only the attention projections change precision with the overlay.
    // Leave NaNs in the skipped query slots and a guard past the last key.
    constexpr int idx = 3 * N, queries = ModelConfig::IDX_Q_HEADS * ModelConfig::IDX_HEAD_DIM;
    constexpr int end = idx + ModelConfig::IDX_QK_DIM;
    static_assert(H == ModelConfig::HIDDEN_SIZE && end == 2 * I && end < H);
    for (bool w8 : {false, true}) {
        const int words = H / (w8 ? 4 : 8);
        auto project = [&](B* dst, int skip) {
            launch_qsa_qkv_idx_fused(x, w, sc, dst, N,
                w + N * words, sc + N * H/128, dst + N, N,
                w + 2*N * words, sc + 2*N * H/128, dst + 2*N, N,
                w + (idx + skip) * H/4, sc + (idx + skip) * H/128, dst + idx + skip,
                ModelConfig::IDX_QK_DIM - skip, 1, H, 0, false, w8);
            CUDA_CHECK(cudaGetLastError());
        };
        CUDA_CHECK(cudaMemset(ref, 0, end * sizeof(B)));
        CUDA_CHECK(cudaMemset(ref + end, 0xff, (H - end) * sizeof(B)));
        project(ref, 0);
        CUDA_CHECK(cudaMemset(ref + idx, 0xff, queries * sizeof(B)));
        CUDA_CHECK(cudaMemset(out, 0xff, H * sizeof(B)));
        project(out, queries);
        exact(ref, out, H, w8 ? "W8 QSA keys only" : "W4 QSA keys only");
    }
    puts("QSA T=1 full vs keys-only indexer, W4 and W8 attention, skipped Q untouched EXACT");

    auto *ids = upload(std::vector<int32_t>{7,2,6,3,0,5,1,4});
    auto *wt = upload(std::vector<float>{.27f,.21f,.16f,.13f,.09f,.08f,.04f,.02f});
    auto *gu = packed(E*2*I*H/8), *down = packed(E*I*H/8), *sd = packed(I*H/4);
    auto *gs = scales(E*2*I*H), *ds = scales(E*I*H), *ss = scales(I*H), *gate = bf(H);
    B *inter = buf(E*I), *sh = buf(2*I), *act = buf(I), *shared = buf(H);
    launch_moe_experts_w4a16(x, ids, wt, gu, gs, down, ds, inter, ref, 1, H, I, E, 0);
    launch_w8a16_linear(x, w, sc, sh, 1, 2*I, H, 0);
    launch_swiglu_split(sh, act, 1, I, 0);
    launch_w8a16_linear(act, sd, ss, shared, 1, H, I, 0);
    launch_moe_shared_gate_add(ref, shared, x, gate, 1, H, 0);
    launch_moe_routed_and_shared_w4a16_m1(x, ids, wt, gu, gs, down, ds, w, sc,
        nullptr, nullptr, sd, ss, gate, buf(E*I), buf(I), upload(std::vector<float>(1)),
        out, H, I, E, 0, 1, true);
    exact(ref, out, H, "MoE");
    for (auto p : allocations) CUDA_CHECK(cudaFree(p));
    printf("Swift W8 fused GDN, QSA and mixed MoE decode EXACT\n");
}

// Compare the exact verifier with independent single-row projections and
// the previous four-node graph. Time both graphs on the same inputs.
static void test_swift_verify_inputs(bool bench) {
    using B = __nv_bfloat16;
    using C = ModelConfig;
    constexpr int H = C::HIDDEN_SIZE, V = C::LIN_V_HEADS, capacity = 9;
    constexpr int channels = C::LIN_QKV_DIM + C::LIN_VAL_DIM;
    static_assert(channels >= C::ATTN_Q_GATE_DIM + 2 * C::ATTN_KV_DIM + C::IDX_QK_DIM);
    std::mt19937 rng(9047);
    std::vector<uint16_t> x(capacity * H), ab(2 * V * H), scale(channels * H / 128);
    std::vector<uint32_t> packed(channels * H / 4);
    fill_rand_bf16(x, rng);
    fill_rand_bf16(ab, rng, 0.03f);
    for (auto& word : packed) word = rng();
    for (auto& sc : scale) sc = f32_to_f16((1 + rng() % 2048) / 1048576.0f);
    auto upload = [](auto*& p, const auto& src) {
        CUDA_CHECK(cudaMalloc(&p, src.size() * sizeof(*p)));
        CUDA_CHECK(cudaMemcpy(p, src.data(), src.size() * sizeof(*p), cudaMemcpyHostToDevice));
    };
    B *dx, *out;
    uint32_t* dw;
    uint16_t *ds, *dab;
    upload(dx, x); upload(dw, packed); upload(ds, scale); upload(dab, ab);
    // Leave space after each result to detect writes past the active rows.
    constexpr int guard = 16, size = capacity * (channels + 2 * V) + 5 * guard;
    std::vector<uint16_t> ref(size), got(size);
    CUDA_CHECK(cudaMalloc(&out, size * sizeof(B)));
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    auto check = [&](bool gdn, int rows, bool exact, bool native) {
        const char* name = gdn ? "GDN" : "QSA";
        const int n[] = {(gdn ? C::LIN_QKV_DIM : C::ATTN_Q_GATE_DIM) - int(!native),
                         gdn ? C::LIN_VAL_DIM : C::ATTN_KV_DIM,
                         gdn ? V : C::ATTN_KV_DIM, gdn ? V : C::IDX_QK_DIM};
        B* y[4];
        const uint32_t* w[4];
        const uint16_t* s[4];
        int offset = 0;
        for (int j = 0; j < 4; ++j) {
            y[j] = out + (j + 1) * guard + capacity * offset;
            if (!gdn || j < 2) {
                w[j] = dw + offset * (H / 4);
                s[j] = ds + offset * (H / 128);
            }
            offset += n[j];
        }
        auto split = [&](int tile) {
            for (int t = 0; t < rows; t += tile) {
                for (int j = 0; j < 4; ++j) {
                    if (gdn && j >= 2)
                        launch_bf16_linear(dx + t*H, dab + (j-2)*V*H, y[j] + t*V, tile, V, H, stream);
                    else
                        launch_w8a16_linear(dx + t*H, w[j], s[j], y[j] + t*n[j], tile, n[j], H, stream, exact);
                }
            }
        };
        auto fused = [&] {
            if (gdn)
                launch_gdn_in_proj_fused(dx, w[0], s[0], y[0], n[0], w[1], s[1], y[1], n[1],
                    dab, y[2], V, dab + V*H, y[3], V, rows, H, stream, nullptr, nullptr, exact, true);
            else
                launch_qsa_qkv_idx_fused(dx, w[0], s[0], y[0], n[0], w[1], s[1], y[1], n[1],
                    w[2], s[2], y[2], n[2], w[3], s[3], y[3], n[3], rows, H, stream, exact, true);
        };
        auto read = [&](auto& host) {
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpyAsync(host.data(), out, size * sizeof(B), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
        };
        CUDA_CHECK(cudaMemsetAsync(out, 0xff, size * sizeof(B), stream));
        // Fast verification deliberately uses different projection kernels.
        split(exact ? 1 : rows);
        read(ref);
        for (int j = 0; j < 4; ++j) {
            for (int i = 0; i < rows * n[j]; ++i) {
                if (!std::isfinite(bf16_to_f32_host(ref[y[j] - out + i]))) {
                    fprintf(stderr, "%s projection %d nonfinite reference at %d\n", name, j, i);
                    exit(1);
                }
            }
        }
        const int calls = bench && native && exact && rows <= 8 ? 8 : 1;
        cudaGraphExec_t exec[2];
        for (int variant = 0; variant < 2; ++variant) {
            CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            for (int i = 0; i < calls; ++i) {
                if (variant) fused();
                else split(rows);
            }
            cudaGraph_t graph;
            CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
            CUDA_CHECK(cudaGraphInstantiate(&exec[variant], graph, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphDestroy(graph));
            CUDA_CHECK(cudaMemsetAsync(out, 0xff, size * sizeof(B), stream));
            CUDA_CHECK(cudaGraphLaunch(exec[variant], stream));
            read(got);
            if (got != ref) {
                fprintf(stderr, "%s W8 rows=%d exact=%d native=%d fused=%d mismatch at %td\n",
                        name, rows, exact, native, variant, std::mismatch(ref.begin(), ref.end(), got.begin()).first - ref.begin());
                exit(1);
            }
        }
        if (calls > 1) {
            cudaEvent_t start, stop;
            CUDA_CHECK(cudaEventCreate(&start));
            CUDA_CHECK(cudaEventCreate(&stop));
            for (int pair = -2; pair < 16; ++pair) {
                for (int order = 0; order < 2; ++order) {
                    int variant = order ^ (pair & 1);
                    CUDA_CHECK(cudaEventRecord(start, stream));
                    CUDA_CHECK(cudaGraphLaunch(exec[variant], stream));
                    CUDA_CHECK(cudaEventRecord(stop, stream));
                    CUDA_CHECK(cudaEventSynchronize(stop));
                    float ms;
                    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
                    if (pair >= 0)
                        printf("w8_inputs kind=%s rows=%d pair=%d order=%d fused=%d calls=%d us=%.6f\n",
                               name, rows, pair, order, variant, calls, ms * 1000. / calls);
                }
            }
            CUDA_CHECK(cudaEventDestroy(start)); CUDA_CHECK(cudaEventDestroy(stop));
        }
        for (auto g : exec) CUDA_CHECK(cudaGraphExecDestroy(g));
    };
    for (bool gdn : {true, false}) {
        for (int rows = 2; rows <= 8; ++rows) check(gdn, rows, true, true);
        check(gdn, 5, false, true); // fast verification
        check(gdn, 3, true, false); // ragged channel count
        check(gdn, 7, true, false); // odd widths must skip the two-channel kernel
        check(gdn, 9, true, true);  // more than one eight-row tile
    }
    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaFree(dx)); CUDA_CHECK(cudaFree(dw)); CUDA_CHECK(cudaFree(ds));
    CUDA_CHECK(cudaFree(dab)); CUDA_CHECK(cudaFree(out));
    puts("Swift W8 GDN and QSA input projections, rows 2..8 and split fallbacks EXACT");
}

// See proofs/Qwen4DraftKey.lean. Compare every BF16 encoding, including
// NaN payloads and subnormals, before timing either implementation.
struct ReferenceKey {
    __device__ unsigned operator()(__nv_bfloat16 value, unsigned offset) const {
        if (!(__bfloat162float(value) > -1e30f)) return 0;
        unsigned bits = __bfloat16_as_ushort(value);
        unsigned magnitude = bits & 0x7fffu;
        unsigned rank = (bits & 0x8000u) ? 0x8000u - magnitude : 0x8000u + magnitude;
        return (rank << 16) | (0xffffu - offset);
    }
};

__global__ void check_keys(unsigned* mismatch) {
    unsigned bits = blockIdx.x * blockDim.x + threadIdx.x;
    auto x = __ushort_as_bfloat16(bits);
    for (unsigned i = 0; i < 65536; ++i) {
        if (DraftKey{}(x, i) != ReferenceKey{}(x, i)) {
            atomicExch(mismatch, 1u);
            break;
        }
    }
}

static void test_keys() {
    unsigned* mismatch;
    CUDA_CHECK(cudaMalloc(&mismatch, sizeof(unsigned)));
    CUDA_CHECK(cudaMemset(mismatch, 0, sizeof(unsigned)));
    check_keys<<<256, 256>>>(mismatch);
    unsigned failed;
    CUDA_CHECK(cudaMemcpy(&failed, mismatch, sizeof(unsigned), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(mismatch));
    if (failed) {
        fprintf(stderr, "DFlash key mismatch\n");
        exit(1);
    }
    puts("DFlash 2 draft keys, all BF16 encodings and 16-bit offsets EXACT");
}

static void bench_keys(__nv_bfloat16* logits, unsigned* scratch, int32_t* ids,
                       float* values, int vocab) {
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    constexpr int calls = 500;
    constexpr int count = 2 * TOPK_K;
    int32_t reference_ids[count], got_ids[count];
    float reference_values[count], got_values[count];
    std::vector<double> samples[2];
    for (int round = 0; round <= 20; ++round) {
        for (int order = 0; order < 2; ++order) {
            int variant = order ^ (round & 1);
            CUDA_CHECK(cudaEventRecord(start));
            for (int i = 0; i < calls; ++i) {
                if (!variant) draft_top16<ReferenceKey>(logits, scratch, ids, values, 2, vocab, 0);
                else draft_top16(logits, scratch, ids, values, 2, vocab, 0);
            }
            CUDA_CHECK(cudaEventRecord(stop));
            CUDA_CHECK(cudaEventSynchronize(stop));
            float ms;
            CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
            // Check the actual timed inputs outside the CUDA events, even
            // when the two variants happen to be equally fast.
            CUDA_CHECK(cudaMemcpy(got_ids, ids, sizeof(got_ids), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(got_values, values, sizeof(got_values), cudaMemcpyDeviceToHost));
            if (!round && !order) {
                memcpy(reference_ids, got_ids, sizeof(got_ids));
                memcpy(reference_values, got_values, sizeof(got_values));
            } else if (memcmp(got_ids, reference_ids, sizeof(got_ids)) ||
                       memcmp(got_values, reference_values, sizeof(got_values))) {
                fprintf(stderr, "Timed DFlash top-16 changed at round %d order %d\n", round, order);
                exit(1);
            }
            if (round) {
                const double us = double(ms) * 1000 / calls;
                samples[variant].push_back(us);
                printf("key_sample vocab=%d round=%d order=%d integer=%d calls=%d us=%.6f EXACT\n",
                       vocab, round, order, variant, calls, us);
            }
        }
    }
    for (auto& v : samples) std::sort(v.begin(), v.end());
    printf("vocab=%d median us reference=%.3f integer=%.3f\n", vocab,
           (samples[0][9]+samples[0][10])/2, (samples[1][9]+samples[1][10])/2);
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
}

static void test_draft_top16(bool bench) {
    constexpr int rows = 5, count = rows * TOPK_K;
    std::mt19937 rng(846);
    unsigned* scratch = nullptr;
    int32_t* ids = nullptr;
    float* values = nullptr;
    CUDA_CHECK(cudaMalloc(&scratch, rows * TOPK_BLOCKS * TOPK_K * sizeof(unsigned)));
    CUDA_CHECK(cudaMalloc(&ids, count * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&values, count * sizeof(float)));
    for (int vocab : {17, 98304, 98305, ModelConfig::VOCAB_SIZE}) {
        std::vector<uint16_t> scores(rows * vocab);
        for (int i = 0; i < vocab; ++i) {
            scores[i] = f32_to_bf16((rng() % 801) * 0.125f - 50);
            scores[vocab + i] = f32_to_bf16((i & 1) ? -0.0f : 0.0f);
            scores[2*vocab + i] = f32_to_bf16(-float(i % 13 + 1));
            scores[3*vocab + i] = f32_to_bf16(i % 3 ? -INFINITY : NAN);
            scores[4*vocab + i] = f32_to_bf16(i < 5 ? 5.0f : NAN);
        }
        scores[2*vocab - 1] = f32_to_bf16(INFINITY);
        scores[2*vocab] = f32_to_bf16(NAN);
        scores[3*vocab - 1] = f32_to_bf16(INFINITY);
        __nv_bfloat16* logits = nullptr;
        CUDA_CHECK(cudaMalloc(&logits, scores.size() * sizeof(uint16_t)));
        CUDA_CHECK(cudaMemcpy(logits, scores.data(), scores.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        draft_top16(logits, scratch, ids, values, rows, vocab, 0);
        int32_t got_ids[count];
        float got_values[count];
        CUDA_CHECK(cudaMemcpy(got_ids, ids, sizeof(got_ids), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_values, values, sizeof(got_values), cudaMemcpyDeviceToHost));
        for (int row = 0; row < rows; ++row) {
            auto score = [&](int i) { return bf16_to_f32_host(scores[row*vocab + i]); };
            std::vector<int> order;
            for (int i = 0; i < vocab; ++i) if (score(i) > -1e30f) order.push_back(i);
            int n = std::min(TOPK_K, int(order.size()));
            std::partial_sort(order.begin(), order.begin() + n, order.end(), [&](int a, int b) {
                return score(a) > score(b) || (score(a) == score(b) && a < b);
            });
            for (int k = 0; k < TOPK_K; ++k) {
                int i = row * TOPK_K + k;
                int id = k < n ? order[k] : 0;
                float v = k < n ? score(id) : -1e30f;
                if (got_ids[i] != id || std::memcmp(&v, &got_values[i], sizeof(v))) {
                    std::fprintf(stderr, "Draft top-16 mismatch vocab=%d row=%d k=%d expected=%d got=%d\n",
                                 vocab, row, k, id, got_ids[i]);
                    std::exit(1);
                }
            }
        }
        if (bench && (vocab == 98304 || vocab == ModelConfig::VOCAB_SIZE)) {
            for (int i = 0; i < 2 * vocab; ++i)
                scores[i] = f32_to_bf16((rng() % 801) * 0.125f - 50);
            CUDA_CHECK(cudaMemcpy(logits, scores.data(), 2 * vocab * sizeof(uint16_t), cudaMemcpyHostToDevice));
            bench_keys(logits, scratch, ids, values, vocab);
        }
        CUDA_CHECK(cudaFree(logits));
    }
    CUDA_CHECK(cudaFree(scratch));
    CUDA_CHECK(cudaFree(ids));
    CUDA_CHECK(cudaFree(values));
    puts("DFlash 2 draft top-16 vs CPU, shortlist, full, ragged, ties and nonfinite EXACT");
}

static void test_draft_window() {
    constexpr int T = 3, H = 16, KV = 2, D = 128, window = 2048, cap = window + 64;
    std::mt19937 rng(817);
    std::vector<uint16_t> q(T*H*D), k(cap*KV*D), v(k.size()), result(8*H*D);  // fragments hold eight rows
    fill_rand_bf16(q, rng);
    fill_rand_bf16(k, rng);
    fill_rand_bf16(v, rng);
    auto device = [](const std::vector<uint16_t>& src) {
        __nv_bfloat16* ptr = nullptr;
        CUDA_CHECK(cudaMalloc(&ptr, src.size()*2));
        CUDA_CHECK(cudaMemcpy(ptr, src.data(), src.size()*2, cudaMemcpyHostToDevice));
        return ptr;
    };
    auto *dq = device(q), *dk = device(k), *dv = device(v), *out = device(result);
    int* pos = nullptr;
    CUDA_CHECK(cudaMalloc(&pos, sizeof(int)));
    for (int base : {0, 30, cap-1, cap+15, 262140}) {
        CUDA_CHECK(cudaMemcpy(pos, &base, sizeof(int), cudaMemcpyHostToDevice));
        dflash2_gqa_window_attn_kernel<<<dim3(H,T), 32*DRAFT_WARPS>>>(
            dq, H*D, dk, dv, out, T, 0, pos, window, cap, H, KV, true);
        CUDA_CHECK(cudaMemcpy(result.data(), out, result.size()*2, cudaMemcpyDeviceToHost));
        for (int t = 0; t < T; ++t) for (int h = 0; h < H; ++h) {
            const int qoff = (t*H+h)*D;
            double sum = 0, acc[D] = {};
            for (int p = std::max(0, base+t-window+1); p <= base+t; ++p) {
                int off = ((p%cap)*KV + h/(H/KV))*D;
                double score = 0;
                for (int i = 0; i < D; ++i)
                    score += bf16_to_f32_host(q[qoff+i]) * bf16_to_f32_host(k[off+i]);
                double weight = std::exp(score/std::sqrt(double(D)));
                sum += weight;
                for (int i = 0; i < D; ++i) acc[i] += weight * bf16_to_f32_host(v[off+i]);
            }
            for (int i = 0; i < D; ++i) {
                double expected = acc[i]/sum;
                double got = bf16_to_f32_host(result[draft_x_index(t, h*D+i, H*D)]);
                if (!std::isfinite(got) || std::abs(got-expected) > 0.004*std::abs(expected) + 1e-6) {
                    fprintf(stderr, "Draft window mismatch pos=%d row=%d head=%d lane=%d\n", base, t, h, i);
                    std::exit(1);
                }
            }
        }
    }
    for (auto* ptr : {dq, dk, dv, out}) CUDA_CHECK(cudaFree(ptr));
    CUDA_CHECK(cudaFree(pos));
    puts("DFlash 2 three-row GQA vs CPU, start, wrap and 256K boundary PASS");
}

// The fragment kernels against a plain FP64 product of the same W4 weights.
static void test_draft_linear() {
    constexpr int N = 128, K = 2048, FF = N, G = 16;
    std::mt19937 rng(4091);
    std::vector<uint32_t> w[2];
    std::vector<uint16_t> sc[2];
    std::vector<uint32_t> tiles[2];
    std::vector<uint16_t> tile_scales[2];
    for (int m = 0; m < 2; ++m) {
        w[m].resize(N*K/8);
        for (auto& v : w[m]) v = rng();
        for (int i = 0; i < N*K/128; ++i) sc[m].push_back(__half_as_ushort(__float2half(0.001f + rng()%100*1e-4f)));
        pack_draft_w4(w[m].data(), sc[m].data(), N, K, tiles[m], tile_scales[m]);
    }
    auto device = [](const void* src, size_t bytes) {
        void* ptr = nullptr;
        CUDA_CHECK(cudaMalloc(&ptr, bytes));
        CUDA_CHECK(cudaMemcpy(ptr, src, bytes, cudaMemcpyHostToDevice));
        return ptr;
    };
    DraftLinear d[2];
    for (int m = 0; m < 2; ++m)
        d[m] = {static_cast<uint4*>(device(tiles[m].data(), tiles[m].size()*4)),
                static_cast<half2*>(device(tile_scales[m].data(), tile_scales[m].size()*2)), N/16, K/128};
    for (int T : {1, 3, 8, 21}) {
        const int R = (T + 7)/8*8;
        std::vector<uint16_t> x(T*K), xf(R*K), dyn(T*2*N/G), base(2*N), res(R*N);
        fill_rand_bf16(x, rng);
        fill_rand_bf16(dyn, rng);
        fill_rand_bf16(base, rng);
        fill_rand_bf16(res, rng);
        for (int t = 0; t < T; ++t) for (int k = 0; k < K; ++k) xf[draft_x_index(t, k, K)] = x[t*K+k];
        std::vector<double> y[2];
        for (int m = 0; m < 2; ++m) for (int t = 0; t < T; ++t) for (int n = 0; n < N; ++n) {
            double v = 0;
            for (int k = 0; k < K; ++k)
                v += (int(w[m][n*(K/8)+k/8] >> (k%8*4) & 15) - 8) *
                     double(__half2float(__ushort_as_half(sc[m][n*(K/128)+k/128]))) * bf16_to_f32_host(x[t*K+k]);
            y[m].push_back(v);
        }
        auto* dx = static_cast<__nv_bfloat16*>(device(x.data(), x.size()*2));
        auto* dxf = static_cast<__nv_bfloat16*>(device(xf.data(), xf.size()*2));
        auto* dd = static_cast<__nv_bfloat16*>(device(dyn.data(), dyn.size()*2));
        auto* db = static_cast<__nv_bfloat16*>(device(base.data(), base.size()*2));
        auto* out = static_cast<__nv_bfloat16*>(device(res.data(), res.size()*2));
        auto check = [&](const char* name, auto index, auto expected, double slack) {
            std::vector<uint16_t> got(res.size());
            CUDA_CHECK(cudaMemcpy(got.data(), out, got.size()*2, cudaMemcpyDeviceToHost));
            for (int t = 0; t < T; ++t) for (int n = 0; n < N; ++n) {
                const double e = expected(t, n), v = bf16_to_f32_host(got[index(t, n)]);
                if (!(std::abs(v-e) <= 0.006*std::abs(e) + slack)) {
                    fprintf(stderr, "Draft linear %s T=%d token=%d row=%d: %g, expected %g\n", name, T, t, n, v, e);
                    std::exit(1);
                }
            }
        };
        auto rows = [&](int t, int n) { return size_t(t)*N+n; };
        auto product = [&](int t, int n) { return y[0][t*N+n]; };
        launch_draft_linear<4, 4, true>(dxf, d[0], out, T, 0);
        check("fragments", rows, product, 1e-4);
        launch_draft_linear<8, 4, false>(dx, d[0], out, T, 0);
        check("rows", rows, product, 1e-4);
        if (T > 8) continue;
        draft_linear_kernel<4, 2, DraftOut::Swiglu><<<dim3(1, N/16), 128>>>(
            dxf, d[0], d[1].w, d[1].s, out, DraftConv{}, T);
        check("swiglu", [&](int t, int n) { return draft_x_index(t, n, FF); }, [&](int t, int n) {
            const double g = product(t, n);
            return g/(1+std::exp(-g))*y[1][t*N+n];
        }, 1e-3);
        CUDA_CHECK(cudaMemcpy(out, res.data(), res.size()*2, cudaMemcpyHostToDevice));
        draft_linear_kernel<4, 4, DraftOut::Conv><<<dim3(1, N/16), 128>>>(
            dxf, d[0], nullptr, nullptr, out, DraftConv{dd, db, 2*N/G, N/G, G}, T);
        auto b = [&](const std::vector<uint16_t>& v, size_t i) { return double(bf16_to_f32_host(v[i])); };
        check("conv", rows, [&](int t, int n) {
            const int l = t*2*N/G + n/G;
            double v = b(res, t*N+n) + (b(base, n) + b(dyn, l))*product(t, n);
            if (t) v += (b(base, N+n) + b(dyn, l+N/G))*product(t-1, n);
            return v;
        }, 2e-2);
        for (auto* p : {dx, dxf, dd, db, out}) CUDA_CHECK(cudaFree(p));
    }
    puts("DFlash 2 fragment projections vs CPU, rows, SwiGLU and convolution PASS");
}

int main(int argc, char** argv) {
    if (argc == 2 && !strcmp(argv[1], "--racecheck")) {
        test_gdn_k2(16, 1);
        return 0;
    }
    if (argc == 2 && !strcmp(argv[1], "--bench-w8-inputs")) {
        test_swift_verify_inputs(true);
        return 0;
    }
    bool bench_conv = argc == 2 && !strcmp(argv[1], "--bench-conv");
    if (bench_conv || argc == 1) {
        cuda_engines::conv_test::run<8192, true>(8192,
            [](auto* x, auto* st, const auto* w, int t) {
                launch_causal_conv1d_silu(x, st, w, t, 8192, nullptr, nullptr);
            }, bench_conv);
        if (bench_conv) return 0;
    }
    test_keys();
    bool bench = argc == 2 && !strcmp(argv[1], "--bench-keys");
    test_draft_top16(bench);
    if (bench) return 0;
    test_draft_window();
    test_draft_linear();
    test_swift_decode_fusion();
    test_swift_verify_inputs(false);
    test_hyper_connections();
    test_ple_ngram_and_conv();
    test_gdn_k2(16, 1);
    test_gdn_k2(31, 16);
    test_gdn_sigmoid_gate();
    test_qsa_verifier_tail();
    test_qsa_indexer_and_sparse_gqa();
    test_router_prefill();
    test_moe_router_and_experts();
    test_mtp_hc_fuse();
    puts("ALL QWEN4 KERNEL TESTS PASSED!");
    return 0;
}
