#include "kernels.cuh"
#include "weights.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <numeric>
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
    return (static_cast<int32_t>(xorshift32(s)) / 2147483648.0f) * amp;
}

struct Stats {
    double max_abs = 0.0;
    double mean_abs = 0.0;
    double cos_sim = 0.0;
};

template <typename T>
double to_f64(T v);
template <>
double to_f64<__nv_bfloat16>(__nv_bfloat16 v) { return __bfloat162float(v); }
template <>
double to_f64<float>(float v) { return v; }

template <typename T>
Stats compare_vecs(const std::vector<T>& ref, const std::vector<T>& got) {
    double mx = 0.0, sa = 0.0, dot = 0.0, nr = 0.0, ng = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double a = to_f64(ref[i]);
        double b = to_f64(got[i]);
        double d = std::fabs(a - b);
        if (d > mx) mx = d;
        sa += d;
        dot += a * b;
        nr += a * a;
        ng += b * b;
    }
    return {mx, sa / static_cast<double>(ref.size()),
            dot / (std::sqrt(nr) * std::sqrt(ng) + 1e-12)};
}

// Reference causal attention on CPU (for a single token range [pos_start .. pos_start+T-1])
// using the normalized/RoPE'd Q [T, 24, 256], Gate [T, 24, 256], and contiguous K/V [kv_max, 4, 256].
std::vector<__nv_bfloat16> cpu_ref_gqa(
    const std::vector<__nv_bfloat16>& q,
    const std::vector<__nv_bfloat16>& gate,
    const std::vector<__nv_bfloat16>& k_contig,
    const std::vector<__nv_bfloat16>& v_contig,
    int pos_start, int T) {
    std::vector<__nv_bfloat16> out(static_cast<size_t>(T) * 24 * 256);
    const double scale = 0.0625;
    for (int t = 0; t < T; ++t) {
        int kv_len = pos_start + t + 1;
        for (int hq = 0; hq < 24; ++hq) {
            int hkv = hq / 6;
            const __nv_bfloat16* qp = &q[(static_cast<size_t>(t) * 24 + hq) * 256];
            std::vector<double> scores(kv_len);
            double mx = -1e30;
            for (int j = 0; j < kv_len; ++j) {
                const __nv_bfloat16* kp = &k_contig[(static_cast<size_t>(j) * 4 + hkv) * 256];
                double d = 0.0;
                for (int i = 0; i < 256; ++i) {
                    d += static_cast<double>(__bfloat162float(qp[i])) * __bfloat162float(kp[i]);
                }
                d *= scale;
                scores[j] = d;
                if (d > mx) mx = d;
            }
            double sum_w = 0.0;
            double acc[256] = {};
            for (int j = 0; j < kv_len; ++j) {
                double w = std::exp(scores[j] - mx);
                sum_w += w;
                const __nv_bfloat16* vp = &v_contig[(static_cast<size_t>(j) * 4 + hkv) * 256];
                for (int i = 0; i < 256; ++i) {
                    acc[i] += w * __bfloat162float(vp[i]);
                }
            }
            const __nv_bfloat16* gp = &gate[(static_cast<size_t>(t) * 24 + hq) * 256];
            __nv_bfloat16* op = &out[(static_cast<size_t>(t) * 24 + hq) * 256];
            for (int i = 0; i < 256; ++i) {
                double g = __bfloat162float(gp[i]);
                double sig = 1.0 / (1.0 + std::exp(-g));
                op[i] = __float2bfloat16(static_cast<float>((acc[i] / sum_w) * sig));
            }
        }
    }
    return out;
}

}  // namespace

int main() {
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));
    uint32_t rng = 0x98765432u;
    int failures = 0;

    // ------------------------------------------------------------------------
    // 1. Chunkwise Gated DeltaNet vs Recurrent Gated DeltaNet
    // ------------------------------------------------------------------------
    std::printf("=== Test 1: Chunkwise vs Recurrent Gated DeltaNet ===\n");
    {
        const int MAX_T = 512;
        const int QKV_STRIDE = 16384;
        std::vector<__nv_bfloat16> h_qkv(MAX_T * QKV_STRIDE);
        std::vector<__nv_bfloat16> h_a(MAX_T * 48);
        std::vector<__nv_bfloat16> h_b(MAX_T * 48);
        std::vector<float> h_Alog(48), h_dt(48), h_ssm0(48ULL * 128 * 128);
        for (auto& x : h_qkv) x = __float2bfloat16(rand_sym(rng, 1.0f));
        for (auto& x : h_a) x = __float2bfloat16(rand_sym(rng, 2.0f) - 1.0f);
        for (auto& x : h_b) x = __float2bfloat16(rand_sym(rng, 2.0f));
        for (auto& x : h_Alog) x = rand_sym(rng, 0.5f) - 1.5f;
        for (auto& x : h_dt) x = rand_sym(rng, 0.5f);
        for (auto& x : h_ssm0) x = rand_sym(rng, 0.2f);

        __nv_bfloat16 *d_qkv, *d_a, *d_b, *d_out_ref, *d_out_chk;
        float *d_Alog, *d_dt, *d_ssm_ref, *d_ssm_chk;
        void* d_ws;
        CUDA_CHECK(cudaMalloc(&d_qkv, h_qkv.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_a, h_a.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_b, h_b.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_Alog, 48 * 4));
        CUDA_CHECK(cudaMalloc(&d_dt, 48 * 4));
        CUDA_CHECK(cudaMalloc(&d_out_ref, MAX_T * 6144 * 2));
        CUDA_CHECK(cudaMalloc(&d_out_chk, MAX_T * 6144 * 2));
        CUDA_CHECK(cudaMalloc(&d_ssm_ref, h_ssm0.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_ssm_chk, h_ssm0.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_ws, 32ULL << 20));

        CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), h_a.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), h_b.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_Alog, h_Alog.data(), 48 * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_dt, h_dt.data(), 48 * 4, cudaMemcpyHostToDevice));

        for (int T : {64, 128, 257, 512}) {
            CUDA_CHECK(cudaMemcpy(d_ssm_ref, h_ssm0.data(), h_ssm0.size() * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_ssm_chk, h_ssm0.data(), h_ssm0.size() * 4, cudaMemcpyHostToDevice));

            qwen::launch_gated_deltanet_recurrent(
                d_qkv, d_a, d_b, d_Alog, d_dt, d_ssm_ref, d_out_ref, T, nullptr, stream, QKV_STRIDE);
            qwen::launch_gated_deltanet_chunkwise(
                d_qkv, d_a, d_b, d_Alog, d_dt, d_ssm_chk, d_out_chk, T, QKV_STRIDE, d_ws, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));

            std::vector<__nv_bfloat16> hr(T * 6144), hc(T * 6144);
            std::vector<float> sr(h_ssm0.size()), sc(h_ssm0.size());
            CUDA_CHECK(cudaMemcpy(hr.data(), d_out_ref, hr.size() * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hc.data(), d_out_chk, hc.size() * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(sr.data(), d_ssm_ref, sr.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(sc.data(), d_ssm_chk, sc.size() * 4, cudaMemcpyDeviceToHost));

            auto st_o = compare_vecs(hr, hc);
            auto st_s = compare_vecs(sr, sc);
            bool ok = (st_o.cos_sim > 0.9998 && st_s.cos_sim > 0.9998);
            if (!ok) ++failures;
            std::printf("  T=%3d out_cos=%.6f out_max=%.4f | ssm_cos=%.6f ssm_max=%.4f %s\n",
                        T, st_o.cos_sim, st_o.max_abs, st_s.cos_sim, st_s.max_abs,
                        ok ? "PASS" : "FAIL");
        }

        // Microbenchmark T=512
        cudaEvent_t e0, e1;
        CUDA_CHECK(cudaEventCreate(&e0));
        CUDA_CHECK(cudaEventCreate(&e1));
        for (int w = 0; w < 3; ++w) {
            qwen::launch_gated_deltanet_recurrent(
                d_qkv, d_a, d_b, d_Alog, d_dt, d_ssm_ref, d_out_ref, 512, nullptr, stream, QKV_STRIDE);
            qwen::launch_gated_deltanet_chunkwise(
                d_qkv, d_a, d_b, d_Alog, d_dt, d_ssm_chk, d_out_chk, 512, QKV_STRIDE, d_ws, stream);
        }
        CUDA_CHECK(cudaEventRecord(e0, stream));
        for (int i = 0; i < 10; ++i)
            qwen::launch_gated_deltanet_recurrent(
                d_qkv, d_a, d_b, d_Alog, d_dt, d_ssm_ref, d_out_ref, 512, nullptr, stream, QKV_STRIDE);
        CUDA_CHECK(cudaEventRecord(e1, stream));
        CUDA_CHECK(cudaEventSynchronize(e1));
        float ms_rec = 0;
        CUDA_CHECK(cudaEventElapsedTime(&ms_rec, e0, e1));

        CUDA_CHECK(cudaEventRecord(e0, stream));
        for (int i = 0; i < 10; ++i)
            qwen::launch_gated_deltanet_chunkwise(
                d_qkv, d_a, d_b, d_Alog, d_dt, d_ssm_chk, d_out_chk, 512, QKV_STRIDE, d_ws, stream);
        CUDA_CHECK(cudaEventRecord(e1, stream));
        CUDA_CHECK(cudaEventSynchronize(e1));
        float ms_chk = 0;
        CUDA_CHECK(cudaEventElapsedTime(&ms_chk, e0, e1));
        std::printf("  GDN T=512 benchmark: recurrent=%.3f ms vs chunkwise=%.3f ms (%.1fx)\n",
                    ms_rec / 10.0f, ms_chk / 10.0f, ms_rec / ms_chk);

        cudaEventDestroy(e0); cudaEventDestroy(e1);
        cudaFree(d_qkv); cudaFree(d_a); cudaFree(d_b); cudaFree(d_Alog); cudaFree(d_dt);
        cudaFree(d_out_ref); cudaFree(d_out_chk); cudaFree(d_ssm_ref); cudaFree(d_ssm_chk);
        cudaFree(d_ws);
    }

    // ------------------------------------------------------------------------
    // 2. Paged GQA-6 Decode (T<=8) + FlashAttention Paged Prefill (T>8)
    // ------------------------------------------------------------------------
    std::printf("\n=== Test 2: Paged GQA-6 Decode & FlashAttention Prefill (BF16 & INT8) ===\n");
    {
        const int MAX_SEQ = 4608;
        const int NUM_BLK = MAX_SEQ / 16;
        std::vector<int32_t> h_bt(NUM_BLK);
        std::iota(h_bt.begin(), h_bt.end(), 0);
        // Deterministic Fisher-Yates shuffle of KV blocks
        for (int i = NUM_BLK - 1; i > 0; --i) {
            int j = static_cast<int>(xorshift32(rng) % (i + 1));
            std::swap(h_bt[i], h_bt[j]);
        }

        const int QG_STRIDE = 14336;
        std::vector<__nv_bfloat16> h_full_qkv(MAX_SEQ * QG_STRIDE);
        std::vector<__nv_bfloat16> h_qnw(256), h_knw(256);
        for (auto& x : h_full_qkv) x = __float2bfloat16(rand_sym(rng, 1.0f));
        for (auto& x : h_qnw) x = __float2bfloat16(rand_sym(rng, 0.2f));
        for (auto& x : h_knw) x = __float2bfloat16(rand_sym(rng, 0.2f));

        __nv_bfloat16 *d_fqkv, *d_q_c, *d_g_c, *d_q_p, *d_g_p;
        uint16_t *d_qnw, *d_knw;
        __nv_bfloat16 *d_kc_c, *d_vc_c, *d_kc_p, *d_vc_p, *d_out_ref, *d_out_p;
        int8_t *d_ki8_c, *d_vi8_c, *d_ki8_p, *d_vi8_p;
        uint16_t *d_ks_c, *d_vs_c, *d_ks_p, *d_vs_p;
        int32_t* d_bt;
        float* d_gqa_split;
        CUDA_CHECK(cudaMalloc(&d_fqkv, 512ULL * QG_STRIDE * 2));
        CUDA_CHECK(cudaMalloc(&d_qnw, 512));
        CUDA_CHECK(cudaMalloc(&d_knw, 512));
        CUDA_CHECK(cudaMalloc(&d_q_c, 512ULL * 6144 * 2));
        CUDA_CHECK(cudaMalloc(&d_g_c, 512ULL * 6144 * 2));
        CUDA_CHECK(cudaMalloc(&d_q_p, 512ULL * 6144 * 2));
        CUDA_CHECK(cudaMalloc(&d_g_p, 512ULL * 6144 * 2));
        CUDA_CHECK(cudaMalloc(&d_kc_c, MAX_SEQ * 4ULL * 256 * 2));
        CUDA_CHECK(cudaMalloc(&d_vc_c, MAX_SEQ * 4ULL * 256 * 2));
        CUDA_CHECK(cudaMalloc(&d_kc_p, MAX_SEQ * 4ULL * 256 * 2));
        CUDA_CHECK(cudaMalloc(&d_vc_p, MAX_SEQ * 4ULL * 256 * 2));
        CUDA_CHECK(cudaMalloc(&d_ki8_c, MAX_SEQ * 4ULL * 256));
        CUDA_CHECK(cudaMalloc(&d_vi8_c, MAX_SEQ * 4ULL * 256));
        CUDA_CHECK(cudaMalloc(&d_ki8_p, MAX_SEQ * 4ULL * 256));
        CUDA_CHECK(cudaMalloc(&d_vi8_p, MAX_SEQ * 4ULL * 256));
        CUDA_CHECK(cudaMalloc(&d_ks_c, MAX_SEQ * 4ULL * 2));
        CUDA_CHECK(cudaMalloc(&d_vs_c, MAX_SEQ * 4ULL * 2));
        CUDA_CHECK(cudaMalloc(&d_ks_p, MAX_SEQ * 4ULL * 2));
        CUDA_CHECK(cudaMalloc(&d_vs_p, MAX_SEQ * 4ULL * 2));
        CUDA_CHECK(cudaMalloc(&d_out_ref, 512ULL * 6144 * 2));
        CUDA_CHECK(cudaMalloc(&d_out_p, 512ULL * 6144 * 2));
        CUDA_CHECK(cudaMalloc(&d_bt, NUM_BLK * 4));
        CUDA_CHECK(cudaMalloc(&d_gqa_split, 8ULL * 24 * 32 * 258 * 4));

        CUDA_CHECK(cudaMemcpy(d_qnw, h_qnw.data(), 512, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_knw, h_knw.data(), 512, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bt, h_bt.data(), NUM_BLK * 4, cudaMemcpyHostToDevice));

        // Populate all MAX_SEQ positions in 512-token chunks (contiguous and paged in parallel!)
        for (int pos = 0; pos < MAX_SEQ; pos += 512) {
            CUDA_CHECK(cudaMemcpy(d_fqkv, &h_full_qkv[static_cast<size_t>(pos) * QG_STRIDE],
                                  512ULL * QG_STRIDE * 2, cudaMemcpyHostToDevice));
            qwen::launch_qk_norm_rope_split_gate(
                d_fqkv, d_fqkv + 12288, d_fqkv + 13312, d_qnw, d_knw, nullptr, pos, 512,
                d_q_c, d_g_c, d_kc_c, d_vc_c, 1e7f, 1e-6f, stream, QG_STRIDE, QG_STRIDE, nullptr);
            qwen::launch_qk_norm_rope_split_gate(
                d_fqkv, d_fqkv + 12288, d_fqkv + 13312, d_qnw, d_knw, nullptr, pos, 512,
                d_q_p, d_g_p, d_kc_p, d_vc_p, 1e7f, 1e-6f, stream, QG_STRIDE, QG_STRIDE, d_bt);
            qwen::launch_qk_norm_rope_split_gate_kv8(
                d_fqkv, d_fqkv + 12288, d_fqkv + 13312, d_qnw, d_knw, nullptr, pos, 512,
                d_q_p, d_g_p, d_ki8_c, d_vi8_c, d_ks_c, d_vs_c, 1e7f, 1e-6f, stream, QG_STRIDE, QG_STRIDE, nullptr);
            qwen::launch_qk_norm_rope_split_gate_kv8(
                d_fqkv, d_fqkv + 12288, d_fqkv + 13312, d_qnw, d_knw, nullptr, pos, 512,
                d_q_p, d_g_p, d_ki8_p, d_vi8_p, d_ks_p, d_vs_p, 1e7f, 1e-6f, stream, QG_STRIDE, QG_STRIDE, d_bt);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));

        struct AttnCase { int pos_start; int T; int hint; };
        const AttnCase cases[] = {
            {36, 1, 37},
            {511, 1, 512},
            {4090, 5, 4096},
            {0, 64, 64},
            {1024, 64, 1088},
            {1024, 512, 1536},
        };
        for (const auto& ac : cases) {
            CUDA_CHECK(cudaMemcpy(d_fqkv, &h_full_qkv[static_cast<size_t>(ac.pos_start) * QG_STRIDE],
                                  static_cast<size_t>(ac.T) * QG_STRIDE * 2, cudaMemcpyHostToDevice));
            // Compute Q & gate using unpaged ref
            qwen::launch_qk_norm_rope_split_gate(
                d_fqkv, d_fqkv + 12288, d_fqkv + 13312, d_qnw, d_knw, nullptr, ac.pos_start, ac.T,
                d_q_c, d_g_c, d_kc_c, d_vc_c, 1e7f, 1e-6f, stream, QG_STRIDE, QG_STRIDE, nullptr);

            // CPU exact reference
            std::vector<__nv_bfloat16> hq(ac.T * 6144), hg(ac.T * 6144);
            int kv_need = ac.pos_start + ac.T;
            std::vector<__nv_bfloat16> hkc(kv_need * 1024), hvc(kv_need * 1024);
            CUDA_CHECK(cudaMemcpy(hq.data(), d_q_c, hq.size() * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hg.data(), d_g_c, hg.size() * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hkc.data(), d_kc_c, hkc.size() * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hvc.data(), d_vc_c, hvc.size() * 2, cudaMemcpyDeviceToHost));
            auto cpu_out = cpu_ref_gqa(hq, hg, hkc, hvc, ac.pos_start, ac.T);

            // GPU Paged BF16
            qwen::launch_gqa_attention_gated(
                d_q_c, d_g_c, d_kc_p, d_vc_p, nullptr, ac.pos_start, ac.T, ac.hint,
                d_gqa_split, d_out_p, stream, d_bt);
            // GPU Paged INT8
            qwen::launch_gqa_attention_gated_kv8(
                d_q_c, d_g_c, d_ki8_p, d_vi8_p, d_ks_p, d_vs_p, nullptr, ac.pos_start, ac.T, ac.hint,
                d_gqa_split, d_out_ref, stream, d_bt);
            CUDA_CHECK(cudaStreamSynchronize(stream));

            std::vector<__nv_bfloat16> go_bf(ac.T * 6144), go_i8(ac.T * 6144);
            CUDA_CHECK(cudaMemcpy(go_bf.data(), d_out_p, go_bf.size() * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(go_i8.data(), d_out_ref, go_i8.size() * 2, cudaMemcpyDeviceToHost));

            auto sbf = compare_vecs(cpu_out, go_bf);
            auto si8 = compare_vecs(cpu_out, go_i8);
            bool ok = (sbf.cos_sim > 0.9999 && si8.cos_sim > 0.999);
            if (!ok) ++failures;
            std::printf("  pos=%4d T=%3d | paged_bf16 cos=%.6f max=%.4f | paged_kv8 cos=%.6f max=%.4f %s\n",
                        ac.pos_start, ac.T, sbf.cos_sim, sbf.max_abs, si8.cos_sim, si8.max_abs,
                        ok ? "PASS" : "FAIL");
        }

        cudaFree(d_fqkv); cudaFree(d_qnw); cudaFree(d_knw);
        cudaFree(d_q_c); cudaFree(d_g_c); cudaFree(d_q_p); cudaFree(d_g_p);
        cudaFree(d_kc_c); cudaFree(d_vc_c); cudaFree(d_kc_p); cudaFree(d_vc_p);
        cudaFree(d_ki8_c); cudaFree(d_vi8_c); cudaFree(d_ki8_p); cudaFree(d_vi8_p);
        cudaFree(d_ks_c); cudaFree(d_vs_c); cudaFree(d_ks_p); cudaFree(d_vs_p);
        cudaFree(d_out_ref); cudaFree(d_out_p); cudaFree(d_bt); cudaFree(d_gqa_split);
    }

    // ------------------------------------------------------------------------
    // 3. Batched topk_topp_filter_probs (M=5) + map_draft_id + inc_int32
    // ------------------------------------------------------------------------
    std::printf("\n=== Test 3: Batched Sampling & MTP Helpers ===\n");
    {
        const int M = 5;
        const int V = 248320;
        std::vector<__nv_bfloat16> h_l(M * V);
        for (int r = 0; r < M; ++r) {
            for (int v = 0; v < V; ++v) {
                h_l[static_cast<size_t>(r) * V + v] = __float2bfloat16(rand_sym(rng, 2.0f));
            }
            for (int hot = 0; hot < 10; ++hot) {
                h_l[static_cast<size_t>(r) * V + r * 100 + hot] = __float2bfloat16(5.0f + 0.1f * hot);
            }
        }
        __nv_bfloat16* d_l;
        float *d_p, *d_sc;
        CUDA_CHECK(cudaMalloc(&d_l, M * V * 2));
        CUDA_CHECK(cudaMalloc(&d_p, M * V * 4));
        CUDA_CHECK(cudaMalloc(&d_sc, M * 16384 * 4));
        CUDA_CHECK(cudaMemcpy(d_l, h_l.data(), M * V * 2, cudaMemcpyHostToDevice));

        qwen::launch_softmax_probs_bf16(d_l, d_p, M, V, 1.0f, 0.0f, d_sc, stream);
        qwen::launch_topk_topp_filter_probs(d_p, M, V, 20, 0.9f, d_sc, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<float> hp(M * V);
        CUDA_CHECK(cudaMemcpy(hp.data(), d_p, M * V * 4, cudaMemcpyDeviceToHost));
        bool ok_top = true;
        for (int r = 0; r < M; ++r) {
            double s = 0.0;
            int nz = 0;
            for (int v = 0; v < V; ++v) {
                float p = hp[static_cast<size_t>(r) * V + v];
                if (p > 0.0f) { ++nz; s += p; }
            }
            if (std::fabs(s - 1.0) > 1e-3 || nz == 0 || nz > 20) {
                std::printf("    row %d: sum=%.6f nz=%d\n", r, s, nz);
                ok_top = false;
            }
        }
        if (!ok_top) ++failures;
        std::printf("  Batched topk/topp M=5: %s\n", ok_top ? "PASS" : "FAIL");

        int32_t *d_sub, *d_full, *d_pos;
        int64_t* d_tab;
        CUDA_CHECK(cudaMalloc(&d_sub, 4));
        CUDA_CHECK(cudaMalloc(&d_full, 4));
        CUDA_CHECK(cudaMalloc(&d_pos, 4));
        CUDA_CHECK(cudaMalloc(&d_tab, 16 * 8));
        int32_t sub = 7, pos0 = 123;
        int64_t tab[16];
        for (int i = 0; i < 16; ++i) tab[i] = 1000 + i * 11;
        CUDA_CHECK(cudaMemcpy(d_sub, &sub, 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pos, &pos0, 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_tab, tab, 16 * 8, cudaMemcpyHostToDevice));

        qwen::launch_map_draft_id(d_sub, d_tab, d_full, stream);
        qwen::launch_inc_int32(d_pos, 1, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        int32_t full_out = 0, pos_out = 0;
        CUDA_CHECK(cudaMemcpy(&full_out, d_full, 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&pos_out, d_pos, 4, cudaMemcpyDeviceToHost));
        bool ok_m = (full_out == 1077 && pos_out == 124);
        if (!ok_m) ++failures;
        std::printf("  map_draft_id=%d inc_int32=%d: %s\n", full_out, pos_out, ok_m ? "PASS" : "FAIL");

        cudaFree(d_l); cudaFree(d_p); cudaFree(d_sc);
        cudaFree(d_sub); cudaFree(d_full); cudaFree(d_pos); cudaFree(d_tab);
    }

    cudaStreamDestroy(stream);
    std::printf("\n%s (%d failures)\n", failures == 0 ? "ALL KERNEL CHECKS PASSED" : "KERNEL CHECKS FAILED", failures);
    return failures == 0 ? 0 : 1;
}
