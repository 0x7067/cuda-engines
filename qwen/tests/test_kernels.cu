#include "kernels.cuh"
#include "weights.hpp"
#include "../../common/test_causal_conv.cuh"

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

// Token t has energy only in rotary pair t. With that input the full
// interleaved result (including quantized K and the WHT) must equal ordinary
// RoPE evaluated at the one selected axis. Exercise all 32 pairs.
bool test_mrope(cudaStream_t stream, int format) {
    constexpr int T = 32;
    using BF = __nv_bfloat16;
    std::vector<BF> qg(T * 12288), kv(T * 1024);
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < 24; ++h) {
            qg[t * 12288 + h * 512 + t] = __float2bfloat16(1.f);
            qg[t * 12288 + h * 512 + t + 32] = __float2bfloat16(-2.f);
        }
        for (int h = 0; h < 4; ++h) {
            kv[t * 1024 + h * 256 + t] = __float2bfloat16(1.f);
            kv[t * 1024 + h * 256 + t + 32] = __float2bfloat16(-2.f);
        }
    }
    std::vector<void*> allocations;
    auto alloc = [&](size_t bytes) {
        void* p;
        CUDA_CHECK(cudaMalloc(&p, bytes));
        allocations.push_back(p);
        CUDA_CHECK(cudaMemset(p, 0, bytes));
        return p;
    };
    auto* dq = static_cast<BF*>(alloc(qg.size() * 2));
    auto* dk = static_cast<BF*>(alloc(kv.size() * 2));
    auto* norm = static_cast<uint16_t*>(alloc(512));
    auto* q = static_cast<BF*>(alloc(T * 6144 * 2));
    auto* gate = static_cast<BF*>(alloc(T * 6144 * 2));
    constexpr int capacity = 128;
    size_t key_row = format == 0 ? 2048 : format == 1 ? 1024 : 512;
    void* k = alloc(capacity * key_row);
    void* v = alloc(capacity * key_row);
    auto* ks = static_cast<uint16_t*>(alloc(capacity * 8));
    auto* vs = static_cast<uint16_t*>(alloc(capacity * 8));
    auto* dp = static_cast<int3*>(alloc(T * sizeof(int3)));
    CUDA_CHECK(cudaMemcpy(dq, qg.data(), qg.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dk, kv.data(), kv.size() * 2, cudaMemcpyHostToDevice));
    auto run = [&](int pos, const int3* xyz, const int32_t* delta = nullptr, bool kv_only = false) {
        auto* q_in = kv_only ? nullptr : dq;
        if (kv_only) {
            // A cache-only launch must recreate both caches, scales included.
            CUDA_CHECK(cudaMemsetAsync(k, 0xa5, capacity * key_row, stream));
            CUDA_CHECK(cudaMemsetAsync(v, 0xa5, capacity * key_row, stream));
            if (format != 0) {
                CUDA_CHECK(cudaMemsetAsync(ks, 0xa5, capacity * 8, stream));
                CUDA_CHECK(cudaMemsetAsync(vs, 0xa5, capacity * 8, stream));
            }
        }
        if (format == 0)
            qwen::launch_qk_norm_rope_split_gate(q_in, dk, dk, norm, norm, nullptr, pos, T, q, gate, (BF*)k,
                                                 (BF*)v, 1e7f, 1e-6f, stream, 12288, 1024, nullptr, xyz, delta);
        if (format == 1)
            qwen::launch_qk_norm_rope_split_gate_kv8(q_in, dk, dk, norm, norm, nullptr, pos, T, q, gate,
                                                     (int8_t*)k, (int8_t*)v, ks, vs, 1e7f, 1e-6f, stream, 12288,
                                                     1024, nullptr, xyz, delta);
        if (format == 2)
            qwen::launch_qk_norm_rope_split_gate_wht4(q_in, dk, dk, norm, norm, nullptr, pos, T, q, gate,
                                                      (uint8_t*)k, (uint8_t*)v, ks, vs, 1e7f, 1e-6f, stream,
                                                      12288, 1024, nullptr, xyz, delta);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<uint8_t> bytes(T * (12288 + 2 * (key_row + 8)));
        CUDA_CHECK(cudaMemcpy(bytes.data(), q, T * 12288, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(bytes.data() + T * 12288, (uint8_t*)k + pos * key_row, T * key_row,
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(
            cudaMemcpy(bytes.data() + T * (12288 + key_row), ks + pos * 4, T * 8, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(bytes.data() + T * (12288 + key_row + 8), (uint8_t*)v + pos * key_row,
                              T * key_row, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(bytes.data() + T * (12288 + 2 * key_row + 8), vs + pos * 4, T * 8,
                              cudaMemcpyDeviceToHost));
        return bytes;
    };
    bool ok = true;
    for (bool distinct : {false, true}) {
        int offsets[3] = {2, distinct ? 41 : 2, distinct ? 89 : 2};
        int3 coords[T];
        for (int t = 0; t < T; ++t)
            coords[t] = make_int3(offsets[0] + t, offsets[1] + t, offsets[2] + t);
        CUDA_CHECK(cudaMemcpy(dp, coords, sizeof(coords), cudaMemcpyHostToDevice));
        auto got = run(2, dp);
        ok &= run(2, dp, nullptr, true) == got;
        for (int axis = 0; axis < 3; ++axis) {
            auto ref = run(offsets[axis], nullptr);
            for (int t = axis; t < T; t += 3) {
                auto same = [&](size_t base, size_t stride) {
                    size_t off = base + t * stride;
                    // Inactive pairs rotated by different angles can produce opposite
                    // signed zeros. Preserve byte-exact checks for equal coordinates
                    // and for every packed integer/scale.
                    if (distinct && (base == 0 || (format == 0 && base == T * 12288))) {
                        for (size_t i = off; i < off + stride; i += 2) {
                            uint16_t a = ref[i] | (ref[i + 1] << 8), b = got[i] | (got[i + 1] << 8);
                            if (a != b && ((a | b) & 0x7fff)) return false;
                        }
                        return true;
                    }
                    return std::equal(ref.begin() + off, ref.begin() + off + stride, got.begin() + off);
                };
                ok &= same(0, 12288) && same(T * 12288, key_row) && same(T * (12288 + key_row), 8);
            }
        }
    }
    // Compare the graph-style delta with explicit equal axes. Clear both caches so
    // a misplaced write cannot pass by reading the previous launch's result.
    constexpr int physical = 64, delta = -39;
    auto* device_delta = static_cast<int32_t*>(alloc(sizeof(delta)));
    CUDA_CHECK(cudaMemcpy(device_delta, &delta, sizeof(delta), cudaMemcpyHostToDevice));
    int3 equal_axes[T];
    for (int t = 0; t < T; ++t) {
        int p = physical + delta + t;
        equal_axes[t] = make_int3(p, p, p);
    }
    CUDA_CHECK(cudaMemcpy(dp, equal_axes, sizeof(equal_axes), cudaMemcpyHostToDevice));
    auto reference = run(physical, dp);
    ok &= run(physical, nullptr, device_delta, true) == reference;
    CUDA_CHECK(cudaMemset(k, 0, capacity * key_row));
    CUDA_CHECK(cudaMemset(v, 0, capacity * key_row));
    ok &= run(physical, nullptr, device_delta) == reference;
    for (void* cache : {k, v}) {
        std::vector<uint8_t> rows(capacity * key_row);
        CUDA_CHECK(cudaMemcpy(rows.data(), cache, rows.size(), cudaMemcpyDeviceToHost));
        for (int row = 0; row < capacity; ++row) {
            auto begin = rows.begin() + row * key_row;
            bool written = std::any_of(begin, begin + key_row, [](uint8_t b) { return b != 0; });
            ok &= written == (row >= physical && row < physical + T);
        }
    }
    for (void* p : allocations)
        cudaFree(p);
    std::printf("  interleaved M-RoPE %s, scalar, distinct coordinates, decode delta and KV-only: %s\n",
                format == 0   ? "BF16"
                : format == 1 ? "INT8"
                              : "WHT4",
                ok ? "PASS" : "FAIL");
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    bool bench_conv = argc == 2 && !std::strcmp(argv[1], "--bench-conv");
    for (int stride : {10240, 16384}) {
        cuda_engines::conv_test::run<10240, false>(stride,
            [stride](auto* x, auto* st, const auto* w, int t) {
                qwen::launch_causal_conv1d_silu(x, st, w, t, nullptr, nullptr, stride);
            }, bench_conv);
    }
    if (bench_conv) return 0;
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));
    uint32_t rng = 0x98765432u;
    int failures = 0;
    for (int format = 0; format < 3; ++format) failures += !test_mrope(stream,format);

    // ------------------------------------------------------------------------
    // 1. Chunkwise Gated DeltaNet vs Recurrent Gated DeltaNet (up to T=1024)
    // ------------------------------------------------------------------------
    std::printf("=== Test 1: Chunkwise vs Recurrent Gated DeltaNet ===\n");
    {
        const int MAX_T = 1024;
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
        CUDA_CHECK(cudaMalloc(&d_ws, 64ULL << 20));

        CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), h_a.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), h_b.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_Alog, h_Alog.data(), 48 * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_dt, h_dt.data(), 48 * 4, cudaMemcpyHostToDevice));

        for (int T : {64, 128, 257, 512, 1024}) {
            CUDA_CHECK(cudaMemcpy(d_ssm_ref, h_ssm0.data(), h_ssm0.size() * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_ssm_chk, h_ssm0.data(), h_ssm0.size() * 4, cudaMemcpyHostToDevice));

            qwen::launch_gated_deltanet_recurrent(
                d_qkv, d_a, d_b, d_Alog, d_dt, d_ssm_ref, d_out_ref, T, nullptr, nullptr, nullptr, stream, QKV_STRIDE);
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
            std::printf("  T=%4d out_cos=%.6f out_max=%.4f | ssm_cos=%.6f ssm_max=%.4f %s\n",
                        T, st_o.cos_sim, st_o.max_abs, st_s.cos_sim, st_s.max_abs,
                        ok ? "PASS" : "FAIL");
        }

        // Microbenchmark T=512
        cudaEvent_t e0, e1;
        CUDA_CHECK(cudaEventCreate(&e0));
        CUDA_CHECK(cudaEventCreate(&e1));
        for (int w = 0; w < 3; ++w) {
            qwen::launch_gated_deltanet_recurrent(
                d_qkv, d_a, d_b, d_Alog, d_dt, d_ssm_ref, d_out_ref, 512, nullptr, nullptr, nullptr, stream, QKV_STRIDE);
            qwen::launch_gated_deltanet_chunkwise(
                d_qkv, d_a, d_b, d_Alog, d_dt, d_ssm_chk, d_out_chk, 512, QKV_STRIDE, d_ws, stream);
        }
        CUDA_CHECK(cudaEventRecord(e0, stream));
        for (int i = 0; i < 10; ++i)
            qwen::launch_gated_deltanet_recurrent(
                d_qkv, d_a, d_b, d_Alog, d_dt, d_ssm_ref, d_out_ref, 512, nullptr, nullptr, nullptr, stream, QKV_STRIDE);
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
    // 2. Paged GQA-6 Decode (T<=8) + GQA-6 FlashAttention Paged Prefill (T>8)
    // ------------------------------------------------------------------------
    std::printf("\n=== Test 2: Paged GQA-6 Decode & FlashAttention Prefill (BF16 & INT8) ===\n");
    {
        const int MAX_SEQ = 4608;
        const int NUM_BLK = MAX_SEQ / 16;
        std::vector<int32_t> h_bt(NUM_BLK);
        std::iota(h_bt.begin(), h_bt.end(), 0);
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
        CUDA_CHECK(cudaMalloc(&d_fqkv, 1024ULL * QG_STRIDE * 2));
        CUDA_CHECK(cudaMalloc(&d_qnw, 512));
        CUDA_CHECK(cudaMalloc(&d_knw, 512));
        CUDA_CHECK(cudaMalloc(&d_q_c, 1024ULL * 6144 * 2));
        CUDA_CHECK(cudaMalloc(&d_g_c, 1024ULL * 6144 * 2));
        CUDA_CHECK(cudaMalloc(&d_q_p, 1024ULL * 6144 * 2));
        CUDA_CHECK(cudaMalloc(&d_g_p, 1024ULL * 6144 * 2));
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
        CUDA_CHECK(cudaMalloc(&d_out_ref, 1024ULL * 6144 * 2));
        CUDA_CHECK(cudaMalloc(&d_out_p, 1024ULL * 6144 * 2));
        CUDA_CHECK(cudaMalloc(&d_bt, NUM_BLK * 4));
        CUDA_CHECK(cudaMalloc(&d_gqa_split, 8ULL * 24 * 32 * 258 * 4));

        CUDA_CHECK(cudaMemcpy(d_qnw, h_qnw.data(), 512, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_knw, h_knw.data(), 512, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bt, h_bt.data(), NUM_BLK * 4, cudaMemcpyHostToDevice));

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
            {4080, 8, 4088},
            {0, 64, 64},
            {1024, 64, 1088},
            {1024, 512, 1536},
            {1024, 1024, 2048},
        };
        for (const auto& ac : cases) {
            CUDA_CHECK(cudaMemcpy(d_fqkv, &h_full_qkv[static_cast<size_t>(ac.pos_start) * QG_STRIDE],
                                  static_cast<size_t>(ac.T) * QG_STRIDE * 2, cudaMemcpyHostToDevice));
            qwen::launch_qk_norm_rope_split_gate(
                d_fqkv, d_fqkv + 12288, d_fqkv + 13312, d_qnw, d_knw, nullptr, ac.pos_start, ac.T,
                d_q_c, d_g_c, d_kc_c, d_vc_c, 1e7f, 1e-6f, stream, QG_STRIDE, QG_STRIDE, nullptr);

            std::vector<__nv_bfloat16> hq(ac.T * 6144), hg(ac.T * 6144);
            int kv_need = ac.pos_start + ac.T;
            std::vector<__nv_bfloat16> hkc(kv_need * 1024), hvc(kv_need * 1024);
            CUDA_CHECK(cudaMemcpy(hq.data(), d_q_c, hq.size() * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hg.data(), d_g_c, hg.size() * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hkc.data(), d_kc_c, hkc.size() * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hvc.data(), d_vc_c, hvc.size() * 2, cudaMemcpyDeviceToHost));
            auto cpu_out = cpu_ref_gqa(hq, hg, hkc, hvc, ac.pos_start, ac.T);

            qwen::launch_gqa_attention_gated(
                d_q_c, d_g_c, d_kc_p, d_vc_p, nullptr, ac.pos_start, ac.T, ac.hint,
                d_gqa_split, d_out_p, stream, d_bt);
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
            std::printf("  pos=%4d T=%4d | paged_bf16 cos=%.6f max=%.4f | paged_kv8 cos=%.6f max=%.4f %s\n",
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

    // ------------------------------------------------------------------------
    // 4. Bit-exact Compact GDN & Conv1D Rollback vs Reference + Point-Mass Residual
    // ------------------------------------------------------------------------
    std::printf("\n=== Test 4: Bit-Exact Compact GDN & Conv1D Commit + Point-Mass Residual ===\n");
    {
        const int L = 48, T_MAX = 8;
        std::vector<__nv_bfloat16> h_conv0(L * 10240ULL * 3), h_convw(L * 10240ULL * 4);
        std::vector<__nv_bfloat16> h_qkv(L * 8ULL * 16384), h_a(L * 8ULL * 48), h_b(L * 8ULL * 48);
        std::vector<float> h_Alog(L * 48), h_dt(L * 48), h_ssm0(L * 48ULL * 128 * 128);
        for (auto& x : h_conv0) x = __float2bfloat16(rand_sym(rng, 1.0f));
        for (auto& x : h_convw) x = __float2bfloat16(rand_sym(rng, 0.5f));
        for (auto& x : h_qkv) x = __float2bfloat16(rand_sym(rng, 1.0f));
        for (auto& x : h_a) x = __float2bfloat16(rand_sym(rng, 2.0f) - 1.0f);
        for (auto& x : h_b) x = __float2bfloat16(rand_sym(rng, 2.0f));
        for (auto& x : h_Alog) x = rand_sym(rng, 0.5f) - 1.5f;
        for (auto& x : h_dt) x = rand_sym(rng, 0.5f);
        for (auto& x : h_ssm0) x = rand_sym(rng, 0.25f);

        __nv_bfloat16 *d_conv_ref, *d_conv_chk, *d_convw, *d_qkv, *d_qkv_copy, *d_a, *d_b, *d_out;
        __nv_bfloat16 *d_craw;
        float *d_Alog, *d_dt, *d_ssm_ref, *d_ssm_chk, *d_cdec, *d_ckn, *d_cdt;
        CUDA_CHECK(cudaMalloc(&d_conv_ref, h_conv0.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_conv_chk, h_conv0.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_convw, h_convw.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_qkv, 8ULL * 16384 * 2));
        CUDA_CHECK(cudaMalloc(&d_qkv_copy, h_qkv.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_a, h_a.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_b, h_b.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_Alog, h_Alog.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_dt, h_dt.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_out, 8ULL * 6144 * 2));
        CUDA_CHECK(cudaMalloc(&d_ssm_ref, h_ssm0.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_ssm_chk, h_ssm0.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_craw, L * 8ULL * 10240 * 2));
        CUDA_CHECK(cudaMalloc(&d_cdec, L * 8ULL * 48 * 4));
        CUDA_CHECK(cudaMalloc(&d_ckn, L * 8ULL * 16 * 128 * 4));
        CUDA_CHECK(cudaMalloc(&d_cdt, L * 8ULL * 48 * 128 * 4));

        CUDA_CHECK(cudaMemcpy(d_convw, h_convw.data(), h_convw.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_qkv_copy, h_qkv.data(), h_qkv.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), h_a.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), h_b.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_Alog, h_Alog.data(), h_Alog.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_dt, h_dt.data(), h_dt.size() * 4, cudaMemcpyHostToDevice));

        for (int keep : {1, 2, 3, 5, 8}) {
            CUDA_CHECK(cudaMemcpy(d_conv_ref, h_conv0.data(), h_conv0.size() * 2, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_conv_chk, h_conv0.data(), h_conv0.size() * 2, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_ssm_ref, h_ssm0.data(), h_ssm0.size() * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_ssm_chk, h_ssm0.data(), h_ssm0.size() * 4, cudaMemcpyHostToDevice));

            // 1. Reference direct advance by `keep` across all 48 layers
            for (int l = 0; l < L; ++l) {
                CUDA_CHECK(cudaMemcpyAsync(d_qkv, d_qkv_copy + l * 8ULL * 16384, 8ULL * 16384 * 2, cudaMemcpyDeviceToDevice, stream));
                qwen::launch_causal_conv1d_silu(
                    d_qkv, d_conv_ref + l * 10240ULL * 3,
                    reinterpret_cast<const uint16_t*>(d_convw) + l * 10240ULL * 4,
                    keep, nullptr, stream, 16384);
                qwen::launch_gated_deltanet_recurrent(
                    d_qkv, d_a + l * 8ULL * 48, d_b + l * 8ULL * 48,
                    d_Alog + l * 48, d_dt + l * 48,
                    d_ssm_ref + l * 48ULL * 128 * 128, d_out, keep,
                    nullptr, nullptr, nullptr, stream, 16384);
            }
            // 2. Speculative T_MAX=8 (must leave ssm_chk/conv_chk unmutated), then compact commit by `keep`
            for (int l = 0; l < L; ++l) {
                CUDA_CHECK(cudaMemcpyAsync(d_qkv, d_qkv_copy + l * 8ULL * 16384, 8ULL * 16384 * 2, cudaMemcpyDeviceToDevice, stream));
                qwen::launch_causal_conv1d_silu(
                    d_qkv, d_conv_chk + l * 10240ULL * 3,
                    reinterpret_cast<const uint16_t*>(d_convw) + l * 10240ULL * 4,
                    T_MAX, d_craw + l * 8ULL * 10240, stream, 16384);
                qwen::launch_gated_deltanet_recurrent(
                    d_qkv, d_a + l * 8ULL * 48, d_b + l * 8ULL * 48,
                    d_Alog + l * 48, d_dt + l * 48,
                    d_ssm_chk + l * 48ULL * 128 * 128, d_out, T_MAX,
                    d_cdec + l * 8ULL * 48, d_ckn + l * 8ULL * 16 * 128, d_cdt + l * 8ULL * 48 * 128,
                    stream, 16384);
            }
            qwen::launch_conv_commit_compact(d_conv_chk, d_craw, keep, stream);
            qwen::launch_gdn_commit_compact(d_ssm_chk, d_cdec, d_ckn, d_cdt, keep, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));

            std::vector<__nv_bfloat16> cr(h_conv0.size()), cc(h_conv0.size());
            std::vector<float> sr(h_ssm0.size()), sc(h_ssm0.size());
            CUDA_CHECK(cudaMemcpy(cr.data(), d_conv_ref, cr.size() * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(cc.data(), d_conv_chk, cc.size() * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(sr.data(), d_ssm_ref, sr.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(sc.data(), d_ssm_chk, sc.size() * 4, cudaMemcpyDeviceToHost));

            auto scv = compare_vecs(cr, cc);
            auto ssm = compare_vecs(sr, sc);
            bool ok = (scv.max_abs == 0.0 && ssm.max_abs == 0.0);
            if (!ok) ++failures;
            std::printf("  keep=%d | conv max_abs=%.6g | ssm max_abs=%.6g %s\n",
                        keep, scv.max_abs, ssm.max_abs, ok ? "PASS" : "FAIL");
        }

        // Point-mass residual check
        float hp[8] = {0.1f, 0.4f, 0.25f, 0.05f, 0.0f, 0.1f, 0.05f, 0.05f}, hres[8] = {};
        float *dp, *dres;
        CUDA_CHECK(cudaMalloc(&dp, 32));
        CUDA_CHECK(cudaMalloc(&dres, 32));
        CUDA_CHECK(cudaMemcpy(dp, hp, 32, cudaMemcpyHostToDevice));
        qwen::launch_residual_point_mass(dp, 1, 8, dres, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaMemcpy(hres, dres, 32, cudaMemcpyDeviceToHost));
        bool ok_pm = (hres[1] == 0.0f && std::fabs(hres[0] - 0.1f) < 1e-6f && std::fabs(hres[2] - 0.25f) < 1e-6f);
        if (!ok_pm) ++failures;
        std::printf("  residual_point_mass: %s\n", ok_pm ? "PASS" : "FAIL");
        cudaFree(dp); cudaFree(dres);

        cudaFree(d_conv_ref); cudaFree(d_conv_chk); cudaFree(d_convw); cudaFree(d_qkv); cudaFree(d_qkv_copy);
        cudaFree(d_a); cudaFree(d_b); cudaFree(d_Alog); cudaFree(d_dt); cudaFree(d_out);
        cudaFree(d_ssm_ref); cudaFree(d_ssm_chk); cudaFree(d_craw); cudaFree(d_cdec); cudaFree(d_ckn); cudaFree(d_cdt);
    }

    // ------------------------------------------------------------------------
    // 5. Batched KV Page Gather/Scatter (BF16 & INT8)
    // ------------------------------------------------------------------------
    std::printf("\n=== Test 5: Batched KV Page Gather/Scatter Round-Trip ===\n");
    {
        const int NL = 17, NB = 64, NP = 12;
        std::vector<qwen::KvLayerDevPtrs> lp_i8(NL), lp_bf(NL);
        std::vector<void*> to_free;
        std::vector<int32_t> h_pids = {3, 19, 0, 42, 7, 55, 11, 28, 61, 2, 33, 47};
        for (int l = 0; l < NL; ++l) {
            void *k8, *v8, *ks, *vs, *kb, *vb;
            CUDA_CHECK(cudaMalloc(&k8, NB * 16384ULL));
            CUDA_CHECK(cudaMalloc(&v8, NB * 16384ULL));
            CUDA_CHECK(cudaMalloc(&ks, NB * 128ULL));
            CUDA_CHECK(cudaMalloc(&vs, NB * 128ULL));
            CUDA_CHECK(cudaMalloc(&kb, NB * 32768ULL));
            CUDA_CHECK(cudaMalloc(&vb, NB * 32768ULL));
            CUDA_CHECK(cudaMemset(k8, (l + 11) & 0x7F, NB * 16384ULL));
            CUDA_CHECK(cudaMemset(v8, (l + 37) & 0x7F, NB * 16384ULL));
            CUDA_CHECK(cudaMemset(ks, (l + 5) & 0x7F, NB * 128ULL));
            CUDA_CHECK(cudaMemset(vs, (l + 9) & 0x7F, NB * 128ULL));
            CUDA_CHECK(cudaMemset(kb, (l + 21) & 0x7F, NB * 32768ULL));
            CUDA_CHECK(cudaMemset(vb, (l + 43) & 0x7F, NB * 32768ULL));
            lp_i8[l] = {k8, v8, ks, vs};
            lp_bf[l] = {kb, vb, nullptr, nullptr};
            to_free.insert(to_free.end(), {k8, v8, ks, vs, kb, vb});
        }
        qwen::KvLayerDevPtrs *d_li8, *d_lbf;
        int32_t* d_pids;
        uint8_t* d_stg;
        CUDA_CHECK(cudaMalloc(&d_li8, NL * sizeof(qwen::KvLayerDevPtrs)));
        CUDA_CHECK(cudaMalloc(&d_lbf, NL * sizeof(qwen::KvLayerDevPtrs)));
        CUDA_CHECK(cudaMalloc(&d_pids, NP * 4));
        CUDA_CHECK(cudaMalloc(&d_stg, NP * NL * 65536ULL));
        CUDA_CHECK(cudaMemcpy(d_li8, lp_i8.data(), NL * sizeof(qwen::KvLayerDevPtrs), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_lbf, lp_bf.data(), NL * sizeof(qwen::KvLayerDevPtrs), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pids, h_pids.data(), NP * 4, cudaMemcpyHostToDevice));

        std::vector<uint8_t> stg0_i8(NP * NL * 33024ULL), stg1_i8(NP * NL * 33024ULL);
        qwen::launch_transfer_kv_pages_kv8(d_li8, NL, d_pids, NP, d_stg, true, stream);
        CUDA_CHECK(cudaMemcpyAsync(stg0_i8.data(), d_stg, stg0_i8.size(), cudaMemcpyDeviceToHost, stream));
        for (int l = 0; l < NL; ++l) {
            CUDA_CHECK(cudaMemsetAsync(lp_i8[l].k, 0, NB * 16384ULL, stream));
            CUDA_CHECK(cudaMemsetAsync(lp_i8[l].v, 0, NB * 16384ULL, stream));
            CUDA_CHECK(cudaMemsetAsync(lp_i8[l].ks, 0, NB * 128ULL, stream));
            CUDA_CHECK(cudaMemsetAsync(lp_i8[l].vs, 0, NB * 128ULL, stream));
        }
        qwen::launch_transfer_kv_pages_kv8(d_li8, NL, d_pids, NP, d_stg, false, stream);
        CUDA_CHECK(cudaMemsetAsync(d_stg, 0xA5, stg0_i8.size(), stream));
        qwen::launch_transfer_kv_pages_kv8(d_li8, NL, d_pids, NP, d_stg, true, stream);
        CUDA_CHECK(cudaMemcpyAsync(stg1_i8.data(), d_stg, stg1_i8.size(), cudaMemcpyDeviceToHost, stream));

        std::vector<uint8_t> stg0_bf(NP * NL * 65536ULL), stg1_bf(NP * NL * 65536ULL);
        qwen::launch_transfer_kv_pages_bf16(d_lbf, NL, d_pids, NP, d_stg, true, stream);
        CUDA_CHECK(cudaMemcpyAsync(stg0_bf.data(), d_stg, stg0_bf.size(), cudaMemcpyDeviceToHost, stream));
        for (int l = 0; l < NL; ++l) {
            CUDA_CHECK(cudaMemsetAsync(lp_bf[l].k, 0, NB * 32768ULL, stream));
            CUDA_CHECK(cudaMemsetAsync(lp_bf[l].v, 0, NB * 32768ULL, stream));
        }
        qwen::launch_transfer_kv_pages_bf16(d_lbf, NL, d_pids, NP, d_stg, false, stream);
        CUDA_CHECK(cudaMemsetAsync(d_stg, 0x5A, stg0_bf.size(), stream));
        qwen::launch_transfer_kv_pages_bf16(d_lbf, NL, d_pids, NP, d_stg, true, stream);
        CUDA_CHECK(cudaMemcpyAsync(stg1_bf.data(), d_stg, stg1_bf.size(), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        bool ok_kv8 = (stg0_i8 == stg1_i8);
        bool ok_bf = (stg0_bf == stg1_bf);
        if (!ok_kv8 || !ok_bf) ++failures;
        std::printf("  kv8 gather/scatter: %s | bf16 gather/scatter: %s\n",
                    ok_kv8 ? "PASS" : "FAIL", ok_bf ? "PASS" : "FAIL");

        for (void* p : to_free) cudaFree(p);
        cudaFree(d_li8); cudaFree(d_lbf); cudaFree(d_pids); cudaFree(d_stg);
    }

    // ------------------------------------------------------------------------
    // 6. WHT-KV4 (256-dim Rademacher WHT + Lloyd-Max 4-bit) GQA & Spill
    // ------------------------------------------------------------------------
    std::printf("\n=== Test 6: WHT-KV4 GQA (Prefill + Decode Split-K) & Spill ===\n");
    {
        const int T_pre = 48;
        const int MAX_SEQ = 64;
        uint32_t rng6 = 777;
        auto rand_bf16 = [&](size_t n) {
            std::vector<__nv_bfloat16> v(n);
            for (auto& x : v) x = __float2bfloat16(rand_sym(rng6, 0.8f));
            return v;
        };
        auto h_qg = rand_bf16(MAX_SEQ * 12288ULL);
        auto h_k  = rand_bf16(MAX_SEQ * 1024ULL);
        auto h_v  = rand_bf16(MAX_SEQ * 1024ULL);
        std::vector<uint16_t> h_qn(256, 0), h_kn(256, 0);

        __nv_bfloat16 *d_qg, *d_kin, *d_vin, *d_q, *d_g, *d_kbf, *d_vbf;
        __nv_bfloat16 *d_out_bf, *d_out_w4, *d_out_dec1, *d_out_dec32;
        uint16_t *d_qn, *d_kn, *d_ks, *d_vs;
        uint8_t *d_kw4, *d_vw4;
        float *d_split;
        CUDA_CHECK(cudaMalloc(&d_qg, h_qg.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_kin, h_k.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_vin, h_v.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_q, MAX_SEQ * 6144ULL * 2));
        CUDA_CHECK(cudaMalloc(&d_g, MAX_SEQ * 6144ULL * 2));
        CUDA_CHECK(cudaMalloc(&d_kbf, MAX_SEQ * 1024ULL * 2));
        CUDA_CHECK(cudaMalloc(&d_vbf, MAX_SEQ * 1024ULL * 2));
        CUDA_CHECK(cudaMalloc(&d_kw4, MAX_SEQ * 4ULL * 128ULL));
        CUDA_CHECK(cudaMalloc(&d_vw4, MAX_SEQ * 4ULL * 128ULL));
        CUDA_CHECK(cudaMalloc(&d_ks, MAX_SEQ * 4ULL * 2));
        CUDA_CHECK(cudaMalloc(&d_vs, MAX_SEQ * 4ULL * 2));
        CUDA_CHECK(cudaMalloc(&d_qn, 512));
        CUDA_CHECK(cudaMalloc(&d_kn, 512));
        CUDA_CHECK(cudaMalloc(&d_out_bf, MAX_SEQ * 6144ULL * 2));
        CUDA_CHECK(cudaMalloc(&d_out_w4, MAX_SEQ * 6144ULL * 2));
        CUDA_CHECK(cudaMalloc(&d_out_dec1, 6144ULL * 2));
        CUDA_CHECK(cudaMalloc(&d_out_dec32, 6144ULL * 2));
        CUDA_CHECK(cudaMalloc(&d_split, 8ULL * 24 * 32 * 258 * 4));

        CUDA_CHECK(cudaMemcpy(d_qg, h_qg.data(), h_qg.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_kin, h_k.data(), h_k.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vin, h_v.data(), h_v.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_qn, h_qn.data(), 512, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_kn, h_kn.data(), 512, cudaMemcpyHostToDevice));

        // BF16 reference prefill
        qwen::launch_qk_norm_rope_split_gate(d_qg, d_kin, d_vin, d_qn, d_kn, nullptr, 0, T_pre,
                                             d_q, d_g, d_kbf, d_vbf, 10000000.0f, 1e-6f, stream);
        qwen::launch_gqa_attention_gated(d_q, d_g, d_kbf, d_vbf, nullptr, 0, T_pre, T_pre,
                                         d_split, d_out_bf, stream);
        // WHT-KV4 prefill
        qwen::launch_qk_norm_rope_split_gate_wht4(d_qg, d_kin, d_vin, d_qn, d_kn, nullptr, 0, T_pre,
                                                  d_q, d_g, d_kw4, d_vw4, d_ks, d_vs, 10000000.0f, 1e-6f, stream);
        qwen::launch_gqa_attention_gated_wht4(d_q, d_g, d_kw4, d_vw4, d_ks, d_vs, nullptr, 0, T_pre, T_pre,
                                              d_split, d_out_w4, stream);
        // WHT-KV4 decode at last token (T=1, splits=1 vs splits=32)
        qwen::launch_gqa_attention_gated_wht4(d_q + (T_pre - 1) * 6144ULL, d_g + (T_pre - 1) * 6144ULL,
                                              d_kw4, d_vw4, d_ks, d_vs, nullptr, T_pre - 1, 1, 16,
                                              d_split, d_out_dec1, stream);
        qwen::launch_gqa_attention_gated_wht4(d_q + (T_pre - 1) * 6144ULL, d_g + (T_pre - 1) * 6144ULL,
                                              d_kw4, d_vw4, d_ks, d_vs, nullptr, T_pre - 1, 1, 2048,
                                              d_split, d_out_dec32, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> o_bf(T_pre * 6144ULL), o_w4(T_pre * 6144ULL), o_d1(6144), o_d32(6144);
        CUDA_CHECK(cudaMemcpy(o_bf.data(), d_out_bf, o_bf.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(o_w4.data(), d_out_w4, o_w4.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(o_d1.data(), d_out_dec1, o_d1.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(o_d32.data(), d_out_dec32, o_d32.size() * 2, cudaMemcpyDeviceToHost));

        std::vector<float> f_bf(o_bf.size()), f_w4(o_w4.size());
        for (size_t i = 0; i < o_bf.size(); ++i) {
            f_bf[i] = __bfloat162float(o_bf[i]);
            f_w4[i] = __bfloat162float(o_w4[i]);
        }
        auto st_pre = compare_vecs(f_bf, f_w4);
        // Check decode splits=1 and splits=32 match prefill last token closely
        std::vector<float> f_last(6144), f_d1(6144), f_d32(6144);
        for (int i = 0; i < 6144; ++i) {
            f_last[i] = __bfloat162float(o_w4[(T_pre - 1) * 6144ULL + i]);
            f_d1[i] = __bfloat162float(o_d1[i]);
            f_d32[i] = __bfloat162float(o_d32[i]);
        }
        auto st_d1 = compare_vecs(f_last, f_d1);
        auto st_d32 = compare_vecs(f_last, f_d32);

        // WHT4 spill gather/scatter round-trip
        qwen::KvLayerDevPtrs lp_w4 = {d_kw4, d_vw4, d_ks, d_vs};
        qwen::KvLayerDevPtrs* d_lw4;
        int32_t h_pid[2] = {0, 2};
        int32_t* d_pid;
        uint8_t* d_stg;
        CUDA_CHECK(cudaMalloc(&d_lw4, sizeof(qwen::KvLayerDevPtrs)));
        CUDA_CHECK(cudaMalloc(&d_pid, 8));
        CUDA_CHECK(cudaMalloc(&d_stg, 2 * 16640ULL));
        CUDA_CHECK(cudaMemcpy(d_lw4, &lp_w4, sizeof(lp_w4), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pid, h_pid, 8, cudaMemcpyHostToDevice));
        std::vector<uint8_t> s0(2 * 16640ULL), s1(2 * 16640ULL);
        qwen::launch_transfer_kv_pages_wht4(d_lw4, 1, d_pid, 2, d_stg, true, stream);
        CUDA_CHECK(cudaMemcpyAsync(s0.data(), d_stg, s0.size(), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemsetAsync(d_kw4, 0, MAX_SEQ * 4ULL * 128ULL, stream));
        CUDA_CHECK(cudaMemsetAsync(d_vw4, 0, MAX_SEQ * 4ULL * 128ULL, stream));
        CUDA_CHECK(cudaMemsetAsync(d_ks, 0, MAX_SEQ * 4ULL * 2, stream));
        CUDA_CHECK(cudaMemsetAsync(d_vs, 0, MAX_SEQ * 4ULL * 2, stream));
        qwen::launch_transfer_kv_pages_wht4(d_lw4, 1, d_pid, 2, d_stg, false, stream);
        CUDA_CHECK(cudaMemsetAsync(d_stg, 0xCC, s0.size(), stream));
        qwen::launch_transfer_kv_pages_wht4(d_lw4, 1, d_pid, 2, d_stg, true, stream);
        CUDA_CHECK(cudaMemcpyAsync(s1.data(), d_stg, s1.size(), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        bool ok_spill = (s0 == s1);

        bool ok_w4 = (st_pre.cos_sim > 0.990 && st_d1.max_abs < 0.005 && st_d32.max_abs < 0.005 && ok_spill);
        if (!ok_w4) ++failures;
        std::printf("  wht4 prefill vs bf16: cos=%.6f | dec1 vs pre max_abs=%.6g | dec32 vs pre max_abs=%.6g | spill=%s -> %s\n",
                    st_pre.cos_sim, st_d1.max_abs, st_d32.max_abs, ok_spill ? "PASS" : "FAIL", ok_w4 ? "PASS" : "FAIL");

        // Performance regression guard: 16K decode WHT-KV4 must not be slower than INT8
        // (catches __constant__ WHT4_LUT warp serialization regressions immediately).
        {
            constexpr int KV16K = 16384;
            constexpr int T_DEC = 6;
            uint8_t *d_kw4_16, *d_vw4_16;
            int8_t *d_ki8_16, *d_vi8_16;
            uint16_t *d_ks_16, *d_vs_16;
            __nv_bfloat16 *d_q6, *d_g6, *d_o6;
            float* d_sp6;
            CUDA_CHECK(cudaMalloc(&d_kw4_16, static_cast<size_t>(KV16K) * 4 * 128));
            CUDA_CHECK(cudaMalloc(&d_vw4_16, static_cast<size_t>(KV16K) * 4 * 128));
            CUDA_CHECK(cudaMalloc(&d_ki8_16, static_cast<size_t>(KV16K) * 4 * 256));
            CUDA_CHECK(cudaMalloc(&d_vi8_16, static_cast<size_t>(KV16K) * 4 * 256));
            CUDA_CHECK(cudaMalloc(&d_ks_16, static_cast<size_t>(KV16K) * 4 * 2));
            CUDA_CHECK(cudaMalloc(&d_vs_16, static_cast<size_t>(KV16K) * 4 * 2));
            CUDA_CHECK(cudaMalloc(&d_q6, static_cast<size_t>(T_DEC) * 6144 * 2));
            CUDA_CHECK(cudaMalloc(&d_g6, static_cast<size_t>(T_DEC) * 6144 * 2));
            CUDA_CHECK(cudaMalloc(&d_o6, static_cast<size_t>(T_DEC) * 6144 * 2));
            CUDA_CHECK(cudaMalloc(&d_sp6, static_cast<size_t>(T_DEC) * 24 * 32 * 258 * sizeof(float)));
            CUDA_CHECK(cudaMemset(d_kw4_16, 0x5A, static_cast<size_t>(KV16K) * 4 * 128));
            CUDA_CHECK(cudaMemset(d_vw4_16, 0xA5, static_cast<size_t>(KV16K) * 4 * 128));
            CUDA_CHECK(cudaMemset(d_ki8_16, 0x11, static_cast<size_t>(KV16K) * 4 * 256));
            CUDA_CHECK(cudaMemset(d_vi8_16, 0x11, static_cast<size_t>(KV16K) * 4 * 256));
            CUDA_CHECK(cudaMemset(d_ks_16, 0x3C, static_cast<size_t>(KV16K) * 4 * 2));
            CUDA_CHECK(cudaMemset(d_vs_16, 0x3C, static_cast<size_t>(KV16K) * 4 * 2));
            CUDA_CHECK(cudaMemset(d_q6, 0x3F, static_cast<size_t>(T_DEC) * 6144 * 2));
            CUDA_CHECK(cudaMemset(d_g6, 0x3F, static_cast<size_t>(T_DEC) * 6144 * 2));

            cudaEvent_t ev0, ev1;
            CUDA_CHECK(cudaEventCreate(&ev0));
            CUDA_CHECK(cudaEventCreate(&ev1));
            for (int i = 0; i < 10; ++i) {
                qwen::launch_gqa_attention_gated_wht4(d_q6, d_g6, d_kw4_16, d_vw4_16, d_ks_16, d_vs_16,
                                                      nullptr, KV16K - T_DEC, T_DEC, KV16K, d_sp6, d_o6, stream);
                qwen::launch_gqa_attention_gated_kv8(d_q6, d_g6, d_ki8_16, d_vi8_16, d_ks_16, d_vs_16,
                                                     nullptr, KV16K - T_DEC, T_DEC, KV16K, d_sp6, d_o6, stream);
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));
            constexpr int ITERS = 40;
            CUDA_CHECK(cudaEventRecord(ev0, stream));
            for (int i = 0; i < ITERS; ++i) {
                qwen::launch_gqa_attention_gated_wht4(d_q6, d_g6, d_kw4_16, d_vw4_16, d_ks_16, d_vs_16,
                                                      nullptr, KV16K - T_DEC, T_DEC, KV16K, d_sp6, d_o6, stream);
            }
            CUDA_CHECK(cudaEventRecord(ev1, stream));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms_w4 = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms_w4, ev0, ev1));
            ms_w4 /= ITERS;

            CUDA_CHECK(cudaEventRecord(ev0, stream));
            for (int i = 0; i < ITERS; ++i) {
                qwen::launch_gqa_attention_gated_kv8(d_q6, d_g6, d_ki8_16, d_vi8_16, d_ks_16, d_vs_16,
                                                     nullptr, KV16K - T_DEC, T_DEC, KV16K, d_sp6, d_o6, stream);
            }
            CUDA_CHECK(cudaEventRecord(ev1, stream));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms_i8 = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms_i8, ev0, ev1));
            ms_i8 /= ITERS;

            bool ok_perf = (ms_w4 <= ms_i8 * 1.25f);
            if (!ok_perf) ++failures;
            std::printf("  wht4 16K T=6 decode perf: wht4=%.3f ms vs kv8=%.3f ms (ratio=%.2fx) -> %s\n",
                        ms_w4, ms_i8, ms_w4 / ms_i8, ok_perf ? "PASS" : "FAIL");
            cudaEventDestroy(ev0); cudaEventDestroy(ev1);
            cudaFree(d_kw4_16); cudaFree(d_vw4_16); cudaFree(d_ki8_16); cudaFree(d_vi8_16);
            cudaFree(d_ks_16); cudaFree(d_vs_16); cudaFree(d_q6); cudaFree(d_g6); cudaFree(d_o6); cudaFree(d_sp6);
        }

        cudaFree(d_qg); cudaFree(d_kin); cudaFree(d_vin); cudaFree(d_q); cudaFree(d_g);
        cudaFree(d_kbf); cudaFree(d_vbf); cudaFree(d_kw4); cudaFree(d_vw4);
        cudaFree(d_ks); cudaFree(d_vs); cudaFree(d_qn); cudaFree(d_kn);
        cudaFree(d_out_bf); cudaFree(d_out_w4); cudaFree(d_out_dec1); cudaFree(d_out_dec32);
        cudaFree(d_split); cudaFree(d_lw4); cudaFree(d_pid); cudaFree(d_stg);
    }

    cudaStreamDestroy(stream);
    std::printf("\n%s (%d failures)\n", failures == 0 ? "ALL KERNEL CHECKS PASSED" : "KERNEL CHECKS FAILED", failures);
    return failures == 0 ? 0 : 1;
}
