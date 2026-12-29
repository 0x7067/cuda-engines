// Unit test for batched N=1..3 MTP kernels (KV ring append, MQA ring attention,
// shared-base 2-bit proxy draft head) vs single-slot reference kernels.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "ncx_kernels.hpp"

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #x, __FILE__, __LINE__, cudaGetErrorString(e)); \
    std::exit(2); } } while (0)

static float hrand(uint64_t& s) {
    s = s * 6364136223846793005ULL + 1442695040888963407ULL;
    return ((int32_t)(s >> 33) / 1073741824.0f) * 0.5f;
}

int main() {
    constexpr int W_MTP = 256;
    constexpr int HD = 256;
    constexpr int HEADS = 16;
    constexpr int H = 3072;
    constexpr int BASE_ROWS = 256;  // 8 tiles
    constexpr int CTX_ROWS = 64;    // 2 tiles
    constexpr int TOT_ROWS = BASE_ROWS + CTX_ROWS;
    constexpr int BASE_TILES = BASE_ROWS / 32;
    constexpr int CTX_TILES = CTX_ROWS / 32;
    constexpr int TOT_TILES = TOT_ROWS / 32;
    constexpr int VOCAB = 512;

    uint64_t rng = 0x123456789abcdef0ULL;
    cudaStream_t st = nullptr;
    CK(cudaStreamCreate(&st));

    // 1. Test KV ring append + MQA ring attention (N=1..3 batched vs serial per-slot)
    int8_t *kc[3], *vc[3], *kc_ref[3], *vc_ref[3];
    float *ks[3], *vs[3], *ks_ref[3], *vs_ref[3];
    for (int s = 0; s < 3; ++s) {
        CK(cudaMalloc(&kc[s], W_MTP * HD));
        CK(cudaMalloc(&vc[s], W_MTP * HD));
        CK(cudaMalloc(&ks[s], W_MTP * sizeof(float)));
        CK(cudaMalloc(&vs[s], W_MTP * sizeof(float)));
        CK(cudaMalloc(&kc_ref[s], W_MTP * HD));
        CK(cudaMalloc(&vc_ref[s], W_MTP * HD));
        CK(cudaMalloc(&ks_ref[s], W_MTP * sizeof(float)));
        CK(cudaMalloc(&vs_ref[s], W_MTP * sizeof(float)));
        CK(cudaMemset(kc[s], 0, W_MTP * HD));
        CK(cudaMemset(vc[s], 0, W_MTP * HD));
        CK(cudaMemset(ks[s], 0, W_MTP * sizeof(float)));
        CK(cudaMemset(vs[s], 0, W_MTP * sizeof(float)));
        CK(cudaMemset(kc_ref[s], 0, W_MTP * HD));
        CK(cudaMemset(vc_ref[s], 0, W_MTP * HD));
        CK(cudaMemset(ks_ref[s], 0, W_MTP * sizeof(float)));
        CK(cudaMemset(vs_ref[s], 0, W_MTP * sizeof(float)));
    }
    const int lens[3] = {17, 65, 140};
    __nv_bfloat16 *d_k = nullptr, *d_v = nullptr, *d_q = nullptr, *d_o_ref = nullptr, *d_o_bat = nullptr;
    float *d_split_o = nullptr, *d_split_ml = nullptr;
    CK(cudaMalloc(&d_k, 12 * HD * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_v, 12 * HD * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_q, 3 * HEADS * HD * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_o_ref, 3 * HEADS * HD * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_o_bat, 3 * HEADS * HD * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_split_o, 3 * 16 * HEADS * HD * sizeof(float)));
    CK(cudaMalloc(&d_split_ml, 3 * 16 * HEADS * 2 * sizeof(float)));

    ncx::MtpRingBatch *d_rb = nullptr;
    CK(cudaMalloc(&d_rb, sizeof(ncx::MtpRingBatch)));

    // Populate each slot with random KV entries via both serial & batched append
    for (int step = 0; step < 140; ++step) {
        ncx::MtpRingBatch h_rb{};
        std::vector<__nv_bfloat16> hk, hv;
        int n = 0;
        for (int s = 0; s < 3; ++s) {
            if (step >= lens[s]) continue;
            for (int j = 0; j < HD; ++j) {
                hk.push_back(__float2bfloat16_rn(hrand(rng)));
                hv.push_back(__float2bfloat16_rn(hrand(rng)));
            }
            h_rb.kc[n] = kc[s]; h_rb.vc[n] = vc[s];
            h_rb.ks[n] = ks[s]; h_rb.vs[n] = vs[s];
            h_rb.pos[n] = step; h_rb.pos_lo[n] = 0;
            ++n;
        }
        CK(cudaMemcpyAsync(d_k, hk.data(), hk.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_v, hv.data(), hv.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_rb, &h_rb, sizeof(h_rb), cudaMemcpyHostToDevice, st));
        ncx::launch_mtp_kv_ring_append_batch(d_k, d_v, d_rb, n, W_MTP, st);

        int idx = 0;
        for (int s = 0; s < 3; ++s) {
            if (step >= lens[s]) continue;
            ncx::launch_mtp_kv_ring_append(d_k + idx * HD, d_v + idx * HD,
                                           kc_ref[s], vc_ref[s], ks_ref[s], vs_ref[s],
                                           nullptr, step, 1, W_MTP, st);
            ++idx;
        }
    }
    CK(cudaStreamSynchronize(st));

    // Compare MQA attention for N = 1, 2, 3
    std::vector<__nv_bfloat16> hq(3 * HEADS * HD);
    for (auto& x : hq) x = __float2bfloat16_rn(hrand(rng));
    CK(cudaMemcpy(d_q, hq.data(), hq.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    for (int N = 1; N <= 3; ++N) {
        ncx::MtpRingBatch h_rb{};
        for (int s = 0; s < N; ++s) {
            h_rb.kc[s] = kc[s]; h_rb.vc[s] = vc[s];
            h_rb.ks[s] = ks[s]; h_rb.vs[s] = vs[s];
            h_rb.pos[s] = lens[s] - 1; h_rb.pos_lo[s] = 0;
            ncx::launch_mtp_mqa_ring(d_q + s * HEADS * HD, kc_ref[s], vc_ref[s], ks_ref[s], vs_ref[s],
                                     nullptr, lens[s] - 1, 0, 1, W_MTP, 16, d_split_o, d_split_ml,
                                     d_o_ref + s * HEADS * HD, st);
        }
        CK(cudaMemcpyAsync(d_rb, &h_rb, sizeof(h_rb), cudaMemcpyHostToDevice, st));
        ncx::launch_mtp_mqa_ring_batch(d_q, d_rb, N, W_MTP, 16, d_split_o, d_split_ml, d_o_bat, st);
        CK(cudaStreamSynchronize(st));
        std::vector<uint16_t> a(N * HEADS * HD), b(N * HEADS * HD);
        CK(cudaMemcpy(a.data(), d_o_ref, a.size() * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(b.data(), d_o_bat, b.size() * 2, cudaMemcpyDeviceToHost));
        if (a != b) {
            std::fprintf(stderr, "FAIL: MQA ring batch N=%d mismatch!\n", N);
            return 1;
        }
    }

    // 2. Test shared-base 2-bit proxy draft head (N=1..3 batched vs serial)
    std::vector<__nv_bfloat16> h_lm(VOCAB * H);
    for (auto& x : h_lm) x = __float2bfloat16_rn(hrand(rng));
    __nv_bfloat16* d_lm = nullptr;
    CK(cudaMalloc(&d_lm, h_lm.size() * sizeof(__nv_bfloat16)));
    CK(cudaMemcpy(d_lm, h_lm.data(), h_lm.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    ncx::MtpLmHeadView lmv{};
    lmv.code = 0;
    lmv.bf = d_lm;

    int32_t *d_base_v = nullptr, *d_ctx_v[3]{}, *d_full_v[3]{};
    uint4 *d_base_c = nullptr, *d_ctx_c[3]{}, *d_full_c[3]{};
    __half2 *d_base_s = nullptr, *d_ctx_s[3]{}, *d_full_s[3]{};
    CK(cudaMalloc(&d_base_v, BASE_ROWS * sizeof(int32_t)));
    CK(cudaMalloc(&d_base_c, BASE_TILES * 48 * 32 * sizeof(uint4)));
    CK(cudaMalloc(&d_base_s, BASE_TILES * 48 * 32 * sizeof(__half2)));
    std::vector<int32_t> h_btoks(BASE_ROWS);
    for (int i = 0; i < BASE_ROWS; ++i) h_btoks[i] = i;
    int32_t* d_tmp_toks = nullptr;
    int32_t* d_tmp_rows = nullptr;
    CK(cudaMalloc(&d_tmp_toks, BASE_ROWS * sizeof(int32_t)));
    CK(cudaMalloc(&d_tmp_rows, CTX_ROWS * sizeof(int32_t)));
    CK(cudaMemcpy(d_tmp_toks, h_btoks.data(), BASE_ROWS * sizeof(int32_t), cudaMemcpyHostToDevice));
    ncx::launch_mtp_proxy_pack_rows(lmv, nullptr, d_tmp_toks, BASE_ROWS, d_base_v, d_base_c, d_base_s, st);

    for (int s = 0; s < 3; ++s) {
        CK(cudaMalloc(&d_ctx_v[s], CTX_ROWS * sizeof(int32_t)));
        CK(cudaMalloc(&d_ctx_c[s], CTX_TILES * 48 * 32 * sizeof(uint4)));
        CK(cudaMalloc(&d_ctx_s[s], CTX_TILES * 48 * 32 * sizeof(__half2)));
        CK(cudaMemsetAsync(d_ctx_v[s], 0xff, CTX_ROWS * sizeof(int32_t), st));
        CK(cudaMemsetAsync(d_ctx_c[s], 0, CTX_TILES * 48 * 32 * sizeof(uint4), st));
        CK(cudaMemsetAsync(d_ctx_s[s], 0, CTX_TILES * 48 * 32 * sizeof(__half2), st));

        // Pack 20 distinct context tokens per slot
        std::vector<int32_t> hr(20), ht(20);
        for (int i = 0; i < 20; ++i) { hr[i] = i * 2 + (s & 1); ht[i] = BASE_ROWS + s * 30 + i; }
        CK(cudaMemcpy(d_tmp_rows, hr.data(), 20 * sizeof(int32_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_tmp_toks, ht.data(), 20 * sizeof(int32_t), cudaMemcpyHostToDevice));
        ncx::launch_mtp_proxy_pack_rows(lmv, d_tmp_rows, d_tmp_toks, 20, d_ctx_v[s], d_ctx_c[s], d_ctx_s[s], st);
        CK(cudaStreamSynchronize(st));

        // Build contiguous reference proxy table (base + slot ctx)
        CK(cudaMalloc(&d_full_v[s], TOT_ROWS * sizeof(int32_t)));
        CK(cudaMalloc(&d_full_c[s], TOT_TILES * 48 * 32 * sizeof(uint4)));
        CK(cudaMalloc(&d_full_s[s], TOT_TILES * 48 * 32 * sizeof(__half2)));
        CK(cudaMemcpy(d_full_v[s], d_base_v, BASE_ROWS * sizeof(int32_t), cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(d_full_v[s] + BASE_ROWS, d_ctx_v[s], CTX_ROWS * sizeof(int32_t), cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(d_full_c[s], d_base_c, BASE_TILES * 48 * 32 * sizeof(uint4), cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(d_full_c[s] + BASE_TILES * 48 * 32, d_ctx_c[s], CTX_TILES * 48 * 32 * sizeof(uint4), cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(d_full_s[s], d_base_s, BASE_TILES * 48 * 32 * sizeof(__half2), cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(d_full_s[s] + BASE_TILES * 48 * 32, d_ctx_s[s], CTX_TILES * 48 * 32 * sizeof(__half2), cudaMemcpyDeviceToDevice));
    }

    __nv_bfloat16* d_x = nullptr;
    float *d_xrot = nullptr, *d_tm = nullptr, *d_tz = nullptr, *d_cval = nullptr;
    ncx::MtpActBlk32* d_act = nullptr;
    int32_t* d_crow = nullptr;
    ncx::MtpProxyResult *d_res_ref = nullptr, *d_res_bat = nullptr;
    ncx::MtpProxyBatch* d_pb = nullptr;
    CK(cudaMalloc(&d_x, 3 * H * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_xrot, 3 * H * sizeof(float)));
    CK(cudaMalloc(&d_act, 3 * 96 * sizeof(ncx::MtpActBlk32)));
    CK(cudaMalloc(&d_tm, 3 * TOT_TILES * sizeof(float)));
    CK(cudaMalloc(&d_tz, 3 * TOT_TILES * sizeof(float)));
    CK(cudaMalloc(&d_cval, 3 * TOT_TILES * 4 * sizeof(float)));
    CK(cudaMalloc(&d_crow, 3 * TOT_TILES * 4 * sizeof(int32_t)));
    CK(cudaMalloc(&d_res_ref, 3 * sizeof(ncx::MtpProxyResult)));
    CK(cudaMalloc(&d_res_bat, 3 * sizeof(ncx::MtpProxyResult)));
    CK(cudaMalloc(&d_pb, sizeof(ncx::MtpProxyBatch)));

    std::vector<__nv_bfloat16> hx(3 * H);
    for (int s = 0; s < 3; ++s) {
        // Bias row s toward one of its private context tokens (BASE_ROWS + s*30 + 7)
        const int target_tok = BASE_ROWS + s * 30 + 7;
        for (int k = 0; k < H; ++k) hx[s * H + k] = h_lm[target_tok * H + k];
    }
    CK(cudaMemcpy(d_x, hx.data(), hx.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    for (int N = 1; N <= 3; ++N) {
        ncx::MtpProxyBatch h_pb{};
        for (int s = 0; s < N; ++s) {
            h_pb.ctx_vocab[s] = d_ctx_v[s];
            h_pb.ctx_codes[s] = d_ctx_c[s];
            h_pb.ctx_scales[s] = d_ctx_s[s];
            ncx::launch_mtp_proxy_head(d_x + s * H, false, lmv, d_full_v[s], d_full_c[s], d_full_s[s], TOT_TILES,
                                       d_xrot, d_act, d_tm, d_tz, d_cval, d_crow, d_res_ref + s, st);
        }
        CK(cudaMemcpyAsync(d_pb, &h_pb, sizeof(h_pb), cudaMemcpyHostToDevice, st));
        ncx::launch_mtp_proxy_head_batch(d_x, N, false, lmv, d_base_v, d_base_c, d_base_s, BASE_TILES, CTX_TILES, d_pb,
                                         d_xrot, d_act, d_tm, d_tz, d_cval, d_crow, d_res_bat, st);
        CK(cudaStreamSynchronize(st));
        ncx::MtpProxyResult ref[3], bat[3];
        CK(cudaMemcpy(ref, d_res_ref, N * sizeof(ncx::MtpProxyResult), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(bat, d_res_bat, N * sizeof(ncx::MtpProxyResult), cudaMemcpyDeviceToHost));
        for (int s = 0; s < N; ++s) {
            if (ref[s].tok != bat[s].tok || ref[s].row != bat[s].row ||
                std::memcmp(&ref[s].prob, &bat[s].prob, 4) != 0 ||
                std::memcmp(&ref[s].logit, &bat[s].logit, 4) != 0) {
                std::fprintf(stderr, "FAIL: proxy head N=%d s=%d ref=(tok=%d row=%d prob=%.6f logit=%.6f) bat=(tok=%d row=%d prob=%.6f logit=%.6f)\n",
                             N, s, ref[s].tok, ref[s].row, ref[s].prob, ref[s].logit,
                             bat[s].tok, bat[s].row, bat[s].prob, bat[s].logit);
                return 1;
            }
            if (bat[s].tok != BASE_ROWS + s * 30 + 7) {
                std::fprintf(stderr, "FAIL: expected private ctx tok %d, got %d\n", BASE_ROWS + s * 30 + 7, bat[s].tok);
                return 1;
            }
        }
    }

    std::printf("Batched MTP (KV ring append, MQA ring, shared-base 2-bit proxy head N=1..3) EXACT\n");
    return 0;
}
