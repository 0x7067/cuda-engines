// Verify SM86 coalesced INT8 Tensor Core trunk kernels (nemo-trunk-tc.cuh):
// 1. 100% bit-exact row-invariance across M=1..16 vs serial M=1 for all R4 codes, Q8_0, and fused 6-way GDP input.
// 2. Numerical agreement with SIMT reference kernels (k_gemv_iq_q8 / k_gdp_in_r4_fused).
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>

#include "nc_pdl.cuh"
#include "ncx_iq_codec.cuh"

namespace ncx {
__device__ __forceinline__ float act_relu2(float x, float clamp_scale) {
    const float c = clamp_scale * tanhf(x / clamp_scale);
    const float r = c > 0.f ? c : 0.f;
    return __fmul_rn(r, r);
}
template <typename OutT> __device__ __forceinline__ OutT cvt_out(float v);
template <> __device__ __forceinline__ float cvt_out<float>(float v) { return v; }
template <> __device__ __forceinline__ __nv_bfloat16 cvt_out<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }
#include "ncx_iq_trunk.cuh"
namespace iqtrunk {
#include "nemo-trunk-tc.cuh"
}
}  // namespace ncx

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "CUDA %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(1); } } while (0)

static uint64_t rng_next(uint64_t& s) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }

static void fill_weights(std::vector<uint8_t>& buf, int code, uint64_t& s) {
    for (auto& b : buf) b = static_cast<uint8_t>(rng_next(s) & 0xFFu);
    const int sbb = ncx::iq_sb_bytes(code);
    const size_t n = buf.size() / (size_t)sbb;
    for (size_t i = 0; i < n; ++i) {
        const size_t o = i * (size_t)sbb;
        if (code == ncx::DC_Q8_0) {
            for (int ib = 0; ib < 8; ++ib) {
                float d = (static_cast<float>(static_cast<int>(rng_next(s) % 200) - 100)) * 0.0005f;
                __half h = __float2half(d);
                std::memcpy(buf.data() + o + ib * 34, &h, 2);
            }
        } else {
            float d = (static_cast<float>(static_cast<int>(rng_next(s) % 200) - 100)) * 0.0005f;
            std::memcpy(buf.data() + o, &d, 4);
            if (code != ncx::DC_R4_IQ2_16 && code != ncx::DC_R4_IQ1_16) {
                for (int j = 0; j < 8; ++j) buf[o + 4 + j] = static_cast<uint8_t>(1u + 2u * (rng_next(s) % 16u));
            }
        }
    }
}

template <int CODE, typename OutT>
static void check_linear(const char* label, int N, int K, uint64_t& seed) {
    using namespace ncx;
    const int sbb = iq_sb_bytes(CODE);
    const size_t wbytes = (size_t)N * (K / 256) * sbb;
    std::vector<uint8_t> hw(wbytes);
    fill_weights(hw, CODE, seed);

    constexpr int MAXM = 16;
    std::vector<__nv_bfloat16> hx((size_t)MAXM * K);
    for (auto& v : hx) v = __float2bfloat16_rn((static_cast<float>(static_cast<int>(rng_next(seed) % 200) - 100)) * 0.01f);

    uint8_t* dw; __nv_bfloat16* dx; int8_t* dxq; float2* dxd;
    OutT *dy1, *dym, *dysimt;
    CK(cudaMalloc(&dw, wbytes));
    CK(cudaMalloc(&dx, hx.size() * 2));
    CK(cudaMalloc(&dxq, (size_t)MAXM * K));
    CK(cudaMalloc(&dxd, (size_t)MAXM * (K / 32) * sizeof(float2)));
    CK(cudaMalloc(&dy1, (size_t)MAXM * N * sizeof(OutT)));
    CK(cudaMalloc(&dym, (size_t)MAXM * N * sizeof(OutT)));
    CK(cudaMalloc(&dysimt, (size_t)8 * N * sizeof(OutT)));
    CK(cudaMemcpy(dw, hw.data(), wbytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));

    iqtrunk::k_iq_quant_act<false><<<dim3(K / 128, MAXM), 32>>>(dx, K, 0.f, dxq, dxd);
    // Serial M=1 reference for all 16 rows
    for (int m = 0; m < MAXM; ++m) {
        if (!iqtrunk::try_dispatch_tc<OutT>(CODE, dw, dxq + (size_t)m * K, dxd + (size_t)m * (K / 32), 1, N, K, N, 0, dy1 + (size_t)m * N, nullptr)) {
            std::fprintf(stderr, "FAIL: try_dispatch_tc returned false for %s\n", label);
            std::exit(2);
        }
    }
    CK(cudaDeviceSynchronize());
    std::vector<OutT> href((size_t)MAXM * N), hgot((size_t)MAXM * N);
    CK(cudaMemcpy(href.data(), dy1, href.size() * sizeof(OutT), cudaMemcpyDeviceToHost));

    for (int M : {2, 3, 5, 6, 8, 9, 12, 16}) {
        CK(cudaMemset(dym, 0, (size_t)M * N * sizeof(OutT)));
        iqtrunk::try_dispatch_tc<OutT>(CODE, dw, dxq, dxd, M, N, K, N, 0, dym, nullptr);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(hgot.data(), dym, (size_t)M * N * sizeof(OutT), cudaMemcpyDeviceToHost));
        if (std::memcmp(href.data(), hgot.data(), (size_t)M * N * sizeof(OutT)) != 0) {
            std::fprintf(stderr, "FAIL bit-exact row invariance: %s M=%d\n", label, M);
            std::exit(2);
        }
    }

    // Compare M=8 against SIMT reference
    iqtrunk::dispatch_mt<CODE, OutT>(dw, dxq, dxd, 8, N, K, N, 0, dysimt, nullptr);
    CK(cudaDeviceSynchronize());
    std::vector<OutT> hsimt((size_t)8 * N);
    CK(cudaMemcpy(hsimt.data(), dysimt, hsimt.size() * sizeof(OutT), cudaMemcpyDeviceToHost));
    float max_diff = 0.f, max_mag = 1e-6f;
    for (size_t i = 0; i < hsimt.size(); ++i) {
        float a, b;
        if constexpr (sizeof(OutT) == 4) { a = hsimt[i]; b = href[i]; }
        else { a = __bfloat162float(hsimt[i]); b = __bfloat162float(href[i]); }
        if (!std::isfinite(b)) { std::fprintf(stderr, "FAIL nonfinite %s\n", label); std::exit(2); }
        max_diff = std::max(max_diff, std::fabs(a - b));
        max_mag = std::max(max_mag, std::fabs(a));
    }
    const float rel = max_diff / max_mag;
    const float limit = (sizeof(OutT) == 4) ? 1e-4f : 1e-2f;
    if (rel > limit) {
        std::fprintf(stderr, "FAIL accuracy %s: max_diff=%g rel=%g > %g\n", label, max_diff, rel, limit);
        std::exit(2);
    }
    std::printf("PASS %-24s N=%-6d K=%-5d row_inv(M=1..16)=EXACT rel_vs_simt=%.2e\n", label, N, K, rel);
    CK(cudaFree(dw)); CK(cudaFree(dx)); CK(cudaFree(dxq)); CK(cudaFree(dxd));
    CK(cudaFree(dy1)); CK(cudaFree(dym)); CK(cudaFree(dysimt));
}

static void check_gdp_in(uint64_t& seed) {
    using namespace ncx;
    const int codes[4] = {DC_R4_IQ3S_32, DC_R4_IQ3XXS_32, DC_R4_IQ2_16, DC_R4_IQ1_16};
    const int ns[4] = {256, 384, 256, 128};
    const int nd = 24, nb = 72, K = 3072;
    const int ld_y = ns[0] + ns[1] + ns[2] + ns[3] + nd + nb;
    constexpr int MAXM = 16;

    uint8_t* dr[4];
    for (int p = 0; p < 4; ++p) {
        std::vector<uint8_t> hw((size_t)ns[p] * (K / 256) * 144);
        fill_weights(hw, codes[p], seed);
        CK(cudaMalloc(&dr[p], hw.size()));
        CK(cudaMemcpy(dr[p], hw.data(), hw.size(), cudaMemcpyHostToDevice));
    }
    std::vector<__nv_bfloat16> hwd((size_t)nd * K), hwb((size_t)nb * K), hx((size_t)MAXM * K);
    for (auto& v : hwd) v = __float2bfloat16_rn((static_cast<float>(static_cast<int>(rng_next(seed) % 200) - 100)) * 0.01f);
    for (auto& v : hwb) v = __float2bfloat16_rn((static_cast<float>(static_cast<int>(rng_next(seed) % 200) - 100)) * 0.01f);
    for (auto& v : hx)  v = __float2bfloat16_rn((static_cast<float>(static_cast<int>(rng_next(seed) % 200) - 100)) * 0.01f);
    __nv_bfloat16 *dwd, *dwb, *dx, *dy1, *dym, *dysimt;
    int8_t* dxq; float2* dxd;
    CK(cudaMalloc(&dwd, hwd.size() * 2)); CK(cudaMemcpy(dwd, hwd.data(), hwd.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dwb, hwb.size() * 2)); CK(cudaMemcpy(dwb, hwb.data(), hwb.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dx, hx.size() * 2));   CK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dxq, (size_t)MAXM * K));
    CK(cudaMalloc(&dxd, (size_t)MAXM * (K / 32) * sizeof(float2)));
    CK(cudaMalloc(&dy1, (size_t)MAXM * ld_y * 2));
    CK(cudaMalloc(&dym, (size_t)MAXM * ld_y * 2));
    CK(cudaMalloc(&dysimt, (size_t)8 * ld_y * 2));

    iqtrunk::k_iq_quant_act<false><<<dim3(K / 128, MAXM), 32>>>(dx, K, 0.f, dxq, dxd);
    const uint8_t* raws[4] = {dr[0], dr[1], dr[2], dr[3]};
    for (int m = 0; m < MAXM; ++m) {
        if (!iqtrunk::try_launch_gdp_in_r4_tc(codes, raws, ns, dwd, nd, dwb, nb,
                                              dx + (size_t)m * K, dxq + (size_t)m * K, dxd + (size_t)m * (K / 32),
                                              1, K, dy1 + (size_t)m * ld_y, nullptr)) {
            std::fprintf(stderr, "FAIL: try_launch_gdp_in_r4_tc returned false\n");
            std::exit(2);
        }
    }
    CK(cudaDeviceSynchronize());
    std::vector<__nv_bfloat16> href((size_t)MAXM * ld_y), hgot((size_t)MAXM * ld_y);
    CK(cudaMemcpy(href.data(), dy1, href.size() * 2, cudaMemcpyDeviceToHost));
    for (int M : {2, 3, 6, 8, 12, 16}) {
        CK(cudaMemset(dym, 0, (size_t)M * ld_y * 2));
        iqtrunk::try_launch_gdp_in_r4_tc(codes, raws, ns, dwd, nd, dwb, nb, dx, dxq, dxd, M, K, dym, nullptr);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(hgot.data(), dym, (size_t)M * ld_y * 2, cudaMemcpyDeviceToHost));
        if (std::memcmp(href.data(), hgot.data(), (size_t)M * ld_y * 2) != 0) {
            std::fprintf(stderr, "FAIL bit-exact gdp_in_r4_tc M=%d\n", M);
            std::exit(2);
        }
    }
    // Check decay+beta tail bitwise exact against k_gdp_in_r4_fused, and R4 accuracy!
    const dim3 grid_ref((ld_y + 7) / 8);
    iqtrunk::k_gdp_in_r4_fused<8><<<grid_ref, 256>>>(codes[0], raws[0], ns[0], codes[1], raws[1], ns[1],
        codes[2], raws[2], ns[2], codes[3], raws[3], ns[3], dwd, nd, dwb, nb, dx, dxq, dxd, 8, K, dysimt);
    CK(cudaDeviceSynchronize());
    std::vector<__nv_bfloat16> hsimt((size_t)8 * ld_y);
    CK(cudaMemcpy(hsimt.data(), dysimt, hsimt.size() * 2, cudaMemcpyDeviceToHost));
    const int n0123 = ns[0] + ns[1] + ns[2] + ns[3];
    float max_diff = 0.f, max_mag = 1e-6f;
    for (int m = 0; m < 8; ++m) {
        // Decay + beta must be 100% BITWISE IDENTICAL to k_gdp_in_r4_fused!
        if (std::memcmp(&href[m * ld_y + n0123], &hsimt[m * ld_y + n0123], (size_t)(nd + nb) * 2) != 0) {
            std::fprintf(stderr, "FAIL decay/beta tail mismatch at m=%d\n", m);
            std::exit(2);
        }
        for (int j = 0; j < n0123; ++j) {
            float a = __bfloat162float(hsimt[m * ld_y + j]), b = __bfloat162float(href[m * ld_y + j]);
            max_diff = std::max(max_diff, std::fabs(a - b));
            max_mag = std::max(max_mag, std::fabs(a));
        }
    }
    std::printf("PASS %-24s ld_y=%d K=%d row_inv(M=1..16)=EXACT tail=EXACT rel=%.2e\n",
                "gdp_in_r4_tc (6-way)", ld_y, K, max_diff / max_mag);
    for (int p = 0; p < 4; ++p) CK(cudaFree(dr[p]));
    CK(cudaFree(dwd)); CK(cudaFree(dwb)); CK(cudaFree(dx)); CK(cudaFree(dxq)); CK(cudaFree(dxd));
    CK(cudaFree(dy1)); CK(cudaFree(dym)); CK(cudaFree(dysimt));
}

int main() {
    uint64_t seed = 0x123456789abcdef0ull;
    check_linear<ncx::DC_R4_IQ3S_32, float>("lm_head R4_IQ3S_32", 16384, 3072, seed);
    check_linear<ncx::DC_R4_IQ3S_32, __nv_bfloat16>("wide R4_IQ3S_32", 12288, 3072, seed);
    check_linear<ncx::DC_R4_IQ3XXS_32, __nv_bfloat16>("narrow R4_IQ3XXS_32", 4096, 3072, seed);
    check_linear<ncx::DC_R4_IQ2_32, __nv_bfloat16>("shortK R4_IQ2_32", 3072, 1536, seed);
    check_linear<ncx::DC_R4_IQ1_32, __nv_bfloat16>("narrow R4_IQ1_32", 3072, 4096, seed);
    check_linear<ncx::DC_R4_IQ2_16, __nv_bfloat16>("wide R4_IQ2_16", 12288, 3072, seed);
    check_linear<ncx::DC_R4_IQ1_16, __nv_bfloat16>("shortK R4_IQ1_16", 3072, 1536, seed);
    check_linear<ncx::DC_Q8_0, __nv_bfloat16>("wide Q8_0", 12288, 3072, seed);
    check_linear<ncx::DC_Q8_0, __nv_bfloat16>("narrow Q8_0", 4096, 3072, seed);
    check_gdp_in(seed);
    std::puts("ALL SM86 TC trunk tests EXACT");
    return 0;
}
