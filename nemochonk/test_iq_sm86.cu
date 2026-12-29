// Bit-exact verification of SM86 specialized IQ expert & R4 trunk kernels against Strata reference kernels.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "nc_pdl.cuh"
#include "ncx_codec.cuh"
#include "ncx_iq_codec.cuh"

namespace ncx {

struct ExpDesc {
    const uint8_t* base;
    uint32_t w2off;
    uint8_t c1, c2;
    uint16_t flags;
};

struct ExpertScratch {
    float* zp = nullptr;
    float* zh = nullptr;
    float* h = nullptr;
    float* a = nullptr;
    const __nv_bfloat16* z = nullptr;
    float* y = nullptr;
    int8_t* aq = nullptr;
    float* as = nullptr;
};

struct GroupedScratch {
    int* order = nullptr;
    int* wl = nullptr;
    int* ng = nullptr;
    int cap = 0, cap2 = 0;
};

static void (*g_probe)(const char*) = nullptr;
static int g_expert_mode = 0;
static int g_cur_T = 0;
static int g_w2p = 2;
static GroupedScratch g_gs[16];

__device__ __forceinline__ float act_relu2(float x, float clamp_scale) {
    const float c = clamp_scale * tanhf(x / clamp_scale);
    const float r = c > 0.f ? c : 0.f;
    return __fmul_rn(r, r);
}

template <typename OutT> __device__ __forceinline__ OutT cvt_out(float v);
template <> __device__ __forceinline__ float cvt_out<float>(float v) { return v; }
template <> __device__ __forceinline__ __nv_bfloat16 cvt_out<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }

template <int G>
__global__ void k_group_pairs_t(const ExpDesc*, const int*, const int*, int, int*, int*, int*, int*, int*) {}

}  // namespace ncx

// Minimal stubs expected by ncx_iq_experts.cuh / ncx_iq_trunk.cuh (ncpdl::g_on comes from nc_pdl.cuh)
namespace ncx {
#include "ncx_iq_experts.cuh"
#include "ncx_iq_trunk.cuh"

// (a) iq_tc16_row_smem vs iq_tc16_row (including DC_IQ1_M uint2 load)
template <int CODE>
__global__ void k_test_tc16_smem(const uint8_t* __restrict__ raw, int n_blocks, int* __restrict__ errs) {
    __shared__ __align__(16) IqLutSmem<CODE> lut;
    lut.load(threadIdx.x);
    __syncthreads();
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tig = lane & 3;
    constexpr int SBB = iqexp::iq_sbb_ct<CODE>();
    for (int b = warp; b < n_blocks; b += 8) {
        const uint8_t* sb = raw + (size_t)b * SBB;
        for (int ib = 0; ib < 8; ++ib) {
            uint32_t rlo, rhi, glo, ghi;
            float rd, gd;
            int rslo, rshi, gslo, gshi;
            iqexp::iq_tc16_row<CODE>(sb, ib, tig, rlo, rhi, rd, rslo, rshi);
            iqexp::iq_tc16_row_smem<CODE>(sb, ib, tig, lut, glo, ghi, gd, gslo, gshi);
            if (rlo != glo || rhi != ghi || __float_as_uint(rd) != __float_as_uint(gd) ||
                rslo != gslo || rshi != gshi) {
                atomicAdd(errs, 1);
            }
        }
    }
}

}  // namespace ncx

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); std::exit(1); } } while (0)

static uint64_t rng_next(uint64_t& s) {
    s ^= s << 13; s ^= s >> 7; s ^= s << 17;
    return s;
}

static void fill_rand_bytes(std::vector<uint8_t>& buf, uint64_t& s) {
    for (auto& b : buf) b = static_cast<uint8_t>(rng_next(s) & 0xFFu);
}

// Keep FP16 scales finite (avoid NaN/Inf).
static void sanitize_fp16_scales(std::vector<uint8_t>& buf, int sbb, int code, uint64_t& s) {
    const size_t n = buf.size() / (size_t)sbb;
    auto put_h = [&](size_t off) {
        uint16_t exp = static_cast<uint16_t>(10u + (rng_next(s) % 8u));  // ~2^-5 .. 2^2
        uint16_t mant = static_cast<uint16_t>(rng_next(s) & 0x3FFu);
        uint16_t sgn = static_cast<uint16_t>((rng_next(s) & 1u) << 15);
        uint16_t h = static_cast<uint16_t>(sgn | (exp << 10) | mant);
        std::memcpy(buf.data() + off, &h, 2);
    };
    for (size_t i = 0; i < n; ++i) {
        size_t o = i * (size_t)sbb;
        if (code == ncx::DC_IQ1_M) {
            // 4-bit nibbles of d sit in high nibble of s0..s3 at offsets 48, 50, 52, 54
            uint16_t exp = static_cast<uint16_t>(10u + (rng_next(s) % 8u));
            uint16_t mant = static_cast<uint16_t>(rng_next(s) & 0x3FFu);
            uint16_t h = static_cast<uint16_t>((exp << 10) | mant);
            for (int k = 0; k < 4; ++k) {
                uint16_t w;
                std::memcpy(&w, buf.data() + o + 48 + k * 2, 2);
                w = static_cast<uint16_t>((w & 0x0FFFu) | (((h >> (4 * k)) & 0xFu) << 12));
                std::memcpy(buf.data() + o + 48 + k * 2, &w, 2);
            }
        } else if (code >= ncx::DC_R4_IQ3S_32 && code <= ncx::DC_R4_IQ1_16) {
            float d = (static_cast<float>(static_cast<int>(rng_next(s) % 200) - 100)) * 0.005f;
            std::memcpy(buf.data() + o, &d, 4);
            for (int j = 0; j < 8; ++j) {
                if (code == ncx::DC_R4_IQ2_32 || code == ncx::DC_R4_IQ1_32 || code == ncx::DC_R4_IQ3S_32 || code == ncx::DC_R4_IQ3XXS_32)
                    buf[o + 4 + j] = static_cast<uint8_t>(1u + 2u * (rng_next(s) % 16u));
            }
        } else {
            put_h(o);
        }
    }
}

static void check_exact(const char* label, const void* a, const void* b, size_t nbytes) {
    if (std::memcmp(a, b, nbytes) != 0) {
        const auto* pa = static_cast<const uint8_t*>(a);
        const auto* pb = static_cast<const uint8_t*>(b);
        for (size_t i = 0; i < nbytes; ++i) {
            if (pa[i] != pb[i]) {
                std::fprintf(stderr, "FAIL %s at byte %zu: ref=0x%02x got=0x%02x\n", label, i, pa[i], pb[i]);
                std::exit(2);
            }
        }
    }
}

template <int CODE>
static void test_code_experts(const char* name, uint64_t& seed) {
    using namespace ncx;
    constexpr int SBB = iqexp::iq_sbb_ct<CODE>();
    const int n_blocks_dec = 64;
    std::vector<uint8_t> h_dec((size_t)n_blocks_dec * SBB);
    fill_rand_bytes(h_dec, seed);
    sanitize_fp16_scales(h_dec, SBB, CODE, seed);
    uint8_t* d_dec = nullptr;
    int* d_errs = nullptr;
    CK(cudaMalloc(&d_dec, h_dec.size()));
    CK(cudaMalloc(&d_errs, 4));
    CK(cudaMemcpy(d_dec, h_dec.data(), h_dec.size(), cudaMemcpyHostToDevice));
    CK(cudaMemset(d_errs, 0, 4));
    if constexpr (CODE == DC_IQ1_M || CODE == DC_IQ2_XS || CODE == DC_IQ2_S) {
        int errs = 0;
        CK(cudaMemset(d_errs, 0, 4));
        k_test_tc16_smem<CODE><<<1, 256>>>(d_dec, n_blocks_dec, d_errs);
        CK(cudaMemcpy(&errs, d_errs, 4, cudaMemcpyDeviceToHost));
        assert(errs == 0);
    }
    CK(cudaFree(d_dec));
    CK(cudaFree(d_errs));

    // Full expert W1 + W2 tests: 2 experts with [4096, 768] W1 and [768, 4096] W2
    const size_t w1_bytes = (((size_t)4096 * 3 * SBB) + 255u) & ~255u;
    const size_t w2_bytes = (((size_t)768 * 16 * SBB) + 255u) & ~255u;
    const size_t slab = w1_bytes + w2_bytes;
    std::vector<uint8_t> h_exp(slab * 2);
    fill_rand_bytes(h_exp, seed);
    sanitize_fp16_scales(h_exp, SBB, CODE, seed);
    uint8_t* d_exp = nullptr;
    CK(cudaMalloc(&d_exp, h_exp.size()));
    CK(cudaMemcpy(d_exp, h_exp.data(), h_exp.size(), cudaMemcpyHostToDevice));

    ExpDesc h_tab[2] = {
        {d_exp,        (uint32_t)w1_bytes, (uint8_t)CODE, (uint8_t)CODE, 0},
        {d_exp + slab, (uint32_t)w1_bytes, (uint8_t)CODE, (uint8_t)CODE, 0},
    };
    ExpDesc* d_tab = nullptr;
    CK(cudaMalloc(&d_tab, sizeof(h_tab)));
    CK(cudaMemcpy(d_tab, h_tab, sizeof(h_tab), cudaMemcpyHostToDevice));

    // T = 8 tokens, deliberately including negative/zero values to trigger ReLU^2 zero-block skipping
    const int T = 8, K10 = 1, np = 8;
    std::vector<__nv_bfloat16> h_z((size_t)T * 768);
    for (int t = 0; t < T; ++t) {
        for (int c = 0; c < 768; ++c) {
            float v = (t == 3) ? -1.0f : (static_cast<float>(static_cast<int>(rng_next(seed) % 200) - 100) * 0.01f);
            h_z[(size_t)t * 768 + c] = __float2bfloat16_rn(v);
        }
    }
    __nv_bfloat16* d_z = nullptr;
    int8_t* d_zq = nullptr;
    float2* d_zd = nullptr;
    int8_t *d_aq_ref = nullptr, *d_aq_got = nullptr;
    float *d_y_ref = nullptr, *d_y_got = nullptr;
    int* d_ids = nullptr;
    CK(cudaMalloc(&d_z, h_z.size() * 2));
    CK(cudaMemcpy(d_z, h_z.data(), h_z.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_zq, (size_t)T * 768));
    CK(cudaMalloc(&d_zd, (size_t)T * 24 * sizeof(float2)));
    CK(cudaMalloc(&d_aq_ref, (size_t)np * 8192));
    CK(cudaMalloc(&d_aq_got, (size_t)np * 8192));
    CK(cudaMalloc(&d_y_ref, (size_t)np * 768 * 4));
    CK(cudaMalloc(&d_y_got, (size_t)np * 768 * 4));
    CK(cudaMalloc(&d_ids, (size_t)np * 4));
    CK(cudaMemset(d_aq_ref, 0, (size_t)np * 8192));
    CK(cudaMemset(d_aq_got, 0, (size_t)np * 8192));
    CK(cudaMemset(d_y_ref, 0, (size_t)np * 768 * 4));
    CK(cudaMemset(d_y_got, 0, (size_t)np * 768 * 4));

    // Reference: single-pair k_iq_w1_single + k_iq_w2_single<2>
    const int h_ids[8] = {0, 0, 0, 0, 1, 1, 1, 1};
    CK(cudaMemcpy(d_ids, h_ids, sizeof(h_ids), cudaMemcpyHostToDevice));
    const float cs = 16.0f;
    iqexp::k_iq_w1_single<<<dim3(4096 / 64, np), 256>>>(d_tab, d_ids, nullptr, d_z, K10, cs, d_aq_ref);
    iqexp::k_iq_w2_single<2><<<dim3(768 / 16, np), 256>>>(d_tab, d_ids, nullptr, d_aq_ref, d_y_ref);

    // (c1) Specialized single-pair k_iq_w1_spec<CODE> + k_iq_w2_spec<CODE, 2>
    std::vector<uint8_t> aq_r((size_t)np * 8192), aq_g((size_t)np * 8192);
    std::vector<float> y_r((size_t)np * 768), y_g((size_t)np * 768);
    CK(cudaMemcpy(aq_r.data(), d_aq_ref, aq_r.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(y_r.data(), d_y_ref, y_r.size() * 4, cudaMemcpyDeviceToHost));

    iqexp::k_iq_zq<<<T, 192>>>(d_z, d_zq, d_zd);

    CK(cudaMemset(d_aq_got, 0, (size_t)np * 8192));
    CK(cudaMemset(d_y_got, 0, (size_t)np * 768 * 4));
    iqexp::k_iq_w1_spec<CODE><<<dim3(4096 / 64, np), 256>>>(d_tab, d_ids, nullptr, d_zq, d_zd, K10, cs, d_aq_got);
    iqexp::k_iq_w2_spec<CODE, 2><<<dim3(768 / 16, np), 256>>>(d_tab, d_ids, nullptr, d_aq_got, d_y_got);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(aq_g.data(), d_aq_got, aq_g.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(y_g.data(), d_y_got, y_g.size() * 4, cudaMemcpyDeviceToHost));
    for (int p = 0; p < np; ++p) check_exact(name, aq_r.data() + p * 8192, aq_g.data() + p * 8192, 5120);
    check_exact(name, y_r.data(), y_g.data(), y_r.size() * 4);

    // (c2) Deduplicated verify k_iq_w1_dedup_spec<CODE> + k_iq_w2_dedup_spec<CODE, 2> for cnt=1,2,3,4
    int *d_it_exp = nullptr, *d_it_cnt = nullptr, *d_it_p = nullptr, *d_nit = nullptr;
    CK(cudaMalloc(&d_it_exp, 16 * 4));
    CK(cudaMalloc(&d_it_cnt, 16 * 4));
    CK(cudaMalloc(&d_it_p, 16 * 16));
    CK(cudaMalloc(&d_nit, 4));
    for (int cnt = 1; cnt <= 4; ++cnt) {
        const int n_it = 1;
        const int it_exp[1] = {0};
        const int it_cnt[1] = {cnt};
        const int it_p[4] = {0, 1, 2, 3};
        CK(cudaMemcpy(d_it_exp, it_exp, 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_it_cnt, it_cnt, 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_it_p, it_p, 16, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_nit, &n_it, 4, cudaMemcpyHostToDevice));
        CK(cudaMemset(d_aq_got, 0, (size_t)np * 8192));
        CK(cudaMemset(d_y_got, 0, (size_t)np * 768 * 4));
        iqexp::k_iq_w1_dedup_spec<CODE><<<dim3(4096 / 64, 1), 256>>>(d_tab, d_it_exp, d_it_cnt, d_it_p, d_nit, d_zq, d_zd, K10, cs, d_aq_got);
        iqexp::k_iq_w2_dedup_spec<CODE, 2><<<dim3(768 / 16, 1), 256>>>(d_tab, d_it_exp, d_it_cnt, d_it_p, d_nit, d_aq_got, d_y_got);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(aq_g.data(), d_aq_got, aq_g.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(y_g.data(), d_y_got, y_g.size() * 4, cudaMemcpyDeviceToHost));
        for (int p = 0; p < cnt; ++p) {
            check_exact(name, aq_r.data() + p * 8192, aq_g.data() + p * 8192, 5120);
            check_exact(name, y_r.data() + p * 768, y_g.data() + p * 768, 768 * 4);
        }
    }
    CK(cudaFree(d_it_exp)); CK(cudaFree(d_it_cnt)); CK(cudaFree(d_it_p)); CK(cudaFree(d_nit));

    // (d) Grouped INT8 TC prefill k_iq_tc_w1_spec<CODE, 4> + k_iq_tc_w2_spec<CODE, 4> vs k_iq_tc_w1<4> + k_iq_tc_w2<4> (64 tokens)
    const int TT = 64;
    std::vector<__nv_bfloat16> h_zt((size_t)TT * 768);
    for (size_t i = 0; i < h_zt.size(); ++i)
        h_zt[i] = __float2bfloat16_rn(static_cast<float>(static_cast<int>(rng_next(seed) % 200) - 100) * 0.01f);
    std::vector<int> h_order(TT), h_wl_e = {0, 1, 0}, h_wl_s = {0, 32, 48}, h_wl_c = {32, 16, 16};
    for (int i = 0; i < TT; ++i) h_order[i] = i;
    __nv_bfloat16* d_zt = nullptr;
    int8_t *d_zqt = nullptr, *d_aqtr = nullptr, *d_aqtg = nullptr;
    float2* d_zdt = nullptr;
    float *d_ytr = nullptr, *d_ytg = nullptr;
    int *d_ord = nullptr, *d_wle = nullptr, *d_wls = nullptr, *d_wlc = nullptr, *d_ng = nullptr;
    CK(cudaMalloc(&d_zt, h_zt.size() * 2));
    CK(cudaMemcpy(d_zt, h_zt.data(), h_zt.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_zqt, (size_t)TT * 768));
    CK(cudaMalloc(&d_zdt, (size_t)TT * 24 * sizeof(float2)));
    CK(cudaMalloc(&d_aqtr, (size_t)TT * 8192));
    CK(cudaMalloc(&d_aqtg, (size_t)TT * 8192));
    CK(cudaMalloc(&d_ytr, (size_t)TT * 768 * 4));
    CK(cudaMalloc(&d_ytg, (size_t)TT * 768 * 4));
    CK(cudaMalloc(&d_ord, (size_t)TT * 4));
    CK(cudaMalloc(&d_wle, 3 * 4)); CK(cudaMalloc(&d_wls, 3 * 4)); CK(cudaMalloc(&d_wlc, 3 * 4)); CK(cudaMalloc(&d_ng, 4));
    const int ng = 3;
    CK(cudaMemcpy(d_ord, h_order.data(), (size_t)TT * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_wle, h_wl_e.data(), 12, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_wls, h_wl_s.data(), 12, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_wlc, h_wl_c.data(), 12, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ng, &ng, 4, cudaMemcpyHostToDevice));
    CK(cudaMemset(d_aqtr, 0, (size_t)TT * 8192));
    CK(cudaMemset(d_aqtg, 0, (size_t)TT * 8192));
    CK(cudaMemset(d_ytr, 0, (size_t)TT * 768 * 4));
    CK(cudaMemset(d_ytg, 0, (size_t)TT * 768 * 4));

    const size_t sm1_r = (size_t)32 * iqexp::IQ_TC_XS1 + (size_t)32 * 24 * sizeof(float2);
    const size_t sm2_r = (size_t)32 * iqexp::IQ_TC_XS2 + (size_t)32 * 32 * sizeof(float2);
    const size_t sm1_s = (size_t)32 * iqexp::IQ_TC_XS1_S + (size_t)32 * 24 * sizeof(float2);
    const size_t sm2_s = (size_t)32 * iqexp::IQ_TC_XS2_S + (size_t)32 * 32 * sizeof(float2);
    CK(cudaFuncSetAttribute(iqexp::k_iq_tc_w1<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm1_r));
    CK(cudaFuncSetAttribute(iqexp::k_iq_tc_w2<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm2_r));
    iqexp::k_iq_zq<<<TT, 192>>>(d_zt, d_zqt, d_zdt);
    iqexp::k_iq_tc_w1<4><<<32 * 3, 256, sm1_r>>>(d_tab, d_ord, d_wle, d_wls, d_wlc, d_ng, d_zqt, d_zdt, 1, cs, d_aqtr);
    iqexp::k_iq_tc_w2<4><<<6 * 3, 256, sm2_r>>>(d_tab, d_ord, d_wle, d_wls, d_wlc, d_ng, d_aqtr, d_ytr);
    iqexp::launch_iq_tc_spec_w1<4>(CODE, 0, 3, sm1_s, d_tab, d_ord, d_wle, d_wls, d_wlc, d_ng, d_zqt, d_zdt, 1, cs, d_aqtg, 0);
    iqexp::launch_iq_tc_spec_w2<4>(CODE, 0, 3, sm2_s, d_tab, d_ord, d_wle, d_wls, d_wlc, d_ng, d_aqtg, d_ytg, 0);
    CK(cudaDeviceSynchronize());

    std::vector<uint8_t> aqtr((size_t)TT * 8192), aqtg((size_t)TT * 8192);
    std::vector<float> ytr((size_t)TT * 768), ytg((size_t)TT * 768);
    CK(cudaMemcpy(aqtr.data(), d_aqtr, aqtr.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(aqtg.data(), d_aqtg, aqtg.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ytr.data(), d_ytr, ytr.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ytg.data(), d_ytg, ytg.size() * 4, cudaMemcpyDeviceToHost));
    for (int p = 0; p < TT; ++p) check_exact(name, aqtr.data() + p * 8192, aqtg.data() + p * 8192, 5120);
    check_exact(name, ytr.data(), ytg.data(), ytr.size() * 4);

    CK(cudaFree(d_zt)); CK(cudaFree(d_zqt)); CK(cudaFree(d_zdt));
    CK(cudaFree(d_aqtr)); CK(cudaFree(d_aqtg)); CK(cudaFree(d_ytr)); CK(cudaFree(d_ytg));
    CK(cudaFree(d_ord)); CK(cudaFree(d_wle)); CK(cudaFree(d_wls)); CK(cudaFree(d_wlc)); CK(cudaFree(d_ng));
    CK(cudaFree(d_exp)); CK(cudaFree(d_tab)); CK(cudaFree(d_z)); CK(cudaFree(d_zq)); CK(cudaFree(d_zd));
    CK(cudaFree(d_aq_ref)); CK(cudaFree(d_aq_got)); CK(cudaFree(d_y_ref)); CK(cudaFree(d_y_got)); CK(cudaFree(d_ids));
    std::printf("  %-10s tc16/w1/w2/dedup(1..4)/tc(64) EXACT\n", name);
}

static void test_r4_gdp6(uint64_t& seed) {
    using namespace ncx;
    const int codes[6] = {DC_R4_IQ3S_32, DC_R4_IQ3XXS_32, DC_R4_IQ2_32, DC_R4_IQ1_32, DC_R4_IQ2_16, DC_R4_IQ1_16};
    const int K = 1024, n0 = 16, n1 = 16, n2 = 16, n3 = 16, nd = 8, nb = 8;
    const int ld_y = n0 + n1 + n2 + n3 + nd + nb;
    std::vector<uint8_t> h_w(16 * (K / 256) * 144);
    std::vector<__nv_bfloat16> h_wd(nd * K), h_wb(nb * K), h_x(5 * K);
    for (auto& v : h_wd) v = __float2bfloat16_rn((static_cast<int>(rng_next(seed) % 200) - 100) * 0.005f);
    for (auto& v : h_wb) v = __float2bfloat16_rn((static_cast<int>(rng_next(seed) % 200) - 100) * 0.005f);
    for (auto& v : h_x)  v = __float2bfloat16_rn((static_cast<int>(rng_next(seed) % 200) - 100) * 0.01f);
    uint8_t* d_w = nullptr;
    __nv_bfloat16 *d_wd = nullptr, *d_wb = nullptr, *d_x = nullptr, *d_yr = nullptr, *d_yg = nullptr;
    int8_t* d_xq = nullptr;
    float2* d_xd = nullptr;
    CK(cudaMalloc(&d_w, h_w.size()));
    CK(cudaMalloc(&d_wd, h_wd.size() * 2));
    CK(cudaMalloc(&d_wb, h_wb.size() * 2));
    CK(cudaMalloc(&d_x, h_x.size() * 2));
    CK(cudaMalloc(&d_yr, (size_t)5 * ld_y * 2));
    CK(cudaMalloc(&d_yg, (size_t)5 * ld_y * 2));
    CK(cudaMalloc(&d_xq, (size_t)5 * K));
    CK(cudaMalloc(&d_xd, (size_t)5 * (K / 32) * sizeof(float2)));
    CK(cudaMemcpy(d_wd, h_wd.data(), h_wd.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_wb, h_wb.data(), h_wb.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));

    for (int ci = 0; ci < 6; ++ci) {
        const int c0 = codes[ci], c1 = codes[(ci + 1) % 6], c2 = codes[(ci + 2) % 6], c3 = codes[(ci + 3) % 6];
        fill_rand_bytes(h_w, seed);
        sanitize_fp16_scales(h_w, 144, c0, seed);
        CK(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));
        std::vector<__nv_bfloat16> yr((size_t)5 * ld_y), yg((size_t)5 * ld_y);
        for (int M = 1; M <= 5; ++M) {
            iqtrunk::k_iq_quant_act<false><<<dim3(K / 128, M), 32>>>(d_x, K, 0.0f, d_xq, d_xd);
            const dim3 grid((ld_y + 7) / 8);
            if (M == 1) {
                iqtrunk::k_gdp_in_iq6_fused<1><<<grid, 256>>>(c0, d_w, n0, c1, d_w, n1, c2, d_w, n2, c3, d_w, n3, d_wd, nd, d_wb, nb, d_x, d_xq, d_xd, M, K, d_yr);
                iqtrunk::k_gdp_in_r4_fused<1><<<grid, 256>>>(c0, d_w, n0, c1, d_w, n1, c2, d_w, n2, c3, d_w, n3, d_wd, nd, d_wb, nb, d_x, d_xq, d_xd, M, K, d_yg);
            } else if (M == 2) {
                iqtrunk::k_gdp_in_iq6_fused<2><<<grid, 256>>>(c0, d_w, n0, c1, d_w, n1, c2, d_w, n2, c3, d_w, n3, d_wd, nd, d_wb, nb, d_x, d_xq, d_xd, M, K, d_yr);
                iqtrunk::k_gdp_in_r4_fused<2><<<grid, 256>>>(c0, d_w, n0, c1, d_w, n1, c2, d_w, n2, c3, d_w, n3, d_wd, nd, d_wb, nb, d_x, d_xq, d_xd, M, K, d_yg);
            } else if (M == 3) {
                iqtrunk::k_gdp_in_iq6_fused<3><<<grid, 256>>>(c0, d_w, n0, c1, d_w, n1, c2, d_w, n2, c3, d_w, n3, d_wd, nd, d_wb, nb, d_x, d_xq, d_xd, M, K, d_yr);
                iqtrunk::k_gdp_in_r4_fused<3><<<grid, 256>>>(c0, d_w, n0, c1, d_w, n1, c2, d_w, n2, c3, d_w, n3, d_wd, nd, d_wb, nb, d_x, d_xq, d_xd, M, K, d_yg);
            } else if (M == 4) {
                iqtrunk::k_gdp_in_iq6_fused<4><<<grid, 256>>>(c0, d_w, n0, c1, d_w, n1, c2, d_w, n2, c3, d_w, n3, d_wd, nd, d_wb, nb, d_x, d_xq, d_xd, M, K, d_yr);
                iqtrunk::k_gdp_in_r4_fused<4><<<grid, 256>>>(c0, d_w, n0, c1, d_w, n1, c2, d_w, n2, c3, d_w, n3, d_wd, nd, d_wb, nb, d_x, d_xq, d_xd, M, K, d_yg);
            } else {
                iqtrunk::k_gdp_in_iq6_fused<5><<<grid, 256>>>(c0, d_w, n0, c1, d_w, n1, c2, d_w, n2, c3, d_w, n3, d_wd, nd, d_wb, nb, d_x, d_xq, d_xd, M, K, d_yr);
                iqtrunk::k_gdp_in_r4_fused<5><<<grid, 256>>>(c0, d_w, n0, c1, d_w, n1, c2, d_w, n2, c3, d_w, n3, d_wd, nd, d_wb, nb, d_x, d_xq, d_xd, M, K, d_yg);
            }
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(yr.data(), d_yr, (size_t)M * ld_y * 2, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(yg.data(), d_yg, (size_t)M * ld_y * 2, cudaMemcpyDeviceToHost));
            check_exact("r4_gdp6", yr.data(), yg.data(), (size_t)M * ld_y * 2);
        }
    }
    CK(cudaFree(d_w)); CK(cudaFree(d_wd)); CK(cudaFree(d_wb)); CK(cudaFree(d_x));
    CK(cudaFree(d_yr)); CK(cudaFree(d_yg)); CK(cudaFree(d_xq)); CK(cudaFree(d_xd));
    std::printf("  R4 GDP6    M=1..5 (all 6 codes) EXACT\n");
}

int main() {
    uint64_t seed = 0x51a7a5e862026ull;
    test_code_experts<ncx::DC_IQ2_XXS>("IQ2_XXS", seed);
    test_code_experts<ncx::DC_IQ2_XS>("IQ2_XS", seed);
    test_code_experts<ncx::DC_IQ2_S>("IQ2_S", seed);
    test_code_experts<ncx::DC_IQ1_M>("IQ1_M", seed);
    test_code_experts<ncx::DC_IQ1_S>("IQ1_S", seed);
    test_code_experts<ncx::DC_IQ3_XXS>("IQ3_XXS", seed);
    test_r4_gdp6(seed);
    std::puts("SM86 IQ expert & R4 trunk tests PASS");
    return 0;
}
