// Verify Phase A packed kernels:
// 1. nc_bf16_linear / nc_bf16_linear_f32 SM86 BF16 TC row-invariance across M=1..16.
// 2. nc_packed_kv_append + nc_packed_mqa_attention bit-exactness vs serial nc_kv_cache_append + nc_mqa_attention
//    across 3 independent slots with distinct context lengths and multi-row windows, inside a CUDA graph.
#include "nc_kernels.cuh"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace strata::nemochonk;
using bf16 = __nv_bfloat16;

#define CK(x) do { auto e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "CUDA %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(1); } } while (0)

static std::mt19937 rng(4242);

template <typename T>
static T* make_dev(size_t n) {
    std::vector<T> h(n);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    for (auto& x : h) x = T(dist(rng));
    T* d = nullptr;
    CK(cudaMalloc(&d, n * sizeof(T)));
    CK(cudaMemcpy(d, h.data(), n * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

template <typename OutT>
static void test_bf16_tc_shape(int N, int K) {
    constexpr int MAXM = 16;
    auto* dA = make_dev<bf16>((size_t)MAXM * K);
    auto* dW = make_dev<bf16>((size_t)N * K);
    OutT* dC = nullptr;
    CK(cudaMalloc(&dC, (size_t)MAXM * N * sizeof(OutT)));
    std::vector<OutT> serial((size_t)MAXM * N), batch((size_t)MAXM * N);
    for (int m = 0; m < MAXM; ++m) {
        if constexpr (std::is_same_v<OutT, bf16>)
            nc_bf16_linear(nullptr, dA + (size_t)m * K, dW, dC, 1, N, K, nullptr);
        else
            nc_bf16_linear_f32(nullptr, dA + (size_t)m * K, dW, dC, 1, N, K, nullptr);
        CK(cudaMemcpy(serial.data() + (size_t)m * N, dC, (size_t)N * sizeof(OutT), cudaMemcpyDeviceToHost));
    }
    for (int M : {2, 3, 6, 8, 9, 12, 16}) {
        if constexpr (std::is_same_v<OutT, bf16>)
            nc_bf16_linear(nullptr, dA, dW, dC, M, N, K, nullptr);
        else
            nc_bf16_linear_f32(nullptr, dA, dW, dC, M, N, K, nullptr);
        CK(cudaMemcpy(batch.data(), dC, (size_t)M * N * sizeof(OutT), cudaMemcpyDeviceToHost));
        if (std::memcmp(batch.data(), serial.data(), (size_t)M * N * sizeof(OutT)) != 0) {
            std::fprintf(stderr, "BF16 TC row-invariance FAIL N=%d K=%d M=%d\n", N, K, M);
            std::exit(1);
        }
    }
    CK(cudaFree(dA)); CK(cudaFree(dW)); CK(cudaFree(dC));
}

static void test_packed_dsa_graph() {
    constexpr int SLOTS = 3, HEADS = 16, HD = 256, MAX_CTX = 256;
    constexpr int64_t STRIDE = (int64_t)MAX_CTX * HD;
    constexpr int64_t SLOT_STRIDE = 2 * STRIDE;
    constexpr int T = 8; // 3 + 3 + 2 rows across 3 slots
    const int starts[3] = {0, 3, 6}, counts[3] = {3, 3, 2}, pos0[3] = {41, 97, 15};

    auto* d_kv_ref = make_dev<bf16>(SLOTS * SLOT_STRIDE);
    bf16* d_kv_got = nullptr;
    CK(cudaMalloc(&d_kv_got, SLOTS * SLOT_STRIDE * sizeof(bf16)));
    CK(cudaMemcpy(d_kv_got, d_kv_ref, SLOTS * SLOT_STRIDE * sizeof(bf16), cudaMemcpyDeviceToDevice));

    auto* d_q = make_dev<bf16>((size_t)T * HEADS * HD);
    auto* d_k = make_dev<bf16>((size_t)T * HD);
    auto* d_v = make_dev<bf16>((size_t)T * HD);
    bf16 *d_o_ref = nullptr, *d_o_got = nullptr;
    float *d_sp_o = nullptr, *d_sp_ml = nullptr;
    CK(cudaMalloc(&d_o_ref, (size_t)T * HEADS * HD * sizeof(bf16)));
    CK(cudaMalloc(&d_o_got, (size_t)T * HEADS * HD * sizeof(bf16)));
    CK(cudaMalloc(&d_sp_o, (size_t)T * 32 * HEADS * HD * sizeof(float)));
    CK(cudaMalloc(&d_sp_ml, (size_t)T * 32 * HEADS * 2 * sizeof(float)));

    cudaStream_t st = nullptr;
    CK(cudaStreamCreate(&st));
    for (int s = 0; s < SLOTS; ++s) {
        bf16* kc = d_kv_ref + s * SLOT_STRIDE;
        bf16* vc = kc + STRIDE;
        nc_kv_cache_append(d_k + starts[s] * HD, d_v + starts[s] * HD, kc, vc, pos0[s], counts[s], HD, st, NcKvType::BF16);
        nc_mqa_attention(d_q + starts[s] * HEADS * HD, kc, vc, nullptr, MAX_CTX,
                         d_o_ref + starts[s] * HEADS * HD, d_sp_o, d_sp_ml,
                         pos0[s], counts[s], HEADS, HD, st, nullptr, NcKvType::BF16, true);
    }

    NcPackedDsa h_meta{};
    for (int s = 0; s < SLOTS; ++s)
        for (int k = 0; k < counts[s]; ++k) {
            h_meta.slot[starts[s] + k] = s;
            h_meta.pos[starts[s] + k] = pos0[s] + k;
        }
    NcPackedDsa* d_meta = nullptr;
    CK(cudaMalloc(&d_meta, sizeof(NcPackedDsa)));
    CK(cudaMemcpyAsync(d_meta, &h_meta, sizeof(NcPackedDsa), cudaMemcpyHostToDevice, st));

    // Capture packed KV append + packed MQA inside a CUDA graph and replay
    cudaGraph_t gr = nullptr;
    cudaGraphExec_t ge = nullptr;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    nc_packed_kv_append(d_k, d_v, d_kv_got, SLOT_STRIDE, STRIDE, d_meta, T, HD, st);
    nc_packed_mqa_attention(d_q, d_kv_got, SLOT_STRIDE, STRIDE, d_meta, d_o_got, d_sp_o, d_sp_ml, T, HEADS, HD, st);
    CK(cudaStreamEndCapture(st, &gr));
    CK(cudaGraphInstantiate(&ge, gr, 0));
    CK(cudaGraphDestroy(gr));
    CK(cudaGraphLaunch(ge, st));
    CK(cudaStreamSynchronize(st));

    std::vector<bf16> a((size_t)T * HEADS * HD), b((size_t)T * HEADS * HD);
    CK(cudaMemcpy(a.data(), d_o_ref, a.size() * sizeof(bf16), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(b.data(), d_o_got, b.size() * sizeof(bf16), cudaMemcpyDeviceToHost));
    if (std::memcmp(a.data(), b.data(), a.size() * sizeof(bf16)) != 0) {
        std::fprintf(stderr, "Packed DSA attention output mismatch!\n");
        std::exit(1);
    }
    std::vector<bf16> kva(SLOTS * SLOT_STRIDE), kvb(SLOTS * SLOT_STRIDE);
    CK(cudaMemcpy(kva.data(), d_kv_ref, kva.size() * sizeof(bf16), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(kvb.data(), d_kv_got, kvb.size() * sizeof(bf16), cudaMemcpyDeviceToHost));
    if (std::memcmp(kva.data(), kvb.data(), kva.size() * sizeof(bf16)) != 0) {
        std::fprintf(stderr, "Packed DSA KV cache mismatch!\n");
        std::exit(1);
    }
    CK(cudaGraphExecDestroy(ge));
    CK(cudaStreamDestroy(st));
    CK(cudaFree(d_meta)); CK(cudaFree(d_kv_ref)); CK(cudaFree(d_kv_got));
    CK(cudaFree(d_q)); CK(cudaFree(d_k)); CK(cudaFree(d_v));
    CK(cudaFree(d_o_ref)); CK(cudaFree(d_o_got)); CK(cudaFree(d_sp_o)); CK(cudaFree(d_sp_ml));
}

int main() {
    test_bf16_tc_shape<float>(512, 3072);
    test_bf16_tc_shape<bf16>(768, 3072);
    test_bf16_tc_shape<bf16>(3072, 768);
    test_bf16_tc_shape<bf16>(256, 3072);
    test_packed_dsa_graph();
    std::puts("Packed BF16 TC (M=1..16) and graphed multi-slot DSA attention EXACT");
    return 0;
}
