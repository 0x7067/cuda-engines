// Include the implementation to compare tuned dispatch against the serial
// kernels, without exposing test-only entry points in the inference API.
#include "../src/kernels.cu"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define CHECK(x) do { auto e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); std::exit(1); } } while (0)

template<class T> struct Buffer {
    T* p;
    explicit Buffer(size_t n) { CHECK(cudaMalloc(&p, n * sizeof(T))); }
    ~Buffer() { cudaFree(p); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    void put(const std::vector<T>& v) { CHECK(cudaMemcpy(p, v.data(), v.size()*sizeof(T), cudaMemcpyHostToDevice)); }
    std::vector<T> get(size_t n) {
        std::vector<T> v(n); CHECK(cudaMemcpy(v.data(), p, n*sizeof(T), cudaMemcpyDeviceToHost)); return v;
    }
};

static void compare(const char* label, Buffer<__nv_bfloat16>& a, Buffer<__nv_bfloat16>& b, size_t n) {
    auto av = a.get(n), bv = b.get(n);
    float err = 0;
    for (size_t i = 0; i < n; ++i) {
        float x = __bfloat162float(av[i]), y = __bfloat162float(bv[i]);
        if (!std::isfinite(x) || !std::isfinite(y) || std::fabs(x-y) > 0.0001f + 0.008f * std::fabs(y)) {
            fprintf(stderr, "%s mismatch [%zu]: %.8f vs %.8f\n", label, i, x, y); std::exit(1);
        }
        err = std::max(err, std::fabs(x-y));
    }
    printf("%s max_abs_diff=%.8f PASS\n", label, err);
}

static void test_argmax() {
    using namespace qwen4;
    for (int n : {1, 255, 8191, 8192, 8193, 248320}) {
        Buffer<__nv_bfloat16> d(n); Buffer<int32_t> out(1);
        cudaStream_t s; CHECK(cudaStreamCreate(&s));
        cudaGraph_t graph; cudaGraphExec_t exec;
        CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
        launch_argmax_bf16(d.p, n, out.p, s);
        CHECK(cudaStreamEndCapture(s, &graph));
        CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        for (int trial = 0; trial < 20; ++trial) {
            std::vector<__nv_bfloat16> v(n, __float2bfloat16(-2.0f));
            int expected = 0;
            if (trial % 4 == 0) {
                expected = (trial * 7919) % n;
                v[expected] = v[n-1] = __float2bfloat16(trial % 8 == 0 ? INFINITY : 4.0f); // cross-block ties
            } else if (trial % 4 == 1) {
                std::fill(v.begin(), v.end(), __float2bfloat16(NAN));
                expected = n - 1; v[expected] = __float2bfloat16(-3.0f);
            } else if (trial % 4 == 2) {
                std::fill(v.begin(), v.end(), __float2bfloat16(-INFINITY));
            } else {
                std::fill(v.begin(), v.end(), __float2bfloat16(NAN));
            }
            d.put(v);
            for (int repeat = 0; repeat < 5; ++repeat) {
                CHECK(cudaGraphLaunch(exec, s)); CHECK(cudaStreamSynchronize(s));
                int got = out.get(1)[0];
                if (got != expected) { fprintf(stderr, "argmax n=%d trial=%d: %d != %d\n", n, trial, got, expected); std::exit(1); }
            }
        }
        CHECK(cudaGraphExecDestroy(exec)); CHECK(cudaGraphDestroy(graph)); CHECK(cudaStreamDestroy(s));
    }
    puts("argmax ties/NaNs/infinities/graph replay PASS");
}

static void test_long_row(std::mt19937& rng) {
    using namespace qwen4;
    const int N = 259, K = 8192, M = 9;
    std::vector<__nv_bfloat16> x(M*K);
    for (auto& v : x) v = __float2bfloat16((int(rng()%2001)-1000)/1000.0f);
    std::vector<uint32_t> w(N*K/4); for (auto& v : w) v = rng();
    std::vector<uint16_t> scales(N*K/128, __half_as_ushort(__float2half(0.001f)));
    Buffer<__nv_bfloat16> dx(x.size()), tuned(M*N), ref(M*N);
    Buffer<uint32_t> dw(w.size()); Buffer<uint16_t> ds(scales.size());
    dx.put(x); dw.put(w); ds.put(scales);
    for (int m : {1, 2, 4, 8, 9}) {
        launch_w8a16_linear(dx.p, dw.p, ds.p, tuned.p, m, N, K, 0);
        w8a16_linear_kernel<4><<<dim3((N+3)/4, (m+3)/4),128>>>(dx.p, dw.p, ds.p, ref.p, m, N, K);
        CHECK(cudaDeviceSynchronize()); compare("W8 long-row vs warp reference", tuned, ref, m*N);
    }
}

static void test_router(std::mt19937& rng) {
    using namespace qwen4;
    const int H = 2048, E = 256, T = 8;
    std::vector<__nv_bfloat16> x(T*H); std::vector<uint16_t> w(E*H);
    for (auto& v : x) v = __float2bfloat16((int(rng()%2001)-1000)/1000.0f);
    for (auto& v : w) v = __bfloat16_as_ushort(__float2bfloat16((int(rng()%2001)-1000)/10000.0f));
    Buffer<__nv_bfloat16> dx(x.size()); Buffer<uint16_t> dw(w.size());
    Buffer<int32_t> ids(T*8), ref_ids(T*8);
    Buffer<float> weights(T*8), ref_weights(T*8), scratch(T*E);
    dx.put(x); dw.put(w);
    for (bool tied : {false, true}) {
        if (tied) { std::fill(w.begin(), w.end(), 0); dw.put(w); }
        for (int e : {16, 256}) for (int t : {1, 4, 8}) {
            launch_moe_router_topk8(dx.p, dw.p, ids.p, weights.p, t, H, e, 8, 0, scratch.p);
            launch_moe_router_topk8(dx.p, dw.p, ref_ids.p, ref_weights.p, t, H, e, 8, 0);
            CHECK(cudaDeviceSynchronize());
            if (ids.get(t*8) != ref_ids.get(t*8) || weights.get(t*8) != ref_weights.get(t*8)) {
                fprintf(stderr, "multi-SM router not bit-exact: E=%d T=%d tied=%d\n",e,t,tied); std::exit(1);
            }
            if (tied) {
                auto i = ids.get(t*8); auto p = weights.get(t*8);
                for (int k=0;k<t*8;++k) if (i[k] != k%8 || p[k] != 0.125f) std::exit(1);
            }
        }
    }
    puts("multi-SM router vs fused reference, including ties: BIT-EXACT PASS");
}

template<int MODE> static void test_attention(std::mt19937& rng) {
    using namespace qwen4;
    const int T = 8, S = 2051, L = 2112, H = 16*256;
    std::vector<__nv_bfloat16> q(T*H), gate(T*H), kv(L*512);
    for (auto& v : q) v = __float2bfloat16((int(rng()%2001)-1000)/1000.0f);
    for (auto& v : gate) v = __float2bfloat16((int(rng()%2001)-1000)/1000.0f);
    for (auto& v : kv) v = __float2bfloat16((int(rng()%2001)-1000)/1000.0f);
    std::vector<uint8_t> codes(L*512); for (auto& v : codes) v = rng();
    std::vector<uint16_t> scales(L*2, __half_as_ushort(__float2half(0.007f)));
    std::vector<int32_t> ns = {0,1,7,31,65,257,2049,2051}, sel(T*S, -1), table(L/16);
    for (int i=0; i<L/16; ++i) table[i] = L/16-1-i;
    for (int t=0; t<T; ++t) for (int j=0; j<ns[t]; ++j) if (j%13) sel[t*S+j] = (j*17)%L;
    Buffer<__nv_bfloat16> dq(q.size()), dg(gate.size()), dk(kv.size()), tuned(T*H), ref(T*H);
    Buffer<uint8_t> dc(codes.size()); Buffer<uint16_t> ds(scales.size());
    Buffer<int32_t> dns(T), dsel(sel.size()), dt(table.size());
    Buffer<float> dsplit(T * 16 * 32 * 260);
    dq.put(q); dg.put(gate); dk.put(kv); dc.put(codes); ds.put(scales); dns.put(ns); dsel.put(sel); dt.put(table);
    const void* cache = MODE == 0 ? static_cast<void*>(dk.p) : static_cast<void*>(dc.p);
    for (bool paged : {false, true}) {
        const int32_t* bt = paged ? dt.p : nullptr;
        qsa_sparse_gqa_kernel<MODE,8><<<dim3(16,T),256>>>(dq.p,dg.p,cache,cache,ds.p,ds.p,dsel.p,dns.p,T,S,tuned.p,bt);
        qsa_sparse_gqa_kernel<MODE,1><<<dim3(16,T),32>>>(dq.p,dg.p,cache,cache,ds.p,ds.p,dsel.p,dns.p,T,S,ref.p,bt);
        CHECK(cudaDeviceSynchronize()); compare("striped QSA vs serial reference", tuned, ref, T*H);
        qsa_sparse_gqa_splitk_kernel<MODE,32><<<dim3(2,32,T),256>>>(dq.p,cache,cache,ds.p,ds.p,dsel.p,dns.p,T,S,dsplit.p,bt);
        qsa_sparse_gqa_splitk_merge_kernel<MODE,32><<<dim3(16,T),32>>>(dsplit.p,dg.p,T,tuned.p);
        CHECK(cudaDeviceSynchronize()); compare("split-K GQA QSA vs serial reference", tuned, ref, T*H);
    }
}

int main() {
    std::mt19937 rng(721);
    test_argmax(); test_long_row(rng); test_router(rng);
    test_attention<0>(rng); test_attention<1>(rng); test_attention<2>(rng);
    puts("ALL DECODE REDUCTION TESTS PASSED");
}
