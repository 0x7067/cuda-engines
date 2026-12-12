// Include the implementation to compare tuned dispatch against the serial
// kernels, without exposing test-only entry points in the inference API.
#include "../src/kernels.cu"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <numeric>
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

static void test_expert_offsets() {
    using namespace qwen4;
    constexpr int N = 4096;
    Buffer<int> ids(N), offsets(257), sorted(N);
    for (int e : {16, 256}) {
        std::vector<int> input(N), expected(e + 1);
        for (int i = 0; i < N; ++i) {
            input[i] = i % 3 ? e - 1 : i % (e - 1);
            ++expected[input[i] + 1];
        }
        std::partial_sum(expected.begin(), expected.end(), expected.begin());
        ids.put(input);
        CHECK(cudaMemset(offsets.p, 0xff, 257 * sizeof(int)));
        moe_group_tokens_by_expert_kernel<<<1, 256>>>(ids.p, N, e, offsets.p, sorted.p);
        auto actual = offsets.get(e + 1);
        if (actual != expected) {
            fprintf(stderr, "Expert offsets mismatch: offsets[%d]=%d, expected %d\n", e, actual.back(), N);
            std::exit(1);
        }
        auto routes = sorted.get(N);
        std::vector<bool> seen(N);
        for (int j = 0; j < e; ++j) {
            for (int i = actual[j]; i < actual[j + 1]; ++i) {
                int route = routes[i];
                if (route < 0 || route >= N || seen[route] || input[route] != j) std::exit(1);
                seen[route] = true;
            }
        }
    }
    puts("Grouped MoE offsets and route coverage including final expert: EXACT");
}

static void test_paired_experts(std::mt19937& rng) {
    using namespace qwen4;
    constexpr int E = 8, T = 32, H = 2048, I = 512, K = 8;
    Buffer<__nv_bfloat16> x(T*H), ref(T*K*I), got(T*K*I);
    Buffer<uint32_t> w(E*2*I*H/8);
    Buffer<uint16_t> scales(E*2*I*H/128);
    Buffer<int> offsets(E+1), ids(T*K);
    std::vector<__nv_bfloat16> hx(T*H);
    std::vector<uint32_t> hw(E*2*I*H/8);
    std::vector<uint16_t> hs(E*2*I*H/128);
    for (auto& v : hx) v = __float2bfloat16((int(rng()%2001)-1000)/1000.f);
    for (auto& v : hw) v = rng();
    for (auto& v : hs) v = __half_as_ushort(__float2half((rng()%1000+1)*.00001f));
    x.put(hx); w.put(hw); scales.put(hs);
    std::vector<int> order(T*K);
    for (int i = 0; i < T*K; ++i) order[i] = i;
    std::shuffle(order.begin(), order.end(), rng);
    ids.put(order);
    offsets.put({0,0,1,3,6,13,44,76,T*K});
    moe_grouped_gate_up_swiglu_w4a16_kernel<<<dim3(I/4,E),128>>>(
        x.p, offsets.p, ids.p, w.p, scales.p, ref.p, H, I, K);
    moe_gate_up_pair_kernel<<<dim3(I/4,E),128>>>(x.p, offsets.p, ids.p, w.p, scales.p, got.p);
    auto a = ref.get(T*K*I), b = got.get(T*K*I);
    if (std::memcmp(a.data(), b.data(), a.size()*sizeof(a[0]))) std::exit(1);
    puts("Paired expert projection vs grouped reference, skewed and odd counts: EXACT");

    // Integer weights and power-of-two scales make both paths exact here.
    // The last expert spans more than eight tiles and ends mid-tile.
    for (auto& v : hx) v = __float2bfloat16((int(rng()%9)-4) / 16.f);
    for (auto& v : hs) v = __half_as_ushort(__float2half(1.f/128));
    x.put(hx); scales.put(hs);
    moe_gate_up_pair_kernel<<<dim3(I/4,E),128>>>(x.p, offsets.p, ids.p, w.p, scales.p, ref.p);
    CHECK(cudaMemset(got.p, 0xff, T*K*I*2));
    moe_grouped_gate_up_wmma_kernel<<<dim3(I/64,E,8),128>>>(
        x.p, offsets.p, ids.p, w.p, scales.p, got.p, H, I, K);
    a = ref.get(T*K*I); b = got.get(T*K*I);
    if (std::memcmp(a.data(), b.data(), a.size()*sizeof(a[0]))) std::exit(1);

    Buffer<float> wt(T*K), baseline(T*K*H), tiled(T*K*H);
    wt.put(std::vector<float>(T*K, 0.125f));
    for (auto& v : b) v = __float2bfloat16((int(rng()%9)-4) / 16.f);
    got.put(b);
    CHECK(cudaMemset(tiled.p, 0xff, T*K*H*sizeof(float)));
    moe_grouped_down_w4a16_shortk_kernel<<<dim3(H/8,E),128>>>(
        got.p, offsets.p, ids.p, wt.p, w.p, scales.p, baseline.p, H, I);
    moe_grouped_down_wmma_kernel<<<dim3(H/64,E,2),128>>>(
        got.p, offsets.p, ids.p, wt.p, w.p, scales.p, tiled.p, H, I);
    if (baseline.get(T*K*H) != tiled.get(T*K*H)) std::exit(1);
    puts("Tensor Core expert tiles vs scalar on exactly representable inputs: EXACT");
}

static void test_indexer_grid(std::mt19937& rng, bool radix) {
    using namespace qwen4;
    constexpr int blocks = 65536, T = 513, pos = 3;
    Buffer<__nv_bfloat16> qk(T*640), tail(512), ref_tail(512), keys(blocks*128), ref_keys(129*128);
    Buffer<int3> tp(4), ref_tp(4);
    Buffer<uint16_t> ln(128);
    std::vector<__nv_bfloat16> input(T*640);
    for (auto& v : input) v = __float2bfloat16((int(rng()%2001)-1000)/1000.f);
    qk.put(input);
    CHECK(cudaMemset(ln.p, 0, 256));
    CHECK(cudaMemset(keys.p, 0x3c, blocks*128*2));
    for (int count : {509,510,511,512,513}) {
        auto compress = [&](int grid, auto& dst, auto& k, auto& p) {
            CHECK(cudaMemset(k.p, 0x3f, 1024));
            CHECK(cudaMemset(p.p, 0, 4*sizeof(int3)));
            qsa_indexer_k_compress_kernel<<<grid,32>>>(qk.p, ln.p, nullptr, pos, count,
                dst.p, k.p, p.p, ModelConfig::ROPE_THETA, 1e-6f, true, nullptr, nullptr);
        };
        compress(1, ref_keys, ref_tail, ref_tp);
        compress((count+3)/4, keys, tail, tp);
        auto same = [](auto& a, auto& b, int n) {
            auto x = a.get(n), y = b.get(n);
            if (std::memcmp(x.data(), y.data(), n*sizeof(x[0]))) std::exit(1);
        };
        same(keys, ref_keys, (pos+count)/4*128);
        same(tail, ref_tail, 512);
        same(tp, ref_tp, 4);
    }
    Buffer<float> scores(blocks), reference(blocks);
    Buffer<int> position(1), sel(ModelConfig::IDX_MAX_SELECTED), nsel(1);
    cudaStream_t stream;
    CHECK(cudaStreamCreate(&stream));
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    launch_qsa_indexer_score_topk(qk.p, keys.p, position.p, 0, 1, 512, scores.p,
                                  sel.p, nsel.p, blocks, stream, radix, blocks);
    CHECK(cudaStreamEndCapture(stream, &graph));
    CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    for (int n : {128,2051,2052,2053,2054,2055,8196,262144,2051}) {
        position.put({n-1});
        CHECK(cudaMemset(scores.p, 0xff, blocks*sizeof(float)));
        CHECK(cudaGraphLaunch(exec, stream));
        CHECK(cudaStreamSynchronize(stream));
        if (nsel.get(1)[0] != std::min(n/4,512)*4+n%4) std::exit(1);
        if (n/4 <= 512) {
            if (!std::isnan(scores.get(1)[0])) std::exit(1);
        } else {
            qsa_indexer_score_kernel<<<blocks/4,128>>>(qk.p, keys.p, nullptr, n-1, 1, reference.p, blocks, 512);
            if (scores.get(n/4) != reference.get(n/4)) std::exit(1);
        }
        if (radix) {
            // The repeated keys create large threshold ties. Require the
            // exact order consumed by GQA, including the uncompressed tail.
            std::vector<int> ids(n / 4);
            std::iota(ids.begin(), ids.end(), 0);
            if (ids.size() > 512) {
                auto values = scores.get(n / 4);
                std::stable_sort(ids.begin(), ids.end(), [&](int a, int b) {
                    return values[a] > values[b];
                });
                ids.resize(512);
                const float cutoff = values[ids.back()];
                auto ties = std::find_if(ids.begin(), ids.end(), [&](int i) {
                    return values[i] == cutoff;
                });
                std::sort(ids.begin(), ties);
            }
            std::vector<int> want;
            for (int id : ids)
                for (int j = 0; j < 4; ++j) want.push_back(4 * id + j);
            for (int j = n / 4 * 4; j < n; ++j) want.push_back(j);
            if (sel.get(want.size()) != want) {
                fprintf(stderr, "Radix selection mismatch at %d tokens\n", n);
                std::exit(1);
            }
        }
    }
    CHECK(cudaGraphExecDestroy(exec)); CHECK(cudaGraphDestroy(graph)); CHECK(cudaStreamDestroy(stream));
    puts("Parallel key compression and dynamic score grid through 262144 tokens: EXACT");
    if (radix) {
        // Force an uneven last tile, including groups straddling the first
        // sparse position and both sides of the 65,536-token CTA switch.
        constexpr int rows = 17, slots = rows * ModelConfig::IDX_MAX_SELECTED;
        Buffer<int> full(slots), tiled(slots), a(rows), b(rows);
        Buffer<float> big(rows * blocks), small(3 * blocks);
        for (int end : {2057, 65539, 131071, 262144}) {
            CHECK(cudaMemset(full.p, 0xff, slots * sizeof(int)));
            CHECK(cudaMemset(tiled.p, 0xff, slots * sizeof(int)));
            launch_qsa_indexer_score_topk(qk.p, keys.p, nullptr, end - rows, rows, 512,
                                          big.p, full.p, a.p, blocks, 0, true);
            launch_qsa_indexer_score_topk(qk.p, keys.p, nullptr, end - rows, rows, 512,
                                          small.p, tiled.p, b.p, blocks, 0, true, 3 * (end / 4));
            if (a.get(rows) != b.get(rows) || full.get(slots) != tiled.get(slots)) {
                fprintf(stderr, "Tiled selection mismatch ending at %d tokens\n", end);
                std::exit(1);
            }
        }
        puts("Tiled vs full radix selection through 262144 tokens: EXACT");
    }
}

static void test_compact_commit(std::mt19937& rng) {
    constexpr int nk = 2, nv = 4, d = 128, steps = 8;
    auto random = [&](size_t count) {
        std::vector<float> v(count);
        for (auto& f : v) f = std::uniform_real_distribution<float>(-1, 1)(rng);
        return v;
    };
    auto initial = random(nv*d*d), decay = random(steps*nv);
    auto keys = random(steps*nk*d), delta = random(steps*nv*d);
    Buffer<float> src(initial.size()), dst(initial.size()), a(decay.size()), k(keys.size()), b(delta.size());
    a.put(decay); k.put(keys); b.put(delta);
    auto expected = initial;
    for (int t = 0; t < steps; ++t) {
        for (int h = 0; h < nv; ++h)
            for (int row = 0; row < d; ++row)
                for (int v = 0; v < d; ++v) {
                    float& cell = expected[(h*d + row)*d + v];
                    cell = std::fma(keys[(t*nk + h/(nv/nk))*d + row],
                                    delta[(t*nv + h)*d + v], cell * decay[t*nv + h]);
                }
        for (auto* out : {&dst, &src}) {
            src.put(initial);
            qwen4::launch_commit_compact_gdn(src.p, a.p, k.p, b.p, out->p, nk, nv, d, t+1, nullptr);
            CHECK(cudaGetLastError());
            if (out->get(expected.size()) != expected) {
                fprintf(stderr, "Compact GDN mismatch at %d steps, alias=%d\n", t+1, out == &src);
                std::exit(1);
            }
        }
    }
    puts("Compact GDN commit, separate and in-place, 1..8 steps EXACT");
}

int main() {
    std::mt19937 rng(721);
    test_argmax(); test_long_row(rng); test_router(rng);
    test_attention<0>(rng); test_attention<1>(rng); test_attention<2>(rng);
    test_expert_offsets(); test_paired_experts(rng); test_indexer_grid(rng, false); test_indexer_grid(rng, true);
    test_compact_commit(rng);
    puts("ALL DECODE REDUCTION TESTS PASSED");
}
