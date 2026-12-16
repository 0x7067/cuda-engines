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

// Integer inputs and sqrt(256)=16 give an exact WHT involution here.
// Generate the desired coefficients in the rotated basis independently
// of the K8V5 encoder. Across slots every signed code visits every field.
__global__ void exercise_mixed(int8_t* keys, uint8_t* values, uint16_t* sk, uint16_t* sv,
                               float* lookup, int* failures) {
    const int lane = threadIdx.x, slot = blockIdx.x + 1;
    float k[8], v[8], expected[8];
    for (int i = 0; i < 8; ++i) {
        const int d = lane*8+i;
        k[i] = (slot+d)%255 - 127;
        expected[i] = v[i] = (slot+d)%31 - 15;
    }
    cuda_engines::wht256_rademacher_warp(v, lane);
    qwen4::store_mixed_kv<4>(k, v, lane, slot, keys, values, sk, sv);
    __syncwarp();
    float a[8], b[8], c[8], d[8];
    qwen4::load_mixed_kv<4, false>(keys, values, slot, lane, 1.f, 1.f, 0.f, a, b);
    qwen4::load_mixed_kv<4, true>(keys, values, slot, lane, 1.f, 1.f, 0.f, c, d);
    for (int i = 0; i < 8; ++i)
        if (a[i] != k[i] || c[i] != k[i] || b[i] != expected[i] || d[i] != expected[i])
            atomicAdd(failures, 1);
    if (sk[slot] != 0x3c00 || sv[slot] != 0x3c00) atomicAdd(failures, 1);
    float lut = cuda_engines::wht4_load_lut_reg(lane);
    lookup[blockIdx.x*32+lane] = cuda_engines::wht4_dequant_nibble(lut, 0xabcd0000u+slot+lane);
    unsigned low = cuda_engines::pack_wht4_4(expected[0], expected[1], expected[2], expected[3], .2f);
    unsigned high = cuda_engines::pack_wht4_4(expected[4], expected[5], expected[6], expected[7], .2f);
    if (cuda_engines::pack_wht4_8(expected, .2f) != (low | (high << 16))) atomicAdd(failures, 1);
}

static void test_mixed_layout() {
    constexpr int slots = 255;
    Buffer<int8_t> keys((slots+1)*256);
    Buffer<uint8_t> values((slots+1)*160);
    Buffer<uint16_t> sk(slots+1), sv(slots+1);
    Buffer<float> lookup(slots*32);
    Buffer<int> failures(1);
    failures.put({0});
    exercise_mixed<<<slots, 32>>>(keys.p, values.p, sk.p, sv.p, lookup.p, failures.p);
    CHECK(cudaGetLastError());
    if (failures.get(1)[0]) { fprintf(stderr, "Mixed KV round trip failed\n"); std::exit(1); }
    const auto data = values.get((slots+1)*160);
    const auto result = lookup.get(slots*32);
    float table[16];
    CHECK(cudaMemcpyFromSymbol(table, cuda_engines::wht4_detail::WHT4_CODEBOOK, sizeof(table)));
    for (int s = 1; s <= slots; ++s) {
        for (int lane = 0; lane < 32; ++lane) {
            if (result[(s-1)*32+lane] != table[(s+lane)%16]) {
                fprintf(stderr, "WHT4 shuffle mismatch\n"); std::exit(1);
            }
            for (int i = 0; i < 8; ++i) {
                int byte = data[s*160 + lane*4 + i/2];
                int low = i%2 ? byte/16 : byte%16;
                int high = (data[s*160 + 128 + lane] >> i) & 1;
                if (low + 16*high != 1 + (s+8*lane+i)%31) {
                    fprintf(stderr, "K8V5 field mismatch\n"); std::exit(1);
                }
            }
        }
    }
    puts("WHT4 lookup/packing, K8V5 fields and scalar/vector loads EXACT");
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

static void test_w8_verify(std::mt19937& rng) {
    using namespace qwen4;
    constexpr int K = 2048, M = 3;
    for (int n : {2049, 16385}) {
        std::vector<__nv_bfloat16> x(M*K);
        for (auto& v : x) v = __float2bfloat16((int(rng()%2001)-1000)/1000.0f);
        std::vector<uint32_t> w(n*K/4);
        for (auto& v : w) v = rng();
        std::vector<uint16_t> scales(n*K/128);
        for (auto& v : scales) v = __half_as_ushort(__float2half((1 + rng()%511) * 1e-5f));
        Buffer<__nv_bfloat16> dx(x.size()), tuned(M*n), ref(M*n);
        Buffer<uint32_t> dw(w.size());
        Buffer<uint16_t> ds(scales.size());
        dx.put(x); dw.put(w); ds.put(scales);
        for (int row = 0; row < M; ++row)
            launch_w8a16_linear(dx.p + row*K, dw.p, ds.p, ref.p + row*n, 1, n, K, 0);
        auto expected = ref.get(M*n);
        for (int m : {2, 3}) {
            launch_w8a16_linear(dx.p, dw.p, ds.p, tuned.p, m, n, K, 0, true);
            auto actual = tuned.get(m*n);
            if (std::memcmp(expected.data(), actual.data(), m*n*sizeof(__nv_bfloat16))) {
                fprintf(stderr, "W8 verifier mismatch M=%d N=%d\n", m, n);
                std::exit(1);
            }
        }
    }
    puts("W8 verification vs individual decode rows, body and output head: EXACT");
}

static void test_w8_prompt_tiles() {
    using namespace qwen4;
    // Select one weight per output, including partial M and N tiles. Each
    // byte lane sees every code and both groups have different FP16 scales.
    constexpr int M = 257, N = 2049, K = 256;
    std::vector<__nv_bfloat16> x(M*K, __float2bfloat16(0.f));
    for (int m = 0; m < M; ++m) x[m*K + m%K] = __float2bfloat16(1.f);
    std::vector<uint32_t> weights(N*K/4);
    std::vector<uint16_t> scale(N*2);
    auto code = [](int row, int col) { return (row + col * 17) & 255; };
    for (int n = 0; n < N; ++n) {
        for (int k = 0; k < K; ++k)
            weights[(n*K+k)/4] |= uint32_t(code(n,k)) << (8*(k%4));
        for (int g = 0; g < 2; ++g)
            scale[n*2+g] = __half_as_ushort(__float2half(0.0007f * (1 + n%29 + 5*g)));
    }
    Buffer<__nv_bfloat16> dx(x.size()), dy(M*N);
    Buffer<uint32_t> dw(weights.size());
    Buffer<uint16_t> ds(scale.size());
    dx.put(x); dw.put(weights); ds.put(scale);
    for (int rows : {32, 65, M}) {
        launch_w8a16_linear(dx.p, dw.p, ds.p, dy.p, rows, N, K, 0);
        auto y = dy.get(rows*N);
        for (int m = 0; m < rows; ++m) for (int n = 0; n < N; ++n) {
            int k = m % K;
            float s = __half2float(__ushort_as_half(scale[n*2+k/128]));
            auto expected = __float2bfloat16((code(n,k) - 128) * s);
            if (__bfloat16_as_ushort(y[m*N+n]) != __bfloat16_as_ushort(expected)) {
                fprintf(stderr, "W8 tile mismatch M=%d m=%d n=%d\n", rows, m, n);
                std::exit(1);
            }
        }
    }
    puts("W8 prompt tiles, all offset-binary codes and ragged edges: EXACT");
}

// Call the cooperative kernel directly. Compare each stage with separate
// launches and report the one-warp vs eight-warp router difference too.
static void test_hyper_connections() {
    using namespace qwen4;
    constexpr int H = 2048, C = 4, D = H*C, R = 256, E = 256, K = 8;
    using BF = __nv_bfloat16;
    std::mt19937 rng(251);
    auto fill = [&](auto& buf, size_t size, auto generate) {
        using V = decltype(generate());
        std::vector<V> v(size);
        std::generate(v.begin(), v.end(), generate);
        buf.put(v);
    };
    auto val = [&] { return __float2bfloat16((int(rng()%2049)-1024)/1024.f); };
    auto bits = [&] { return __bfloat16_as_ushort(__float2bfloat16(__bfloat162float(val())/64)); };
    auto word = [&] { return uint32_t(rng()); };
    auto scale = [&] { return __half_as_ushort(__float2half((rng()%15+1)*.00001f)); };
    Buffer<BF> y(H), up(D);
    Buffer<float> old_scores(E), old_prob(K);
    Buffer<int32_t> old_ids(K), done(1);
    done.put({0});
    Buffer<uint16_t> norm(D), inject(C*D), router(E*H), sd(R*D/128), su(D*R/128);
    Buffer<uint32_t> down(R*D/4), wup(D*R/4);
    fill(y,H,val); fill(norm,D,bits); fill(inject,C*D,bits); fill(router,E*H,bits);
    fill(sd,R*D/128,scale); fill(su,D*R/128,scale);
    fill(down,R*D/4,word); fill(wup,D*R/4,word);
    struct Stage {
        Buffer<BF> hidden{D}, normal{D}, mid{R}, mixed{H};
        Buffer<float> gates{C}, scores{E}, prob{K};
        Buffer<int32_t> ids{K};
    } a, b;
    auto match = [](const char* name, auto& left, auto& right, size_t n) {
        auto l = left.get(n), r = right.get(n);
        if (std::memcmp(l.data(), r.data(), n*sizeof(l[0]))) {
            std::fprintf(stderr, "Cooperative HC mismatch in %s\n", name);
            std::exit(1);
        }
    };
    int count = C, hidden = H, rank = R, experts = E, top = K;
    float eps = 1e-6f;
    int device = 0, blocks = 0, sm = 0;
    CHECK(cudaGetDevice(&device));
    CHECK(cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, device));
    CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, hc_full_m1_coop_kernel, 256, 0));
    int grid = std::min(blocks * sm, R + C);
    if (grid < C) std::exit(1);
    for (bool add : {false,true}) for (bool route : {false,true}) {
        fill(a.hidden,D,val);
        b.hidden.put(a.hidden.get(D));
        a.gates.put({0.75f, -0.5f, 0.333f, 0.25f});
        b.gates.put(a.gates.get(C));
        // When add is true the input gates and next gates share storage.
        auto residual = add ? y.p : nullptr;
        auto gates = add ? b.gates.p : nullptr;
        auto wr = route ? router.p : nullptr;
        if (add)
            launch_hc_inject_and_gemma_rmsnorm(a.hidden.p,y.p,a.gates.p,norm.p,
                                               a.normal.p,1,C,H,eps,0);
        else
            launch_grouped_gemma_rmsnorm(a.hidden.p,norm.p,a.normal.p,1,C,H,eps,0);
        launch_hc_mix_and_inject_w8(a.normal.p,down.p,sd.p,wup.p,su.p,inject.p,
                                    a.mid.p,up.p,a.mixed.p,a.gates.p,1,C,H,R,0);
        if (route) {
            launch_moe_router_topk8(a.mixed.p,wr,old_ids.p,old_prob.p,1,H,E,K,0,old_scores.p,done.p);
            launch_moe_router_topk8(a.mixed.p,wr,a.ids.p,a.prob.p,1,H,E,K,0,a.scores.p,nullptr,true);
        }
        void* args[] = {&b.hidden.p,&residual,&gates,&norm.p,&b.normal.p,&down.p,&sd.p,
            &wup.p,&su.p,&inject.p,&b.mid.p,&b.mixed.p,&b.gates.p,&count,&hidden,&rank,&eps,
            &wr,&b.scores.p,&b.ids.p,&b.prob.p,&experts,&top};
        CHECK(cudaLaunchCooperativeKernel(reinterpret_cast<void*>(hc_full_m1_coop_kernel),
                                           dim3(grid),dim3(256),args));
        CHECK(cudaDeviceSynchronize());
        match("residual",a.hidden,b.hidden,D);
        match("norm",a.normal,b.normal,D);
        match("down",a.mid,b.mid,R);
        match("mix",a.mixed,b.mixed,H);
        match("injection",a.gates,b.gates,C);
        if (route) {
            match("router logits",a.scores,b.scores,E);
            match("expert IDs",a.ids,b.ids,K);
            match("weights",a.prob,b.prob,K);
            auto ref = old_scores.get(E), current = b.scores.get(E);
            float worst = 0;
            int changed = 0;
            for (int i = 0; i < E; ++i) {
                if (!std::isfinite(ref[i]) || !std::isfinite(current[i])) std::exit(1);
                changed += ref[i] != current[i];
                worst = std::max(worst, std::fabs(ref[i]-current[i]));
            }
            std::printf("HC router one vs eight warps add=%d changed=%d/%d max_abs=%.9g "
                        "same_ids=%d same_weights=%d\n", int(add),changed,E,worst,
                        int(old_ids.get(K)==b.ids.get(K)),int(old_prob.get(K)==b.prob.get(K)));
        }
    }
    puts("Cooperative HC vs separate phases, residual, aliased gates and eight-warp router EXACT");
}

// A half-ulp tie at expert 8. The one-warp path adds 1 + 2^-24 first.
// The decode tree first cancels 1 and -1, preserving the small term.
static void test_router_order() {
    using namespace qwen4;
    constexpr int H = 2048, E = 256, K = 8;
    Buffer<__nv_bfloat16> x(H);
    Buffer<uint16_t> w(H*E);
    Buffer<int32_t> ids(K), done(1);
    Buffer<float> weights(K), scores(E);
    x.put(std::vector<__nv_bfloat16>(H, __float2bfloat16(1.f)));
    std::vector<uint16_t> gate(H*E, 0);
    gate[8*H] = __bfloat16_as_ushort(__float2bfloat16(1.f));
    gate[8*H + 256] = __bfloat16_as_ushort(__float2bfloat16(0x1p-24f));
    gate[8*H + 512] = __bfloat16_as_ushort(__float2bfloat16(-1.f));
    w.put(gate);
    done.put({0});
    auto run = [&](int* counter, bool match_decode, float expected, int winner) {
        launch_moe_router_topk8(x.p,w.p,ids.p,weights.p,1,H,E,K,0,scores.p,counter,match_decode);
        CHECK(cudaDeviceSynchronize());
        auto score = scores.get(E)[8];
        auto result = ids.get(K);
        if (score != expected || result[0] != winner) {
            std::fprintf(stderr, "Router match=%d counter=%d got %a expert %d expected %a expert %d\n",
                         int(match_decode),counter!=nullptr,score,result[0],expected,winner);
            std::exit(1);
        }
        return result;
    };
    run(done.p, false, 0.f, 0);
    auto wanted = run(nullptr, true, 0x1p-24f, 8);
    if (run(done.p, true, 0x1p-24f, 8) != wanted) std::exit(1);
    puts("Router cancellation, decode ordering with and without a counter EXACT");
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
    constexpr int splits = MODE == 4 ? 40 : 32;
    constexpr int split_size = T * 16 * splits * 260;
    Buffer<float> dsplit(split_size);
    dq.put(q); dg.put(gate); dk.put(kv); dc.put(codes); ds.put(scales); dns.put(ns); dsel.put(sel); dt.put(table);
    const void* cache = MODE == 0 ? static_cast<void*>(dk.p) : static_cast<void*>(dc.p);
    for (bool paged : {false, true}) {
        const int32_t* bt = paged ? dt.p : nullptr;
        qsa_sparse_gqa_kernel<MODE,8><<<dim3(16,T),256>>>(dq.p,dg.p,cache,cache,ds.p,ds.p,dsel.p,dns.p,T,S,tuned.p,bt);
        qsa_sparse_gqa_kernel<MODE,1><<<dim3(16,T),32>>>(dq.p,dg.p,cache,cache,ds.p,ds.p,dsel.p,dns.p,T,S,ref.p,bt);
        CHECK(cudaDeviceSynchronize()); compare("striped QSA vs serial reference", tuned, ref, T*H);
        if constexpr (MODE == 4) {
            auto a = tuned.get(T*H);
            qsa_sparse_gqa_kernel<MODE,8,4><<<dim3(4,T),256>>>(
                dq.p,dg.p,cache,cache,ds.p,ds.p,dsel.p,dns.p,T,S,tuned.p,bt);
            auto b = tuned.get(T*H);
            if (std::memcmp(a.data(), b.data(), T*H*sizeof(a[0]))) {
                fprintf(stderr, "K8V5 grouped prefill differs (paged=%d)\n", paged);
                std::exit(1);
            }
            CHECK(cudaMemset(dsplit.p, 0, split_size*sizeof(float)));
        }
        qsa_sparse_gqa_splitk_kernel<MODE,splits><<<dim3(2,splits,T),256>>>(dq.p,cache,cache,ds.p,ds.p,dsel.p,dns.p,T,S,dsplit.p,bt);
        qsa_sparse_gqa_splitk_merge_kernel<MODE,splits><<<dim3(16,T),32>>>(dsplit.p,dg.p,T,tuned.p);
        CHECK(cudaDeviceSynchronize()); compare("split-K GQA QSA vs serial reference", tuned, ref, T*H);
        if constexpr (MODE == 4) {
            // Include masked slots, empty splits, partial tiles and a full
            // 2,051-token selection. Zero the two padding floats per split.
            Buffer<float> actual(split_size);
            CHECK(cudaMemset(actual.p, 0, split_size*sizeof(float)));
            launch_qsa_sparse_gqa_wht4(dq.p, dg.p, dc.p, dc.p, ds.p, ds.p, dsel.p,
                dns.p, T, S, ref.p, 0, bt, actual.p, KvCacheMode::K8V5);
            auto partials = dsplit.get(split_size), tiles = actual.get(split_size);
            auto a = tuned.get(T*H), b = ref.get(T*H);
            if (std::memcmp(partials.data(), tiles.data(), split_size*sizeof(float)) ||
                std::memcmp(a.data(), b.data(), T*H*sizeof(a[0]))) {
                fprintf(stderr, "K8V5 tiled splits or parallel merge differ (paged=%d)\n", paged);
                std::exit(1);
            }
            printf("K8V5 grouped prefill, tiled 40 splits and parallel merge paged=%d EXACT\n", paged);
        }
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
    moe_gate_up_routes_kernel<2><<<dim3(I/4,E),128>>>(x.p, offsets.p, ids.p, w.p, scales.p, got.p);
    auto a = ref.get(T*K*I), b = got.get(T*K*I);
    if (std::memcmp(a.data(), b.data(), a.size()*sizeof(a[0]))) std::exit(1);
    CHECK(cudaMemset(got.p, 0xff, T*K*I*2));
    moe_gate_up_routes_kernel<3><<<dim3(I/4,E),128>>>(x.p, offsets.p, ids.p, w.p, scales.p, got.p);
    b = got.get(T*K*I);
    if (std::memcmp(a.data(), b.data(), a.size()*sizeof(a[0]))) std::exit(1);
    puts("Two- and three-route expert projections vs grouped reference, skewed and ragged: EXACT");

    // Integer weights and power-of-two scales make both paths exact here.
    // The last expert spans more than eight tiles and ends mid-tile.
    for (auto& v : hx) v = __float2bfloat16((int(rng()%9)-4) / 16.f);
    for (auto& v : hs) v = __half_as_ushort(__float2half(1.f/128));
    x.put(hx); scales.put(hs);
    moe_gate_up_routes_kernel<2><<<dim3(I/4,E),128>>>(x.p, offsets.p, ids.p, w.p, scales.p, ref.p);
    CHECK(cudaMemset(got.p, 0xff, T*K*I*2));
    moe_grouped_gate_up_mma_kernel<<<dim3(I/64,E),128>>>(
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
    moe_grouped_down_mma_kernel<<<dim3(H/64,E),128>>>(
        got.p, offsets.p, ids.p, wt.p, w.p, scales.p, tiled.p, H, I);
    if (baseline.get(T*K*H) != tiled.get(T*K*H)) std::exit(1);
    puts("Tensor Core expert tiles vs scalar on exactly representable inputs: EXACT");
}

// Independent scalar load path for the vectorized score kernels.
namespace qwen4 {
__global__ void scalar_indexer_scores(
    const __nv_bfloat16* __restrict__ q_idx,
    const __nv_bfloat16* __restrict__ compressed_k_cache,
    const int32_t* __restrict__ d_pos_arr, int host_pos_start, int T,
    float* __restrict__ score_scratch, int max_blocks_stride, int budget_blocks) {
    // 1 warp per (t, block b)
    int t = blockIdx.y;
    int b = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (t >= T) return;

    int pos_t = ((d_pos_arr != nullptr) ? d_pos_arr[0] : host_pos_start) + t;
    int num_complete = (pos_t + 1) >> 2;
    if (num_complete <= budget_blocks) return;
    for (; b < num_complete; b += gridDim.x * (blockDim.x >> 5)) {
        const __nv_bfloat16* kb = compressed_k_cache + static_cast<int64_t>(b) * 128;
        float kv[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) kv[i] = __bfloat162float(kb[lane * 4 + i]);

        float total_score = 0.0f;
#pragma unroll
        for (int h = 0; h < ModelConfig::IDX_Q_HEADS; ++h) {
            const __nv_bfloat16* qh = q_idx + (static_cast<int64_t>(t) * ModelConfig::IDX_Q_HEADS + h) * 128;
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) dot += __bfloat162float(qh[lane * 4 + i]) * kv[i];
            dot = warp_reduce_sum(dot);
            if (dot > 0.0f) total_score += dot;
        }
        if (lane == 0) {
            score_scratch[static_cast<int64_t>(t) * max_blocks_stride + b] = total_score * 0.08838834764831845f; // 1/sqrt(128)
        }
    }
}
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
            scalar_indexer_scores<<<blocks/4,128>>>(qk.p, keys.p, nullptr, n-1, 1, reference.p, blocks, 512);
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
        Buffer<float> big(rows * blocks), old(rows * blocks), small(3 * blocks);
        // Non-uniform BF16 keys exercise the low and high halves of every vector.
        std::vector<__nv_bfloat16> random_keys(blocks * 128);
        for (auto& v : random_keys) v = __float2bfloat16((int(rng()%2001)-1000)/1000.f);
        keys.put(random_keys);
        for (int end : {2057, 65539, 131071, 262144}) {
            CHECK(cudaMemset(big.p, 0, rows * blocks * sizeof(float)));
            CHECK(cudaMemset(old.p, 0, rows * blocks * sizeof(float)));
            scalar_indexer_scores<<<dim3(blocks/4, rows), 128>>>(
                qk.p, keys.p, nullptr, end - rows, rows, old.p, blocks, 512);
            CHECK(cudaMemset(full.p, 0xff, slots * sizeof(int)));
            CHECK(cudaMemset(tiled.p, 0xff, slots * sizeof(int)));
            launch_qsa_indexer_score_topk(qk.p, keys.p, nullptr, end - rows, rows, 512,
                                          big.p, full.p, a.p, blocks, 0, true);
            launch_qsa_indexer_score_topk(qk.p, keys.p, nullptr, end - rows, rows, 512,
                                          small.p, tiled.p, b.p, blocks, 0, true, 3 * (end / 4));
            if (big.get(rows * blocks) != old.get(rows * blocks) ||
                a.get(rows) != b.get(rows) || full.get(slots) != tiled.get(slots)) {
                fprintf(stderr, "Tiled selection mismatch ending at %d tokens\n", end);
                std::exit(1);
            }
        }
        puts("Tiled vs full radix selection through 262144 tokens: EXACT");
    }
}

static void test_compact_commit(std::mt19937& rng) {
    constexpr int nk = 2, nv = 4, d = 128, steps = 8, layers = 3;
    auto random = [&](size_t count) {
        std::vector<float> v(count);
        for (auto& f : v) f = std::uniform_real_distribution<float>(-1, 1)(rng);
        return v;
    };
    auto initial = random(layers*nv*d*d), decay = random(layers*steps*nv);
    auto keys = random(layers*steps*nk*d), delta = random(layers*steps*nv*d);
    Buffer<float> src(initial.size()), dst(initial.size()), a(decay.size()), k(keys.size()), b(delta.size());
    a.put(decay); k.put(keys); b.put(delta);
    auto expected = initial;
    for (int t = 0; t < steps; ++t) {
        for (int l = 0; l < layers; ++l) {
            int r = l*steps + t;
            for (int h = 0; h < nv; ++h)
                for (int row = 0; row < d; ++row)
                    for (int v = 0; v < d; ++v) {
                        float& cell = expected[((l*nv + h)*d + row)*d + v];
                        cell = std::fma(keys[(r*nk + h/(nv/nk))*d + row],
                                        delta[(r*nv + h)*d + v], cell * decay[r*nv + h]);
                    }
        }
        for (auto* out : {&dst, &src}) {
            src.put(initial);
            qwen4::launch_commit_compact_gdn(src.p, a.p, k.p, b.p, out->p, nk, nv, d, t+1, nullptr, layers, steps);
            CHECK(cudaGetLastError());
            if (out->get(expected.size()) != expected) {
                fprintf(stderr, "Compact GDN mismatch at %d steps, alias=%d\n", t+1, out == &src);
                std::exit(1);
            }
        }
    }
    constexpr int channels = 257;
    for (int len : {3, 9}) {
        std::vector<__nv_bfloat16> conv(layers*channels*len), raw(layers*steps*channels);
        for (auto& v : conv) v = __float2bfloat16(float(rng()%243));
        for (auto& v : raw) v = __float2bfloat16(float(rng()%243));
        Buffer<__nv_bfloat16> backup(conv.size()), frames(raw.size()), committed(conv.size());
        frames.put(raw);
        for (int keep = 1; keep <= steps; ++keep) {
            auto want = conv;
            for (int l = 0; l < layers; ++l)
                for (int c = 0; c < channels; ++c) {
                    auto* hist = want.data() + (l*channels+c)*len;
                    for (int t = 0; t < keep; ++t) {
                        std::memmove(hist, hist+1, (len-1)*sizeof(*hist));
                        hist[len-1] = raw[(l*steps+t)*channels+c];
                    }
                }
            for (auto* out : {&backup, &committed}) {
                backup.put(conv);
                qwen4::launch_commit_compact_conv(backup.p, frames.p, out->p, channels, len,
                                                   keep, nullptr, layers, steps);
                auto got = out->get(want.size());
                if (std::memcmp(want.data(), got.data(), want.size()*sizeof(__nv_bfloat16))) {
                    fprintf(stderr, "Convolution commit mismatch len=%d keep=%d\n", len, keep);
                    std::exit(1);
                }
            }
        }
    }
    puts("Multi-layer compact GDN and convolution commit, separate and in-place, 1..8 steps EXACT");
}

int main() {
    std::mt19937 rng(721);
    test_mixed_layout(); test_argmax(); test_long_row(rng); test_router(rng); test_hyper_connections();
    test_router_order();
    test_attention<0>(rng); test_attention<1>(rng); test_attention<2>(rng);
    test_expert_offsets(); test_paired_experts(rng); test_indexer_grid(rng, false); test_indexer_grid(rng, true);
    test_compact_commit(rng); test_w8_prompt_tiles(); test_w8_verify(rng);
    test_attention<3>(rng); test_attention<4>(rng);
    puts("ALL DECODE REDUCTION TESTS PASSED");
}
