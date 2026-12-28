// Include the implementation to compare tuned dispatch against the serial
// kernels, without exposing test-only entry points in the inference API.
#include "../src/kernels.cu"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <iterator>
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
    constexpr int K = 2048, M = 8;
    for (int n : {2049, 16384, 16385}) {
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
        for (int m = 2; m <= M; ++m) {
            CHECK(cudaMemset(tuned.p, 0xa5, M*n*sizeof(__nv_bfloat16)));
            launch_w8a16_linear(dx.p, dw.p, ds.p, tuned.p, m, n, K, 0, true);
            auto actual = tuned.get(M*n);
            if (std::memcmp(expected.data(), actual.data(), m*n*sizeof(__nv_bfloat16)) ||
                !std::all_of(actual.begin()+m*n, actual.end(),
                             [](auto v) { return __bfloat16_as_ushort(v) == 0xa5a5; })) {
                fprintf(stderr, "W8 verifier mismatch M=%d N=%d\n", m, n);
                std::exit(1);
            }
        }
        if (n == 16384) {
            // Non-matched heads must retain their original MMA rounding.
            w8a16_gemm_wmma_kernel<16><<<n/64, 128>>>(dx.p, dw.p, ds.p, ref.p, M, n, K);
            launch_w8a16_linear(dx.p, dw.p, ds.p, tuned.p, M, n, K, 0, false);
            auto mma = ref.get(M*n), actual = tuned.get(M*n);
            if (std::memcmp(mma.data(), actual.data(), M*n*sizeof(__nv_bfloat16))) {
                fprintf(stderr, "W8 unmatched head no longer follows WMMA\n");
                std::exit(1);
            }
        }
    }
    puts("W8 verification vs individual decode rows, body and output head: EXACT");
}

// Prompt HC-down originally used one warp per output, unlike the block
// reduction used by its single-row decode. Check all eight last-tile sizes.
static void test_w8_hc_down(bool tiny = false) {
    using namespace qwen4;
    using B = __nv_bfloat16;
    const int n = tiny ? 16 : ModelConfig::HC_LOWRANK;
    const int k = tiny ? 1536 : ModelConfig::HC_HIDDEN_SIZE;
    const int rows = tiny ? 9 : 96;
    constexpr int guard = 16;
    const int size = rows*n + 2*guard;
    std::mt19937 rng(3029);
    std::vector<B> x(rows*k);
    std::vector<uint32_t> w(n*k/4);
    std::vector<uint16_t> s(n*k/128);
    for (auto& v : x) v = __ushort_as_bfloat16((rng() & 0x807f) | ((117 + rng()%15) << 7));
    for (auto& v : w) v = rng();
    for (auto& v : s) v = 0x1000 + (rng() & 0x7ff);
    Buffer<B> dx(x.size()), ref(size), tuned(size);
    Buffer<uint32_t> dw(w.size());
    Buffer<uint16_t> ds(s.size());
    dx.put(x); dw.put(w); ds.put(s);
    for (int m : {9, 10, 11, 12, 13, 14, 15, 16, 36, 41, 42, 96}) {
        if (m > rows) break;
        CHECK(cudaMemset(ref.p, 0xff, size*sizeof(B)));
        CHECK(cudaMemset(tuned.p, 0xff, size*sizeof(B)));
        w8a16_linear_kernel<8><<<dim3(n/4, (m+7)/8), 128>>>(
            dx.p, dw.p, ds.p, ref.p+guard, m, n, k);
        if (tiny) {
            // Three stripes exercise both buffers and the first reuse.
            w8a16_multi_kernel<8, 2, true><<<dim3(n/16, (m+7)/8), 256>>>(
                dx.p, dw.p, ds.p, tuned.p+guard, m, n, k);
        } else {
            launch_w8a16_linear(dx.p, dw.p, ds.p, tuned.p+guard, m, n, k, 0);
        }
        auto a = tuned.get(size), b = ref.get(size);
        if (std::memcmp(a.data(), b.data(), size*sizeof(B)) ||
            !std::all_of(a.begin()+guard, a.begin()+guard+m*n, [](B v) { return std::isfinite(float(v)); })) {
            fprintf(stderr, "W8 HC-down mismatch M=%d N=%d K=%d\n", m, n, k);
            std::exit(1);
        }
    }
    puts("W8 HC-down vs warp reference with tail guards EXACT");
}

static void test_w8_prompt_tiles(int N) {
    using namespace qwen4;
    // Select one weight per output, including partial M and N tiles. Each
    // byte lane sees every code and both groups have different FP16 scales.
    constexpr int M = 257, K = 256;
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
    for (int rows : {16, 32, 65, M}) {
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
    printf("W8 prompt tiles, all offset-binary codes and ragged edges N=%d EXACT\n", N);
}

// Compare both the cooperative kernel and production dispatcher against
// separate stages. Also report the one-warp vs eight-warp router difference.
static void test_hyper_connections(bool bench = false) {
    using namespace qwen4;
    constexpr int H = 2048, C = 4, D = H*C, R = 256, E = 256, K = 8;
    constexpr int words = R*D/4, scales = R*D/128;
    const int banks = bench ? 8 : 1; // 32 MiB of W8 projections in timed graphs.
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
    Buffer<BF> y(banks*H), up(D);
    Buffer<float> old_scores(E), old_prob(K);
    Buffer<int32_t> old_ids(K), done(1);
    done.put({0});
    Buffer<uint16_t> norm(banks*D), inject(banks*C*D), router(banks*E*H), sd(banks*scales), su(banks*scales);
    Buffer<uint32_t> down(banks*words), wup(banks*words);
    fill(y,banks*H,val); fill(norm,banks*D,bits); fill(inject,banks*C*D,bits); fill(router,banks*E*H,bits);
    fill(sd,banks*scales,scale); fill(su,banks*scales,scale);
    fill(down,banks*words,word); fill(wup,banks*words,word);
    struct Stage {
        Buffer<BF> hidden{D}, normal{D}, mid{R}, mixed{H};
        Buffer<float> gates{C}, scores{E}, prob{K};
        Buffer<int32_t> ids{K};
    } a, b, wrapped;
    int experts = E, top = K;
    float eps = 1e-6f;
    auto launch = [&](int bank, bool add, bool route, cudaStream_t stream) {
        launch_hc_full_m1_coop(
            wrapped.hidden.p, add ? y.p + bank*H : nullptr, add ? wrapped.gates.p : nullptr,
            norm.p + bank*D, wrapped.normal.p, down.p + bank*words, sd.p + bank*scales,
            wup.p + bank*words, su.p + bank*scales, inject.p + bank*C*D,
            wrapped.mid.p, up.p, wrapped.mixed.p, wrapped.gates.p, C, H, R, eps, stream,
            route ? router.p + bank*E*H : nullptr, route ? wrapped.scores.p : nullptr,
            route ? wrapped.ids.p : nullptr, route ? wrapped.prob.p : nullptr,
            route ? E : 0, route ? K : 0, route ? done.p : nullptr);
    };
    int device = 0, blocks = 0, sm = 0;
    CHECK(cudaGetDevice(&device));
    CHECK(cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, device));
    CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, hc_full_m1_coop_kernel, 256, 0));
    int grid = std::min(blocks * sm, R + C);
    if (grid < C) std::exit(1);
    for (bool add : {false,true}) for (bool route : {false,true}) {
        fill(a.hidden,D,val);
        a.gates.put({0.75f, -0.5f, 0.333f, 0.25f});
        auto initial = a.hidden.get(D);
        auto initial_gates = a.gates.get(C);
        b.hidden.put(initial); wrapped.hidden.put(initial);
        b.gates.put(initial_gates); wrapped.gates.put(initial_gates);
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
            &wup.p,&su.p,&inject.p,&b.mid.p,&b.mixed.p,&b.gates.p,&eps,
            &wr,&b.scores.p,&b.ids.p,&b.prob.p,&experts,&top};
        CHECK(cudaLaunchCooperativeKernel(reinterpret_cast<void*>(hc_full_m1_coop_kernel),
                                           dim3(grid),dim3(256),args));
        launch(0, add, route, nullptr);
        CHECK(cudaDeviceSynchronize());
        for (auto* out : {&b, &wrapped}) {
            auto match = [&](const char* name, auto& left, auto& right, size_t n) {
                auto l = left.get(n), r = right.get(n);
                if (std::memcmp(l.data(), r.data(), n*sizeof(l[0]))) {
                    std::fprintf(stderr, "HC %s mismatch in %s add=%d route=%d\n",
                                 out == &b ? "direct" : "wrapper", name, add, route);
                    std::exit(1);
                }
            };
            match("residual",a.hidden,out->hidden,D);
            match("norm",a.normal,out->normal,D);
            match("down",a.mid,out->mid,R);
            match("mix",a.mixed,out->mixed,H);
            match("injection",a.gates,out->gates,C);
            if (route) {
                match("router logits",a.scores,out->scores,E);
                match("expert IDs",a.ids,out->ids,K);
                match("weights",a.prob,out->prob,K);
            }
        }
        if (route) {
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
    puts("Cooperative HC and wrapper vs separate phases, residual, aliased gates and eight-warp router EXACT");
    if (!bench) return;

    constexpr int calls = 2 * ModelConfig::NUM_LAYERS;
    cudaStream_t stream;
    cudaEvent_t start, stop;
    CHECK(cudaStreamCreate(&stream));
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    struct Sample {
        const char* name;
        cudaGraphExec_t exec{};
        int adds = 0, routes = 0;
    };
    auto capture = [&](const char* name, bool add, bool route, bool decode = false) {
        Sample sample{name};
        CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        for (int i = 0; i < calls; ++i) {
            if (decode) {
                // Each layer runs attention then routed MLP. The initial
                // and PLE attention calls have no pending residual.
                int layer = i / 2;
                route = i % 2;
                add = route || (layer > 0 && layer != ModelConfig::PLE_LAYER_IDX);
            }
            launch(i % banks, add, route, stream);
            sample.adds += add;
            sample.routes += route;
        }
        cudaGraph_t graph;
        CHECK(cudaStreamEndCapture(stream, &graph));
        CHECK(cudaGraphInstantiate(&sample.exec, graph, nullptr, nullptr, 0));
        CHECK(cudaGraphDestroy(graph));
        return sample;
    };
    Sample samples[] = {capture("first", false, false), capture("attention", true, false),
                        capture("mlp", true, true), capture("decode", false, false, true)};
    for (int pass = -2; pass < 10; ++pass) {
        for (auto sample : samples) {
            CHECK(cudaMemcpyAsync(wrapped.hidden.p, a.hidden.p, D*sizeof(BF), cudaMemcpyDeviceToDevice, stream));
            CHECK(cudaMemcpyAsync(wrapped.gates.p, a.gates.p, C*sizeof(float), cudaMemcpyDeviceToDevice, stream));
            CHECK(cudaEventRecord(start, stream));
            CHECK(cudaGraphLaunch(sample.exec, stream));
            CHECK(cudaEventRecord(stop, stream));
            CHECK(cudaEventSynchronize(stop));
            float ms;
            CHECK(cudaEventElapsedTime(&ms, start, stop));
            if (pass >= 0)
                printf("hc_single mode=%s pass=%d calls=%d adds=%d routes=%d inject=1 us=%.6f\n",
                       sample.name, pass, calls, sample.adds, sample.routes, ms*1000.0/calls);
        }
        std::rotate(std::begin(samples), std::begin(samples) + 1, std::end(samples));
    }
    for (auto sample : samples) CHECK(cudaGraphExecDestroy(sample.exec));
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    CHECK(cudaStreamDestroy(stream));
}

static void time_graph_pair(const char* label, cudaStream_t stream, cudaGraphExec_t* exec, int rows, int calls) {
    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    for (int pair = -2; pair < 10; ++pair) {
        for (int order : {0, 1}) {
            int tuned = (pair & 1) ^ order;
            CHECK(cudaEventRecord(start, stream));
            CHECK(cudaGraphLaunch(exec[tuned], stream));
            CHECK(cudaEventRecord(stop, stream));
            CHECK(cudaEventSynchronize(stop));
            float ms;
            CHECK(cudaEventElapsedTime(&ms, start, stop));
            if (pair >= 0)
                printf("%s rows=%d pair=%d order=%d tuned=%d calls=%d us=%.6f\n",
                       label, rows, pair, order, tuned, calls, ms * 1000.0 / calls);
        }
    }
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
}

// Keep raw-bit comparisons to the general WMMA implementation. Random
// exponents and random bytes at each group boundary exercise rounding,
// shared-memory permutations, zero-fill of short rows and scale reuse.
template<int BM>
static void check_w8_prompt(int m, int n, int k, bool bench, bool tiny) {
    using namespace qwen4;
    using B = __nv_bfloat16;
    std::mt19937 rng(1012);
    constexpr int guard = 32;
    const size_t size = size_t(m) * n + 2*guard;
    std::vector<B> x(m*k);
    std::vector<uint32_t> w(n*k/4);
    std::vector<uint16_t> scale(n*k/128);
    for (auto& v : x)
        v = __ushort_as_bfloat16((rng() & 0x807f) | ((117 + rng()%15) << 7));
    for (auto& v : w) v = rng();
    for (auto& v : scale) v = __half_as_ushort(__float2half((rng()%512 + 1)*1e-5f));
    Buffer<B> dx(x.size()), ref(size), actual(size);
    Buffer<uint32_t> dw(w.size());
    Buffer<uint16_t> ds(scale.size());
    dx.put(x); dw.put(w); ds.put(scale);
    cudaStream_t stream;
    CHECK(cudaStreamCreate(&stream));
    cudaGraphExec_t exec[2];
    const int calls = bench ? 8 : 1;
    for (int tuned : {0, 1}) {
        B* y = tuned ? actual.p : ref.p;
        CHECK(cudaMemsetAsync(y, 0xff, size*sizeof(B), stream));
        y += guard;
        cudaGraph_t graph;
        CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        for (int i = 0; i < calls; ++i) {
            if (!tuned) {
                dim3 grid((n+63)/64, (m+BM-1)/BM);
                w8a16_gemm_wmma_kernel<BM><<<grid, BM == 64 ? 256 : 128, 0, stream>>>(
                    dx.p, dw.p, ds.p, y, m, n, k);
            } else if (tiny) {
                // Exercise both B-buffer counts with a sanitizer-sized grid.
                launch_w8a16_prefill<BM>(dx.p, dw.p, ds.p, y, m, n, k, stream);
            } else {
                launch_w8a16_linear(dx.p, dw.p, ds.p, y, m, n, k, stream);
            }
        }
        CHECK(cudaStreamEndCapture(stream, &graph));
        CHECK(cudaGraphInstantiate(&exec[tuned], graph, nullptr, nullptr, 0));
        CHECK(cudaGraphDestroy(graph));
        CHECK(cudaGraphLaunch(exec[tuned], stream));
    }
    CHECK(cudaStreamSynchronize(stream));
    auto a = actual.get(size), b = ref.get(size);
    if (std::memcmp(a.data(), b.data(), size*sizeof(B)) ||
        !std::all_of(a.begin()+guard, a.end()-guard, [](B v) { return std::isfinite(float(v)); })) {
        fprintf(stderr, "W8 prefill mismatch M=%d N=%d K=%d\n", m, n, k);
        std::exit(1);
    }
    if (bench) {
        char label[90];
        std::snprintf(label, sizeof(label), "w8_prompt n=%d k=%d", n, k);
        time_graph_pair(label, stream, exec, m, calls);
    }
    for (auto g : exec) CHECK(cudaGraphExecDestroy(g));
    CHECK(cudaStreamDestroy(stream));
}

static void test_w8_prefill(bool bench, bool tiny = false) {
    if (tiny) {
        check_w8_prompt<16>(17, 64, 256, false, true);
        check_w8_prompt<32>(53, 64, 256, false, true);
        check_w8_prompt<64>(95, 64, 256, false, true);
    } else {
        check_w8_prompt<16>(16, 1024, 2048, bench, false);
        check_w8_prompt<16>(32, 4096, 2048, bench, false);
        check_w8_prompt<16>(65, 2048, 4096, bench, false);
        check_w8_prompt<16>(97, 256, 8192, bench, false);
        check_w8_prompt<16>(512, 256, 8192, bench, false);
        check_w8_prompt<32>(63, 8192, 256, bench, false);
        check_w8_prompt<32>(129, 2048, 4096, bench, false);
        check_w8_prompt<64>(128, 8192, 256, bench, false);
        check_w8_prompt<64>(257, 2048, 4096, bench, false);
        check_w8_prompt<64>(512, 4096, 2048, bench, false);
    }
    puts("W8 prompt projections vs WMMA with graph replay and guards EXACT");
}

// GDN and QSA both project a 4096-wide row back to the hidden dimension.
// Compare each graph to serial one-token decode, including unused row slots.
static void test_w8_attention_output(bool bench) {
    using namespace qwen4;
    using B = __nv_bfloat16;
    constexpr int N = ModelConfig::HIDDEN_SIZE, K = ModelConfig::LIN_VAL_DIM;
    static_assert(N == 2048 && K == ModelConfig::ATTN_Q_DIM);
    constexpr int capacity = 8 * N + 32;
    std::mt19937 rng(9048);
    std::vector<B> in(8 * K);
    std::vector<uint32_t> packed(N * K / 4);
    std::vector<uint16_t> scale(N * K / 128);
    for (auto& x : in) x = __float2bfloat16((int(rng() % 8193) - 4096) / 4096.f);
    for (auto& w : packed) w = rng();
    for (auto& s : scale) s = 0x1000 + (rng() & 0x7ff);
    Buffer<B> x(in.size()), y(capacity), ref(8 * N);
    Buffer<uint32_t> w(packed.size());
    Buffer<uint16_t> s(scale.size());
    x.put(in);
    w.put(packed);
    s.put(scale);
    for (int t = 0; t < 8; ++t)
        launch_w8a16_linear(x.p + t * K, w.p, s.p, ref.p + t * N, 1, N, K, nullptr);
    auto serial = ref.get(8 * N);
    cudaStream_t stream;
    CHECK(cudaStreamCreate(&stream));
    const int calls = bench ? ModelConfig::NUM_LAYERS : 1;
    for (int rows = 2; rows <= 8; ++rows) {
        cudaGraphExec_t exec[2];
        for (int tuned : {0, 1}) {
            CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            for (int i = 0; i < calls; ++i) {
                B* out = y.p + 16;
                if (tuned)
                    launch_w8a16_linear(x.p, w.p, s.p, out, rows, N, K, stream, true);
                else
                    dispatch_verify_w8_rows(rows, [&]<int T>() {
                        // The prior fixed-shape implementation for rows 4..8.
                        // Rows 2..3 still compare unroll-2 to the generic loop.
                        w8a16_linear_kernel<T, true, (T >= 4 ? 2 : 1), (T >= 4)><<<N/4, 128, 0, stream>>>(
                            x.p, w.p, s.p, out, T, N, K);
                    });
            }
            cudaGraph_t graph;
            CHECK(cudaStreamEndCapture(stream, &graph));
            CHECK(cudaGraphInstantiate(&exec[tuned], graph, nullptr, nullptr, 0));
            CHECK(cudaGraphDestroy(graph));
            CHECK(cudaMemsetAsync(y.p, 0xa5, capacity * sizeof(B), stream));
            CHECK(cudaGraphLaunch(exec[tuned], stream));
            CHECK(cudaStreamSynchronize(stream));
            auto result = y.get(capacity);
            for (int i = 0; i < capacity; ++i) {
                uint16_t expected = (i >= 16 && i < 16 + rows*N)
                    ? __bfloat16_as_ushort(serial[i-16]) : 0xa5a5;
                if (__bfloat16_as_ushort(result[i]) != expected) {
                    std::fprintf(stderr, "Attention projection rows=%d tuned=%d index=%d mismatch\n", rows, tuned, i);
                    std::exit(1);
                }
            }
        }
        if (bench) time_graph_pair("w8_output", stream, exec, rows, calls);
        for (auto graph : exec) CHECK(cudaGraphExecDestroy(graph));
    }
    CHECK(cudaStreamDestroy(stream));
    puts("Swift W8 attention output vs serial decode, 2..8 rows and guards EXACT");
}

// Compare the verifier dispatch with the original fused pair, including the
// rounded SiLU intermediate. The final mixer omits both injection pointers.
static void test_hc_verify(bool bench) {
    using namespace qwen4;
    using BF = __nv_bfloat16;
    constexpr int C = 4, H = 2048, D = C * H, R = 256, words = D * R / 4, scales = D * R / 128;
    // Eight sets of projections cycle through 32 MiB of W8 weights.
    const int banks = bench ? 8 : 1;
    const int capacity = 8 * (bench ? 64 : 1);
    Buffer<BF> input(capacity*D), up(8*D);
    Buffer<uint32_t> down(banks*words), wup(banks*words);
    Buffer<uint16_t> sd(banks*scales), su(banks*scales), inject(banks*C*D);
    std::mt19937 rng(1201);
    auto value = [&] { return (int(rng()%8193) - 4096) / 2048.f; };
    std::vector<BF> x(capacity*D);
    for (auto& v : x) v = __float2bfloat16(value());
    for (size_t i = 0; i < x.size(); i += 129) {
        // Alternate signs on zeros and the smallest BF16 subnormals.
        x[i] = __ushort_as_bfloat16(((i & 1) << 15) | ((i >> 1) & 1));
    }
    input.put(x);
    std::vector<uint32_t> w(banks*words);
    for (auto* dst : {&down, &wup}) {
        for (auto& v : w) v = rng();
        dst->put(w);
    }
    std::vector<uint16_t> s(banks*scales);
    for (auto* dst : {&sd, &su}) {
        for (auto& v : s) v = 0x0400 + rng() % 0x1200; // finite positive FP16 scales
        dst->put(s);
    }
    std::vector<uint16_t> gates(banks*C*D);
    for (auto& v : gates) v = __bfloat16_as_ushort(__float2bfloat16(value()/64));
    inject.put(gates);

    struct Output {
        Buffer<BF> mid, mixed;
        Buffer<float> gates;
        explicit Output(int n) : mid(n*R), mixed(n*H), gates(n*C) {}
    } ref(capacity), got(capacity);
    cudaStream_t stream;
    CHECK(cudaStreamCreate(&stream));
    for (int rows = 2; rows <= 8; ++rows) for (bool add : {false, true}) {
        const int calls = bench && add && (rows <= 5 || rows == 8) ? 64 : 1;
        const int n = calls * rows;
        cudaGraphExec_t exec[2];
        for (int tuned : {0, 1}) {
            auto& out = tuned ? got : ref;
            // A missing write must not inherit the previous shape's output.
            const int poison = tuned ? 0xcd : 0xff;
            CHECK(cudaMemsetAsync(out.mid.p, poison, n*R*sizeof(BF), stream));
            CHECK(cudaMemsetAsync(out.mixed.p, poison, n*H*sizeof(BF), stream));
            CHECK(cudaMemsetAsync(out.gates.p, poison, n*C*sizeof(float), stream));
            CHECK(cudaStreamSynchronize(stream));
            CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            for (int f = 0; f < calls; ++f) {
                int b = f % banks, t = f * rows;
                auto* in = input.p + t*D;
                auto* dw = down.p + b*words;
                auto* ds = sd.p + b*scales;
                auto* uw = wup.p + b*words;
                auto* us = su.p + b*scales;
                auto* iw = add ? inject.p + b*C*D : nullptr;
                auto* mid = out.mid.p + t*R;
                auto* mixed = out.mixed.p + t*H;
                auto* gate = add ? out.gates.p + t*C : nullptr;
                int blocks = R + (add ? C : 0);
                if (tuned) {
                    launch_hc_mix_and_inject_w8(in, dw, ds, uw, us, iw, mid, up.p,
                                                mixed, gate, rows, C, H, R, stream);
                } else if (rows <= 5) {
                    hc_down_silu_inject_w8_kernel<5><<<blocks, 256, 0, stream>>>(
                        in, dw, ds, iw, mid, gate, rows, R, C, D);
                    hc_up_sigmoid_mix_w8_kernel<5><<<H/8, 128, 0, stream>>>(
                        mid, uw, us, in, mixed, rows, C, H, R);
                } else {
                    hc_down_silu_inject_w8_kernel<8><<<blocks, 256, 0, stream>>>(
                        in, dw, ds, iw, mid, gate, rows, R, C, D);
                    hc_up_sigmoid_mix_w8_kernel<8><<<H/8, 128, 0, stream>>>(
                        mid, uw, us, in, mixed, rows, C, H, R);
                }
            }
            cudaGraph_t graph;
            CHECK(cudaStreamEndCapture(stream, &graph));
            CHECK(cudaGraphInstantiate(&exec[tuned], graph, nullptr, nullptr, 0));
            CHECK(cudaGraphDestroy(graph));
            CHECK(cudaGraphLaunch(exec[tuned], stream));
            CHECK(cudaStreamSynchronize(stream));
        }
        auto check = [&](const char* name, auto& a, auto& b, int count) {
            auto expected = a.get(count), actual = b.get(count);
            if (std::memcmp(expected.data(), actual.data(), count * sizeof(expected[0]))) {
                fprintf(stderr, "HC %s mismatch rows=%d inject=%d\n", name, rows, int(add));
                std::exit(1);
            }
        };
        check("down", ref.mid, got.mid, n*R);
        check("mix", ref.mixed, got.mixed, n*H);
        if (add) check("injection", ref.gates, got.gates, n*C);
        if (calls > 1) time_graph_pair("hc", stream, exec, rows, calls);
        for (auto graph : exec) CHECK(cudaGraphExecDestroy(graph));
    }
    CHECK(cudaStreamDestroy(stream));
    puts("HC W8 verifier rows 2..8, BF16 SiLU and mix, optional FP32 injection EXACT");
}

// Compare against the original scalar mix and 256-thread gate reduction.
// Offset the 129-row output by one BF16 to exercise the unaligned fallback.
static void test_hc_prefill(bool bench, bool tiny = false) {
    using namespace qwen4;
    using B = __nv_bfloat16;
    constexpr int C = 4, H = 2048, D = C*H, guard = 32;
    const int calls = bench ? 8 : 1, capacity = (tiny ? 128 : 512) * calls;
    Buffer<B> x(capacity*D), up(capacity*D), mix[2] = {
        Buffer<B>(capacity*H + 2*guard+1), Buffer<B>(capacity*H + 2*guard+1)};
    Buffer<float> gates[2] = {Buffer<float>(capacity*C + 2*guard), Buffer<float>(capacity*C + 2*guard)};
    Buffer<uint16_t> weights(calls*C*D);
    std::mt19937 rng(9435);
    std::vector<B> input(capacity*D);
    auto value = [&](float scale) { return __float2bfloat16((int(rng()%16385) - 8192) * scale); };
    for (auto& v : input) v = value(1.f/4096);
    for (size_t i = 0; i < input.size(); i += 129)
        input[i] = __ushort_as_bfloat16(((i & 1) << 15) | ((i >> 1) & 1));
    x.put(input);
    for (auto& v : input) v = value(1.f/1024);
    up.put(input);
    std::vector<uint16_t> w(calls*C*D);
    for (auto& v : w) v = __bfloat16_as_ushort(value(1.f/131072));
    weights.put(w);

    cudaStream_t stream;
    CHECK(cudaStreamCreate(&stream));
    for (int rows : {16, 32, 127, 128, 129, 257, 512}) for (bool add : {false, true}) {
        if ((tiny && (rows != 128 || !add)) || (bench && rows == 129)) continue;
        const int pad = guard + (rows == 129);
        const int nm = rows*calls*H + pad + guard, ng = rows*calls*C + 2*guard;
        cudaGraphExec_t exec[2];
        for (int tuned : {0, 1}) {
            CHECK(cudaMemsetAsync(mix[tuned].p, 0xff, nm*sizeof(B), stream));
            CHECK(cudaMemsetAsync(gates[tuned].p, 0xff, ng*sizeof(float), stream));
            CHECK(cudaStreamSynchronize(stream));
            CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            for (int f = 0; f < calls; ++f) {
                const int t = f*rows;
                auto* in = x.p + t*D;
                auto* u = up.p + t*D;
                auto* iw = add ? weights.p + f*C*D : nullptr;
                auto* out = mix[tuned].p + pad + t*H;
                auto* gate = add ? gates[tuned].p + guard + t*C : nullptr;
                if (tuned) {
                    launch_hc_mix_and_gates(u, in, iw, out, gate, rows, C, H, stream);
                } else {
                    hc_sigmoid_mix_mean_kernel<false><<<rows*H/256, 256, 0, stream>>>(u, in, out, rows, C, H);
                    if (add) hc_inject_weights_kernel<false><<<dim3(C, rows), 256, 0, stream>>>(
                        in, iw, gate, rows, C, D);
                }
            }
            cudaGraph_t graph;
            CHECK(cudaStreamEndCapture(stream, &graph));
            CHECK(cudaGraphInstantiate(&exec[tuned], graph, nullptr, nullptr, 0));
            CHECK(cudaGraphDestroy(graph));
            CHECK(cudaGraphLaunch(exec[tuned], stream));
            CHECK(cudaStreamSynchronize(stream));
        }
        if (std::memcmp(mix[0].get(nm).data(), mix[1].get(nm).data(), nm*sizeof(B)) ||
            std::memcmp(gates[0].get(ng).data(), gates[1].get(ng).data(), ng*sizeof(float))) {
            std::fprintf(stderr, "HC prefill mismatch rows=%d inject=%d\n", rows, int(add));
            std::exit(1);
        }
        if (bench) time_graph_pair(add ? "hc_mix_gates" : "hc_mix", stream, exec, rows, calls);
        for (auto g : exec) CHECK(cudaGraphExecDestroy(g));
    }
    CHECK(cudaStreamDestroy(stream));
    puts("HC prefill BF16 mix, optional FP32 gates and guards EXACT");
}

// Constant magnitudes make the normalized BF16 keys and queries exact.
// Vary their signs to cover positive, negative and zero gate correlations.
static void test_ple_gate() {
    using namespace qwen4;
    using BF = __nv_bfloat16;
    constexpr int T = 3, C = ModelConfig::HC_COUNT, H = ModelConfig::HIDDEN_SIZE, D = C * H;
    constexpr float eps = ModelConfig::RMS_EPS;
    auto bits = [](float v) { return __bfloat16_as_ushort(__float2bfloat16(v)); };
    std::vector<BF> q(T*D), k(T*D), v(T*H);
    std::vector<uint16_t> wk(D), wq(D), wc(D), gated(T*D), normalized(T*D);
    for (int t = 0; t < T; ++t) {
        const float amplitude = float(1 << t);
        for (int i = 0; i < H; ++i)
            v[t*H+i] = __float2bfloat16(amplitude * (i & 1 ? -1.f : 1.f) * (i & 2 ? .5f : 1.f));
        for (int s = 0; s < C; ++s) {
            const float ks = (s+1) * .5f, qs = s & 1 ? .5f : 1.f;
            const int positive = H/2 + 32*(s+t-2);
            const float g = (2*positive-H) * ks * qs / std::sqrt(float(H));
            const float root = std::copysign(std::sqrt(std::max(std::fabs(g), 1e-6f)), g);
            const float gate = 1.f / (1.f + std::exp(-root));
            // Half of each row has half the amplitude of the other half.
            const float peak = __bfloat162float(__float2bfloat16(gate * amplitude));
            const float inv = 1.f / std::sqrt(.625f * peak * peak + eps);
            for (int i = 0; i < H; ++i) {
                const int j = s*H+i, idx = t*D+j;
                k[idx] = __float2bfloat16(float(s+1));
                q[idx] = __float2bfloat16((i < positive ? 1.f : -1.f) * (t+1));
                const float conv = .5f + .25f * ((s+i) % 4);
                wk[j] = bits(ks-1.f);
                wq[j] = bits(qs-1.f);
                wc[j] = bits(conv-1.f);
                const BF y = __float2bfloat16(gate * __bfloat162float(v[t*H+i]));
                gated[idx] = __bfloat16_as_ushort(y);
                normalized[idx] = bits(__bfloat162float(y) * inv * conv);
            }
        }
    }
    Buffer<BF> dq(T*D), dk(T*D), dv(T*H), dg(T*D), dn(T*D);
    Buffer<uint16_t> dwk(D), dwq(D), dwc(D);
    dq.put(q); dk.put(k); dv.put(v); dwk.put(wk); dwq.put(wq); dwc.put(wc);
    for (int rows : {1, T}) {
        CHECK(cudaMemset(dg.p, 0xff, rows*D*sizeof(BF)));
        CHECK(cudaMemset(dn.p, 0xff, rows*D*sizeof(BF)));
        launch_ple_gate_and_norm(dq.p, dk.p, dv.p, dwk.p, dwq.p, dwc.p,
                                 dg.p, dn.p, rows, C, H, eps, 0);
        CHECK(cudaGetLastError());
        auto gate = dg.get(rows*D), norm = dn.get(rows*D);
        for (int i = 0; i < rows*D; ++i) {
            if (__bfloat16_as_ushort(gate[i]) != gated[i] || __bfloat16_as_ushort(norm[i]) != normalized[i]) {
                fprintf(stderr, "PLE mismatch rows=%d token=%d stream=%d channel=%d\n",
                        rows, i/D, i/H%C, i%H);
                std::exit(1);
            }
        }
    }
    puts("PLE gated and normalized BF16 outputs, rows 1 and 3 EXACT");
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
    for (int t=0; t<T; ++t) for (int j=0; j<ns[t]; ++j) if (j%13 || t == 6) sel[t*S+j] = (j*17)%L;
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
        {
            auto a = tuned.get(T*H);
            qsa_sparse_gqa_kernel<MODE,8,4><<<dim3(4,T),256>>>(
                dq.p,dg.p,cache,cache,ds.p,ds.p,dsel.p,dns.p,T,S,tuned.p,bt);
            auto b = tuned.get(T*H);
            if (std::memcmp(a.data(), b.data(), T*H*sizeof(a[0]))) {
                fprintf(stderr, "QSA grouped prefill differs (mode=%d paged=%d)\n", MODE, paged);
                std::exit(1);
            }
            if constexpr (MODE == 4) CHECK(cudaMemset(dsplit.p, 0, split_size*sizeof(float)));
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

// Exercise both implementations directly so a dispatch change cannot turn
// the comparison into two calls to the same kernel.
template<int MODE> static void test_qsa_pair(bool bench) {
    using namespace qwen4;
    using BF = __nv_bfloat16;
    constexpr int T = 8, S = ModelConfig::IDX_MAX_SELECTED, L = 8192;
    constexpr int H = ModelConfig::ATTN_Q_DIM, heads = ModelConfig::ATTN_Q_HEADS;
    constexpr int slots = L * ModelConfig::ATTN_KV_HEADS, pages = L / ModelConfig::KV_BLOCK_SIZE;
    constexpr int splits = 40, stride = heads * splits * 260;
    std::mt19937 rng(1751);
    auto bf = [&] { return __float2bfloat16((int(rng() % 4097) - 2048) / 2048.f); };
    Buffer<BF> q(T*H), gate(T*H), ref(T*H), got(T*H);
    for (auto* d : {&q, &gate}) {
        std::vector<BF> x(T*H);
        std::generate(x.begin(), x.end(), bf);
        d->put(x);
    }
    // Independent K/V data and scales catch swapped or mis-strided loads.
    constexpr int words = slots * (MODE == 0 ? 256 : 128);
    Buffer<uint16_t> k(words), v(words), ks(slots), vs(slots);
    for (auto* d : {&k, &v}) {
        std::vector<uint16_t> x(words);
        for (auto& a : x) a = MODE == 0 ? __bfloat16_as_ushort(bf()) : uint16_t(rng());
        d->put(x);
    }
    for (auto* d : {&ks, &vs}) {
        std::vector<uint16_t> x(slots);
        float scale = 0.007f;
        if (MODE == 2 || (MODE == 3 && d == &vs)) scale = 0.5f;
        if (MODE == 4 && d == &vs) scale = 0.05f;
        for (auto& a : x) a = __half_as_ushort(__float2half(scale * (128 + rng()%256) / 256.f));
        d->put(x);
    }
    Buffer<int> indices(T*S), counts(T), table(pages);
    std::vector<int> sel(T*S), map(pages);
    for (int b = 0; b < pages; ++b) map[b] = (73*b + 39) % pages;
    table.put(map);
    Buffer<float> partial(T*stride), tiled(T*stride);
    cudaStream_t stream;
    CHECK(cudaStreamCreate(&stream));
    auto run = [&](int rows, int length, bool paged) {
        const int calls = !bench ? 1 : length == 128 ? 32 : 8;
        if (bench) counts.put(std::vector<int>(rows, length));
        else counts.put({0, 1, 7, 39, 40, 321, 2048, S});
        // Four contiguous positions per selected block, including a tail.
        for (int t = 0; t < rows; ++t) for (int j = 0; j < S; ++j) {
            int group = j / 4 * (L / 4 - 1) / (length / 4);
            sel[t*S+j] = (j >= length || (!bench && (j+t)%13 == 5)) ? -1 : 4*group + j%4;
        }
        indices.put(sel);
        cudaGraphExec_t exec[2];
        auto capture = [&]<bool tuned>() {
            auto* tmp = tuned ? tiled.p : partial.p;
            auto* out = tuned ? got.p : ref.p;
            // Both kernels leave two padding floats untouched per split.
            CHECK(cudaMemsetAsync(tmp, 0xa5, rows*stride*sizeof(float), stream));
            CHECK(cudaMemsetAsync(out, tuned ? 0xcd : 0xff, rows*H*sizeof(BF), stream));
            CHECK(cudaStreamSynchronize(stream));
            CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            for (int i = 0; i < calls; ++i) {
                qsa_sparse_gqa_splitk_kernel<MODE,splits,tuned><<<dim3(2,splits,rows),256,0,stream>>>(
                    q.p, k.p, v.p, MODE ? ks.p : nullptr, MODE ? vs.p : nullptr,
                    indices.p, counts.p, rows, S, tmp, paged ? table.p : nullptr);
                qsa_sparse_gqa_splitk_merge_kernel<MODE,splits,tuned><<<dim3(heads,rows),tuned ? 256 : 32,0,stream>>>(
                    tmp, gate.p, rows, out);
            }
            cudaGraph_t graph;
            CHECK(cudaStreamEndCapture(stream, &graph));
            CHECK(cudaGraphInstantiate(&exec[tuned], graph, nullptr, nullptr, 0));
            CHECK(cudaGraphDestroy(graph));
            CHECK(cudaGraphLaunch(exec[tuned], stream));
            CHECK(cudaStreamSynchronize(stream));
        };
        capture.template operator()<false>();
        capture.template operator()<true>();
        auto compare_bits = [&](const char* part, auto& a, auto& b, int n) {
            auto x = a.get(n), y = b.get(n);
            if (std::memcmp(x.data(), y.data(), n*sizeof(x[0]))) {
                fprintf(stderr, "QSA %s mismatch mode=%d rows=%d selected=%d paged=%d\n",
                        part, MODE, rows, length, paged);
                std::exit(1);
            }
        };
        compare_bits("split", partial, tiled, rows*stride);
        compare_bits("merge", ref, got, rows*H);
        if (!bench && !paged) {
            // Empty, invalid and masked splits must not read stale values.
            auto poison = partial.get(rows*stride);
            for (int h = 0; h < rows*heads; ++h) {
                for (int i : {0, 2, 33}) {
                    float* p = poison.data() + (h*splits + i)*260;
                    std::fill_n(p, 256, NAN);
                    p[256] = -FLT_MAX;
                    p[257] = i == 0 ? NAN : i == 2 ? 0.f : -1.f;
                }
            }
            partial.put(poison);
            qsa_sparse_gqa_splitk_merge_kernel<MODE,splits><<<dim3(heads,rows),32>>>(
                partial.p, gate.p, rows, ref.p);
            qsa_sparse_gqa_splitk_merge_kernel<MODE,splits,true><<<dim3(heads,rows),256>>>(
                partial.p, gate.p, rows, got.p);
            compare_bits("invalid split", ref, got, rows*H);
        }
        if (bench) {
            char label[64];
            std::snprintf(label, sizeof(label), "qsa mode=%d selected=%d paged=%d", MODE, length, paged);
            time_graph_pair(label, stream, exec, rows, calls);
        }
        for (auto graph : exec) CHECK(cudaGraphExecDestroy(graph));
    };
    if (bench) {
        for (int length : {128, 1024, S}) for (int rows : {1, 3, 8}) run(rows, length, true);
    } else {
        for (bool paged : {false, true}) run(T, S, paged);
        printf("QSA mode=%d flat and paged, tiled 40 splits and parallel merge EXACT\n", MODE);
    }
    CHECK(cudaStreamDestroy(stream));
}

static void test_qsa_pairs(bool bench) {
    test_qsa_pair<0>(bench); test_qsa_pair<1>(bench); test_qsa_pair<2>(bench);
    test_qsa_pair<3>(bench); test_qsa_pair<4>(bench);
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
    moe_grouped_gate_up_mma_kernel<<<dim3(I/64,moe_prefill_slots(E,T*K)),128>>>(
        x.p, offsets.p, ids.p, w.p, scales.p, got.p, H, I, K, E);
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
            fprintf(stderr, "QSA selection mismatch at %d tokens (radix=%d)\n", n, radix);
            std::exit(1);
        }
    }
    CHECK(cudaGraphExecDestroy(exec)); CHECK(cudaGraphDestroy(graph)); CHECK(cudaStreamDestroy(stream));
    puts("Parallel key compression and dynamic score grid through 262144 tokens: EXACT");
    {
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
                                          big.p, full.p, a.p, blocks, 0, radix);
            launch_qsa_indexer_score_topk(qk.p, keys.p, nullptr, end - rows, rows, 512,
                                          small.p, tiled.p, b.p, blocks, 0, radix, 3 * (end / 4));
            if (big.get(rows * blocks) != old.get(rows * blocks) ||
                a.get(rows) != b.get(rows) || full.get(slots) != tiled.get(slots)) {
                fprintf(stderr, "Tiled selection mismatch ending at %d tokens\n", end);
                std::exit(1);
            }
        }
        puts("Tiled vs full QSA selection through 262144 tokens: EXACT");
    }
}

// Replay every accepted prefix in FP32. The state multiply rounds before
// the rank-one update. Comparing bytes also checks signed zeros and guards.
static void check_gdn_commit(std::mt19937& rng, int nk, int nv, int d, int layers,
                             int steps, int pad, bool bench) {
    using namespace qwen4;
    auto random = [&](size_t count, float lo, float hi) {
        std::vector<float> v(count);
        std::uniform_real_distribution<float> dist(lo, hi);
        for (auto& f : v) f = dist(rng);
        return v;
    };
    const size_t cells = size_t(layers)*nv*d*d, count = cells + 2*pad, bytes = count*sizeof(float);
    auto initial = random(count, -1.f, 1.f), decay = random(layers*steps*nv, .75f, 1.f);
    auto keys = random(layers*steps*nk*d, -.125f, .125f);
    auto delta = random(layers*steps*nv*d, -.125f, .125f);
    std::memset(initial.data(), 0xff, pad*sizeof(float));
    std::memset(initial.data()+pad+cells, 0xff, pad*sizeof(float));
    // The first three probes distinguish -0, an unfused key*delta, and
    // an incorrectly contracted state*decay. Both heads share one key.
    constexpr float eps = 0x1p-23f;
    initial[pad] = -0.f; initial[pad+1] = 1.f; initial[pad+d*d+d+2] = 1.f + eps;
    decay[0] = 1.f; decay[1] = 1.f - eps;
    keys[0] = 1.f + eps; keys[1] = 1.f;
    delta[0] = -0.f; delta[1] = eps - 1.f; delta[d+2] = -1.f;
    Buffer<float> seed(count), src(count), dst(count), a(decay.size()), k(keys.size()), b(delta.size());
    seed.put(initial); a.put(decay); k.put(keys); b.put(delta);
    cudaStream_t stream;
    CHECK(cudaStreamCreate(&stream));
    auto expected = initial;
    for (int t = 0; t < steps; ++t) {
        for (int l = 0; l < layers; ++l) {
            int r = l*steps + t;
            for (int h = 0; h < nv; ++h)
                for (int row = 0; row < d; ++row)
                    for (int v = 0; v < d; ++v) {
                        float& cell = expected[pad + ((l*nv + h)*d + row)*d + v];
                        cell = std::fma(keys[(r*nk + h/(nv/nk))*d + row],
                                        delta[(r*nv + h)*d + v], cell * decay[r*nv + h]);
                    }
        }
        const int keep = t + 1;
        for (bool alias : {true, false}) {
            auto& out = alias ? src : dst;
            auto reset = [&] {
                CHECK(cudaMemcpyAsync(src.p, seed.p, bytes, cudaMemcpyDeviceToDevice, stream));
                if (!alias) CHECK(cudaMemsetAsync(dst.p, 0xff, bytes, stream));
            };
            auto run = [&](bool tuned) {
                if (tuned)
                    launch_commit_compact_gdn(src.p+pad, a.p, k.p, b.p, out.p+pad,
                                              nk, nv, d, keep, stream, layers, steps);
                else
                    commit_compact_gdn_kernel<<<dim3((d+1)/2, nv, layers), dim3(d, 2), 0, stream>>>(
                        src.p+pad, a.p, k.p, b.p, out.p+pad, nk, nv, d, keep, steps);
            };
            for (int tuned = bench ? 0 : 1; tuned <= 1; ++tuned) {
                reset();
                run(tuned);
                CHECK(cudaGetLastError());
                CHECK(cudaStreamSynchronize(stream));
                auto got = out.get(count);
                if (std::memcmp(got.data(), expected.data(), bytes)) {
                    size_t i = 0;
                    while (i < count && !std::memcmp(&got[i], &expected[i], sizeof(float))) ++i;
                    fprintf(stderr, "Compact GDN d=%d layers=%d keep=%d pad=%d alias=%d tuned=%d "
                                    "mismatch at %zu, expected %a got %a\n",
                            d, layers, keep, pad, alias, tuned, i, expected[i], got[i]);
                    std::exit(1);
                }
                if (!alias && std::memcmp(src.get(count).data(), initial.data(), bytes)) {
                    fprintf(stderr, "Compact GDN modified distinct backup at keep=%d\n", keep);
                    std::exit(1);
                }
            }
            if (!bench) continue;
            // Production commits run after acceptance, outside graph replay.
            // Give both variants identical initial state for every sample.
            constexpr int calls = 4;
            cudaEvent_t start, stop;
            CHECK(cudaEventCreate(&start));
            CHECK(cudaEventCreate(&stop));
            for (int pair = -2; pair < 12; ++pair) {
                for (int order : {0, 1}) {
                    const int tuned = (pair & 1) ^ order;
                    reset();
                    CHECK(cudaEventRecord(start, stream));
                    for (int i = 0; i < calls; ++i) run(tuned);
                    CHECK(cudaEventRecord(stop, stream));
                    CHECK(cudaEventSynchronize(stop));
                    float ms;
                    CHECK(cudaEventElapsedTime(&ms, start, stop));
                    if (pair >= 0)
                        printf("commit alias=%d keep=%d pair=%d order=%d tuned=%d calls=%d us=%.6f\n",
                               alias, keep, pair, order, tuned, calls, ms*1000.0/calls);
                }
            }
            CHECK(cudaEventDestroy(start));
            CHECK(cudaEventDestroy(stop));
        }
    }
    CHECK(cudaStreamDestroy(stream));
    printf("Compact GDN layers=%d heads=%d/%d d=%d pad=%d cells=%zu separate and in-place 1..%d EXACT\n",
           layers, nk, nv, d, pad, cells, steps);
}

static void test_compact_commit(std::mt19937& rng) {
    using C = qwen4::ModelConfig;
    constexpr int steps = 8, layers = 3;
    check_gdn_commit(rng, 2, 4, 128, layers, steps, 4, false);
    check_gdn_commit(rng, 2, 4, 37, layers, 5, 4, false);
    for (int pad : {64, 1}) // preserve cudaMalloc alignment or offset by one float
        check_gdn_commit(rng, C::LIN_K_HEADS, C::LIN_V_HEADS, C::LIN_HEAD_DIM, 1, steps, pad, false);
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

int main(int argc, char** argv) {
    if (argc == 2 && !std::strcmp(argv[1], "--racecheck-ple")) {
        test_ple_gate();
        test_w8_prefill(false, true);
        test_hc_prefill(false, true);
        test_w8_hc_down(true);
        return 0;
    }
    if (argc == 2 && !std::strcmp(argv[1], "--bench-hc-prefill")) {
        test_hc_prefill(true);
        return 0;
    }
    if (argc == 2 && !std::strcmp(argv[1], "--bench-hc")) {
        test_hc_verify(true);
        return 0;
    }
    if (argc == 2 && !std::strcmp(argv[1], "--bench-hc-single")) {
        test_hyper_connections(true);
        return 0;
    }
    if (argc == 2 && !std::strcmp(argv[1], "--bench-w8-output")) {
        test_w8_attention_output(true);
        return 0;
    }
    if (argc == 2 && !std::strcmp(argv[1], "--bench-w8-prompt")) {
        test_w8_prefill(true);
        return 0;
    }
    if (argc == 2 && !std::strcmp(argv[1], "--bench-qsa")) {
        test_qsa_pairs(true);
        return 0;
    }
    if (argc == 2 && !std::strcmp(argv[1], "--bench-commit")) {
        using C = qwen4::ModelConfig;
        std::mt19937 rng(43127);
        check_gdn_commit(rng, C::LIN_K_HEADS, C::LIN_V_HEADS, C::LIN_HEAD_DIM, C::NUM_LINEAR, 8, 64, true);
        return 0;
    }
    if (argc != 1) {
        fprintf(stderr, "Usage: %s [--bench-hc|--bench-hc-single|--bench-hc-prefill|--bench-qsa|--bench-commit|--bench-w8-output|--bench-w8-prompt|--racecheck-ple]\n", argv[0]);
        return 2;
    }
    std::mt19937 rng(721);
    test_mixed_layout(); test_argmax(); test_long_row(rng); test_router(rng); test_hyper_connections();
    test_hc_verify(false);
    test_hc_prefill(false);
    test_ple_gate();
    test_router_order();
    test_attention<0>(rng); test_attention<1>(rng); test_attention<2>(rng);
    test_expert_offsets(); test_paired_experts(rng); test_indexer_grid(rng, false); test_indexer_grid(rng, true);
    test_compact_commit(rng); test_w8_prompt_tiles(2049); test_w8_prompt_tiles(2048);
    test_w8_prefill(false); test_w8_verify(rng); test_w8_hc_down();
    test_w8_attention_output(false);
    test_attention<3>(rng); test_attention<4>(rng);
    test_qsa_pairs(false);
    puts("ALL DECODE REDUCTION TESTS PASSED");
}
