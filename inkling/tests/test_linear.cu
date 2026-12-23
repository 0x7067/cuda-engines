// Link against each revision of kernels.o and diff the "linear" lines.
// --bench adds CUDA event samples for the same production shapes.
#include "kernels.cuh"
#include "weights.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <vector>

namespace {
using BF = __nv_bfloat16;
using Config = inkling::InklingConfig;
constexpr float cap = Config::FINAL_LOGIT_SOFTCAP;
constexpr int reference_rows = 9; // Always selects the original 16-row MMA tile.

#define CHECK(call) do { auto err = (call); if (err != cudaSuccess) { \
    std::fprintf(stderr, "line %d: %s\n", __LINE__, cudaGetErrorString(err)); std::exit(1); \
} } while (0)

template<class T> struct Buffer {
    T* p;
    explicit Buffer(size_t n) { CHECK(cudaMalloc(&p, n*sizeof(T))); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { cudaFree(p); }
    void put(const std::vector<T>& x) {
        CHECK(cudaMemcpy(p, x.data(), x.size()*sizeof(T), cudaMemcpyHostToDevice));
    }
    std::vector<T> get(size_t n) const {
        std::vector<T> x(n);
        CHECK(cudaMemcpy(x.data(), p, n*sizeof(T), cudaMemcpyDeviceToHost));
        return x;
    }
};

__host__ __device__ uint32_t mix(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    return x ^ (x >> 16);
}

// Independent integer dot products. Even the sum of absolute products is
// below 2^24. Every intermediate is exactly representable before tanh.
static void check_cpu(int K, int N = 67) {
    constexpr int M = 8;
    const int ldx = K + 8, ldy = N + 5;
    std::vector<BF> x(M*K), padded(M*ldx), w(N*K);
    std::vector<int8_t> iw(N*K);
    std::vector<float> scale(N), bias(N);
    std::vector<int> dot(M*N);
    for (int n = 0; n < N; ++n) {
        scale[n] = 1.f / (128 << (n % 4));
        bias[n] = (n-32) / 64.f;
        for (int k = 0; k < K; ++k) {
            iw[n*K+k] = int(mix(n*K+k+13) & 255) - 128;
            w[n*K+k] = __float2bfloat16(iw[n*K+k] / 128.f);
        }
    }
    for (int m = 0; m < M; ++m) for (int k = 0; k < K; ++k) {
        int v = int(mix(m*K+k+901) % 31) - 15;
        x[m*K+k] = padded[m*ldx+k] = __float2bfloat16(v / 16.f);
        for (int n = 0; n < N; ++n) dot[m*N+n] += v * iw[n*K+k];
    }
    Buffer<BF> dx(x.size()), dp(padded.size()), dw(w.size()), yb(M*ldy);
    Buffer<int8_t> di(iw.size());
    Buffer<float> ds(N), db(N), yf(M*ldy);
    dx.put(x); dp.put(padded); dw.put(w); di.put(iw); ds.put(scale); db.put(bias);
    for (int rows = 1; rows <= M; ++rows) for (int mode : {0, 1, 2}) {
        int stride = mode ? N : ldy;
        CHECK(cudaMemset(yb.p, 0xff, M*ldy*sizeof(BF)));
        CHECK(cudaMemset(yf.p, 0xff, M*ldy*sizeof(float)));
        if (mode)
            inkling::launch_int8_linear(dx.p, di.p, ds.p, db.p, yb.p, yf.p,
                                        rows, N, K, mode == 2 ? cap : 0.f, nullptr);
        else
            inkling::launch_bf16_gemm(dp.p, dw.p, yb.p, yf.p, rows, N, K, ldx, ldy, nullptr);
        auto b = yb.get(M*ldy);
        auto f = yf.get(M*ldy);
        for (int i = 0; i < M*ldy; ++i) {
            int m = i / stride, n = i % stride;
            if (m >= rows || n >= N) {
                if (!std::isnan(f[i]) || __bfloat16_as_ushort(b[i]) != 0xffff) {
                    std::fprintf(stderr, "Linear padding overwritten at %d\n", i);
                    std::exit(1);
                }
                continue;
            }
            float v = dot[m*N+n] / 16.f;
            float expected = mode ? v * scale[n] + bias[n] : v / 128.f;
            if (mode == 2) expected = cap * std::tanh(expected / cap);
            if (!std::isfinite(f[i]) || std::fabs(f[i]-expected) > (mode == 2 ? 1e-5f : 0.f) ||
                __bfloat16_as_ushort(b[i]) != __bfloat16_as_ushort(__float2bfloat16_rn(f[i]))) {
                std::fprintf(stderr, "Linear mode=%d M=%d K=%d [%d,%d] %.9g vs %.9g\n",
                             mode, rows, K, m, n, f[i], expected);
                std::exit(1);
            }
        }
    }
}

// Fill full-size weights in place. Vary exponents enough to expose changes
// in accumulation order. Bank zero is identical with and without --bench.
template<class T>
__global__ void generate(T* out, int count, unsigned seed) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    uint32_t v = mix(i + seed);
    if constexpr (std::is_same_v<T, BF>)
        out[i] = __ushort_as_bfloat16((v & 0x807f) | ((118 + (v >> 16) % 10) << 7));
    else if constexpr (std::is_same_v<T, float>)
        out[i] = (33 + (v & 255)) / 32768.f;
    else out[i] = int(v & 255) - 128;
}

// Compare all rows to independent launches, including the Q-side tail
// (6552 % 64 == 24) and the separate half-tile dynamic projections.
static void check_qkvr(bool bench) {
    constexpr int H = Config::HIDDEN, Q = Config::Q_SIDE_DIM, V = Config::KV_DIM;
    constexpr int N = Config::QKVR_DIM, Max = 512, D = 32, guard = 64;
    Buffer<BF> w(N*H), wk(D*H), wv(D*H), x(3*Max*H);
    const int size = Max * (N + 2*D) + 6*guard;
    Buffer<BF> ref(size), out(size);
    auto fill = [](Buffer<BF>& buf, int n, unsigned seed) {
        generate<<<(n+255)/256,256>>>(buf.p, n, seed);
    };
    fill(w, N*H, 998);
    fill(wk, D*H, 323);
    fill(wv, D*H, 61232);
    fill(x, 3*Max*H, 722);
    CHECK(cudaGetLastError());
    cudaStream_t stream;
    CHECK(cudaStreamCreate(&stream));
    for (int m : {1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 32, 63, 64, 65, 96, 128,
                  129, 160, 192, 193, 257, 384, 385, 512}) {
        for (bool dyn : {false, true}) {
            int k = 3*guard + m*N, v = k + 2*guard + m*D;
            const int count = v + m*D + guard;
            auto run = [&](bool fused) {
                if (fused) {
                    inkling::launch_qkvr(x.p, w.p, out.p + guard,
                                         dyn ? wk.p : nullptr, dyn ? wv.p : nullptr,
                                         dyn ? out.p+k : nullptr, dyn ? out.p+v : nullptr, m, stream);
                    return;
                }
                auto proj = [&](int s, BF* weight, int n, int start, int ld) {
                    inkling::launch_bf16_gemm(x.p + s*m*H, weight, ref.p + start, nullptr,
                                              m, n, H, H, ld, stream);
                };
                proj(0, w.p, Q, guard, N);
                proj(1, w.p+Q*H, V, guard+Q, N);
                proj(2, w.p+(Q+V)*H, V, guard+Q+V, N);
                if (dyn) {
                    proj(1, wk.p, D, k, D);
                    proj(2, wv.p, D, v, D);
                }
            };
            CHECK(cudaMemsetAsync(out.p, 0xff, count*sizeof(BF), stream));
            CHECK(cudaMemsetAsync(ref.p, 0xff, count*sizeof(BF), stream));
            run(false);
            run(true);
            CHECK(cudaGetLastError());
            CHECK(cudaStreamSynchronize(stream));
            auto a = ref.get(count), b = out.get(count);
            if (std::memcmp(a.data(), b.data(), count*sizeof(BF))) {
                std::fprintf(stderr, "QKVR mismatch m=%d dynamic=%d\n", m, int(dyn));
                std::exit(1);
            }
            if (!bench) continue;
            cudaEvent_t start, stop;
            CHECK(cudaEventCreate(&start));
            CHECK(cudaEventCreate(&stop));
            for (int pair = 0; pair < 6; ++pair) {
                for (int order = 0; order < 2; ++order) {
                    bool fused = (pair + order) & 1;
                    run(fused);
                    constexpr int calls = 8;
                    CHECK(cudaEventRecord(start, stream));
                    for (int i = 0; i < calls; ++i) run(fused);
                    CHECK(cudaEventRecord(stop, stream));
                    CHECK(cudaEventSynchronize(stop));
                    float ms;
                    CHECK(cudaEventElapsedTime(&ms, start, stop));
                    std::printf("qkvr m=%d dyn=%d pair=%d order=%d fused=%d us=%.3f\n",
                                m, int(dyn), pair, order, int(fused), ms * 1000 / calls);
                }
            }
            CHECK(cudaEventDestroy(start));
            CHECK(cudaEventDestroy(stop));
        }
    }
    CHECK(cudaStreamDestroy(stream));
    std::puts("QKVR three streams, dynamic K/V and guards vs separate launches M=1..512 EXACT");
}

// A padded destination forces the independent 64x64 MMA path. Compare
// every bit of each batch with it, including the last partial tile.
template<class T>
static void check_projection(int batches, int m, int n, int k, bool bench) {
    constexpr int guard = 32;
    const int rows = batches*m, ld = n+8, total = rows*n + 2*guard;
    Buffer<BF> x(rows*k), w(batches*n*k);
    Buffer<T> ref(rows*ld), y(total);
    generate<<<(rows*k+255)/256,256>>>(x.p, rows*k, 1327);
    generate<<<(batches*n*k+255)/256,256>>>(w.p, batches*n*k, 332);
    CHECK(cudaMemset(y.p, 0xff, total*sizeof(T)));
    auto run = [&](bool fast) {
        auto bf = [](T* p) -> BF* {
            if constexpr (std::is_same_v<T, BF>) return p;
            else return nullptr;
        };
        auto fp = [](T* p) -> float* {
            if constexpr (std::is_same_v<T, float>) return p;
            else return nullptr;
        };
        if (fast) {
            inkling::launch_bf16_bmm(x.p, w.p, bf(y.p+guard), fp(y.p+guard),
                                     batches, m, n, k, nullptr);
        } else for (int s = 0; s < batches; ++s) {
            T* dst = ref.p + s*m*ld;
            inkling::launch_bf16_gemm(x.p+s*m*k, w.p+s*n*k, bf(dst), fp(dst),
                                      m, n, k, k, ld, nullptr);
        }
    };
    run(false);
    run(true);
    CHECK(cudaGetLastError());
    const auto expected = ref.get(rows*ld), got = y.get(total);
    for (int r = 0; r < rows; ++r) {
        const T* row = got.data()+guard+r*n;
        if (std::memcmp(expected.data()+r*ld, row, n*sizeof(T)) ||
            !std::all_of(row, row+n, [](T v){ return std::isfinite(float(v)); })) {
            std::fprintf(stderr, "BF16 projection S=%d M=%d N=%d K=%d failed row %d\n",
                         batches, m, n, k, r);
            std::exit(1);
        }
    }
    unsigned char poison[guard*sizeof(T)];
    std::memset(poison, 0xff, sizeof(poison));
    if (std::memcmp(got.data(), poison, sizeof(poison)) ||
        std::memcmp(got.data()+total-guard, poison, sizeof(poison))) {
        std::fprintf(stderr, "BF16 projection wrote outside output\n");
        std::exit(1);
    }
    // Only time one batch. Three reference launches would skew the result.
    if (!bench || batches > 1) return;
    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    for (int pair = 0; pair < 6; ++pair) for (int order = 0; order < 2; ++order) {
        bool fast = (order+pair) & 1;
        constexpr int calls = 8;
        run(fast);
        CHECK(cudaEventRecord(start));
        for (int i = 0; i < calls; ++i) run(fast);
        CHECK(cudaEventRecord(stop));
        CHECK(cudaEventSynchronize(stop));
        float ms;
        CHECK(cudaEventElapsedTime(&ms, start, stop));
        std::printf("bf16_prefill m=%d n=%d k=%d pair=%d order=%d fast=%d us=%.3f\n",
                    m, n, k, pair, order, int(fast), ms * 1000 / calls);
    }
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
}

static void check_prefill(bool bench, bool small) {
    constexpr int H = Config::HIDDEN, G = Config::GATE_RANK;
    for (int m : {9, 64, 65, 96, 97, 128, 129, 160, 192, 193, 384, 385, 512}) {
        if (small && m != 9 && m != 97) continue;
        check_projection<float>(1, m, Config::NUM_EXPERTS, H, bench);
        if (small) continue;
        check_projection<BF>(1, m, Config::QKVR_DIM, H, bench);
        check_projection<BF>(1, m, H, Config::Q_DIM, bench);
        check_projection<BF>(1, m*24, Config::REL_EXTENT, Config::D_REL, bench);
        for (int s : {1, 3}) {
            check_projection<BF>(s, m, G, 2*H, bench);
            check_projection<float>(s, m, 2*H, G, bench);
        }
    }
    std::puts("BF16 projections vs padded MMA and guards EXACT");
}

// Bias and scales with non-power-of-two denominators exercise the FP32
// epilogue. Both outputs have guards, including all unused rows up to M=9.
static void check_int8_mma(int M, int N, int K, bool graph) {
    constexpr int guard = 16;
    int total = 2*guard + reference_rows*N;
    Buffer<BF> x(reference_rows*K), b(total), ref_b(reference_rows*N);
    Buffer<int8_t> w(N*K);
    Buffer<float> scales(N), bias(N), f(total), ref_f(reference_rows*N);
    std::vector<float> s(N), h(N);
    for (int n = 0; n < N; ++n) {
        s[n] = (13 + mix(n+551)%221) / 32749.f;
        h[n] = (int(mix(n+913)%4001)-2000) / 1079.f;
    }
    scales.put(s);
    bias.put(h);
    cudaStream_t stream;
    CHECK(cudaStreamCreate(&stream));
    auto launch = [&] {
        inkling::launch_int8_linear(x.p, w.p, scales.p, bias.p, b.p+guard, f.p+guard, M, N, K, 0.f, stream);
    };
    cudaGraphExec_t exec = nullptr;
    if (graph) {
        cudaGraph_t captured;
        CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        launch();
        CHECK(cudaStreamEndCapture(stream, &captured));
        CHECK(cudaGraphInstantiate(&exec, captured, nullptr, nullptr, 0));
        CHECK(cudaGraphDestroy(captured));
    }
    CHECK(cudaMemsetAsync(x.p + M*K, 0, (reference_rows-M)*K*sizeof(BF), stream));
    for (int pass = 0; pass < (graph ? 2 : 1); ++pass) {
        generate<<<(M*K+255)/256,256,0,stream>>>(x.p, M*K, 314 + pass*7301);
        generate<<<(N*K+255)/256,256,0,stream>>>(w.p, N*K, 8887 + pass*1531);
        inkling::launch_int8_linear(x.p, w.p, scales.p, bias.p, ref_b.p, ref_f.p,
                                    reference_rows, N, K, 0.f, stream);
        CHECK(cudaMemsetAsync(b.p, 0xa5, total*sizeof(BF), stream));
        CHECK(cudaMemsetAsync(f.p, 0xa5, total*sizeof(float), stream));
        if (graph) CHECK(cudaGraphLaunch(exec, stream));
        else launch();
        CHECK(cudaStreamSynchronize(stream));
        auto compare = [&](const char* type, const auto& actual, const auto& reference) {
            auto got = actual.get(total);
            const size_t bytes = sizeof(got[0]);
            std::vector<uint8_t> expected(total*bytes, 0xa5);
            CHECK(cudaMemcpy(expected.data() + guard*bytes, reference.p, M*N*bytes, cudaMemcpyDeviceToHost));
            if (std::memcmp(got.data(), expected.data(), expected.size()) ||
                !std::all_of(got.begin()+guard, got.begin()+guard+M*N, [](auto v){ return std::isfinite(float(v)); })) {
                std::fprintf(stderr, "INT8 MMA %s output or guard mismatch M=%d N=%d K=%d pass=%d\n",
                             type, M, N, K, pass);
                std::exit(1);
            }
        };
        compare("BF16", b, ref_b);
        compare("FP32", f, ref_f);
    }
    if (graph) CHECK(cudaGraphExecDestroy(exec));
    CHECK(cudaStreamDestroy(stream));
}

// Compare every verification logit with eight single-token reductions.
// Zero softcap selects draft MMA. A negative cap keeps the decode path
// and exposes the exact scaled, biased result before tanhf can hide errors.
static void check_verify_head(int N, bool bench) {
    constexpr int M = Config::DRAFT_BLOCK_SIZE, K = Config::HIDDEN, guard = 32;
    const int total = guard + M*N + guard;
    Buffer<BF> x(M*K);
    Buffer<int8_t> w(N*K);
    Buffer<float> scales(N), bias(N), out(total), ref(M*N);
    cudaStream_t stream;
    CHECK(cudaStreamCreate(&stream));
    for (bool biased : {false, true}) for (float limit : {-1.f, cap}) {
        auto launch = [&](bool singles) {
            int rows = singles ? 1 : M;
            float* y = singles ? ref.p : out.p + guard;
            for (int m = 0; m < M; m += rows)
                inkling::launch_int8_linear(x.p + m*K, w.p, scales.p, biased ? bias.p : nullptr,
                                             nullptr, y + m*N, rows, N, K, limit, stream);
        };
        cudaGraphExec_t exec[2];
        for (int singles : {0, 1}) {
            cudaGraph_t graph;
            CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            launch(singles);
            CHECK(cudaStreamEndCapture(stream, &graph));
            CHECK(cudaGraphInstantiate(&exec[singles], graph, nullptr, nullptr, 0));
            CHECK(cudaGraphDestroy(graph));
        }
        for (int pass = 0; pass < 2; ++pass) {
            std::vector<float> s(N), b(N);
            for (int n = 0; n < N; ++n) {
                s[n] = (11 + mix(n + 83*pass) % 251) / 32749.f;
                b[n] = (int(mix(n + 103*pass) % 8191) - 4095) / 1373.f;
            }
            scales.put(s);
            bias.put(b);
            generate<<<(M*K+255)/256,256,0,stream>>>(x.p, M*K, 314 + 7301*pass);
            generate<<<(N*K+255)/256,256,0,stream>>>(w.p, N*K, 8887 + 1531*pass);
            CHECK(cudaMemsetAsync(ref.p, 0xff, M*N*sizeof(float), stream));
            launch(true);
            CHECK(cudaStreamSynchronize(stream));
            auto expected = ref.get(M*N);
            std::vector<uint8_t> guarded(total*sizeof(float), 0xa5);
            std::memcpy(guarded.data() + guard*sizeof(float), expected.data(), M*N*sizeof(float));
            for (bool replay : {false, true}) {
                CHECK(cudaMemsetAsync(out.p, 0xa5, total*sizeof(float), stream));
                if (replay) CHECK(cudaGraphLaunch(exec[0], stream));
                else launch(false);
                CHECK(cudaStreamSynchronize(stream));
                auto got = out.get(total);
                if (std::memcmp(got.data(), guarded.data(), guarded.size()) ||
                    !std::all_of(got.begin()+guard, got.end()-guard, [](float v){ return std::isfinite(v); })) {
                    std::fprintf(stderr, "INT8 verify mismatch N=%d bias=%d cap=%g pass=%d graph=%d\n",
                                 N, int(biased), limit, pass, int(replay));
                    std::exit(1);
                }
            }
        }
        if (bench) {
            cudaEvent_t start, stop;
            CHECK(cudaEventCreate(&start));
            CHECK(cudaEventCreate(&stop));
            for (int pair = -1; pair < 6; ++pair) for (int order = 0; order < 2; ++order) {
                int singles = (pair + order + 1) & 1;
                constexpr int calls = 16;
                CHECK(cudaEventRecord(start, stream));
                for (int i = 0; i < calls; ++i) CHECK(cudaGraphLaunch(exec[singles], stream));
                CHECK(cudaEventRecord(stop, stream));
                CHECK(cudaEventSynchronize(stop));
                float ms;
                CHECK(cudaEventElapsedTime(&ms, start, stop));
                if (pair >= 0)
                    std::printf("verify_head n=%d bias=%d cap=%g pair=%d order=%d singles=%d us=%.3f\n",
                                N, int(biased), limit, pair, order, singles, ms * 1000 / calls);
            }
            CHECK(cudaEventDestroy(start));
            CHECK(cudaEventDestroy(stop));
        }
        for (auto g : exec) CHECK(cudaGraphExecDestroy(g));
    }
    CHECK(cudaStreamDestroy(stream));
}

template<class W, class Out>
void run(bool bench, const char* name, int M, int N, int K, int S = 1, float softcap = 0.f) {
    constexpr bool quant = std::is_same_v<W, int8_t>;
    const int count = S*M*N, weights = S*N*K, bytes = weights*sizeof(W);
    const int banks = bench ? 1 + (8 << 20) / bytes : 1;
    // Uncapped INT8 uses MMA from M=5. Compare its first M rows with the
    // zero-padded M=9 path, retaining single-token parity for other shapes.
    const bool padded = quant && S == 1 && M >= 5 && M <= 8 && softcap == 0.f;
    const int capacity = padded ? reference_rows : S*M;
    Buffer<BF> x(capacity*K);
    Buffer<W> w(banks*weights);
    Buffer<float> scales(N);
    Buffer<Out> y(capacity*N);
    if (padded) CHECK(cudaMemset(x.p + M*K, 0, (capacity-M)*K*sizeof(BF)));
    generate<<<(S*M*K+255)/256,256>>>(x.p, S*M*K, 314);
    generate<<<(banks*weights+255)/256,256>>>(w.p, banks*weights, 8887);
    if constexpr (quant) generate<<<(N+255)/256,256>>>(scales.p, N, 912);
    CHECK(cudaGetLastError());
    cudaStream_t stream;
    CHECK(cudaStreamCreate(&stream));
    auto launch = [&](int bank, bool reference) {
        bool singles = reference && !padded;
        int rows = reference ? (padded ? reference_rows : 1) : M;
        for (int i = 0; i < (singles ? S*M : 1); ++i) {
            auto* input = x.p + i*K;
            auto* weight = w.p + bank*weights + (i/M)*N*K;
            BF* b = nullptr;
            float* f = nullptr;
            if constexpr (std::is_same_v<Out, BF>) b = y.p + i*N;
            else f = y.p + i*N;
            if constexpr (quant)
                inkling::launch_int8_linear(input, weight, scales.p, nullptr, b, f, rows, N, K, softcap, stream);
            else if (!singles && S > 1)
                inkling::launch_bf16_bmm(input, weight, b, f, S, M, N, K, stream);
            else
                inkling::launch_bf16_gemm(input, weight, b, f, rows, N, K, K, N, stream);
        }
    };
    auto result = [&](bool reference) {
        CHECK(cudaMemsetAsync(y.p, 0xff, count*sizeof(Out), stream));
        launch(0, reference);
        CHECK(cudaStreamSynchronize(stream));
        return y.get(count);
    };
    auto actual = result(false);
    auto ref = result(true);
    for (int i = 0; i < count; i += N) {
        auto first = actual.data() + i;
        if (std::memcmp(first, ref.data() + i, N*sizeof(Out)) ||
            !std::all_of(first, first + N, [](Out v) { return std::isfinite(float(v)); }) ||
            std::none_of(first, first + N, [](Out v) { return float(v) != 0.f; })) {
            std::fprintf(stderr, "Linear %s M=%d row=%d invalid or %s mismatch\n",
                         name, M, i/N, padded ? "padded M=9" : "single-row");
            std::exit(1);
        }
    }
    uint64_t hash = 14695981039346656037ull;
    auto* data = reinterpret_cast<const uint8_t*>(actual.data());
    for (size_t i = 0; i < count*sizeof(Out); ++i) hash = (hash ^ data[i]) * 1099511628211ull;
    std::printf("linear op=%s S=%d M=%d N=%d K=%d cap=%.0f hash=%016llx\n",
                name, S, M, N, K, softcap, static_cast<unsigned long long>(hash));
    if (bench) {
        // Complete each bank cycle so replays do not start on hot weights.
        int calls = bytes > (128 << 20) ? 3 : ((32 + banks - 1) / banks) * banks;
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        for (int i = 0; i < calls; ++i) launch(i % banks, false);
        CHECK(cudaStreamEndCapture(stream, &graph));
        CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        CHECK(cudaGraphDestroy(graph));
        cudaEvent_t start, stop;
        CHECK(cudaEventCreate(&start));
        CHECK(cudaEventCreate(&stop));
        for (int pass = -2; pass < 8; ++pass) {
            CHECK(cudaEventRecord(start, stream));
            CHECK(cudaGraphLaunch(exec, stream));
            CHECK(cudaEventRecord(stop, stream));
            CHECK(cudaEventSynchronize(stop));
            float ms;
            CHECK(cudaEventElapsedTime(&ms, start, stop));
            if (pass >= 0)
                std::printf("bench op=%s S=%d M=%d N=%d K=%d cap=%.0f pass=%d calls=%d us=%.6f\n",
                            name, S, M, N, K, softcap, pass, calls, ms*1000.0/calls);
        }
        CHECK(cudaEventDestroy(start));
        CHECK(cudaEventDestroy(stop));
        CHECK(cudaGraphExecDestroy(exec));
    }
    CHECK(cudaStreamDestroy(stream));
}
} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && !std::strcmp(argv[1], "--racecheck")) {
        check_prefill(false, true);
        for (int m : {7, 8}) for (int tiles = 1; tiles <= 4; ++tiles)
            check_int8_mma(m, 64, tiles*128, false);
        std::puts("INT8 MMA direct M=7,8, 1..4 K tiles vs padded M=9 EXACT");
        return 0;
    }
    bool bench = argc == 2 && !std::strcmp(argv[1], "--bench");
    if (argc != 1 && !bench) return 2;
    constexpr int H = Config::HIDDEN, V = Config::VOCAB_SIZE, D = Config::DRAFT_INTER;
    check_qkvr(bench);
    check_prefill(bench, false);
    check_cpu(64);
    check_cpu(64, 68);  // Full four-column warps with a partial final CTA.
    check_cpu(H);
    std::puts("CPU linear checks passed for M=1..8, ragged N, padded strides and both outputs");
    // One warp, two warps, a half-empty final CTA, and adjacent tails.
    for (int n : {1, 4, 8, 67, 68, 69}) check_verify_head(n, bench && n >= 67);
    std::puts("INT8 target verification before and after softcap, bias, graph replay and guards EXACT");
    for (int m = 5; m <= 8; ++m) {
        check_int8_mma(m, 64, 128, true);
        check_int8_mma(m, 192, H, true);
        check_int8_mma(m, 320, D, true);
    }
    std::puts("INT8 MMA biased graph replays M=5..8 vs padded M=9, BF16 and FP32 EXACT");
    for (int m : {1, 4, 7, 8}) run<int8_t,float>(bench, "lm_head", m, V, H, 1, cap);
    run<int8_t,float>(bench, "draft_logits", 7, V, H);
    for (int m : {1, 3, 8}) {
        run<int8_t,BF>(bench, "draft_context", m, 2048, H);
        run<BF,BF>(bench, "qkvr", m, Config::QKVR_DIM, H);
        run<BF,BF>(bench, "q_side", m, Config::Q_SIDE_DIM, H);
        run<BF,BF>(bench, "kv", m, Config::KV_DIM, H);
        run<BF,BF>(bench, "sconv", m, 32, H);
        run<BF,BF>(bench, "out", m, H, Config::Q_DIM);
        run<BF,float>(bench, "router", m, Config::NUM_EXPERTS, H);
        for (int s : {1, 3}) {
            run<BF,BF>(bench, "ctrl_down", m, 64, 2*H, s);
            run<BF,float>(bench, "ctrl_gain", m, 2*H, 64, s);
        }
    }
    run<BF,float>(bench, "markov_ctx", 7, 3*Config::MARKOV_RANK, 2*H);
    run<int8_t,BF>(bench, "draft_qkv", 8, 5120, H);
    run<int8_t,BF>(bench, "draft_out", 8, H, Config::Q_DIM);
    run<int8_t,BF>(bench, "draft_gate_up", 8, 2*D, H);
    run<int8_t,BF>(bench, "draft_down", 8, H, D);
}
