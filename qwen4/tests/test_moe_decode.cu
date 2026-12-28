// Compare the 2048 x 512 decode path with generic gate/up and two-channel
// down. For W8 verify every row against an independent single-token launch.
#include "../src/kernels.cu"
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

#define CHECK(x) do { auto e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); std::exit(1); } } while (0)

namespace {
using namespace qwen4;
using BF = __nv_bfloat16;
constexpr int H = 2048, I = 512, K = 8;

template<class T> struct Buffer {
    T* p;
    size_t n;
    size_t guard;
    explicit Buffer(size_t count, size_t tail = 0) : n(count), guard(tail) {
        CHECK(cudaMalloc(&p, (n + guard) * sizeof(T)));
    }
    ~Buffer() { cudaFree(p); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    template<class F> void fill(F fn) {
        std::vector<T> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = fn(i);
        CHECK(cudaMemcpy(p, v.data(), n * sizeof(T), cudaMemcpyHostToDevice));
    }
    void poison(int tag, cudaStream_t stream) {
        CHECK(cudaMemsetAsync(p, tag, (n + guard) * sizeof(T), stream));
    }
    void compare(const char* name, const Buffer& other) const {
        std::vector<unsigned char> a((n + guard) * sizeof(T)), b(a.size());
        CHECK(cudaMemcpy(a.data(), p, a.size(), cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(b.data(), other.p, b.size(), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < n * sizeof(T); ++i) if (a[i] != b[i]) {
            fprintf(stderr, "%s[%zu] byte %zu: expected %02x, got %02x\n",
                    name, i / sizeof(T), i % sizeof(T), a[i], b[i]);
            std::exit(1);
        }
        for (size_t i = n * sizeof(T); i < a.size(); ++i) if (a[i] != 0xa5 || b[i] != 0x3c) {
            fprintf(stderr, "%s guard overwritten at byte %zu\n", name, i);
            std::exit(1);
        }
    }
};

struct Result {
    Buffer<BF> inter, act, out;
    Buffer<float> gate;
    explicit Result(int rows) : inter(rows*K*I, 64), act(rows*I, 64), out(rows*H, 64), gate(rows, 64) {}
    void poison(int tag, cudaStream_t stream) {
        inter.poison(tag, stream); act.poison(tag, stream);
        gate.poison(tag, stream); out.poison(tag, stream);
    }
};

__global__ void center_pairs(float2* out) {
    // All 16 x 16 pairs, with every bit outside the two fields set.
    unsigned i = threadIdx.x;
    out[i] = moe_center_pair(0xfff0fff0u | (i & 15u) | ((i >> 4) << 16));
}

__global__ void unpack_swift(float* out) {
    // Each of the four bytes covers all low/high nibble combinations.
    unsigned i = threadIdx.x;
    auto q = moe_unpack_swift_q4((i * 0x01010101u) ^ 0xA53C0FF0u);
    for (int j = 0; j < 8; ++j) out[i * 8 + j] = q.w[j];
}

// In --bench both graphs batch the same number of rows. tuned=0 is the
// generic control. Compare tuned=1 across builds for production timings.
static void time_graphs(cudaStream_t stream, cudaGraphExec_t* exec, int rows, const char* label, int frames) {
    cudaEvent_t start, end;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&end));
    for (int pair = -2; pair < 16; ++pair) {
        for (int order = 0; order < 2; ++order) {
            int tuned = order ^ (pair & 1);
            CHECK(cudaEventRecord(start, stream));
            CHECK(cudaGraphLaunch(exec[tuned], stream));
            CHECK(cudaEventRecord(end, stream));
            CHECK(cudaEventSynchronize(end));
            float ms;
            CHECK(cudaEventElapsedTime(&ms, start, end));
            if (pair >= 0)
                printf("%s rows=%d pair=%d order=%d tuned=%d calls=%d us=%.6f\n",
                       label, rows, pair, order, tuned, frames, ms * 1000. / frames);
        }
    }
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(end));
}

// Compare the fused residual update and norm fed by the MoE down projection.
void check_hc(int rows, bool bench) {
    const int streams = 4, n = rows * streams * H, calls = bench ? 78 : 1;
    Buffer<BF> h(n), blk(rows*H), ref(n), got(n), old_norm(n,64), new_norm(n,64);
    Buffer<float> gate(rows*streams);
    Buffer<uint16_t> norm(streams*H*calls);
    std::mt19937 gen(11);
    auto next = [&](size_t) { return (int(gen()%20001)-10000)*.0001f; };
    h.fill(next); blk.fill(next); gate.fill(next);
    norm.fill([&](size_t i) { return __bfloat16_as_ushort(__float2bfloat16(next(i))); });
    cudaStream_t stream;
    CHECK(cudaStreamCreate(&stream));
    cudaGraphExec_t exec[2];
    old_norm.poison(0xa5, stream);
    new_norm.poison(0x3c, stream);
    for (int tuned : {0,1}) {
        BF* residual = tuned ? got.p : ref.p;
        CHECK(cudaMemcpyAsync(residual, h.p, n*sizeof(BF), cudaMemcpyDeviceToDevice, stream));
        CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        for (int j=0; j<calls; ++j) {
            auto* w = norm.p + j*streams*H;
            if (tuned)
                launch_hc_inject_and_gemma_rmsnorm(residual, blk.p, gate.p, w, new_norm.p,
                    rows, streams, H, ModelConfig::RMS_EPS, stream);
            else
                hc_inject_and_gemma_rmsnorm_kernel<false><<<rows*streams,256,0,stream>>>(
                    residual, blk.p, gate.p, w, old_norm.p, rows, streams, H, ModelConfig::RMS_EPS);
        }
        cudaGraph_t graph;
        CHECK(cudaStreamEndCapture(stream, &graph));
        CHECK(cudaGraphInstantiate(&exec[tuned], graph, nullptr, nullptr, 0));
        CHECK(cudaGraphDestroy(graph));
        CHECK(cudaGraphLaunch(exec[tuned], stream));
    }
    CHECK(cudaStreamSynchronize(stream));
    ref.compare("HC inject", got);
    old_norm.compare("HC norm", new_norm);
    printf("HC rows=%d residual and norm EXACT\n",rows);
    if (bench) {
        time_graphs(stream, exec, rows, "hc", calls);
        ref.compare("HC inject after timing", got);
        old_norm.compare("HC norm after timing", new_norm);
    }
    for (auto g : exec) CHECK(cudaGraphExecDestroy(g));
    CHECK(cudaStreamDestroy(stream));
}

template<bool W8>
void check(int rows, bool bench, bool racecheck = false) {
    // For --bench, cycle 128 experts and eight sets of shared weights to
    // avoid measuring repeated reads of a single hot layer (under 227 MiB).
    const int frames = bench ? 16 : 1, banks = bench ? 8 : 1;
    const int experts_per_frame = K + (rows - 1) * (K/2);
    const int experts = bench ? 128 : experts_per_frame;
    const int n = rows * frames;
    std::mt19937 gen(0x6171 + rows);
    Buffer<BF> x(n*H);
    Buffer<int> ids(n*K);
    Buffer<float> wt(n*K);
    Buffer<uint32_t> gu(experts*2*H*I/8), down(experts*H*I/8), sg(banks*2*H*I/4), sd(banks*H*I/4);
    Buffer<uint16_t> gus(experts*2*H*I/128), ds(experts*H*I/128), sgs(banks*2*H*I/128),
                     sds(banks*H*I/128), gw(banks*H);
    for (auto* p : {&gu, &down, &sg, &sd}) p->fill([&](size_t) { return gen(); });
    for (auto* p : {&gus, &ds, &sgs, &sds}) p->fill([&](size_t) {
        return (W8 && (p == &sgs || p == &sds) ? 0x1000 : 0x2000) + (gen() & 0xfff);
    });
    auto randf = [&] { return (int(gen() % 20001) - 10000) * .0001f; };
    gw.fill([&](size_t) { return __bfloat16_as_ushort(__float2bfloat16(.03f * randf())); });
    Result ref(n), got(n);
    cudaStream_t stream;
    cudaGraphExec_t exec[2];
    CHECK(cudaStreamCreate(&stream));
    for (int tuned = 0; tuned < 2; ++tuned) {
        CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        for (int f = 0; f < frames; ++f) {
            int b = f % banks, t = f * rows;
            auto* input = x.p + t*H;
            auto* route = ids.p + t*K;
            auto* weights = wt.p + t*K;
            auto* packed = sg.p + b*2*H*I/4;
            auto* scales = sgs.p + b*2*H*I/128;
            auto* su = W8 ? nullptr : packed + H*I/8;
            auto* sus = W8 ? nullptr : scales + H*I/128;
            auto* shared_down = sd.p + b*H*I/4;
            auto* shared_scales = sds.p + b*H*I/128;
            if (tuned) {
                launch_moe_routed_and_shared_w4a16_m1(input, route, weights, gu.p, gus.p, down.p, ds.p,
                    packed, scales, su, sus, shared_down, shared_scales, gw.p + b*H, got.inter.p + t*K*I,
                    got.act.p + t*I, got.gate.p + t, got.out.p + t*H, H, I, K, stream, rows, W8);
            } else {
                constexpr int warps = W8 ? 8 : 4;
                const int step = W8 && !bench ? 1 : rows;
                for (int j = 0; j < rows; j += step) {
                    const int r = t + j;
                    moe_gate_up_routed_shared_w4a16_m1_kernel<W8, false>
                        <<<dim3((K+1)*(I/warps) + int(W8), step), 32*warps, 0, stream>>>(
                            input + j*H, route + j*K, gu.p, gus.p, packed, scales, su, sus, gw.p + b*H,
                            ref.inter.p + r*K*I, ref.act.p + r*I, ref.gate.p + r, H, I, K);
                    moe_down_top8_kernel<W8, false><<<dim3(H/2, step), W8 ? 320 : 288, 0, stream>>>(
                        ref.inter.p + r*K*I, route + j*K, weights + j*K, down.p, ds.p, ref.act.p + r*I,
                        shared_down, shared_scales, ref.gate.p + r, ref.out.p + r*H, H, I, K);
                }
            }
        }
        cudaGraph_t graph;
        CHECK(cudaStreamEndCapture(stream, &graph));
        if (W8 && tuned && !bench) {
            size_t nodes = 0;
            CHECK(cudaGraphGetNodes(graph, nullptr, &nodes));
            if (nodes != 2) {
                fprintf(stderr, "Expected two W8 MoE graph nodes for %d rows, got %zu\n", rows, nodes);
                std::exit(1);
            }
        }
        CHECK(cudaGraphInstantiate(&exec[tuned], graph, nullptr, nullptr, 0));
        CHECK(cudaGraphDestroy(graph));
    }
    std::vector<int> perm(experts);
    std::iota(perm.begin(), perm.end(), 0);
    for (int trial = racecheck ? 2 : 0; trial < 3; ++trial) {
        x.fill([&](size_t) {
            return trial == 1 ? __ushort_as_bfloat16(gen()) : __float2bfloat16(randf());
        });
        std::shuffle(perm.begin(), perm.end(), gen);
        // Force duplicates on the first replay. In later replays four
        // experts recur at different ranks and four are unique per row.
        ids.fill([&](size_t i) {
            if (trial == 0) return int(gen() % (K/2));
            int f = i / K / rows, row = i / K % rows, rank = (i + 3 * row) % K;
            int slot = rank < K/2 ? rank : rank + row * (K/2);
            return perm[(f * experts_per_frame + slot) % experts];
        });
        wt.fill([&](size_t i) { return trial == 0 && i % 3 == 0 ? 0.f : (K - i % K) / 36.f; });
        ref.poison(0xa5, stream);
        got.poison(0x3c, stream);
        for (auto g : exec) CHECK(cudaGraphLaunch(g, stream));
        CHECK(cudaStreamSynchronize(stream));
        ref.inter.compare("inter", got.inter);
        ref.act.compare("shared", got.act);
        ref.gate.compare("shared_gate", got.gate);
        ref.out.compare("out", got.out);
    }
    printf("MoE shared W%d rows=%d frames=%d activation, gate and output bits EXACT\n", W8 ? 8 : 4, rows, frames);
    if (bench) time_graphs(stream, exec, rows, W8 ? "moe shared=8" : "moe shared=4", frames);
    for (auto g : exec) CHECK(cudaGraphExecDestroy(g));
    CHECK(cudaStreamDestroy(stream));
}
} // namespace

int main(int argc, char** argv) {
    const bool bench_hc = argc == 2 && !std::strcmp(argv[1], "--bench-hc");
    if (argc == 1 || bench_hc) {
        for (int n = 1; n <= 8; ++n) check_hc(n, bench_hc);
        if (bench_hc) return 0;
    }
    const bool bench = argc == 2 && !std::strcmp(argv[1], "--bench");
    if (argc == 2 && !std::strcmp(argv[1], "--racecheck")) {
        check<true>(2, false, true);
        check<true>(3, false, true);
        return 0;
    }
    if (argc != 1 && !bench) {
        fprintf(stderr, "Usage: %s [--bench|--bench-hc|--racecheck]\n", argv[0]);
        return 2;
    }
    Buffer<float2> ref(256), got(256);
    ref.fill([](size_t i) { return make_float2(float(i & 15) - 8.f, float(i >> 4) - 8.f); });
    center_pairs<<<1, 256>>>(got.p);
    CHECK(cudaGetLastError());
    ref.compare("centered pair", got);
    Buffer<float> qref(256 * 8), qgot(256 * 8);
    qref.fill([](size_t i) {
        uint32_t word = ((i / 8) * 0x01010101u) ^ 0xA53C0FF0u;
        return float((word >> (4 * (i % 8))) & 15) - 8.f;
    });
    unpack_swift<<<1, 256>>>(qgot.p);
    CHECK(cudaGetLastError());
    qref.compare("Swift W4", qgot);
    for (int rows : {1, 2, 4, 8}) check<false>(rows, bench);
    for (int rows = 1; rows <= 8; ++rows) check<true>(rows, bench);
}
