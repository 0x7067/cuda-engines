// Test the fixed 2048 x 512 decode path against its generic gate/up and
// original two-channel down instantiations, including internal BF16 stores.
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
    explicit Buffer(size_t count) : n(count) { CHECK(cudaMalloc(&p, n * sizeof(T))); }
    ~Buffer() { cudaFree(p); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    template<class F> void fill(F fn) {
        std::vector<T> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = fn(i);
        CHECK(cudaMemcpy(p, v.data(), n * sizeof(T), cudaMemcpyHostToDevice));
    }
    void compare(const char* name, const Buffer& other) const {
        std::vector<unsigned char> a(n * sizeof(T)), b(a.size());
        CHECK(cudaMemcpy(a.data(), p, a.size(), cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(b.data(), other.p, b.size(), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < a.size(); ++i) if (a[i] != b[i]) {
            fprintf(stderr, "%s[%zu] byte %zu: expected %02x, got %02x\n",
                    name, i / sizeof(T), i % sizeof(T), a[i], b[i]);
            std::exit(1);
        }
    }
};

struct Result {
    Buffer<BF> inter, act, out;
    Buffer<float> gate;
    explicit Result(int rows) : inter(rows*K*I), act(rows*I), out(rows*H), gate(rows) {}
};

__global__ void center_pairs(float2* out) {
    // All 16 x 16 pairs, with every bit outside the two fields set.
    unsigned i = threadIdx.x;
    out[i] = moe_center_pair(0xfff0fff0u | (i & 15u) | ((i >> 4) << 16));
}

// Timings include both graph nodes per frame. Alternate order and leave
// correctness assertions independent of GPU clock or system load.
static void time_graphs(cudaStream_t stream, cudaGraphExec_t* exec, int rows, int bits, int frames) {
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
                printf("moe shared=%d rows=%d pair=%d order=%d tuned=%d calls=%d us=%.6f\n",
                       bits, rows, pair, order, tuned, frames, ms * 1000. / frames);
        }
    }
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(end));
}

template<bool W8>
void check(int rows, bool bench) {
    // For --bench, cycle 128 experts and eight sets of shared weights to
    // avoid measuring repeated reads of a single hot layer (under 227 MiB).
    const int frames = bench ? 16 : 1, banks = bench ? 8 : 1, experts = bench ? 128 : 16;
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
                moe_gate_up_routed_shared_w4a16_m1_kernel<W8, false>
                    <<<dim3((K+1)*(I/warps) + int(W8), rows), 32*warps, 0, stream>>>(
                        input, route, gu.p, gus.p, packed, scales, su, sus, gw.p + b*H,
                        ref.inter.p + t*K*I, ref.act.p + t*I, ref.gate.p + t, H, I, K);
                moe_down_top8_kernel<W8, false><<<dim3(H/2, rows), W8 ? 320 : 288, 0, stream>>>(
                    ref.inter.p + t*K*I, route, weights, down.p, ds.p, ref.act.p + t*I,
                    shared_down, shared_scales, ref.gate.p + t, ref.out.p + t*H, H, I, K);
            }
        }
        cudaGraph_t graph;
        CHECK(cudaStreamEndCapture(stream, &graph));
        CHECK(cudaGraphInstantiate(&exec[tuned], graph, nullptr, nullptr, 0));
        CHECK(cudaGraphDestroy(graph));
    }
    std::vector<int> perm(experts);
    std::iota(perm.begin(), perm.end(), 0);
    for (int trial = 0; trial < 3; ++trial) {
        x.fill([&](size_t) {
            return trial == 1 ? __ushort_as_bfloat16(gen()) : __float2bfloat16(randf());
        });
        std::shuffle(perm.begin(), perm.end(), gen);
        // First replay includes repeated IDs. In the final replay half
        // the routed experts are shared across rows in a frame.
        ids.fill([&](size_t i) {
            if (trial == 0) return int(gen() % experts);
            int f = i / K / rows, row = i / K % rows, rank = i % K;
            return perm[((f + (rank >= 4 ? row : 0))*K + rank) % experts];
        });
        wt.fill([&](size_t i) { return trial == 0 && i % 3 == 0 ? 0.f : (K - i % K) / 36.f; });
        for (auto g : exec) CHECK(cudaGraphLaunch(g, stream));
        CHECK(cudaStreamSynchronize(stream));
        ref.inter.compare("inter", got.inter);
        ref.act.compare("shared", got.act);
        ref.gate.compare("shared_gate", got.gate);
        ref.out.compare("out", got.out);
    }
    printf("MoE shared W%d rows=%d frames=%d activation, gate and output bits EXACT\n", W8 ? 8 : 4, rows, frames);
    if (bench) time_graphs(stream, exec, rows, W8 ? 8 : 4, frames);
    for (auto g : exec) CHECK(cudaGraphExecDestroy(g));
    CHECK(cudaStreamDestroy(stream));
}
} // namespace

int main(int argc, char** argv) {
    bool bench = argc == 2 && !std::strcmp(argv[1], "--bench");
    Buffer<float2> ref(256), got(256);
    ref.fill([](size_t i) { return make_float2(float(i & 15) - 8.f, float(i >> 4) - 8.f); });
    center_pairs<<<1, 256>>>(got.p);
    CHECK(cudaGetLastError());
    ref.compare("centered pair", got);
    for (int rows : {1, 2, 4, 8}) {
        check<false>(rows, bench);
        check<true>(rows, bench);
    }
}
