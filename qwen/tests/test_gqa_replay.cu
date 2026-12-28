// Link this driver against either revision of kernels.o and diff stdout.
// Flat eager launches and remapped graph replays must also agree in each run.
#include "kernels.cuh"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <vector>

namespace {
using BF = __nv_bfloat16;
constexpr int width = 24 * 256, max_rows = 512, capacity = 4608;
constexpr int pages = capacity / 16, long_pos = 4085, guard = 16;

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "GQA: %s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

template<class T> struct Buffer {
    T* p;
    explicit Buffer(size_t n) { check(cudaMalloc(&p, n * sizeof(T))); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { cudaFree(p); }
    void upload(const std::vector<T>& data) {
        check(cudaMemcpy(p, data.data(), data.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
};

// Permute whole pages, including their scale rows, with a non-unit stride.
template<class T, class Generate>
void fill(Buffer<T>& flat, Buffer<T>& paged, const std::vector<int>& map, int pitch, Generate next) {
    std::vector<T> x(pages * pitch), y(x.size());
    std::generate(x.begin(), x.end(), next);
    for (int b = 0; b < pages; ++b)
        std::copy_n(x.data() + b * pitch, pitch, y.data() + map[b] * pitch);
    flat.upload(x);
    paged.upload(y);
}

struct Replay { int rows; cudaGraphExec_t exec; };

void measure(const char* mode, std::vector<Replay>& graphs, cudaStream_t stream) {
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));
    std::swap(graphs[1], graphs[2]); // Alternate decode and prefill: 1, 32, 8, 512.
    for (int pass = 0; pass < 8; ++pass) {
        for (const auto& g : graphs) {
            int calls = g.rows == 1 ? 128 : g.rows == 512 ? 2 : 16;
            check(cudaGraphLaunch(g.exec, stream));
            check(cudaEventRecord(start, stream));
            for (int i = 0; i < calls; ++i) check(cudaGraphLaunch(g.exec, stream));
            check(cudaEventRecord(stop, stream));
            check(cudaEventSynchronize(stop));
            float ms;
            check(cudaEventElapsedTime(&ms, start, stop));
            std::printf("bench kv=%s T=%d pos=%d pass=%d calls=%d us=%.6f\n",
                        mode, g.rows, long_pos, pass + 1, calls, ms * 1000.0 / calls);
        }
        std::reverse(graphs.begin(), graphs.end());
    }
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(stop));
}

template<class KV>
void run(const char* mode, bool bench) {
    constexpr bool wht = std::is_same_v<KV, uint8_t>;
    constexpr int kv_pitch = 16 * 4 * (wht ? 128 : 256), scale_pitch = 16 * 4;
    constexpr int scratch_max = 8 * 24 * 32 * 258;
    Buffer<KV> k(pages * kv_pitch), v(pages * kv_pitch), pk(pages * kv_pitch), pv(pages * kv_pitch);
    Buffer<uint16_t> ks(capacity * 4), vs(capacity * 4), pks(capacity * 4), pvs(capacity * 4);
    Buffer<BF> q(max_rows * width), gate(max_rows * width), out(max_rows * width + 2 * guard);
    Buffer<float> direct(scratch_max + 2 * guard), replay(scratch_max + 2 * guard);
    Buffer<int> table(pages), pos(1);
    std::vector<int> map(pages);
    for (int b = 0; b < pages; ++b) map[b] = (5 * b + 13) % pages;
    table.upload(map);

    uint32_t seed = 317;
    auto rng = [&] {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        return seed;
    };
    auto bf = [&] { return __float2bfloat16((int(rng() & 2047) - 1024) / 1024.f); };
    auto value = [&]() -> KV {
        if constexpr (std::is_same_v<KV, BF>) return bf();
        else if constexpr (wht) return uint8_t(rng());
        else return int(rng() % 255) - 127;
    };
    auto scale = [&] {
        return __half_as_ushort(__float2half((128 + (rng() & 255)) * (wht ? 1.f/256 : 1.f/32768)));
    };
    std::vector<BF> x(max_rows * width);
    std::generate(x.begin(), x.end(), bf);
    q.upload(x);
    std::generate(x.begin(), x.end(), bf);
    gate.upload(x);
    fill(k, pk, map, kv_pitch, value);
    fill(v, pv, map, kv_pitch, value);
    fill(ks, pks, map, scale_pitch, scale);
    fill(vs, pvs, map, scale_pitch, scale);

    cudaStream_t stream;
    check(cudaStreamCreate(&stream));
    std::vector<Replay> timers;
    std::vector<uint16_t> prefix[3];
    auto test = [&](int rows, int hint, int start) {
        int count = rows * width, work = rows <= 8 ? rows * 24 * 32 * 258 : 0;
        auto launch = [&](bool paged, int host_pos) {
            auto* key = paged ? pk.p : k.p;
            auto* val = paged ? pv.p : v.p;
            auto* dp = paged ? pos.p : nullptr;
            auto* blocks = paged ? table.p : nullptr;
            auto* temp = (paged ? replay.p : direct.p) + guard;
            if constexpr (std::is_same_v<KV, BF>)
                qwen::launch_gqa_attention_gated(q.p, gate.p, key, val, dp, host_pos, rows, hint,
                                                temp, out.p + guard, stream, blocks);
            else if constexpr (wht)
                qwen::launch_gqa_attention_gated_wht4(q.p, gate.p, key, val, paged ? pks.p : ks.p,
                    paged ? pvs.p : vs.p, dp, host_pos, rows, hint, temp, out.p + guard, stream, blocks);
            else
                qwen::launch_gqa_attention_gated_kv8(q.p, gate.p, key, val, paged ? pks.p : ks.p,
                    paged ? pvs.p : vs.p, dp, host_pos, rows, hint, temp, out.p + guard, stream, blocks);
        };
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        launch(true, 5);
        check(cudaStreamEndCapture(stream, &graph));
        check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        check(cudaGraphDestroy(graph));

        for (auto* scratch : {direct.p, replay.p}) {
            check(cudaMemsetAsync(scratch, 0xa5, guard * sizeof(float), stream));
            check(cudaMemsetAsync(scratch + guard + work, 0xa5, guard * sizeof(float), stream));
        }
        uint64_t digest = 14695981039346656037ull;
        int sample = 0;
        for (int p : {start, 13, 0}) {
            auto fail = [&](const char* error, int i) {
                std::fprintf(stderr, "GQA %s T=%d hint=%d pos=%d %s at %d\n", mode, rows, hint, p, error, i);
                std::exit(1);
            };
            std::vector<uint16_t> expected(count + 2 * guard), got(expected.size());
            for (bool paged : {false, true}) {
                auto* scratch = paged ? replay.p : direct.p;
                auto& result = paged ? got : expected;
                check(cudaMemsetAsync(out.p, 0xff, result.size() * sizeof(BF), stream));
                // Preserve all long-context partials at 13, then poison every
                // split with positive sums at 0. Eager always starts clean.
                if (work && (!paged || p != 13))
                    check(cudaMemsetAsync(scratch + guard, paged ? 0x3f : 0, work * sizeof(float), stream));
                if (paged) {
                    check(cudaMemcpyAsync(pos.p, &p, sizeof(int), cudaMemcpyHostToDevice, stream));
                    check(cudaGraphLaunch(exec, stream));
                } else launch(false, p);
                uint32_t edge[2 * guard];
                check(cudaMemcpyAsync(edge, scratch, guard * sizeof(float), cudaMemcpyDeviceToHost, stream));
                check(cudaMemcpyAsync(edge + guard, scratch + guard + work, guard * sizeof(float), cudaMemcpyDeviceToHost, stream));
                check(cudaMemcpyAsync(result.data(), out.p, result.size() * sizeof(BF), cudaMemcpyDeviceToHost, stream));
                check(cudaStreamSynchronize(stream));
                for (int i = 0; i < 2 * guard; ++i) {
                    if (edge[i] != 0xa5a5a5a5u) fail("scratch overrun", i);
                    if (result[i < guard ? i : count + i] != 0xffff) fail("output overrun", i);
                }
            }
            auto& prior = prefix[sample++];
            bool nonzero = false;
            for (int i = 0; i < count; ++i) {
                uint16_t bits = got[guard + i];
                if (bits != expected[guard + i]) fail("replay mismatch", i);
                if ((bits & 0x7f80) == 0x7f80) fail("nonfinite or unwritten", i);
                nonzero |= (bits & 0x7fff) != 0;
                if (i % 256 == 255) {
                    if (!nonzero) fail("empty head", i);
                    nonzero = false;
                }
                if (hint == capacity && i < int(prior.size()) && prior[i] != bits)
                    fail("causal prefix changed", i);
                digest = (digest ^ (bits & 255)) * 1099511628211ull;
                digest = (digest ^ (bits >> 8)) * 1099511628211ull;
            }
            if (hint == capacity) prior.assign(got.begin() + guard, got.end() - guard);
        }
        // The T=8 trace includes the one-row prefix and both partial and
        // full pages. Comparing dispatches alone misses a shared FMA change.
        if (wht && rows == 8 && hint == capacity && digest != 0x00ee8a56ae7278e0ull) {
            std::fprintf(stderr, "WHT4 replay changed from aefb968: %016llx\n",
                         static_cast<unsigned long long>(digest));
            std::exit(1);
        }
        std::printf("GQA %s T=%d hint=%d pos=%d,13,0 digest=%016llx EXACT\n",
                    mode, rows, hint, start, static_cast<unsigned long long>(digest));
        if (bench && hint == capacity && (rows == 1 || rows == 8 || rows == 32 || rows == 512))
            timers.push_back({rows, exec});
        else check(cudaGraphExecDestroy(exec));
    };
    // 256 pages activate all 32 splits. Keep causal comparisons within
    // each dispatch family because prefill uses tensor-core arithmetic.
    for (int rows = 1; rows <= 8; ++rows) test(rows, capacity, long_pos);
    for (auto& prior : prefix) prior.clear();
    for (int rows : {9, 31, 32, 33, 129, 512}) test(rows, capacity, long_pos);
    for (int hint : {63, 128, 256}) test(8, hint, hint - 11);
    if (bench) {
        pos.upload({long_pos});
        measure(mode, timers, stream);
        for (auto g : timers) check(cudaGraphExecDestroy(g.exec));
    }
    check(cudaStreamDestroy(stream));
}
} // namespace

int main(int argc, char** argv) {
    bool bench = argc == 2 && !std::strcmp(argv[1], "--bench");
    if (argc != 1 && !bench) return 2;
    run<BF>("bf16", bench);
    run<int8_t>("int8", bench);
    run<uint8_t>("wht4", bench);
}
