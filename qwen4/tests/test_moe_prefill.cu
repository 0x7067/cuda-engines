// Build this driver against both revisions and diff the "moe_prefill" lines.
// Include the implementation to isolate each production MMA stage from routing.
#include "../src/kernels.cu"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

#define CHECK(x) do { auto status = (x); if (status != cudaSuccess) { \
    std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(status)); std::exit(1); } } while (0)

namespace {
using namespace qwen4;
using BF = __nv_bfloat16;
constexpr int H = 2048, I = 512, K = 8, E = 256;

template<class T> struct Buffer {
    T* p;
    size_t n;
    explicit Buffer(size_t count) : n(count) { CHECK(cudaMalloc(&p, n * sizeof(T))); }
    ~Buffer() { cudaFree(p); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    void put(const std::vector<T>& v) {
        CHECK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
};

// Poison every result with NaNs and check both guard regions. A second
// launch changes each expert's row order but must return identical bytes.
template<class T> struct Output {
    static constexpr size_t pad = 64;
    Buffer<T> storage;
    std::vector<T> reference;
    explicit Output(size_t n) : storage(n + 2*pad) {}
    T* data() { return storage.p + pad; }
    void poison() { CHECK(cudaMemset(storage.p, 0xff, storage.n * sizeof(T))); }
    unsigned long long check(const char* name) {
        std::vector<T> v(storage.n);
        const size_t bytes = v.size() * sizeof(T), guard = pad * sizeof(T);
        CHECK(cudaMemcpy(v.data(), storage.p, bytes, cudaMemcpyDeviceToHost));
        const auto* raw = reinterpret_cast<const unsigned char*>(v.data());
        for (size_t j = 0; j < guard; ++j) {
            if (raw[j] != 0xff || raw[bytes-guard+j] != 0xff) {
                std::fprintf(stderr, "%s wrote outside its output\n", name);
                std::exit(1);
            }
        }
        if (!reference.empty()) {
            if (std::memcmp(reference.data(), v.data(), bytes)) {
                std::fprintf(stderr, "%s changed after route reordering\n", name);
                std::exit(1);
            }
            return 0;
        }
        for (size_t j = pad; j < v.size()-pad; ++j) {
            if (!std::isfinite(float(v[j]))) {
                std::fprintf(stderr, "%s[%zu] nonfinite or unwritten\n", name, j-pad);
                std::exit(1);
            }
        }
        // FNV-1a over every output byte, including the signs of zeros.
        unsigned long long hash = 14695981039346656037ull;
        for (size_t j = guard; j < bytes-guard; ++j)
            hash = (hash ^ raw[j]) * 1099511628211ull;
        reference.swap(v);
        return hash;
    }
};

// Integer-only generation keeps the packed weights reproducible across
// builds without constructing or transferring 396 MiB of host tensors.
__host__ __device__ uint32_t mix(uint32_t i) {
    i = (i ^ (i >> 16)) * 0x7feb352du;
    i = (i ^ (i >> 15)) * 0x846ca68bu;
    return i ^ (i >> 16);
}

__global__ void fill_weights(uint32_t* packed, uint16_t* scales, int words, uint32_t seed) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < words) packed[i] = mix(seed + i);
    // One positive FP16 scale in [2^-8, 2^-7) per 128 W4 values.
    if (i < words / 16) scales[i] = 0x1c00u + (mix(seed ^ ~unsigned(i)) & 1023u);
}

struct Weights {
    Buffer<uint32_t> packed;
    Buffer<uint16_t> scales;
    Weights(int words, uint32_t seed) : packed(words), scales(words/16) {
        fill_weights<<<(words+255)/256, 256>>>(packed.p, scales.p, words, seed);
        CHECK(cudaGetLastError());
    }
};

template<class Launch>
void time_stage(const char* pattern, int rows, const char* stage, Launch launch) {
    constexpr int calls = 8;
    cudaEvent_t start, end;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&end));
    for (int sample = -2; sample < 11; ++sample) {
        CHECK(cudaEventRecord(start));
        for (int i = 0; i < calls; ++i) launch();
        CHECK(cudaEventRecord(end));
        CHECK(cudaEventSynchronize(end));
        float ms;
        CHECK(cudaEventElapsedTime(&ms, start, end));
        if (sample >= 0)
            std::printf("moe_bench pattern=%s rows=%d stage=%s sample=%d calls=%d us=%.6f\n",
                        pattern, rows, stage, sample, calls, ms * 1000.0 / calls);
    }
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(end));
}

template<class Route>
void check_case(const Weights& gu, const Weights& down, const char* pattern, int rows,
                int experts, int k, Route route, bool bench) {
    const int n = rows*k;
    std::vector<BF> input(rows*H);
    for (int i = 0; i < rows*H; ++i) {
        uint32_t r = mix(0x45f0u + i);
        input[i] = __float2bfloat16((int(r & 65535u) + int(r >> 16) - 65535) / 32768.f);
    }
    std::vector<int> ids(n), offsets(experts+1), order(n);
    std::vector<float> weights(n);
    for (int t = 0; t < rows; ++t) {
        float total = 0;
        for (int rank = 0; rank < k; ++rank) {
            int tk = t*k + rank;
            ids[tk] = route(t, rank);
            ++offsets[ids[tk]+1];
            weights[tk] = float((k-rank)*128 + (mix(tk) & 63u));
            total += weights[tk];
        }
        for (int rank = 0; rank < k; ++rank) weights[t*k + rank] /= total;
    }
    // Stable counting sort avoids atomic arrival order in the timing run.
    std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
    auto cursor = offsets;
    for (int tk = 0; tk < n; ++tk) order[cursor[ids[tk]]++] = tk;
    Buffer<int> off(experts+1), sorted(n);
    Buffer<BF> x(rows*H);
    Buffer<float> wt(n);
    x.put(input); off.put(offsets); wt.put(weights);
    Output<BF> mid(n*I), out(rows*H);
    Output<float> partial(n*H);
    auto gate_up = [&] {
        moe_grouped_gate_up_mma_kernel<<<dim3(I/64, moe_prefill_slots(experts, n)), 128>>>(
            x.p, off.p, sorted.p, gu.packed.p, gu.scales.p, mid.data(), H, I, k, experts);
    };
    auto project_down = [&] {
        moe_grouped_down_mma_kernel<<<dim3(H/64, experts), 128>>>(
            mid.data(), off.p, sorted.p, wt.p, down.packed.p, down.scales.p, partial.data(), H, I);
    };
    for (int pass = 0; pass < 2; ++pass) {
        if (pass) for (int e = 0; e < experts; ++e)
            std::reverse(order.begin()+offsets[e], order.begin()+offsets[e+1]);
        sorted.put(order);
        mid.poison(); partial.poison(); out.poison();
        gate_up();
        project_down();
        moe_reduce_topk_partial_kernel<<<dim3(H/256, rows), 256>>>(partial.data(), out.data(), rows, H, k);
        CHECK(cudaGetLastError());
        auto a = mid.check("gate_up"), b = partial.check("down"), c = out.check("reduced");
        if (!pass)
            std::printf("moe_prefill pattern=%s rows=%d experts=%d k=%d gate_up_bf16=%016llx "
                        "down_fp32=%016llx reduced_bf16=%016llx\n", pattern, rows, experts, k, a, b, c);
    }
    if (bench) {
        time_stage(pattern, rows, "gate_up", gate_up);
        time_stage(pattern, rows, "down", project_down);
    }
}
} // namespace

int main(int argc, char** argv) {
    const bool bench = argc == 2 && !std::strcmp(argv[1], "--bench");
    const bool racecheck = argc == 2 && !std::strcmp(argv[1], "--racecheck");
    if (argc > 1 && !bench && !racecheck) {
        std::fprintf(stderr, "Usage: %s [--bench|--racecheck]\n", argv[0]);
        return 2;
    }
    const int experts = racecheck ? 1 : E;
    Weights gu(experts*2*H*I/8, 0x231205u), down(experts*H*I/8, 0x9a1c42u);
    if (racecheck) {
        // Exercise both K-group reuse and the 32-to-1 row transition.
        check_case(gu, down, "racecheck", 33, 1, 1, [](int, int) { return 0; }, false);
        return 0;
    }
    // Each rank uses a disjoint set of experts. The odd multiplier
    // permutes their IDs, including the last expert and empty ranges.
    auto expert = [](int slot, int rank) { return ((slot*K + rank)*73 + 81) % E; };
    check_case(gu, down, "small", 32, E, K,
               [&](int t, int r) { return expert(t, r); }, bench);
    check_case(gu, down, "full", 128, E, K,
               [&](int t, int r) { return expert(t%4, r); }, bench);
    check_case(gu, down, "scattered", 512, E, K,
               [&](int t, int r) { return expert(mix(t*K+r) % 32, r); }, bench);
    check_case(gu, down, "skewed", 512, E, K, [&](int t, int r) {
        // The first four hot experts end in 1, 2, 3 and 4 eight-row tiles.
        constexpr int hot[K] = {33, 73, 113, 153, 191, 256, 321, 481};
        return expert(t < hot[r] ? 0 : 1 + mix(t*K+r) % 31, r);
    }, bench);
}
