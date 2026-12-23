#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include "sampling.cuh"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <random>

using sampling::Params;
using std::vector;

static void check(cudaError_t err) {
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(err));
        std::abort();
    }
}

// Full stable sort and sequential CDF, independent of the GPU selection algorithm.
static int reference(const float* row, int vocab, int pos, Params p) {
    vector<int> ids;
    for (int i = 0; i < vocab; ++i)
        if (row[i] > -INFINITY) ids.push_back(i);
    if (ids.empty()) return 0;
    std::stable_sort(ids.begin(), ids.end(), [&](int i, int j) { return row[i] > row[j]; });
    if (p.temperature == 0) return ids.front();
    if (p.top_k > 0 && p.top_k < int(ids.size())) ids.resize(p.top_k);
    const double best = row[ids.front()];
    vector<double> cdf;
    double sum = 0;
    for (int id : ids) {
        double w = row[id] == best ? 1.0 : std::exp((double(row[id]) - best) / p.temperature);
        if (w < p.min_p || w == 0) break;
        sum += w;
        cdf.push_back(sum);
    }
    if (p.top_p < 1)
        sum = *std::lower_bound(cdf.begin(), cdf.end(), p.top_p * sum);
    const double draw = sampling::philox(p.seed, pos) * 0x1p-32 * sum;
    return ids[std::upper_bound(cdf.begin(), cdf.end(), draw) - cdf.begin()];
}

template<class T = float>
static vector<int> run(vector<float> logits, const vector<int>& pos, Params p, bool bench = false) {
    const int rows = pos.size(), vocab = logits.size() / rows;
    assert(logits.size() == size_t(rows) * vocab);
    T* x;
    int *positions, *out;
    Params* params;
    check(cudaMallocManaged(&x, logits.size() * sizeof(T)));
    check(cudaMallocManaged(&positions, rows * sizeof(int)));
    check(cudaMallocManaged(&out, rows * sizeof(int)));
    check(cudaMallocManaged(&params, sizeof(Params)));
    for (size_t i = 0; i < logits.size(); ++i) {
        x[i] = T(logits[i]);
        logits[i] = float(x[i]);
    }
    std::copy(pos.begin(), pos.end(), positions);
    *params = p;
    sampling::sample_rows<<<rows, 512>>>(x, vocab, rows, positions, params, out);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    if (bench) {
        cudaEvent_t start, stop;
        check(cudaEventCreate(&start));
        check(cudaEventCreate(&stop));
        constexpr int iterations = 100;
        check(cudaEventRecord(start));
        for (int i = 0; i < iterations; ++i)
            sampling::sample_rows<<<rows, 512>>>(x, vocab, rows, positions, params, out);
        check(cudaEventRecord(stop));
        check(cudaEventSynchronize(stop));
        float ms;
        check(cudaEventElapsedTime(&ms, start, stop));
        printf("float %dx%d k=%d p=%g T=%g %.4f ms\n", rows, vocab, p.top_k,
               p.top_p, p.temperature, ms / iterations);
        check(cudaEventDestroy(start));
        check(cudaEventDestroy(stop));
    }
    vector<int> result(out, out + rows);
    check(cudaFree(x));
    check(cudaFree(positions));
    check(cudaFree(out));
    check(cudaFree(params));
    for (int i = 0; i < rows; ++i) {
        int expected = reference(logits.data() + i * vocab, vocab, pos[i], p);
        if (result[i] != expected) {
            fprintf(stderr, "vocab=%d pos=%d T=%g p=%g min=%g k=%d got %d expected %d\n",
                    vocab, pos[i], p.temperature, p.top_p, p.min_p, p.top_k, result[i], expected);
            std::abort();
        }
    }
    return result;
}

static vector<int> repeat(const vector<float>& row, Params p) {
    vector<float> logits;
    vector<int> pos;
    for (int i = 0; i < 32; ++i) {
        logits.insert(logits.end(), row.begin(), row.end());
        pos.push_back(i);
    }
    return run(logits, pos, p);
}

static void verify_graph_replay() {
    cudaStream_t stream;
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    float* logits;
    int *pos, *out;
    Params* params;
    check(cudaStreamCreate(&stream));
    check(cudaMallocManaged(&logits, 4 * sizeof(float)));
    check(cudaMallocManaged(&pos, sizeof(int)));
    check(cudaMallocManaged(&out, sizeof(int)));
    check(cudaMalloc(&params, sizeof(Params)));
    std::fill_n(logits, 4, 0.f);
    *pos = 1;
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    sampling::sample_rows<<<1, 512, 0, stream>>>(logits, 4, 1, pos, params, out);
    check(cudaStreamEndCapture(stream, &graph));
    check(cudaGraphInstantiate(&exec, graph, 0));
    for (int k : {1, 0, 2, 1}) {
        Params p{1, 1, 0, k, 0};
        check(cudaMemcpyAsync(params, &p, sizeof(p), cudaMemcpyHostToDevice, stream));
        check(cudaGraphLaunch(exec, stream));
        check(cudaStreamSynchronize(stream));
        assert(*out == (k ? k - 1 : 3)); // Philox(0, 1) is in the last quartile.
    }
    check(cudaGraphExecDestroy(exec));
    check(cudaGraphDestroy(graph));
    check(cudaStreamDestroy(stream));
    check(cudaFree(logits));
    check(cudaFree(pos));
    check(cudaFree(out));
    check(cudaFree(params));
}

static void verify_dflash() {
    // Each speculative row conditions on the previous draft token. At the
    // first disagreement commit the target draw and discard the stale suffix.
    constexpr int count = 64, start = 65530;
    Params p{1, 1, 0, 0, UINT64_MAX};
    auto head = [](int prev) {
        vector<float> row(4, 0);
        row[(prev + 1) % 4] = 2;
        return row;
    };
    vector<int> serial, verified;
    int prev = 0;
    for (int i = 0; i < count; ++i) {
        prev = run(head(prev), {start + i}, p).front();
        serial.push_back(prev);
    }
    int accepted = 0, rejected = 0;
    while (verified.size() < count) {
        vector<float> logits;
        vector<int> pos, draft;
        prev = verified.empty() ? 0 : verified.back();
        for (int i = 0; i < 16; ++i) {
            auto row = head(prev);
            logits.insert(logits.end(), row.begin(), row.end());
            pos.push_back(start + int(verified.size()) + i);
            prev = (prev + 1) % 4;
            draft.push_back(prev);
        }
        auto target = run(logits, pos, p);
        for (int i = 0; i < 16 && verified.size() < count; ++i) {
            verified.push_back(target[i]);
            if (target[i] != draft[i]) {
                ++rejected;
                break;
            }
            ++accepted;
        }
    }
    assert(accepted && rejected && verified == serial);
}

int main() {
    assert(sampling::philox(0, 0) == 0x6627e8d5u);
    assert(sampling::philox(0, 1) == 0xf8e4cca4u);
    assert(sampling::philox(UINT64_MAX, 900001) == 0x97710536u);
    for (uint64_t seed : {uint64_t(0), UINT64_MAX}) {
        vector<float> row{1, 3, -1, 3, 2};
        auto cold = repeat(row, {.1f, 1, 0, 0, seed});
        auto hot = repeat(row, {8, 1, 0, 0, seed});
        assert(cold != hot);
        assert(repeat(row, {1, 1, 0, 1, seed}) == vector<int>(32, 1));
        assert(repeat(row, {0, 1, 0, 0, seed}) == vector<int>(32, 1));
        repeat(row, {1, 1, 1, 0, seed});
        repeat(row, {1, .8f, .25f, 4, seed});
        repeat(row, {1, 1, 0, 5, seed});
        repeat({NAN, -INFINITY, 3, INFINITY, INFINITY}, {1, 1, 0, 0, seed});
        repeat({NAN, -INFINITY}, {1, 1, 0, 0, seed});
        repeat({-3e38f, 0, 3e38f}, {1e-30f, 1, 0, 0, seed});
    }
    vector<float> equal(4, 0);
    auto half = repeat(equal, {1, .5f, 0, 0, 0});
    assert(half == repeat(equal, {1, 1, 0, 2, 0}));
    auto above = repeat(equal, {1, std::nextafter(.5f, 1.f), 0, 0, 0});
    assert(std::count(above.begin(), above.end(), 2) > 0);
    vector<float> wide(1027);
    for (int i = 0; i < int(wide.size()); ++i) wide[i] = (i * 13 % 101) * .017f;
    Params p{.9f, .84f, .1f, 333, UINT64_MAX};
    vector<float> batch;
    for (int i = 0; i < 3; ++i) batch.insert(batch.end(), wide.begin(), wide.end());
    auto draws = run<__nv_bfloat16>(batch, {900001, 7, 900001}, p);
    assert(draws[0] == draws[2] && draws[0] == run<__nv_bfloat16>(wide, {900001}, p)[0]);
    repeat({NAN, 0, -0.f, -INFINITY, 1, 1}, {1, .95f, 0, 5, 19});
    repeat({INFINITY, 3, INFINITY, NAN}, {1, .5f, 0, 3, 7});
    vector<float> tied(9001, -0.f);
    run(tied, {19}, {1, .95f, 0, 0, 42});
    run(tied, {19}, {1, .95f, 0, 64, 42});
    verify_graph_replay();
    verify_dflash();
    std::mt19937 rng(42);
    std::normal_distribution<float> normal;
    vector<float> logits(16 * 202048);
    for (float& x : logits) x = normal(rng);
    vector<int> positions(16);
    for (int i = 0; i < 16; ++i) positions[i] = 900001 + i;
    for (int k : {64, 0})
        run(logits, positions, {1, .95f, 0, k, UINT64_MAX}, true);
    puts("sampling: CPU/GPU and 16-row speculative parity EXACT");
}
