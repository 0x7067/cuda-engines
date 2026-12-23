#include "kernels.cuh"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

void check(cudaError_t status) {
    if (status == cudaSuccess) return;
    std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
    std::exit(1);
}

// Independent reference for the fast path. Top-k caps the number of tokens
// (lower IDs win), while top-p retains the entire boundary tie within that cap.
void reference(const float* input, float* output, int V, int k, float p) {
    std::vector<int> ids;
    ids.reserve(V);
    for (int i = 0; i < V; ++i)
        if (input[i] > 0.0f) ids.push_back(i);
    k = std::min(k, int(ids.size()));
    std::partial_sort(ids.begin(), ids.begin() + k, ids.end(), [&](int a, int b) {
        return input[a] == input[b] ? a < b : input[a] > input[b];
    });
    float total = 0;
    for (int i = 0; i < k; ++i) total += input[ids[i]];
    float kept = 0;
    int end = 0;
    for (; end < k; ++end) {
        if (p < 0.9999f && end && kept >= p * total && input[ids[end]] < input[ids[end - 1]]) break;
        kept += input[ids[end]];
    }
    std::fill_n(output, V, 0.0f);
    if (kept <= 1e-30f) {
        output[0] = 1.0f;
        return;
    }
    const float inv = 1.0f / kept;
    for (int i = 0; i < end; ++i) output[ids[i]] = input[ids[i]] * inv;
}

constexpr int repeats = 16;

void benchmark(float* rows, const float* original, float* scratch, int M, int V, int k, cudaStream_t s) {
    const size_t n = size_t(M) * V;
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    check(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
    for (int i = 0; i < repeats; ++i)
        qwen::launch_topk_topp_filter_probs(rows + i * n, M, V, k, 0.9f, scratch, s);
    check(cudaStreamEndCapture(s, &graph));
    check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    check(cudaGraphDestroy(graph));
    std::vector<float> times;
    for (int trial = -2; trial < 9; ++trial) {
        // Filtering is in-place. Restore independent dense inputs before timing.
        for (int i = 0; i < repeats; ++i)
            check(cudaMemcpyAsync(rows + i * n, original, n * sizeof(float), cudaMemcpyDeviceToDevice, s));
        check(cudaEventRecord(start, s));
        check(cudaGraphLaunch(exec, s));
        check(cudaEventRecord(stop, s));
        check(cudaEventSynchronize(stop));
        float ms;
        check(cudaEventElapsedTime(&ms, start, stop));
        if (trial >= 0) times.push_back(ms * 1000 / repeats);
    }
    std::sort(times.begin(), times.end());
    std::printf("filter M=%d V=%d k=%d p=0.9 graph=%d median_us=%.4f\n",
                M, V, k, repeats, times[times.size() / 2]);
    check(cudaGraphExecDestroy(exec));
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(stop));
}

void run(int M, int V, bool bench) {
    const size_t n = size_t(M) * V;
    std::vector<float> input(n), expected(n), actual(n);
    uint32_t rng = 0x836FA519u;
    for (float& x : input) {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        x = float(rng >> 8) * (0x1p-23f / V);
    }
    if (!bench && M == 8) {
        std::fill_n(input.data() + V, V, 1.0f / V);
        std::fill_n(input.data() + 2 * V, 3 * V, 0.0f);
        // Row 2 is empty. Row 3 crosses exactly at p=0.5. Row 4 tests
        // the p=0.9999 bypass and the tiny tail at the end of a ragged tile.
        input[3 * V] = 0.25f;
        input[3 * V + 1] = input[3 * V + 2] = 0.125f;
        input[4 * V - 1] = 0.5f;
        input[4 * V] = 1.0f - 0x1p-14f;
        input[5 * V - 1] = 0x1p-14f;
        const float mixed[] = {NAN, -INFINITY, -0.0f, -1.0f, 0.125f, 0.25f, 0.25f};
        for (int i = 0; i < V; ++i) {
            input[5 * V + i] = mixed[i % 7];
            input[6 * V + i] = 0x1p-108f;
            input[7 * V + i] = std::bit_cast<float>(0x37000000u + i % 17);
        }
        input.back() = std::bit_cast<float>(0x37000011u);
    }
    cudaStream_t s;
    check(cudaStreamCreate(&s));
    float *rows, *scratch;
    check(cudaMalloc(&rows, n * sizeof(float) * (bench ? repeats + 1 : 1)));
    check(cudaMalloc(&scratch, M * 16384 * sizeof(float)));
    if (bench) check(cudaMemcpy(rows + repeats * n, input.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    uint64_t digest = 14695981039346656037ull;
    const struct { int k; float p; } cases[] = {
        {1, .9f}, {2, .5f}, {7, .9f}, {20, .5f}, {20, .9f}, {31, .9999f},
        {32, .9998f}, {33, 1.0f}, {63, .95f}, {64, .9f}, {64, 1.0f}
    };
    for (auto [k, p] : cases) {
        if (bench) {
            if (p != .9f || (k != 1 && k != 20 && k != 64)) continue;
            benchmark(rows, rows + repeats * n, scratch, M, V, k, s);
        } else {
            check(cudaMemcpyAsync(rows, input.data(), n * sizeof(float), cudaMemcpyHostToDevice, s));
            qwen::launch_topk_topp_filter_probs(rows, M, V, k, p, scratch, s);
            check(cudaGetLastError());
        }
        check(cudaMemcpyAsync(actual.data(), rows + (bench ? repeats - 1 : 0) * n,
                              n * sizeof(float), cudaMemcpyDeviceToHost, s));
        for (int row = 0; row < M; ++row)
            reference(input.data() + row * V, expected.data() + row * V, V, k, p);
        check(cudaStreamSynchronize(s));
        for (size_t i = 0; i < n; ++i) {
            uint32_t bits = std::bit_cast<uint32_t>(actual[i]);
            if (bits != std::bit_cast<uint32_t>(expected[i])) {
                std::fprintf(stderr, "M=%d V=%d k=%d p=%g row=%zu token=%zu got=%a expected=%a\n",
                             M, V, k, p, i / V, i % V, actual[i], expected[i]);
                std::exit(1);
            }
            digest = (digest ^ bits) * 1099511628211ull;
        }
    }
    std::printf("filter %s M=%d V=%d digest=%016llx EXACT\n",
                bench ? "graph" : "direct", M, V, (unsigned long long)digest);
    check(cudaFree(scratch));
    check(cudaFree(rows));
    check(cudaStreamDestroy(s));
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && !std::strcmp(argv[1], "--racecheck")) {
        // A full tile followed by a one-element tail, with cross-tile ties.
        run(8, 4097, false);
        return 0;
    }
    if (argc > 2 || (argc == 2 && std::strcmp(argv[1], "--bench"))) {
        std::fprintf(stderr, "usage: %s [--bench|--racecheck]\n", argv[0]);
        return 2;
    }
    for (int V : {65, 129, 4095, 4096, 4097, 8193, 248320, 262144}) run(8, V, false);
    for (int V : {40960, 248320}) run(1, V, false);
    if (argc == 2) {
        run(1, 40960, true);
        run(1, 248320, true);
        run(8, 248320, true);
    }
}
