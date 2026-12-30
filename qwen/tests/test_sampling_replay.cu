#include "kernels.cuh"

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

template<class T> struct Device {
    T* data;
    explicit Device(size_t n) { check(cudaMalloc(&data, n * sizeof(T))); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    ~Device() { cudaFree(data); }
};

void argmax_cases(int vocab) {
    constexpr int rows = 6;
    const size_t n = size_t(rows) * vocab;
    Device<__nv_bfloat16> logits(n);
    Device<float> values(rows * 256);
    Device<int32_t> indices(rows * 256), picks(rows);
    cudaStream_t stream;
    check(cudaStreamCreate(&stream));
    auto launch = [&] {
        qwen::launch_argmax_bf16(logits.data, rows, vocab, picks.data, values.data, indices.data, stream);
    };
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    launch();
    check(cudaStreamEndCapture(stream, &graph));
    check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    check(cudaGraphDestroy(graph));
    for (int trial = 0; trial < 3; ++trial) {
        std::vector<__nv_bfloat16> input(n, __float2bfloat16(NAN));
        // A finite BF16 can be smaller than -1e38. Empty chunks must
        // never beat it. Rows 1 and 2 have no usable logit.
        const int last = vocab - 1 - trial;
        input[last] = __float2bfloat16(-3.38e38f);
        for (int i = 0; i < vocab; ++i) input[vocab + i] = __float2bfloat16(-INFINITY);
        const float ties[] = {-2e38f, INFINITY, 7.0f};
        for (int r = 3; r < rows; ++r) {
            for (int id : {257 + trial, 511, last})
                input[r * vocab + id] = __float2bfloat16(ties[r - 3]);
            // Chunk zero wins only if the second reduction compares
            // chunk order instead of the original vocabulary IDs.
            if (vocab > 65536) input[r * vocab + 65536] = __float2bfloat16(ties[r - 3]);
        }
        check(cudaMemcpyAsync(logits.data, input.data(), n * sizeof(input[0]), cudaMemcpyHostToDevice, stream));
        if (trial == 0) launch();
        else check(cudaGraphLaunch(exec, stream));
        int32_t actual[rows];
        check(cudaMemcpyAsync(actual, picks.data, sizeof(actual), cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
        for (int r = 0; r < rows; ++r) {
            int expected = r == 0 ? last : r < 3 ? 0 : 257 + trial;
            if (actual[r] != expected) {
                std::fprintf(stderr, "Argmax V=%d trial=%d row=%d got=%d expected=%d\n",
                             vocab, trial, r, actual[r], expected);
                std::exit(1);
            }
        }
    }
    check(cudaGraphExecDestroy(exec));
    check(cudaStreamDestroy(stream));
    std::printf("Argmax V=%d extreme BF16, ties and nonfinite eager + replay EXACT\n", vocab);
}

void replay(int rows, int vocab) {
    const size_t n = size_t(rows) * vocab;
    std::vector<__nv_bfloat16> input(n);
    for (size_t i = 0; i < n; ++i) {
        // Repeated logits exercise cutoff ties, including the last partial tile.
        float x = float((i * 7919) % 2048) / 128.0f - 8.0f;
        input[i] = __float2bfloat16(i / vocab == 1 ? 0.0f : x);
    }
    input[7] = __float2bfloat16(9.0f);
    input[vocab - 1] = __float2bfloat16(8.5f);
    const int32_t seen[] = {7, 42, vocab - 1};
    Device<__nv_bfloat16> logits(n);
    Device<qwen::GpuSampleParams> params(1);
    Device<float> eager(n + 1), captured(n + 1), scratch(rows * 16384);
    Device<int32_t> ids(3), picks(2);
    check(cudaMemcpy(ids.data, seen, sizeof(seen), cudaMemcpyHostToDevice));
    cudaStream_t stream;
    check(cudaStreamCreate(&stream));
    auto sample = [&](float* p, int index) {
        qwen::launch_sample_from_probs(p, nullptr, vocab, 0.625f, nullptr,
                                      picks.data + index, p + n, scratch.data, stream);
    };

    // Instantiate once for this shape. Every configuration reuses this executable.
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    qwen::launch_sampling_probs_bf16(logits.data, captured.data, rows, vocab,
                                     params.data, scratch.data, stream);
    sample(captured.data, 1);
    check(cudaStreamEndCapture(stream, &graph));
    check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    check(cudaGraphDestroy(graph));

    const qwen::GpuSampleParams cases[] = {
        {1.f, -1, 1.f, 0.f}, {1.25f, 20, .9f, .05f}, {1.f, 65, .9f, 0.f},
        {.75f, 64, 1.f, .02f}, {1.f, 0, .7f, 0.f}, {1.f, vocab, 1.f, .25f},
        {2.f, 1, .8f, 0.f}, {1.f, vocab, .9f, 0.f}, {1.f, 0, .9999f, 0.f},
        {1.25f, 20, .9f, .05f}, {1.f, -1, 1.f, 0.f},
    };
    std::vector<float> expected(n + 1), actual(n + 1);
    int iteration = 0;
    for (const auto& p : cases) {
        check(cudaMemcpyAsync(logits.data, input.data(), n * sizeof(input[0]), cudaMemcpyHostToDevice, stream));
        check(cudaMemcpyAsync(params.data, &p, sizeof(p), cudaMemcpyHostToDevice, stream));
        if (iteration++ & 1)
            qwen::launch_apply_penalties_bf16(logits.data, rows, vocab, ids.data, 3, 1.25f, 1.5f, stream);
        qwen::launch_softmax_probs_bf16(logits.data, eager.data, rows, vocab, p.inv_temp, p.min_p,
                                        scratch.data, stream);
        qwen::launch_topk_topp_filter_probs(eager.data, rows, vocab, p.top_k, p.top_p, scratch.data, stream);
        sample(eager.data, 0);
        check(cudaMemsetAsync(scratch.data, 0xff, rows * 16384 * sizeof(float), stream));
        check(cudaMemsetAsync(captured.data, 0xff, actual.size() * sizeof(float), stream));
        check(cudaGraphLaunch(exec, stream));
        check(cudaStreamSynchronize(stream));
        int32_t tokens[2];
        check(cudaMemcpy(tokens, picks.data, sizeof(tokens), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(expected.data(), eager.data, expected.size() * sizeof(float), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(actual.data(), captured.data, actual.size() * sizeof(float), cudaMemcpyDeviceToHost));
        if (tokens[0] != tokens[1] || std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(float))) {
            std::fprintf(stderr, "Sampling replay %d V=%d k=%d p=%g min_p=%g picks=%d/%d failed\n",
                         iteration, vocab, p.top_k, p.top_p, p.min_p, tokens[0], tokens[1]);
            std::exit(1);
        }
    }
    check(cudaGraphExecDestroy(exec));
    check(cudaStreamDestroy(stream));
    std::printf("Sampling M=%d V=%d one graph, %d replays, probabilities and token EXACT\n",
                rows, vocab, iteration);
}

} // namespace

int main() {
    argmax_cases(40960);
    argmax_cases(248320);
    replay(1, 40960);
    replay(8, 248320);
}
