#include "kernels.cuh"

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
    replay(1, 40960);
    replay(8, 248320);
}
