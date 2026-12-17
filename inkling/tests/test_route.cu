// Compare production routing to the pre-warp CUDA implementation, including
// the exact log/exp instructions and serial summation used for the weights.
#include "kernels.cuh"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>

namespace {
void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "test_route: %s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

__global__ void serial_route(const float* __restrict__ logits,
                             const float* __restrict__ bias,
                             int32_t* __restrict__ topk_ids,
                             float* __restrict__ topk_weights,
                             float route_scale) {
    // 1 block of 128 threads per token (1 thread per expert)
    __shared__ float s_score[128];
    __shared__ float s_logit[128];
    __shared__ int32_t s_ids[8];
    __shared__ float s_logp[8];

    int t = blockIdx.x;
    int e = threadIdx.x;
    float lg = logits[static_cast<size_t>(t) * 128 + e];
    float sig = 1.0f / (1.0f + expf(-lg));
    s_score[e] = sig + bias[e];
    s_logit[e] = lg;
    __syncthreads();

    if (e == 0) {
        for (int k = 0; k < 8; ++k) {
            int best_e = 0;
            float best_s = -INFINITY;
            for (int j = 0; j < 128; ++j) {
                if (s_score[j] > best_s) {
                    best_s = s_score[j];
                    best_e = j;
                }
            }
            s_score[best_e] = -INFINITY;
            s_ids[k] = best_e;
            float sel = s_logit[best_e];
            // log_sigmoid(sel) = min(sel, 0) - log1p(exp(-|sel|))
            s_logp[k] = fminf(sel, 0.0f) - log1pf(expf(-fabsf(sel)));
        }
        float mx = s_logp[0];
        for (int k = 1; k < 8; ++k) mx = fmaxf(mx, s_logp[k]);
        float sum = 0.0f;
        float ex[8];
        for (int k = 0; k < 8; ++k) {
            ex[k] = expf(s_logp[k] - mx);
            sum += ex[k];
        }
        float lse = mx + logf(sum);
        for (int k = 0; k < 8; ++k) {
            topk_ids[t * 8 + k] = s_ids[k];
            topk_weights[t * 8 + k] = expf(s_logp[k] - lse) * route_scale;
        }
    }
}

constexpr int max_tokens = 512;
struct Inputs {
    float logits[max_tokens * 128];
    float bias[128];
};
struct Outputs {
    int32_t ids[max_tokens * 8];
    float weights[max_tokens * 8];
};

void compare(const char* name, int T, const Outputs& expected, const Outputs& actual) {
    for (int i = 0; i < T * 8; ++i) {
        auto before = std::bit_cast<uint32_t>(expected.weights[i]);
        auto after = std::bit_cast<uint32_t>(actual.weights[i]);
        if (expected.ids[i] != actual.ids[i] || before != after) {
            std::fprintf(stderr, "%s T=%d row=%d rank=%d expected %d/%08x got %d/%08x\n",
                         name, T, i / 8, i % 8, expected.ids[i], before, actual.ids[i], after);
            std::exit(1);
        }
    }
}

void run(int T, bool bench) {
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    Inputs in{}, *device;
    Outputs expected, actual, *reference, *candidate;
    check(cudaMalloc(&device, sizeof(Inputs)));
    check(cudaMalloc(&reference, sizeof(Outputs)));
    check(cudaMalloc(&candidate, sizeof(Outputs)));
    auto launch = [&](bool warp) {
        if (warp) {
            inkling::launch_moe_route(device->logits, device->bias, candidate->ids,
                                      candidate->weights, T, 8.0f, stream);
        } else {
            serial_route<<<T, 128, 0, stream>>>(device->logits, device->bias, reference->ids,
                                               reference->weights, 8.0f);
        }
    };
    auto capture = [&](bool warp, int launches) {
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        for (int i = 0; i < launches; ++i) launch(warp);
        check(cudaStreamEndCapture(stream, &graph));
        check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        check(cudaGraphDestroy(graph));
        return exec;
    };
    auto verify = [&](const char* name) {
        check(cudaMemcpyAsync(&expected, reference, sizeof(Outputs), cudaMemcpyDeviceToHost, stream));
        check(cudaMemcpyAsync(&actual, candidate, sizeof(Outputs), cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
        compare(name, T, expected, actual);
    };

    // Replay one graph against changing logits and biases at the same addresses.
    cudaGraphExec_t replay = capture(true, 1);
    auto test = [&](const char* name) {
        check(cudaMemcpyAsync(device, &in, sizeof(in), cudaMemcpyHostToDevice, stream));
        check(cudaMemsetAsync(reference, 0, sizeof(Outputs), stream));
        check(cudaMemsetAsync(candidate, 0xff, sizeof(Outputs), stream));
        launch(false);
        launch(true);
        check(cudaGetLastError());
        verify(name);
        check(cudaMemsetAsync(candidate, 0xff, sizeof(Outputs), stream));
        check(cudaGraphLaunch(replay, stream));
        verify(name);
    };
    test("all tied");
    for (int i = 0; i < T * 128; ++i) in.logits[i] = float((i + i / 128) % 13);
    test("ties across lanes");
    std::fill_n(in.bias, 128, -INFINITY);
    test("all ineligible");
    in.bias[2] = NAN;
    in.bias[31] = in.bias[64] = in.bias[127] = INFINITY;
    test("positive infinity then repeated expert 0");
    std::fill_n(in.logits, T * 128, NAN);
    test("NaN fallback logit");

    // sigmoid(-inf) = 0, so scores straddle zero down to the least subnormal.
    std::fill_n(in.logits, T * 128, -INFINITY);
    std::fill_n(in.bias, 128, -INFINITY);
    in.bias[1] = -0x1p-126f;
    in.bias[32] = -0x1p-149f;
    in.bias[34] = -0.0f;
    in.bias[63] = 0.0f;
    in.bias[64] = 0x1p-149f;
    in.bias[95] = 0x1p-126f;
    in.bias[96] = 0x1p-148f;
    in.bias[127] = -0x1p-148f;
    test("subnormals");

    std::mt19937 rng(711);
    for (float& v : in.bias) v = std::bit_cast<float>(uint32_t(rng()));
    for (float& v : in.logits) v = std::bit_cast<float>(uint32_t(rng()));
    test("random bit patterns");
    std::uniform_real_distribution<float> sample(-1.0f, 1.0f);
    for (float& v : in.bias) v = sample(rng) * 0.1f;
    for (float& v : in.logits) v = sample(rng) * 6.0f;
    test("random finite");
    check(cudaGraphExecDestroy(replay));
    std::printf("Inkling route T=%d direct + graph IDs and FP32 weight bits EXACT\n", T);

    if (bench) {
        // Time a chain of kernel nodes so host launch latency does not dominate.
        constexpr int launches = 256;
        cudaGraphExec_t graphs[] = {capture(false, launches), capture(true, launches)};
        cudaEvent_t start, stop;
        check(cudaEventCreate(&start));
        check(cudaEventCreate(&stop));
        for (auto graph : graphs) check(cudaGraphLaunch(graph, stream));
        verify("warmup");
        for (int pair = 0; pair < 6; ++pair) {
            for (int order = 0; order < 2; ++order) {
                int warp = (pair + order) % 2;
                check(cudaEventRecord(start, stream));
                check(cudaGraphLaunch(graphs[warp], stream));
                check(cudaEventRecord(stop, stream));
                check(cudaEventSynchronize(stop));
                float ms;
                check(cudaEventElapsedTime(&ms, start, stop));
                verify("timed");
                std::printf("T=%d pair=%d order=%d warp=%d launches=%d us=%.6f EXACT\n",
                            T, pair + 1, order, warp, launches, ms * 1000.0 / launches);
            }
        }
        check(cudaEventDestroy(stop));
        check(cudaEventDestroy(start));
        for (auto graph : graphs) check(cudaGraphExecDestroy(graph));
    }

    check(cudaFree(candidate));
    check(cudaFree(reference));
    check(cudaFree(device));
    check(cudaStreamDestroy(stream));
}
}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc == 2 && std::strcmp(argv[1], "--bench") == 0;
    if (argc != 1 && !bench) {
        std::fprintf(stderr, "Usage: test_route [--bench]\n");
        return 2;
    }
    for (int T : {1, 8, 512}) run(T, bench);
}
