#include "../../qwen/src/kernels.cuh"
#include "../../qwen/src/weights.hpp"

#include <cuda.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
constexpr int width = qwen::ModelConfig::VOCAB_SIZE;
constexpr int threads = 128, rows = 16, nodes = 64, replays = 32;
static_assert(width % (4 * threads) == 0 && nodes % rows == 0);
enum Variant { scalar, packed, direct };
const char* names[] = {"qwen", "cuda4", "sass4"};

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "runtime: %s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

void check(CUresult status) {
    if (status != CUDA_SUCCESS) {
        const char* msg = nullptr;
        cuGetErrorString(status, &msg);
        std::fprintf(stderr, "driver: %d %s\n", int(status), msg ? msg : "");
        std::exit(1);
    }
}

// Same layout, grid and no-tail contract as the Blood emitter.
__global__ void cuda4(const uint2* in, uint4* out) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    uint2 v = in[i];
    out[i] = make_uint4(v.x << 16, v.x & 0xffff0000u, v.y << 16, v.y & 0xffff0000u);
}

struct Runner {
    CUfunction fn;
    cudaStream_t stream;
    uint16_t* input;
    uint32_t* output;

    void launch(Variant v, int row) const {
        auto* src = input + row * width;
        auto* dst = output + row * width;
        constexpr int blocks = width / (threads * 4);
        if (v == scalar) {
            qwen::launch_bf16_to_f32(reinterpret_cast<__nv_bfloat16*>(src),
                                    reinterpret_cast<float*>(dst), width, stream);
            check(cudaGetLastError());
        } else if (v == packed) {
            cuda4<<<blocks, threads, 0, stream>>>(reinterpret_cast<uint2*>(src),
                                                  reinterpret_cast<uint4*>(dst));
            check(cudaGetLastError());
        } else {
            void* args[] = {&src, &dst};
            check(cuLaunchKernel(fn, blocks, 1, 1, threads, 1, 1, 0, stream, args, nullptr));
        }
    }

    void verify() const {
        std::vector<uint16_t> bits(width * rows);
        // Every possible pattern in each of the four vector positions.
        for (unsigned i = 0; i < bits.size(); ++i)
            bits[i] = uint16_t((i / 4) * 40503u + (i % 4) * 7919u);
        check(cudaMemcpy(input, bits.data(), bits.size() * 2, cudaMemcpyHostToDevice));
        std::vector<uint32_t> result(bits.size());
        for (Variant v : {scalar, packed, direct}) {
            check(cudaMemsetAsync(output, 0xcd, result.size() * 4, stream));
            for (int row = 0; row < rows; ++row) launch(v, row);
            check(cudaStreamSynchronize(stream));
            check(cudaMemcpy(result.data(), output, result.size() * 4, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < result.size(); ++i) {
                if (result[i] != uint32_t(bits[i]) << 16) {
                    std::fprintf(stderr, "%s [%zu] %04x -> %08x\n", names[v], i, bits[i], result[i]);
                    std::exit(1);
                }
            }
            std::printf("%s EXACT (%zu elements)\n", names[v], result.size());
        }
    }

    void bench(int working_rows) const {
        cudaGraphExec_t graphs[3];
        for (Variant v : {scalar, packed, direct}) {
            cudaGraph_t graph;
            check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            for (int i = 0; i < nodes; ++i) launch(v, i % working_rows);
            check(cudaStreamEndCapture(stream, &graph));
            check(cudaGraphInstantiate(&graphs[v], graph, 0));
            check(cudaGraphDestroy(graph));
        }
        cudaEvent_t start, end;
        check(cudaEventCreate(&start));
        check(cudaEventCreate(&end));
        auto measure = [&](Variant v) {
            check(cudaEventRecord(start, stream));
            for (int i = 0; i < replays; ++i) check(cudaGraphLaunch(graphs[v], stream));
            check(cudaEventRecord(end, stream));
            check(cudaEventSynchronize(end));
            float ms;
            check(cudaEventElapsedTime(&ms, start, end));
            return ms * 1000 / (nodes * replays);
        };
        for (int i = 0; i < 12; ++i) measure(Variant(i % 3));

        // Pair each permutation with its reverse so every pair sees ABBA and BAAB.
        std::vector<float> times[3], ratios;
        int wins = 0;
        for (int round = 0; round < 24; ++round) {
            float t[3]{};
            for (int j : {0, 1, 2, 2, 1, 0}) {
                int position = (round % 2 == 0) ? j : 2 - j;
                auto v = Variant((round + position) % 3);
                t[v] += measure(v) * 0.5f;
            }
            for (Variant v : {scalar, packed, direct}) times[v].push_back(t[v]);
            ratios.push_back(t[packed] / t[direct]);
            wins += t[direct] < t[packed];
        }
        auto median = [](std::vector<float>& values) {
            std::sort(values.begin(), values.end());
            auto mid = values.size() / 2;
            return (values[mid - 1] + values[mid]) * 0.5f;
        };
        std::printf("rows=%d median us/row", working_rows);
        for (Variant v : {scalar, packed, direct})
            std::printf(" %s=%.4f", names[v], median(times[v]));
        float speedup = median(ratios);
        std::printf(" paired cuda4/sass4=%.4fx (middle 50%% %.4f..%.4f) sass4 wins=%d/24\n",
                    speedup, ratios[6], ratios[17], wins);
        for (auto graph : graphs) check(cudaGraphExecDestroy(graph));
        check(cudaEventDestroy(start));
        check(cudaEventDestroy(end));
    }
};
}  // namespace

int main(int argc, char** argv) {
    bool verify_only = argc == 3 && std::strcmp(argv[2], "--verify-only") == 0;
    if (argc != 2 && !verify_only) return 2;
    cudaDeviceProp gpu{};
    check(cudaGetDeviceProperties(&gpu, 0));
    std::printf("%s SM%d%d, %d logits/row\n", gpu.name, gpu.major, gpu.minor, width);
    if (gpu.major != 8 || gpu.minor != 6) return 2;

    Runner run{};
    check(cudaStreamCreateWithFlags(&run.stream, cudaStreamNonBlocking));
    CUmodule module;
    check(cuModuleLoad(&module, argv[1]));
    check(cuModuleGetFunction(&run.fn, module, "widen"));
    check(cudaMalloc(&run.input, width * rows * 2));
    check(cudaMalloc(&run.output, width * rows * 4));
    run.verify();
    if (!verify_only) {
        run.bench(1);
        run.bench(rows);
    }
    check(cudaFree(run.input));
    check(cudaFree(run.output));
    check(cuModuleUnload(module));
    check(cudaStreamDestroy(run.stream));
}
