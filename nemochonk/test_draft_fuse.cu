// Compare the single-row DMTP graph fusions to their separate BF16 operations.
#include "nc_kernels.cuh"
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>

using namespace strata::nemochonk;
using bf16 = __nv_bfloat16;
#define CK(f) do { auto err = (f); if (err != cudaSuccess) { \
    std::fprintf(stderr, "%s:%d %s %s\n", __FILE__, __LINE__, #f, cudaGetErrorString(err)); \
    std::exit(1); } } while (0)

int main() {
    constexpr int H = 3072, D = 256, count = 2 * (H + D);
    constexpr float eps = 1e-5f;
    setenv("NCX_BF16_TC", "1", 1);
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    bf16 *in, *outputs;
    std::vector<bf16> data(3 * H + 2 * D * H);
    CK(cudaMalloc(&in, data.size() * sizeof(bf16)));
    CK(cudaMalloc(&outputs, 2 * count * sizeof(bf16)));
    auto b = in + H, norm = b + H, wk = norm + H, wv = wk + D * H;
    cudaGraphExec_t exec[2];
    for (int fused = 0; fused < 2; ++fused) {
        auto residual = outputs + fused * count;
        auto y = residual + H, k = y + H, v = k + D;
        cudaGraph_t graph;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        if (fused) {
            nc_add_rmsnorm_bf16(in, b, norm, residual, y, eps, st);
            nc_draft_kv_bf16(y, wk, wv, k, v, st);
        } else {
            nc_add_bf16(in, b, residual, H, st);
            nc_rmsnorm_bf16(residual, norm, y, 1, H, eps, st);
            nc_bf16_linear(nullptr, y, wk, k, 1, D, H, st);
            nc_bf16_linear(nullptr, y, wv, v, 1, D, H, st);
        }
        CK(cudaStreamEndCapture(st, &graph));
        CK(cudaGraphInstantiate(&exec[fused], graph, 0));
        CK(cudaGraphDestroy(graph));
    }
    uint32_t seed = 42;
    auto next = [&]() {
        seed = seed * 1664525u + 1013904223u;
        return float(int(seed >> 8) - 8388608) * 0x1p-23f;
    };
    for (auto& x : data) x = __float2bfloat16(next());
    CK(cudaMemcpy(in, data.data(), data.size() * sizeof(bf16), cudaMemcpyHostToDevice));
    std::vector<uint16_t> bits(2 * count);
    for (int i = 0; i < 64; ++i) {
        // Include zero, exact cancellation, BF16 halfway cases, and different RMS ranges.
        for (int j = 0; j < H; ++j) {
            float x = i == 0 ? 0.f : i == 2 ? 1.f : next() * float(1 << (i % 16));
            float z = i == 0 ? 0.f : i == 1 ? -x : i == 2 ? 0x1p-8f : next();
            data[j] = __float2bfloat16(x);
            data[j + H] = __float2bfloat16(z);
        }
        CK(cudaMemcpyAsync(in, data.data(), 2 * H * sizeof(bf16), cudaMemcpyHostToDevice, st));
        for (auto path : exec) CK(cudaGraphLaunch(path, st));
        CK(cudaMemcpyAsync(bits.data(), outputs, bits.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        for (int j = 0; j < count; ++j) {
            if (bits[j] == bits[count + j]) continue;
            std::fprintf(stderr, "draft fusion mismatch, case %d index %d: %04x vs %04x\n",
                         i, j, bits[j], bits[count + j]);
            return 1;
        }
    }
    std::puts("DMTP residual, RMSNorm, K, V EXACT across 64 graph replays");
    cudaEvent_t begin, end;
    CK(cudaEventCreate(&begin));
    CK(cudaEventCreate(&end));
    float us[2] = {};
    constexpr int iters = 500;
    for (int path : {0, 1, 1, 0, 1, 0, 0, 1}) {
        CK(cudaEventRecord(begin, st));
        for (int i = 0; i < iters; ++i) CK(cudaGraphLaunch(exec[path], st));
        CK(cudaEventRecord(end, st));
        CK(cudaEventSynchronize(end));
        float ms;
        CK(cudaEventElapsedTime(&ms, begin, end));
        us[path] += 1000 * ms / (4 * iters);
    }
    std::printf("DMTP BF16 graph (us) separate %.3f fused %.3f\n", us[0], us[1]);
    CK(cudaEventDestroy(begin));
    CK(cudaEventDestroy(end));
    for (auto path : exec) CK(cudaGraphExecDestroy(path));
    CK(cudaFree(outputs));
    CK(cudaFree(in));
    CK(cudaStreamDestroy(st));
}
