#include "gather.cuh"
#include "prefill.cuh"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static void check(cudaError_t rc) {
    if (rc != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(rc));
        std::exit(1);
    }
}

struct Tile { int expert, col_low, col_high, padding; };

int main() {
    // Map the same host memory as the engine. Include the first/last bank,
    // repeated IDs, disabled experts, and a partial final block.
    constexpr int n = 24577;
    constexpr size_t stride = n * sizeof(uint4);
    uint4 *host, *device, *weights;
    int32_t *ids, *slots;
    cudaStream_t stream;
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    check(cudaHostAlloc(&host, 512 * stride, cudaHostAllocMapped));
    check(cudaHostGetDevicePointer(&device, host, 0));
    for (int i = 0; i < 512*n; ++i) {
        host[i] = make_uint4(i, ~i, i % 7, i / n);
    }
    check(cudaMalloc(&weights, 10 * stride));
    check(cudaMalloc(&ids, 10 * sizeof(int32_t)));
    check(cudaMalloc(&slots, 10 * sizeof(int32_t)));
    check(cudaStreamCreate(&stream));
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    nemo_gather<<<dim3((n + 255)/256, 10), 256, 0, stream>>>(device, n, ids, weights, slots);
    check(cudaStreamEndCapture(stream, &graph));
    check(cudaGraphInstantiate(&exec, graph, 0));
    std::vector<uint4> result(10*n);
    for (int step = 0; step < 32; ++step) {
        int32_t selected[10] = {511, 0, 8+step, 0, -1, 255, 19, 490-step, 512, 6};
        int32_t remapped[10];
        check(cudaMemcpyAsync(ids, selected, sizeof(selected), cudaMemcpyHostToDevice, stream));
        check(cudaGraphLaunch(exec, stream));
        check(cudaMemcpyAsync(remapped, slots, sizeof(remapped), cudaMemcpyDeviceToHost, stream));
        check(cudaMemcpyAsync(result.data(), weights, 10 * stride, cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
        for (int j = 0; j < 10; ++j) {
            const bool valid = unsigned(selected[j]) < 512;
            if (remapped[j] != (valid ? j : -1) ||
                (valid && std::memcmp(result.data() + j*n, host + selected[j]*n, stride))) {
                std::fprintf(stderr, "step %d slot %d failed\n", step, j);
                return 1;
            }
        }
    }
    // One tile per expert, a duplicate, and empty tiles. Odd IDs are cold.
    Tile *input, *output;
    int *used;
    uint4 *slab;
    constexpr int count = 514;
    check(cudaMallocManaged(&input, count * sizeof(Tile)));
    check(cudaMallocManaged(&output, count * sizeof(Tile)));
    check(cudaMallocManaged(&used, nemo_slab * sizeof(int)));
    check(cudaMallocManaged(&slab, nemo_slab * stride));
    for (int i = 0; i < count; ++i) {
        input[i] = {i % 512, i, i + (i % 2 == 0), 0};
    }
    for (int first = 0; first < 512; first += nemo_slab) {
        check(cudaMemset(used, 0, nemo_slab * sizeof(int)));
        check(cudaMemset(slab, 0, nemo_slab * stride));
        nemo_select_tiles<<<3, 256>>>(input, output, count, first, used);
        nemo_stage_slab<<<dim3((n + 255)/256, nemo_slab), 256>>>(device + first*n, slab, used, n);
        check(cudaDeviceSynchronize());
        for (int i = 0; i < count; ++i) {
            const int id = i % 512 - first;
            Tile expected{};
            if (unsigned(id) < nemo_slab && i % 2 == 0) expected = {id, i, i+1, 0};
            if (std::memcmp(&expected, &output[i], sizeof(Tile))) return 1;
        }
        for (int j = 0; j < nemo_slab; ++j) {
            if (used[j] != (j % 2 == 0)) return 1;
            if (used[j] && std::memcmp(slab + j*n, host + (first+j)*n, stride)) return 1;
            if (!used[j] && slab[j*n].y != 0) return 1;
        }
    }
    check(cudaFree(input));
    check(cudaFree(output));
    check(cudaFree(used));
    check(cudaFree(slab));
    std::puts("Prefill slabs EXACT");
    check(cudaGraphExecDestroy(exec));
    check(cudaGraphDestroy(graph));
    check(cudaStreamDestroy(stream));
    check(cudaFree(ids));
    check(cudaFree(slots));
    check(cudaFree(weights));
    check(cudaFreeHost(host));
    std::puts("Mapped expert gather, 32 graph replays EXACT");
}
