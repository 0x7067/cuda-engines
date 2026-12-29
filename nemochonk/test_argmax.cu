// Link with the patched Strata nc_kernels.cu object and its normal dependencies.
#include "nc_kernels.cuh"
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace strata::nemochonk;
#define CHECK(call) do { auto err = (call); if (err != cudaSuccess) { \
    std::fprintf(stderr, "%s:%d %s failed: %s\n", __FILE__, __LINE__, #call, cudaGetErrorString(err)); \
    std::exit(2); } } while (0)

int main() {
    constexpr int max_rows = 8, vocab = 262144, guard = 4;
    constexpr int capacity = max_rows * NC_ARGMAX_F32_WORDS + 2 * guard;
    float *logits, *val, *old_val;
    int32_t *id, *old_id;
    cudaStream_t stream;
    CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CHECK(cudaMalloc(&logits, max_rows * vocab * sizeof(float)));
    CHECK(cudaMalloc(&id, capacity * sizeof(int32_t)));
    CHECK(cudaMalloc(&val, capacity * sizeof(float)));
    CHECK(cudaMalloc(&old_id, 64 * sizeof(int32_t)));
    CHECK(cudaMalloc(&old_val, 64 * sizeof(float)));
    std::mt19937 rng(37);
    int cases = 0;
    for (int v : {31, 8193, vocab}) for (int n = 1; n <= max_rows; ++n) {
        std::vector<float> x(n * v);
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        nc_argmax_f32_rows(logits, v, n, id + guard, val + guard, stream);
        CHECK(cudaStreamEndCapture(stream, &graph));
        CHECK(cudaGraphInstantiate(&exec, graph, 0));
        for (int pass = 0; pass < 4; ++pass) {
            for (float& f : x) f = static_cast<float>(static_cast<int>(rng() % 20001) - 10000);
            if (pass >= 2) for (int i = 0; i < n; ++i) {
                float* row = x.data() + i * v;
                const int a = i + 1;
                switch ((i + 4 * (pass - 2)) % 8) {
                    case 0: row[a] = row[v-1] = 20000; break;
                    case 1: row[a] = row[v-1] = INFINITY; break;
                    case 2: std::fill_n(row, v, NAN); break;
                    case 3: std::fill_n(row, v, -INFINITY); break;
                    case 4: row[0] = NAN; row[v-1] = INFINITY; break;
                    case 5: std::fill_n(row, v, -1.f); row[a] = -0.f; row[v-1] = 0.f; break;
                    case 6: row[a] = row[std::min(v-1, a+8192)] = 20000; break;
                    case 7: std::fill_n(row, v, -FLT_MAX); break;
                }
            }
            CHECK(cudaMemcpyAsync(logits, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
            CHECK(cudaMemsetAsync(id, 0xa5, capacity * sizeof(int32_t), stream));
            CHECK(cudaMemsetAsync(val, 0xa5, capacity * sizeof(float), stream));
            // Reproduce the original overlapping 64-word scratch layout and launch order.
            for (int i = 0; i < n; ++i)
                nc_argmax_f32(logits + i * v, v, old_id + i, old_val + i, stream);
            if (pass == 0) nc_argmax_f32_rows(logits, v, n, id + guard, val + guard, stream);
            else CHECK(cudaGraphLaunch(exec, stream));
            CHECK(cudaGetLastError());
            int32_t ids[capacity], refs[max_rows];
            float vals[capacity], refvals[max_rows];
            CHECK(cudaMemcpyAsync(ids, id, sizeof(ids), cudaMemcpyDeviceToHost, stream));
            CHECK(cudaMemcpyAsync(vals, val, sizeof(vals), cudaMemcpyDeviceToHost, stream));
            CHECK(cudaMemcpyAsync(refs, old_id, n * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            CHECK(cudaMemcpyAsync(refvals, old_val, n * sizeof(float), cudaMemcpyDeviceToHost, stream));
            CHECK(cudaStreamSynchronize(stream));
            for (int j = 0; j < capacity; ++j) {
                if (j >= guard && j < guard + n * NC_ARGMAX_F32_WORDS) continue;
                if (static_cast<uint32_t>(ids[j]) != 0xa5a5a5a5u || std::memcmp(vals + j, ids + j, 4)) {
                    std::fprintf(stderr, "scratch overrun V=%d n=%d word=%d\n", v, n, j);
                    return 1;
                }
            }
            for (int i = 0; i < n; ++i) {
                float best = -FLT_MAX;
                int idx = 0;
                for (int j = 0; j < v; ++j) if (x[i*v + j] > best) {
                    best = x[i*v + j];
                    idx = j;
                }
                if (ids[guard + i] != idx || refs[i] != idx ||
                    std::memcmp(&best, vals + guard + i, sizeof(float)) ||
                    std::memcmp(&best, refvals + i, sizeof(float))) {
                    std::fprintf(stderr, "mismatch V=%d n=%d pass=%d row=%d CPU=%d/%g single=%d/%g batch=%d/%g\n",
                                 v, n, pass, i, idx, best, refs[i], refvals[i], ids[guard+i], vals[guard+i]);
                    return 1;
                }
            }
            ++cases;
        }
        CHECK(cudaGraphExecDestroy(exec));
        CHECK(cudaGraphDestroy(graph));
    }
    CHECK(cudaFree(old_val));
    CHECK(cudaFree(old_id));
    CHECK(cudaFree(val));
    CHECK(cudaFree(id));
    CHECK(cudaFree(logits));
    CHECK(cudaStreamDestroy(stream));
    std::printf("NCX argmax EXACT: %d cases, CPU + original + batched, direct and graph replay\n", cases);
}
