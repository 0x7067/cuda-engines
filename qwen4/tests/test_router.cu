// Freeze the old selector separately: the HC fallback and cooperative
// path both call decode_topk_256, so comparing just those paths can miss drift.
#include "../src/kernels.cu"
#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

#define CHECK(x) do { auto e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); std::exit(1); } } while (0)

namespace {

__device__ __forceinline__ void original_decode_topk_256(
    const float* router_logits, int* router_topk_ids, float* router_topk_weights, int router_top_k) {
    int lane = threadIdx.x & 31;
    float v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = router_logits[i * 32 + lane];
    float max_top = -FLT_MAX;
    float w_sum = 0.0f;
    for (int k = 0; k < router_top_k; ++k) {
        float best_l = -FLT_MAX;
        int best_e = 256;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int idx_e = i * 32 + lane;
            if (v[i] > best_l || (v[i] == best_l && idx_e < best_e)) {
                best_l = v[i];
                best_e = idx_e;
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            float ol = __shfl_xor_sync(0xffffffffu, best_l, off);
            int oe = __shfl_xor_sync(0xffffffffu, best_e, off);
            if (ol > best_l || (ol == best_l && oe < best_e)) {
                best_l = ol;
                best_e = oe;
            }
        }
        if (lane == 0) {
            if (k == 0) max_top = best_l;
            float w = __expf(best_l - max_top);
            router_topk_ids[k] = best_e;
            router_topk_weights[k] = w;
            w_sum += w;
        }
        if ((best_e & 31) == lane) {
            int slot = best_e >> 5;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (i == slot) v[i] = -FLT_MAX;
            }
        }
    }
    if (lane == 0 && w_sum > 0.0f) {
        float inv_w = 1.0f / w_sum;
        for (int k = 0; k < router_top_k; ++k) router_topk_weights[k] *= inv_w;
    }
}

__global__ void original_router(const float* logits, int* ids, float* weights, int k) {
    original_decode_topk_256(logits + blockIdx.x * 256, ids + blockIdx.x * k, weights + blockIdx.x * k, k);
}

template<class T> struct Buffer {
    T* p;
    explicit Buffer(size_t n) { CHECK(cudaMalloc(&p, n * sizeof(T))); }
    ~Buffer() { cudaFree(p); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

struct Outputs {
    Buffer<int> ids;
    Buffer<float> weights;
    explicit Outputs(int n) : ids(n), weights(n) {}
};

template<class F>
cudaGraphExec_t capture(cudaStream_t stream, F launch) {
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    launch();
    CHECK(cudaStreamEndCapture(stream, &graph));
    CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    CHECK(cudaGraphDestroy(graph));
    return exec;
}

constexpr int rows = 1024;
void inputs(std::vector<float>& logits, int trial) {
    std::mt19937 rng(70263 + trial);
    std::uniform_real_distribution<float> uniform(-12, 12);
    for (int r = 0; r < rows; ++r) {
        auto* v = logits.data() + 256 * r;
        for (int e = 0; e < 256; ++e) {
            if (r < 256) v[e] = e == ((r + trial) & 255) ? 1.f : -1.f; // Every winning slot.
            else if (r < 512) v[e] = uniform(rng);
            else if (r < 768) v[e] = std::bit_cast<float>(uint32_t(rng()));
            else v[e] = int(rng() % 7) - 3; // Ties within and across lanes.
        }
    }
    // Change positions on replay as well as values. The old -FLT_MAX mask
    // can select an already chosen ID again, or 256 if every input is invalid.
    auto row = [&](int i) { return logits.data() + 256 * (768 + i + 16 * trial); };
    const float special[] = {NAN, -INFINITY, -FLT_MAX, -0.f, 0.f, FLT_MAX, INFINITY};
    for (int i = 0; i < 7; ++i) std::fill_n(row(i), 256, special[i]);
    for (int i = 0; i < 256; ++i) {
        row(7)[i] = i % 2 ? -0.f : 0.f;
        row(8)[i] = i % 2 ? -INFINITY : NAN;
        row(9)[i] = i % 2 ? -FLT_MAX : NAN;
        row(10)[i] = std::bit_cast<float>(uint32_t((i % 2 ? 0x80000000u : 0u) | i));
        row(11)[i] = std::bit_cast<float>(0x3f800000u + uint32_t(i % 53));
        row(12)[i] = -INFINITY;
        row(13)[i] = special[(i + trial) % 7];
    }
    row(12)[255 - trial] = 1.f;
    row(14)[31] = row(14)[32] = row(14)[63] = row(14)[255] = FLT_MAX;
    row(15)[32] = row(15)[255] = INFINITY;
}

// The old selector is a bitwise oracle only when neither its -FLT_MAX
// removal marker nor a nonfinite value can enter the selected set.
void check_outputs(const std::vector<float>& logits, Outputs& actual, Outputs& reference,
                   int k, int trial, bool prefill = false) {
    std::vector<int> ids(rows*k), ref_ids(rows*k);
    std::vector<float> weights(rows*k), ref_weights(rows*k);
    CHECK(cudaMemcpy(ids.data(), actual.ids.p, ids.size()*sizeof(int), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(weights.data(), actual.weights.p, weights.size()*sizeof(float), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(ref_ids.data(), reference.ids.p, ids.size()*sizeof(int), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(ref_weights.data(), reference.weights.p, weights.size()*sizeof(float), cudaMemcpyDeviceToHost));
    for (int r = 0; r < rows; ++r) {
        const float* v = logits.data() + 256*r;
        bool exact = prefill || (std::count_if(v, v+256, [](float x) { return x > -FLT_MAX; }) >= k &&
                                  std::find(v, v+256, INFINITY) == v+256);
        int order[256];
        auto score = [&](int id) { return std::isnan(v[id]) ? -INFINITY : v[id]; };
        if (!exact) {
            std::iota(order, order+256, 0);
            std::stable_sort(order, order+256, [&](int a, int b) { return score(a) > score(b); });
        }
        bool seen[256] = {};
        double sum = 0;
        for (int rank = 0; rank < k; ++rank) {
            int i = r*k + rank;
            int id = ids[i];
            float w = weights[i];
            bool ok = id >= 0 && id < 256 && !seen[id] && w >= 0 && std::isfinite(w);
            if (exact) {
                ok = ok && id == ref_ids[i] && std::bit_cast<unsigned>(w) == std::bit_cast<unsigned>(ref_weights[i]);
            } else {
                // Check mass relative to the winning expert before normalization.
                float peak = score(order[0]);
                float ratio = score(order[rank]) == peak ? 1.f : std::exp(score(order[rank]) - peak);
                ok = ok && id == order[rank] && std::abs(w - weights[r*k]*ratio) < 2e-6f;
            }
            if (!ok) {
                fprintf(stderr, "prefill=%d k=%d trial=%d row=%d rank=%d id=%d weight=%g expected ID=%d\n",
                        prefill, k, trial, r, rank, id, w, exact ? ref_ids[i] : order[rank]);
                std::exit(1);
            }
            seen[id] = true;
            sum += w;
        }
        if (std::abs(sum - 1.) > 2e-5) {
            fprintf(stderr, "router k=%d trial=%d row=%d weights sum to %g\n", k, trial, r, sum);
            std::exit(1);
        }
    }
}

void check_router(cudaStream_t stream) {
    std::vector<float> v(rows * 256);
    Buffer<float> logits(v.size());
    for (int k : {1, 4, 8, 16, 31, 32, 33, 65, 256}) {
        Outputs original(rows * k), tuned(rows * k);
        auto launch = [&] {
            qwen4::moe_router_verify_topk_kernel<<<rows, 32, 0, stream>>>(logits.p, tuned.ids.p, tuned.weights.p, k);
        };
        cudaGraphExec_t exec = capture(stream, launch);
        for (int trial = 0; trial < 3; ++trial) {
            inputs(v, trial);
            CHECK(cudaMemcpy(logits.p, v.data(), v.size()*sizeof(float), cudaMemcpyHostToDevice));
            CHECK(cudaMemset(tuned.ids.p, 0xff, rows*k*sizeof(int)));
            CHECK(cudaMemset(tuned.weights.p, 0xff, rows*k*sizeof(float)));
            original_router<<<rows, 32, 0, stream>>>(logits.p, original.ids.p, original.weights.p, k);
            if (trial == 0) launch();
            else CHECK(cudaGraphLaunch(exec, stream));
            CHECK(cudaGetLastError());
            CHECK(cudaStreamSynchronize(stream));
            check_outputs(v, tuned, original, k, trial);
            if (k == 8) {
                // Prefill normalizes twice. Compare its warp and block paths
                // to each other, including their handling of invalid logits.
                qwen4::moe_router_topk8_warp256_kernel<<<rows, 32, 0, stream>>>(
                    logits.p, tuned.ids.p, tuned.weights.p, rows, k);
                qwen4::moe_router_topk8_kernel<<<rows, 256, 0, stream>>>(
                    nullptr, nullptr, original.ids.p, original.weights.p, rows, 0, 256, k, logits.p);
                CHECK(cudaGetLastError());
                CHECK(cudaStreamSynchronize(stream));
                check_outputs(v, tuned, original, k, trial, true);
            }
        }
        CHECK(cudaGraphExecDestroy(exec));
        printf("router k=%d rows=%d eager + 2 changed-input graph replays ordinary rows EXACT, exceptional rows checked\n", k, rows);
    }
}

// Optional selector-only timing, including graph node dispatch. Alternate
// which graph runs first to reduce clock drift. No timing threshold in CI.
void bench(cudaStream_t stream, int batch) {
    constexpr int calls = 128, k = 8;
    std::vector<float> v(rows * 256);
    inputs(v, 0);
    Buffer<float> logits(v.size());
    CHECK(cudaMemcpy(logits.p, v.data(), v.size()*sizeof(float), cudaMemcpyHostToDevice));
    Outputs out(batch*k);
    cudaGraphExec_t graph[2];
    for (int tuned = 0; tuned < 2; ++tuned) {
        graph[tuned] = capture(stream, [&] {
            for (int i = 0; i < calls; ++i) {
                const float* x = logits.p + (256 + (i * batch) % 256) * 256;
                if (tuned) qwen4::moe_router_verify_topk_kernel<<<batch, 32, 0, stream>>>(x, out.ids.p, out.weights.p, k);
                else original_router<<<batch, 32, 0, stream>>>(x, out.ids.p, out.weights.p, k);
            }
        });
        CHECK(cudaGraphLaunch(graph[tuned], stream));
    }
    cudaEvent_t start, end;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&end));
    for (int pair = 0; pair < 10; ++pair) {
        for (int pos = 0; pos < 2; ++pos) {
            int tuned = (pair + pos) % 2;
            CHECK(cudaEventRecord(start, stream));
            CHECK(cudaGraphLaunch(graph[tuned], stream));
            CHECK(cudaEventRecord(end, stream));
            CHECK(cudaEventSynchronize(end));
            float ms;
            CHECK(cudaEventElapsedTime(&ms, start, end));
            printf("router rows=%d pair=%d order=%d tuned=%d calls=%d us=%.6f\n",
                   batch, pair, pos, tuned, calls, ms * 1000 / calls);
        }
    }
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(end));
    for (auto g : graph) CHECK(cudaGraphExecDestroy(g));
}

} // namespace

int main(int argc, char** argv) {
    cudaStream_t stream;
    CHECK(cudaStreamCreate(&stream));
    check_router(stream);
    if (argc == 2 && !std::strcmp(argv[1], "--bench")) {
        for (int batch : {1, 8}) bench(stream, batch);
    }
    CHECK(cudaStreamDestroy(stream));
}
