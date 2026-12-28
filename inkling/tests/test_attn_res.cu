// AttnRes parity against e6c575f, before source and mixture caching.
// --tune compares cached serial vs grouped reductions.
// --bench times a graph of the 119 AttnRes launches per Inkling forward.
// Instantiate the cached serial control only in this test binary.
#include "kernels.cu"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {
using B = __nv_bfloat16;
using Config = inkling::InklingConfig;

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "test_attn_res: %s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

// Keep the old CUDA implementation independent of the new template,
// including the original block reduction and rsqrt instructions.
__device__ __forceinline__ float rsqrt_approx(float x) {
    float r;
    asm("rsqrt.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v, float* smem) {
    // Another warp may already have begun the next reduction. Its partial
    // sums must not overwrite a result that slow readers still need.
    __shared__ float result;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int nwarps = blockDim.x >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float x = (lane < nwarps) ? smem[lane] : 0.0f;
        x = warp_reduce_sum(x);
        if (lane == 0) result = x;
    }
    __syncthreads();
    return result;
}

__global__ void original(
    const B* __restrict__ stack,
    size_t stack_stride_elems,
    int n_stack,
    const B* __restrict__ last,
    const B* __restrict__ addend,
    const float* __restrict__ queries,
    const B* __restrict__ norm_w,
    B* __restrict__ out_bf16,
    float* __restrict__ out_f32,
    int T, int H, float eps) {
    constexpr int MAX_SRC = 8;
    __shared__ float smem[32];
    __shared__ float s_probs[MAX_SRC];

    int q_idx = blockIdx.x;
    int t = blockIdx.y;
    int tid = threadIdx.x;
    int n_src = n_stack + 1;
    const float* q_ptr = queries + static_cast<size_t>(q_idx) * H;
    size_t row_off = static_cast<size_t>(t) * H;

    float logits[MAX_SRC];
    float inv_rms[MAX_SRC];

    for (int n = 0; n < n_src; ++n) {
        float sq = 0.0f;
        float dot = 0.0f;
        for (int d = tid; d < H; d += blockDim.x) {
            float x;
            if (n < n_stack) {
                x = __bfloat162float(stack[static_cast<size_t>(n) * stack_stride_elems + row_off + d]);
            } else {
                x = __bfloat162float(last[row_off + d]);
                if (addend) x += __bfloat162float(addend[row_off + d]);
            }
            sq = fmaf(x, x, sq);
            dot = fmaf(q_ptr[d], x, dot);
        }
        auto totals = cuda_engines::block_sum_pair<256>(sq, dot);
        float rstd = rsqrt_approx(totals.x / static_cast<float>(H) + eps);
        inv_rms[n] = rstd;
        logits[n] = totals.y * rstd;
    }

    if (tid == 0) {
        float mx = logits[0];
        for (int n = 1; n < n_src; ++n) mx = fmaxf(mx, logits[n]);
        float sum_exp = 0.0f;
        for (int n = 0; n < n_src; ++n) {
            s_probs[n] = expf(logits[n] - mx);
            sum_exp += s_probs[n];
        }
        float inv_sum = 1.0f / sum_exp;
        for (int n = 0; n < n_src; ++n) {
            s_probs[n] = s_probs[n] * inv_sum * inv_rms[n];  // normalize_values=true
        }
    }
    __syncthreads();

    // Compute mixed vector and optional RMSNorm
    float out_rstd = 1.0f;
    if (norm_w != nullptr) {
        float sum_sq = 0.0f;
        for (int d = tid; d < H; d += blockDim.x) {
            float acc = 0.0f;
            for (int n = 0; n < n_src; ++n) {
                float x;
                if (n < n_stack) {
                    x = __bfloat162float(stack[static_cast<size_t>(n) * stack_stride_elems + row_off + d]);
                } else {
                    x = __bfloat162float(last[row_off + d]);
                    if (addend) x += __bfloat162float(addend[row_off + d]);
                }
                acc = fmaf(s_probs[n], x, acc);
            }
            sum_sq = fmaf(acc, acc, sum_sq);
        }
        float total_sq = block_reduce_sum(sum_sq, smem);
        out_rstd = rsqrt_approx(total_sq / static_cast<float>(H) + eps);
    }

    size_t out_off = (static_cast<size_t>(q_idx) * T + t) * H;
    const B* nw = norm_w ? (norm_w + static_cast<size_t>(q_idx) * H) : nullptr;
    for (int d = tid; d < H; d += blockDim.x) {
        float acc = 0.0f;
        for (int n = 0; n < n_src; ++n) {
            float x;
            if (n < n_stack) {
                x = __bfloat162float(stack[static_cast<size_t>(n) * stack_stride_elems + row_off + d]);
            } else {
                x = __bfloat162float(last[row_off + d]);
                if (addend) x += __bfloat162float(addend[row_off + d]);
            }
            acc = fmaf(s_probs[n], x, acc);
        }
        if (nw) {
            float y = acc * out_rstd * __bfloat162float(nw[d]);
            out_bf16[out_off + d] = __float2bfloat16_rn(y);
        } else {
            out_f32[out_off + d] = acc;
        }
    }
}

struct Call {
    int sources, queries;
    bool add, norm;
};

// Same launch shapes and order as the 48 target visits in model.cu.
// Input buffers are synthetic and reused. No other kernels are timed.
std::vector<Call> schedule() {
    std::vector<Call> calls;
    for (int visit = 0; visit < 48; ++visit) {
        const bool loop = visit >= 18 && visit < 42;
        const int i = loop ? 6 + (visit - 18) % 12 : visit < 18 ? visit : visit - 24;
        if (visit == 18) calls.push_back({2, 1, false, false});  // prelude destination
        if (loop) calls.push_back({2, 4, false, false});        // cross-pass messages
        int n = 2 + i / 6;
        calls.push_back({n, 1, i % 6 != 0, !loop});             // feed-forward input
        if (visit == 17 || visit == 29) continue;               // next visit resets the bank
        int nq = Config::is_local_layer(i + 1) ? 1 : 3;
        calls.push_back({n, nq, false, visit < 18 || visit >= 41});
    }
    return calls;
}

void run(int T, int H, bool bench, bool racecheck, bool tune = false) {
    const size_t rows = size_t(T) * H;
    const size_t stride = rows + 17;  // detect assuming packed stack slices
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> draw(-1.f, 1.f);
    std::vector<B> data(9 * stride + 4 * H);
    std::vector<float> queries(4 * H);
    for (auto& x : data) x = B(draw(rng));
    for (auto& q : queries) q = draw(rng) / std::sqrt(float(H));
    // Include exact cancellation in one source and tied logits for query 3.
    for (int d = 0; d < H; d += 3) data[8 * stride + d] = B(-float(data[7 * stride + d]));
    std::fill(queries.begin() + 3 * H, queries.end(), 0.f);

    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    B* stack;
    float *q, *out[2];
    check(cudaMalloc(&stack, data.size() * sizeof(B)));
    check(cudaMalloc(&q, queries.size() * sizeof(float)));
    check(cudaMemcpyAsync(stack, data.data(), data.size() * sizeof(B), cudaMemcpyHostToDevice, stream));
    check(cudaMemcpyAsync(q, queries.data(), queries.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    for (auto& ptr : out) check(cudaMalloc(&ptr, 4 * rows * sizeof(float)));
    auto launch = [&](bool cached, Call c) {
        B* last = stack + 7 * stride;
        B* add = c.add ? stack + 8 * stride : nullptr;
        B* norm = c.norm ? stack + 9 * stride : nullptr;
        B* y = c.norm ? reinterpret_cast<B*>(out[cached]) : nullptr;
        float* z = c.norm ? nullptr : out[cached];
        if (cached) {
            inkling::launch_attn_res(stack, stride, c.sources - 1, last, add, q, c.queries,
                                     norm, y, z, T, H, Config::RMS_NORM_EPS, stream);
        } else if (tune) {
            inkling::dispatch_attn_res(H, c.sources - 1, [&]<int Sources>() {
                inkling::attn_res_kernel<Sources, false><<<dim3(c.queries, T), 256, 0, stream>>>(
                    stack, stride, c.sources - 1, last, add, q, norm, y, z, T, H, Config::RMS_NORM_EPS);
            });
        } else {
            original<<<dim3(c.queries, T), 256, 0, stream>>>(
                stack, stride, c.sources - 1, last, add, q, norm, y, z, T, H, Config::RMS_NORM_EPS);
        }
    };
    auto capture = [&](bool cached, const std::vector<Call>& calls) {
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        for (Call c : calls) launch(cached, c);
        check(cudaStreamEndCapture(stream, &graph));
        check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        check(cudaGraphDestroy(graph));
        return exec;
    };
    std::vector<unsigned char> before(4 * rows * sizeof(float)), after(before.size());
    auto verify = [&](Call c) {
        size_t bytes = rows * c.queries * (c.norm ? sizeof(B) : sizeof(float));
        check(cudaMemcpyAsync(before.data(), out[0], bytes, cudaMemcpyDeviceToHost, stream));
        check(cudaMemcpyAsync(after.data(), out[1], bytes, cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
        if (std::memcmp(before.data(), after.data(), bytes)) {
            auto mismatch = std::mismatch(before.begin(), before.begin() + bytes, after.begin());
            std::fprintf(stderr, "AttnRes T=%d H=%d sources=%d q=%d add=%d norm=%d byte=%td %02x != %02x\n",
                         T, H, c.sources, c.queries, c.add, c.norm,
                         mismatch.first - before.begin(), *mismatch.first, *mismatch.second);
            std::exit(1);
        }
    };
    auto compare = [&](Call c) {
        size_t bytes = rows * c.queries * (c.norm ? sizeof(B) : sizeof(float));
        check(cudaMemsetAsync(out[0], 0x55, bytes, stream));
        check(cudaMemsetAsync(out[1], 0xaa, bytes, stream));
        launch(false, c);
        launch(true, c);
        check(cudaGetLastError());
        verify(c);
        if (T == 1 && !racecheck) {
            // Check every graph shape separately before timing the full
            // schedule, whose launches reuse one output buffer.
            auto graph = capture(true, {c});
            check(cudaMemsetAsync(out[1], 0xaa, bytes, stream));
            check(cudaGraphLaunch(graph, stream));
            verify(c);
            check(cudaGraphExecDestroy(graph));
        }
    };
    if (racecheck) {
        compare({2, 1, false, false});
        compare({3, 4, true, false});
        compare({4, 3, false, true});
        compare({5, 1, true, true});
        compare({8, 1, true, true});
    } else {
        for (int n = 1; n <= 8; ++n)
            for (int nq : {1, 3, 4})
                for (bool add : {false, true})
                    for (bool norm : {false, true}) compare({n, nq, add, norm});
    }
    std::printf("Inkling AttnRes T=%d H=%d raw FP32 and normalized BF16 EXACT\n", T, H);

    if (bench) {
        const auto calls = schedule();
        cudaGraphExec_t graphs[] = {capture(false, calls), capture(true, calls)};
        for (auto graph : graphs) check(cudaGraphLaunch(graph, stream));
        verify(calls.back());
        cudaEvent_t start, end;
        check(cudaEventCreate(&start));
        check(cudaEventCreate(&end));
        for (int pair = 1; pair <= 6; ++pair) {
            for (int order : {0, 1}) {
                int cached = (pair - 1 + order) % 2;
                check(cudaEventRecord(start, stream));
                check(cudaGraphLaunch(graphs[cached], stream));
                check(cudaEventRecord(end, stream));
                check(cudaEventSynchronize(end));
                float ms;
                check(cudaEventElapsedTime(&ms, start, end));
                std::printf("T=%d pair=%d order=%d %s=%d launches=%zu us=%.6f\n",
                            T, pair, order, tune ? "grouped" : "cached", cached, calls.size(), ms * 1000.0);
            }
            verify(calls.back());
        }
        check(cudaEventDestroy(start));
        check(cudaEventDestroy(end));
        for (auto graph : graphs) check(cudaGraphExecDestroy(graph));
    }
    check(cudaFree(stack));
    check(cudaFree(q));
    for (auto ptr : out) check(cudaFree(ptr));
    check(cudaStreamDestroy(stream));
}
}  // namespace

int main(int argc, char** argv) {
    const bool tune = argc == 2 && std::strcmp(argv[1], "--tune") == 0;
    const bool bench = argc == 2 && std::strcmp(argv[1], "--bench") == 0;
    const bool racecheck = argc == 2 && std::strcmp(argv[1], "--racecheck") == 0;
    if (argc != 1 && !bench && !racecheck && !tune) {
        std::fprintf(stderr, "Usage: test_attn_res [--bench|--racecheck|--tune]\n");
        return 2;
    }
    if (racecheck) {
        run(1, Config::HIDDEN, false, true);
    } else {
        run(2, 513, false, false);
        for (int T : {1, 8, 512}) {
            run(T, Config::HIDDEN, bench || tune, false, tune);
            if (!bench && !tune) run(T, Config::HIDDEN, false, false, true);
        }
    }
}
