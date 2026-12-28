// Compare the production M=1 recurrence with the four-CTA implementation
// frozen at e6c575f. Include its device helpers so both sides cannot drift
// together. Also compare compact verification against the general recurrence.
// --bench and --bench-verify time alternating CUDA graphs after equality checks.
#include "kernels.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

// Directly launch the general recurrence for an independent compact reference.
namespace qwen4 {
__global__ void gated_deltanet_recurrent_kernel(
    const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, const float*,
    const float*, float*, __nv_bfloat16*, int, int, int, int, float*, float*, float*, int);
}

namespace {

__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
    __nv_bfloat16 v = *reinterpret_cast<const __nv_bfloat16*>(&bits);
    return __bfloat162float(v);
}

__device__ __forceinline__ float sigmoidf_fast(float x) {
    return __frcp_rn(1.0f + __expf(-x));
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__global__ void __launch_bounds__(128, 4) original_m1(
    const __nv_bfloat16* __restrict__ qkv_conv,
    const __nv_bfloat16* __restrict__ z_in,
    const __nv_bfloat16* __restrict__ a_in,
    const __nv_bfloat16* __restrict__ b_in,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const uint16_t* __restrict__ norm_w,
    float* __restrict__ ssm_state,
    __nv_bfloat16* __restrict__ norm_out,
    int32_t* completion,
    int n_k_heads, int n_v_heads, int head_dim, float rms_eps) {
    int sub = blockIdx.x;       // 0..3
    int hv = blockIdx.y;        // 0..31
    int group = n_v_heads / n_k_heads;
    int hk = hv / group;
    int key_dim = n_k_heads * 128;
    int tid = threadIdx.x;      // 0..127
    int warp = tid >> 5;        // 0..3
    int lane = tid & 31;        // 0..31
    int v_idx = sub * 32 + lane;

    __shared__ float s_tile[128][32];  // 16 KB, 32-way bank-conflict-free on [k][lane]
    __shared__ float q_sh[128], k_sh[128], red_q[4], red_k[4], delta_sh[32];

    float qv = __bfloat162float(qkv_conv[hk * 128 + tid]);
    float kv = __bfloat162float(qkv_conv[key_dim + hk * 128 + tid]);
    float qsq = warp_reduce_sum(qv * qv);
    float ksq = warp_reduce_sum(kv * kv);
    if (lane == 0) { red_q[warp] = qsq; red_k[warp] = ksq; }
    __syncthreads();
    float q_tot = red_q[0] + red_q[1] + red_q[2] + red_q[3];
    float k_tot = red_k[0] + red_k[1] + red_k[2] + red_k[3];
    float q_scale = rsqrtf(static_cast<float>(head_dim));
    q_sh[tid] = qv * rsqrtf(q_tot + 1e-6f) * q_scale;
    k_sh[tid] = kv * rsqrtf(k_tot + 1e-6f);
    __syncthreads();

    float A_val = expf(A_log[hv]);
    float x_sp = __bfloat162float(a_in[hv]) + dt_bias[hv];
    float sp = (x_sp > 20.0f) ? x_sp : log1pf(expf(x_sp));
    float decay = expf(-A_val * sp);
    float beta = sigmoidf_fast(__bfloat162float(b_in[hv]));

    float* st = ssm_state + static_cast<int64_t>(hv) * 16384 + v_idx;
    // SM86: issue eight state loads at a time and fully unroll the two
    // dependent dot products to schedule shared loads ahead of each FMA.
    // Pass 1: 4 warps cooperatively load all 128 rows (coalesced 128B/warp) into smem
#pragma unroll 8
    for (int k = warp; k < 128; k += 4) {
        s_tile[k][lane] = __fmul_rn(st[k * 128], decay);
    }
    __syncthreads();

    // Exact sequential k=0..127 dot in smem (zero DRAM reads!)
    if (warp == 0) {
        float kv_mem = 0.0f;
#pragma unroll 128
        for (int k = 0; k < 128; ++k) {
            kv_mem += s_tile[k][lane] * k_sh[k];
        }
        float vv = __bfloat162float(qkv_conv[2 * key_dim + hv * 128 + v_idx]);
        delta_sh[lane] = (vv - kv_mem) * beta;
    }
    __syncthreads();

    // Pass 2: 4 warps cooperatively update smem & write coalesced 128B/warp to DRAM
    float delta = delta_sh[lane];
#pragma unroll 8
    for (int k = warp; k < 128; k += 4) {
        float s = s_tile[k][lane] + k_sh[k] * delta;
        s_tile[k][lane] = s;
        st[k * 128] = s;
    }
    __syncthreads();

    __shared__ int is_last;
    if (warp == 0) {
        float out_v = 0.0f;
#pragma unroll 128
        for (int k = 0; k < 128; ++k) {
            out_v += s_tile[k][lane] * q_sh[k];
        }
        norm_out[hv * 128 + v_idx] = __float2bfloat16(out_v);
        __threadfence();
        __syncwarp();
        if (lane == 0) {
            is_last = (atomicAdd(&completion[hv], 1) == 3) ? 1 : 0;
        }
    }
    __syncthreads();
    if (!is_last) return;
    if (tid == 0) completion[hv] = 0;
    uint16_t raw_u = __ldcg(reinterpret_cast<const uint16_t*>(norm_out + hv * 128 + tid));
    float x_bf = bf16_to_f32(raw_u);
    q_sh[tid] = x_bf;
    __syncthreads();
    if (warp == 0) {
        float sq = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float v = q_sh[j * 32 + lane];
            sq += v * v;
        }
        sq = warp_reduce_sum(sq);
        if (lane == 0) red_q[0] = rsqrtf(sq / 128.0f + rms_eps);
    }
    __syncthreads();
    float inv_rms = red_q[0];
    float wv = bf16_to_f32(norm_w[tid]) * __bfloat162float(__float2bfloat16(x_bf * inv_rms));
    float gv = sigmoidf_fast(__bfloat162float(z_in[hv * 128 + tid]));
    norm_out[hv * 128 + tid] = __float2bfloat16(wv * gv);
}

#define CHECK(call) do { auto err = (call); if (err != cudaSuccess) { \
    std::fprintf(stderr, "%d: %s\n", __LINE__, cudaGetErrorString(err)); std::exit(2); } } while (0)

using BF = __nv_bfloat16;
using C = qwen4::ModelConfig;
constexpr int heads = C::LIN_V_HEADS, dim = C::LIN_HEAD_DIM, layers = C::NUM_LINEAR;
constexpr int width = heads * dim, cells = width * dim;
static_assert(dim == 128 && heads == 32);

struct Input {
    BF qkv[C::LIN_QKV_DIM], z[width], a[heads], b[heads];
    float log_A[heads], bias[heads];
    uint16_t weight[dim];
};

template<class T> struct Buffer {
    T* p;
    explicit Buffer(size_t n) { CHECK(cudaMalloc(&p, n * sizeof(T))); }
    ~Buffer() { cudaFree(p); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

struct Worker {
    Buffer<float> state;
    Buffer<BF> output;
    Buffer<int32_t> completion{heads};

    Worker(const std::vector<float>& initial, int rows) : state(initial.size()), output(rows * width) {
        CHECK(cudaMemcpy(state.p, initial.data(), initial.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK(cudaMemset(output.p, 0x5a, rows * width * sizeof(BF)));
        CHECK(cudaMemset(completion.p, 0, heads * sizeof(int32_t)));
    }
};

void launch(bool tuned, cudaStream_t s, const Input* in, Worker& w, int nk, int nv,
            int state_row = 0, int out_row = 0) {
    float* state = w.state.p + state_row * cells;
    BF* out = w.output.p + out_row * width;
    if (tuned) {
        qwen4::launch_gated_deltanet_recurrent_m1_norm(
            in->qkv, in->z, in->a, in->b, in->log_A, in->bias, in->weight, state, out,
            w.completion.p, nk, nv, dim, C::RMS_EPS, s, (2 * nk + nv) * dim);
    } else {
        original_m1<<<dim3(4, nv), 128, 0, s>>>(
            in->qkv, in->z, in->a, in->b, in->log_A, in->bias, in->weight, state, out,
            w.completion.p, nk, nv, dim, C::RMS_EPS);
    }
}

template<class F>
cudaGraphExec_t capture(cudaStream_t s, F body) {
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    body();
    CHECK(cudaStreamEndCapture(s, &graph));
    CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    CHECK(cudaGraphDestroy(graph));
    return exec;
}

template<class Bits>
void compare(const char* field, const void* original, const void* tuned, size_t n) {
    std::vector<Bits> a(n), b(n);
    CHECK(cudaMemcpy(a.data(), original, n * sizeof(Bits), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(b.data(), tuned, n * sizeof(Bits), cudaMemcpyDeviceToHost));
    auto it = std::mismatch(a.begin(), a.end(), b.begin()).first;
    if (it != a.end()) {
        auto i = it - a.begin();
        std::fprintf(stderr, "%s[%td] original=%08x tuned=%08x\n", field, i, unsigned(a[i]), unsigned(b[i]));
        std::exit(1);
    }
}

void exact(const Worker& a, const Worker& b, int states, int rows) {
    compare<uint32_t>("state", a.state.p, b.state.p, states * cells);
    compare<uint16_t>("output", a.output.p, b.output.p, rows * width);
    for (auto* done : {a.completion.p, b.completion.p}) {
        int32_t counts[heads];
        CHECK(cudaMemcpy(counts, done, sizeof(counts), cudaMemcpyDeviceToHost));
        for (int n : counts) if (n != 0) {
            std::fprintf(stderr, "Unfinished GDN head\n");
            std::exit(1);
        }
    }
}

Input sample(std::mt19937& rng) {
    std::normal_distribution<float> normal;
    Input x;
    for (auto& v : x.qkv) v = __float2bfloat16(0.39f * normal(rng));
    for (auto& v : x.z) v = __float2bfloat16(1.6f * normal(rng));
    for (int i = 0; i < heads; ++i) {
        x.a[i] = __float2bfloat16(0.7f * normal(rng));
        x.b[i] = __float2bfloat16(1.2f * normal(rng));
        x.log_A[i] = 0.6f * normal(rng);
        x.bias[i] = -4.9f + 1.5f * normal(rng);
    }
    for (auto& w : x.weight) w = __bfloat16_as_ushort(__float2bfloat16(1.f + 0.23f * normal(rng)));
    return x;
}

std::vector<float> initial_state(std::mt19937& rng, int count) {
    std::normal_distribution<float> normal(0.f, 0.07f);
    std::vector<float> initial(count * cells);
    for (float& v : initial) v = normal(rng);
    return initial;
}

void validate(cudaStream_t stream, int nk, int nv) {
    std::mt19937 rng(5731);
    auto state = initial_state(rng, 1);
    state[0] = -0.f;
    state[1] = 0x1p-149f;
    state[2] = -0x1p-126f;
    Worker original(state, 1), tuned(state, 1);
    Buffer<Input> input(1);
    auto graph = capture(stream, [&] { launch(true, stream, input.p, tuned, nk, nv); });
    for (int step = 0; step < 8; ++step) {
        auto x = sample(rng);
        for (int i = 0; i < 2 * nk * dim; ++i) {
            if (step == 1) x.qkv[i] = __float2bfloat16(1e-5f * __bfloat162float(x.qkv[i]));
            if (step == 2) x.qkv[i] = __float2bfloat16(i % dim == i / dim ? -2.f : 0.f);
            if (step == 3) x.qkv[i] = __float2bfloat16(i % 2 ? -0.f : 0.f);
        }
        if (step == 4) {
            for (int i = 0; i < nv; ++i) {
                x.bias[i] = 0.f;
                x.a[i] = __float2bfloat16(i % 3 == 0 ? 20.f : i % 3 == 1 ? 21.f : -12.f);
                x.b[i] = __float2bfloat16(i % 2 ? 28.f : -24.f);
            }
        }
        if (step == 5) for (auto& v : x.qkv) v = __float2bfloat16(12.f * __bfloat162float(v));
        if (step == 7) {
            x.qkv[0] = __float2bfloat16(INFINITY);
            x.qkv[nk * dim + 1] = __ushort_as_bfloat16(0x7fc3);
            x.z[2] = __float2bfloat16(-INFINITY);
        }
        CHECK(cudaMemcpy(input.p, &x, sizeof(x), cudaMemcpyHostToDevice));
        launch(false, stream, input.p, original, nk, nv);
        if (step == 0) launch(true, stream, input.p, tuned, nk, nv);
        else CHECK(cudaGraphLaunch(graph, stream));
        CHECK(cudaGetLastError());
        CHECK(cudaStreamSynchronize(stream));
        // Compare unused heads as well. Short grids must leave them alone.
        exact(original, tuned, 1, 1);
    }
    CHECK(cudaGraphExecDestroy(graph));
    std::printf("GDN M1 K=%d V=%d eager and 7 graph replays, FP32 state and BF16 output EXACT\n", nk, nv);
}

// Keep racecheck focused on the new shared-memory barriers. The frozen
// reference has a separate inter-block completion protocol.
void racecheck(cudaStream_t stream) {
    std::mt19937 rng(5731);
    Worker tuned(initial_state(rng, 1), 1);
    Buffer<Input> input(1);
    auto x = sample(rng);
    CHECK(cudaMemcpy(input.p, &x, sizeof(x), cudaMemcpyHostToDevice));
    launch(true, stream, input.p, tuned, C::LIN_K_HEADS, heads);
    CHECK(cudaGetLastError());
    CHECK(cudaStreamSynchronize(stream));
}

template<class Verify>
void time_graphs(cudaStream_t stream, cudaGraphExec_t (&graph)[2], const char* name,
                 const char* mode, Verify verify) {
    constexpr int repeats = 40, pairs = 10;
    for (int i = 0; i < 32; ++i)
        for (auto g : graph) CHECK(cudaGraphLaunch(g, stream));
    CHECK(cudaStreamSynchronize(stream));
    verify();

    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    for (int pair = 0; pair < pairs; ++pair) {
        for (int order = 0; order < 2; ++order) {
            int i = (pair + order) % 2;
            CHECK(cudaEventRecord(start, stream));
            for (int j = 0; j < repeats; ++j) CHECK(cudaGraphLaunch(graph[i], stream));
            CHECK(cudaEventRecord(stop, stream));
            CHECK(cudaEventSynchronize(stop));
            float ms;
            CHECK(cudaEventElapsedTime(&ms, start, stop));
            std::printf("%s mode=%s pair=%d order=%d tuned=%d calls=%d us=%.6f\n",
                        name, mode, pair, order, i, repeats * layers, double(ms) * 1000 / (repeats * layers));
        }
    }
    verify();
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    for (auto g : graph) CHECK(cudaGraphExecDestroy(g));
}

// Each graph applies 30 different inputs. Sweep visits all 60 MiB of
// recurrent state once, reuse revisits one 2 MiB state. Save every output.
void benchmark(cudaStream_t stream, bool sweep) {
    const int states = sweep ? layers : 1;
    const char* mode = sweep ? "sweep" : "reuse";
    std::mt19937 rng(5731);
    std::vector<Input> h(layers);
    for (auto& x : h) x = sample(rng);
    Buffer<Input> inputs(layers);
    CHECK(cudaMemcpy(inputs.p, h.data(), layers * sizeof(Input), cudaMemcpyHostToDevice));
    auto state = initial_state(rng, states);
    Worker original(state, layers), tuned(state, layers);
    cudaGraphExec_t graph[2];
    for (int i = 0; i < 2; ++i) {
        graph[i] = capture(stream, [&] {
            for (int l = 0; l < layers; ++l)
                launch(i, stream, inputs.p + l, i ? tuned : original,
                       C::LIN_K_HEADS, heads, sweep ? l : 0, l);
        });
    }
    time_graphs(stream, graph, "gdn_m1", mode, [&] { exact(original, tuned, states, layers); });
    std::printf("GDN M1 %s graph warm-up and final state and outputs EXACT\n", mode);
}

constexpr int capacity = 8;
struct VerifyInput {
    BF qkv[capacity * (C::LIN_QKV_DIM + 3)], a[capacity * heads], b[capacity * heads];
    float log_A[heads], bias[heads];
};

struct Compact {
    Buffer<float> decay, knorm, delta;
    explicit Compact(size_t steps) : decay(steps * heads), knorm(steps * C::LIN_KEY_DIM), delta(steps * width) {
        CHECK(cudaMemset(decay.p, 0xff, steps * heads * sizeof(float)));
        CHECK(cudaMemset(knorm.p, 0xff, steps * C::LIN_KEY_DIM * sizeof(float)));
        CHECK(cudaMemset(delta.p, 0xff, steps * width * sizeof(float)));
    }
};

void verify_compact(cudaStream_t stream, int steps, bool bench) {
    const int count = bench ? layers : 1;
    const int rows = capacity * count;
    const int stride = C::LIN_QKV_DIM + (!bench && steps % 2 ? 3 : 0);
    std::mt19937 rng(5731 + steps);
    std::vector<VerifyInput> h(count);
    for (auto& input : h) {
        for (int t = 0; t < steps; ++t) {
            auto x = sample(rng);
            std::copy_n(x.qkv, C::LIN_QKV_DIM, input.qkv + t * stride);
            std::copy_n(x.a, heads, input.a + t * heads);
            std::copy_n(x.b, heads, input.b + t * heads);
            if (t == 0) {
                std::copy_n(x.log_A, heads, input.log_A);
                std::copy_n(x.bias, heads, input.bias);
            }
        }
    }
    if (!bench) {
        h[0].bias[0] = 0.f;
        h[0].a[0] = __float2bfloat16(20.f);
        h[0].a[heads] = __float2bfloat16(21.f);
        std::fill_n(h[0].qkv + stride, dim, __float2bfloat16(-0.f));
        std::fill_n(h[0].qkv + C::LIN_KEY_DIM, dim, __float2bfloat16(1e-6f));
        h[0].qkv[2 * dim] = __float2bfloat16(INFINITY);
        h[0].qkv[stride + C::LIN_KEY_DIM + 3 * dim] = __ushort_as_bfloat16(0x7fc3);
    }
    Buffer<VerifyInput> inputs(count);
    CHECK(cudaMemcpy(inputs.p, h.data(), count * sizeof(VerifyInput), cudaMemcpyHostToDevice));
    auto state = initial_state(rng, count);
    Worker original(state, rows), tuned(state, rows);
    Compact ref(rows), got(rows);
    cudaGraphExec_t graph[2];
    for (int i = 0; i < 2; ++i) {
        graph[i] = capture(stream, [&] {
            for (int l = 0; l < count; ++l) {
                auto* x = inputs.p + l;
                int r = l * capacity;
                if (i == 0) {
                    qwen4::gated_deltanet_recurrent_kernel<<<heads, dim, 0, stream>>>(
                        x->qkv, x->a, x->b, x->log_A, x->bias, original.state.p + l*cells,
                        original.output.p + r*width, steps, C::LIN_K_HEADS, heads, dim,
                        ref.decay.p + r*heads, ref.knorm.p + r*C::LIN_KEY_DIM, ref.delta.p + r*width, stride);
                } else {
                    qwen4::launch_gated_deltanet_recurrent(
                        x->qkv, x->a, x->b, x->log_A, x->bias, tuned.state.p + l*cells,
                        tuned.output.p + r*width, steps, C::LIN_K_HEADS, heads, dim,
                        got.decay.p + r*heads, got.knorm.p + r*C::LIN_KEY_DIM, got.delta.p + r*width, stream, stride);
                }
            }
        });
    }
    auto verify = [&] {
        exact(original, tuned, count, rows);
        compare<uint32_t>("decay", ref.decay.p, got.decay.p, rows * heads);
        compare<uint32_t>("knorm", ref.knorm.p, got.knorm.p, rows * C::LIN_KEY_DIM);
        compare<uint32_t>("delta", ref.delta.p, got.delta.p, rows * width);
    };
    if (bench) {
        char mode[16];
        std::snprintf(mode, sizeof(mode), "T%d", steps);
        time_graphs(stream, graph, "gdn_verify", mode, verify);
    } else {
        for (auto g : graph) CHECK(cudaGraphLaunch(g, stream));
        CHECK(cudaStreamSynchronize(stream));
        verify();
        for (auto g : graph) CHECK(cudaGraphExecDestroy(g));

        // A draft can stop at any row. Commit every possible prefix from
        // the same snapshot and compare with sequential state updates.
        Buffer<float> committed(cells);
        const auto* x = inputs.p;
        for (int t = 0; t < steps; ++t) {
            qwen4::launch_gated_deltanet_recurrent(
                x->qkv + t * stride, x->a + t * heads, x->b + t * heads, x->log_A, x->bias,
                original.state.p, original.output.p + t * width, 1, C::LIN_K_HEADS, heads, dim,
                nullptr, nullptr, nullptr, stream, stride);
            qwen4::launch_commit_compact_gdn(
                tuned.state.p, got.decay.p, got.knorm.p, got.delta.p, committed.p,
                C::LIN_K_HEADS, heads, dim, t + 1, stream, 1, capacity);
            CHECK(cudaStreamSynchronize(stream));
            compare<uint32_t>("committed state", original.state.p, committed.p, cells);
            compare<uint16_t>("step output", original.output.p + t * width, tuned.output.p + t * width, width);
        }
    }
    std::printf("GDN T=%d compact FP32 decay, key, delta and BF16 output EXACT\n", steps);
}

}  // namespace

int main(int argc, char** argv) {
    const bool check_races = argc == 2 && !std::strcmp(argv[1], "--racecheck");
    const bool verify_bench = argc == 2 && !std::strcmp(argv[1], "--bench-verify");
    if (argc > 2 || (argc == 2 && !check_races && !verify_bench && std::strcmp(argv[1], "--bench"))) {
        std::fprintf(stderr, "Usage: test_gdn_m1 [--bench|--bench-verify|--racecheck]\n");
        return 2;
    }
    cudaStream_t stream;
    CHECK(cudaStreamCreate(&stream));
    if (check_races) {
        racecheck(stream);
        verify_compact(stream, 8, false);
        CHECK(cudaStreamDestroy(stream));
        return 0;
    }
    if (argc == 1 || verify_bench) {
        for (int t = 2; t <= capacity; ++t) verify_compact(stream, t, verify_bench);
        if (verify_bench) {
            CHECK(cudaStreamDestroy(stream));
            return 0;
        }
    }
    validate(stream, C::LIN_K_HEADS, heads);
    validate(stream, 1, 1);
    validate(stream, 1, heads);
    validate(stream, 2, 6);
    validate(stream, 4, 4);
    if (argc == 2) {
        benchmark(stream, true);
        benchmark(stream, false);
    }
    CHECK(cudaStreamDestroy(stream));
    return 0;
}
