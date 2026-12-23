// Compare the tiled Markov step with the original row-major CUDA kernel
// and check the folded Markov logits and proposal IDs.
#include "kernels.cuh"
#include "weights.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <random>
#include <utility>
#include <vector>

namespace {
using B = __nv_bfloat16;
constexpr int R = inkling::InklingConfig::MARKOV_RANK;
constexpr int steps = inkling::InklingConfig::DRAFT_BLOCK_SIZE - 1;
constexpr int tokens = 19;

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "test_markov: %s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

__device__ __forceinline__ float round_bf16_f32(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

// Keep the original launch shape, serial projections and all rounding points.
__global__ void original(const B* __restrict__ state, int32_t imm, const int32_t* __restrict__ dev,
                         const B* __restrict__ embed, const float* __restrict__ ctx,
                         const B* __restrict__ rows, B* __restrict__ out, B* __restrict__ latent) {
    __shared__ float x[2 * R];
    int c = threadIdx.x;
    int32_t token = dev ? dev[0] : imm;
    x[c] = __bfloat162float(state[c]);
    x[R + c] = __bfloat162float(embed[static_cast<size_t>(token) * R + c]);
    __syncthreads();
    float raw[3];
    #pragma unroll 1
    for (int k = 0; k < 3; ++k) {
        int row = k * R + c;
        const B* w = rows + static_cast<size_t>(row) * (2 * R);
        float acc = ctx[row];
        #pragma unroll 4
        for (int j = 0; j < 2 * R; ++j) acc = fmaf(x[j], __bfloat162float(w[j]), acc);
        raw[k] = round_bf16_f32(acc);
    }
    float gate = round_bf16_f32(1.0f / (1.0f + expf(-raw[0])));
    float cand = round_bf16_f32(tanhf(raw[1]));
    float keep = round_bf16_f32(gate * x[c]);
    float upd = round_bf16_f32(round_bf16_f32(1.0f - gate) * cand);
    out[c] = __float2bfloat16_rn(keep + upd);
    latent[c] = __float2bfloat16_rn(tanhf(raw[2]));
}

struct Inputs { float ctx[steps][3 * R]; int32_t ids[steps]; alignas(16) B seed[R]; };
struct Outputs { B state[2][R], latent[R]; };
struct Device {
    B rows[3 * R * 2 * R], tiles[3 * R * 2 * R];
    Inputs in;
    Outputs out[2];
};

void test_logits(cudaStream_t stream) {
    constexpr int V = inkling::InklingConfig::UNPADDED_VOCAB_SIZE;
    constexpr float cap = inkling::InklingConfig::FINAL_LOGIT_SOFTCAP;
    struct Buffers {
        int8_t weights[(V + 1) * R];
        B latent[R];
        float scale[V + 1], bias[V + 1], base[V + 1], logits[V + 1];
        int32_t ids[2];
    };
    Buffers* d;
    check(cudaMalloc(&d, sizeof(Buffers)));
    // The fold is exactly +1 per token. Include a padding row beyond the vocab.
    B latent[R];
    std::fill_n(latent, R, B(1.f));
    std::vector<float> scale(V + 1, 1.f / R), base(V + 1), logits(V + 1);
    check(cudaMemsetAsync(d->weights, 1, sizeof(d->weights), stream));
    check(cudaMemsetAsync(d->bias, 0, sizeof(d->bias), stream));
    check(cudaMemcpyAsync(d->latent, latent, sizeof(latent), cudaMemcpyHostToDevice, stream));
    check(cudaMemcpyAsync(d->scale, scale.data(), sizeof(d->scale), cudaMemcpyHostToDevice, stream));

    auto run = [&](const char* name, int n, float fill,
                   std::initializer_list<std::pair<int, float>> values, int expected) {
        std::fill_n(base.begin(), n, fill);
        for (auto [i, value] : values) base[i] = value;
        base[n] = INFINITY;
        size_t bytes = (n + 1) * sizeof(float);
        check(cudaMemcpyAsync(d->base, base.data(), bytes, cudaMemcpyHostToDevice, stream));
        // A finite sentinel above the cap also detects unwritten NaN rows.
        check(cudaMemsetAsync(d->logits, 0x42, bytes, stream));
        check(cudaMemsetAsync(d->ids, 0xff, sizeof(d->ids), stream));
        for (int i = 0; i < 2; ++i) {
            inkling::launch_markov_logits_argmax(d->base, d->bias, d->latent, d->weights, d->scale,
                                                 i ? nullptr : d->logits, d->ids + i, n, cap, stream);
            check(cudaGetLastError());
        }
        int32_t ids[2];
        check(cudaMemcpyAsync(ids, d->ids, sizeof(ids), cudaMemcpyDeviceToHost, stream));
        check(cudaMemcpyAsync(logits.data(), d->logits, bytes, cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
        if (ids[0] != expected || ids[1] != expected || !(logits[n] > cap)) {
            std::fprintf(stderr, "Markov %s expected=%d got=%d/%d padding=%g\n",
                         name, expected, ids[0], ids[1], logits[n]);
            std::exit(1);
        }
        for (int i = 0; i < n; ++i) {
            float x = float(B(base[i] + 1.f));
            float ref = cap * std::tanh(x / cap);
            bool ok = std::isnan(x) ? std::isnan(logits[i]) :
                      std::isinf(x) ? logits[i] == ref : std::fabs(logits[i] - ref) < 1e-5f;
            if (!ok) {
                std::fprintf(stderr, "Markov %s token=%d expected=%g got=%g\n", name, i, ref, logits[i]);
                std::exit(1);
            }
        }
    };
    // 5248 is the first token revisited by block zero (328 blocks * 16 rows).
    // Earlier IDs win within a block, across warp lanes, and within one lane.
    run("BF16 tie", V, 0.f, {{1, 2.f}, {5248, 2.001f}}, 1);
    run("block tie", V, 0.f, {{16, 2.f}, {5248, 2.f}}, 16);
    run("lane tie", V, 0.f, {{512, 2.f}, {5248, 2.f}}, 512);
    run("extremes", V, NAN, {{0, INFINITY}, {V - 1, INFINITY}}, 0);
    run("last valid", V, NAN, {{0, -INFINITY}, {V - 1, INFINITY}}, V - 1);
    run("odd tail", 33, NAN, {{32, -INFINITY}}, 32);
    run("all invalid", V, NAN, {}, 0);
    check(cudaFree(d));
    std::printf("Inkling Markov logits, lowest-ID ties, NaN/Inf and vocabulary bounds PASS\n");
}
}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc == 2 && std::strcmp(argv[1], "--bench") == 0;
    if (argc != 1 && !bench) return 2;
    cudaStream_t stream;
    Device* d;
    B* embed;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    check(cudaMalloc(&d, sizeof(Device)));
    check(cudaHostAlloc(&embed, tokens * R * sizeof(B), cudaHostAllocMapped));
    std::mt19937 rng(712);
    std::uniform_real_distribution<float> draw(-1.f, 1.f);
    std::vector<B> rows(3 * R * 2 * R), tiles(rows.size());
    for (auto& w : rows) w = B(draw(rng) * 0.09f);
    for (int i = 0; i < tokens * R; ++i) embed[i] = B(i % R < 3 ? 1.f : draw(rng));
    // The first latent channel detects reassociation of 2^24 + 1 - 2^24.
    B* row = rows.data() + 2 * R * (2 * R);
    std::fill_n(row, 2 * R, B(0.f));
    row[R] = B(0x1p24f); row[R + 1] = B(1.f); row[R + 2] = B(-0x1p24f);
    check(cudaMemcpyAsync(d->rows, rows.data(), sizeof(d->rows), cudaMemcpyHostToDevice, stream));
    inkling::launch_tile_markov_step(d->rows, d->tiles, stream);
    check(cudaMemcpyAsync(tiles.data(), d->tiles, sizeof(d->tiles), cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    for (int r = 0; r < 3 * R; ++r) {
        for (int j = 0; j < 2 * R; j += 8) {
            if (std::memcmp(&rows[r * 2 * R + j], &tiles[j * 3 * R + r * 8], 8 * sizeof(B))) {
                std::fprintf(stderr, "Markov tile mismatch row=%d column=%d\n", r, j);
                return 1;
            }
        }
    }

    Inputs in{};
    auto launch = [&](bool tiled, int s, bool device_id) {
        const B* src = s ? d->out[tiled].state[s & 1] : d->in.seed;
        B* dst = d->out[tiled].state[(s + 1) & 1];
        int32_t imm = device_id ? 0 : in.ids[s];
        const auto* id = device_id ? &d->in.ids[s] : nullptr;
        if (tiled) inkling::launch_markov_step(src, imm, id, embed, d->in.ctx[s], d->tiles,
                                               dst, d->out[1].latent, stream);
        else original<<<1, R, 0, stream>>>(src, imm, id, embed, d->in.ctx[s], d->rows,
                                            dst, d->out[0].latent);
    };
    auto verify = [&](const char* mode, int s) {
        Outputs out[2];
        check(cudaMemcpyAsync(out, d->out, sizeof(out), cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
        const auto* expected = reinterpret_cast<const unsigned char*>(&out[0]);
        const auto* actual = reinterpret_cast<const unsigned char*>(&out[1]);
        auto diff = std::mismatch(expected, expected + sizeof(Outputs), actual);
        if (diff.first != expected + sizeof(Outputs)) {
            std::fprintf(stderr, "Markov %s step=%d output byte=%td expected=%02x got=%02x\n",
                         mode, s, diff.first - expected, *diff.first, *diff.second);
            std::exit(1);
        }
    };
    cudaGraphExec_t graphs[2];
    for (int i = 0; i < 2; ++i) {
        cudaGraph_t graph;
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        for (int s = 0; s < steps; ++s) launch(i, s, true);
        check(cudaStreamEndCapture(stream, &graph));
        check(cudaGraphInstantiate(&graphs[i], graph, nullptr, nullptr, 0));
        check(cudaGraphDestroy(graph));
    }
    // Exercise immediate IDs, then replay the same graphs with changing device IDs.
    for (int pass = 0; pass < 3; ++pass) {
        for (auto& x : in.seed) x = B(pass ? 0.f : draw(rng));
        for (int s = 0; s < steps; ++s) {
            in.ids[s] = 1 + (pass * steps + s) % (tokens - 1);
            for (float& x : in.ctx[s]) x = draw(rng);
            in.ctx[s][2 * R] = 0.f;
        }
        check(cudaMemcpyAsync(&d->in, &in, sizeof(in), cudaMemcpyHostToDevice, stream));
        check(cudaMemsetAsync(d->out, 0, sizeof(d->out), stream));
        for (int s = 0; s < steps; ++s) {
            launch(false, s, pass != 0);
            launch(true, s, pass != 0);
            check(cudaGetLastError());
            verify(pass ? "device" : "immediate", s);
        }
        if (pass) {
            for (int i = 0; i < 2; ++i) {
                check(cudaMemsetAsync(&d->out[i], 0xff, sizeof(Outputs), stream));
                check(cudaGraphLaunch(graphs[i], stream));
                verify("graph", steps - 1);
            }
        }
    }
    std::printf("Inkling Markov tiles, immediate and device IDs, %d-step BF16 state + latent, graph EXACT\n", steps);
    if (bench) {
        constexpr int repeats = 32;
        cudaEvent_t begin, end;
        check(cudaEventCreate(&begin));
        check(cudaEventCreate(&end));
        for (int pair = 0; pair < 6; ++pair) {
            for (int order = 0; order < 2; ++order) {
                int tiled = (pair + order) % 2;
                check(cudaEventRecord(begin, stream));
                for (int i = 0; i < repeats; ++i) check(cudaGraphLaunch(graphs[tiled], stream));
                check(cudaEventRecord(end, stream));
                check(cudaEventSynchronize(end));
                float ms;
                check(cudaEventElapsedTime(&ms, begin, end));
                verify("timed", steps - 1);
                std::printf("Markov pair=%d order=%d tiled=%d steps=%d us_per_step=%.6f EXACT\n",
                            pair + 1, order, tiled, repeats * steps, ms * 1000.0 / (repeats * steps));
            }
        }
        check(cudaEventDestroy(begin));
        check(cudaEventDestroy(end));
    }
    for (auto graph : graphs) check(cudaGraphExecDestroy(graph));
    check(cudaFreeHost(embed));
    check(cudaFree(d));
    test_logits(stream);
    check(cudaStreamDestroy(stream));
}
