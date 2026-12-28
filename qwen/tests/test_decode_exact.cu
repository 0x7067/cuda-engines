#include "../src/kernels.cu"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#include <numeric>

static void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

template <typename Value> struct Buffer {
    Value* data;
    size_t count;
    explicit Buffer(size_t size) : count(size) { check(cudaMalloc(&data, count * sizeof(Value))); }
    ~Buffer() { cudaFree(data); }
    void fill(float scale, unsigned seed) {
        std::vector<Value> values(count);
        for (auto& value : values) {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            value = static_cast<Value>((static_cast<int>(seed) / 2147483648.0f) * scale);
        }
        check(cudaMemcpy(data, values.data(), count * sizeof(Value), cudaMemcpyHostToDevice));
    }
    void copy(const Buffer& other) { check(cudaMemcpy(data, other.data, count * sizeof(Value), cudaMemcpyDeviceToDevice)); }
    void equal(const Buffer& other, size_t elements, const char* label) {
        std::vector<Value> expected(elements), actual(elements);
        check(cudaMemcpy(expected.data(), data, elements * sizeof(Value), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(actual.data(), other.data, elements * sizeof(Value), cudaMemcpyDeviceToHost));
        if (std::memcmp(expected.data(), actual.data(), elements * sizeof(Value))) {
            for (size_t index = 0; index < elements; ++index) {
                if (std::memcmp(&expected[index], &actual[index], sizeof(Value))) {
                    std::fprintf(stderr, "%s mismatch at %zu: %.9g vs %.9g\n", label, index,
                        static_cast<double>(expected[index]), static_cast<double>(actual[index]));
                    break;
                }
            }
            std::exit(1);
        }
    }
};

template<int Threads, bool Paired>
__global__ void sum_test(const float* x, const float* y, float* out, int iterations) {
    int i = blockIdx.x * Threads + threadIdx.x;
    int pitch = gridDim.x * Threads;
    for (int t = 0; t < iterations; ++t, i += pitch) {
        float a = x[i], b = y[i];
        float2 result;
        if constexpr (Paired) {
            result = cuda_engines::block_sum_pair<Threads>(a, b);
        } else if constexpr (Threads == 128) {
            result.x = qwen::block_reduce_sum_128(a);
            result.y = qwen::block_reduce_sum_128(b);
        } else {
            result.x = qwen::block_reduce_sum_256(a);
            result.y = qwen::block_reduce_sum_256(b);
        }
        out[2*i] = result.x;
        out[2*i + 1] = result.y;
    }
}

template<int Threads>
static void check_pair(bool bench) {
    // Every lane consumes both values, including during scratch reuse.
    constexpr int blocks = 257, iterations = 8, count = Threads*blocks*iterations;
    Buffer<float> a(count), b(count), scalar(2*count), paired(2*count);
    a.fill(1e-3f, 113);
    b.fill(1e5f, 831);
    sum_test<Threads,false><<<blocks,Threads>>>(a.data, b.data, scalar.data, iterations);
    sum_test<Threads,true><<<blocks,Threads>>>(a.data, b.data, paired.data, iterations);
    check(cudaDeviceSynchronize());
    scalar.equal(paired, 2*count, "Paired block sum");
    std::printf("Paired sums vs separate, %d threads, %d component results EXACT\n", Threads, 2*count);
    if (!bench) return;

    cudaEvent_t start, end;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&end));
    constexpr int launches = 256;
    auto measure = [&](bool fused) {
        auto launch = [&] {
            if (fused) sum_test<Threads,true><<<blocks,Threads>>>(a.data, b.data, paired.data, iterations);
            else sum_test<Threads,false><<<blocks,Threads>>>(a.data, b.data, scalar.data, iterations);
        };
        for (int i = 0; i < 16; ++i) launch();
        check(cudaEventRecord(start));
        for (int i = 0; i < launches; ++i) launch();
        check(cudaEventRecord(end));
        check(cudaEventSynchronize(end));
        float ms;
        check(cudaEventElapsedTime(&ms, start, end));
        return ms * 1000.0 / launches;
    };
    for (int i = 0; i < 10; ++i) {
        bool fused = (i/2 + i%2)%2;
        double us = measure(fused);
        scalar.equal(paired, 2*count, "Paired reduction timing");
        std::printf("threads=%d pair=%d order=%d fused=%d launches=%d us=%.6f EXACT\n",
                    Threads, i/2 + 1, i%2, int(fused), launches, us);
    }
    check(cudaEventDestroy(end));
    check(cudaEventDestroy(start));
}

static void check_sampling() {
    for (int vocabulary : {129, 4097, 248320}) {
        constexpr int rows = 4;
        Buffer<float> probabilities(rows * vocabulary), scratch(rows * 16384);
        std::vector<float> original(rows * vocabulary);
        for (int token = 0; token < vocabulary; ++token) {
            original[token] = 1.0f / vocabulary;
            original[vocabulary + token] = static_cast<float>((token * 73) % 997 + 1) / (vocabulary * 1000.0f);
            original[2 * vocabulary + token] = token >= vocabulary - 7 ? 1.0f / 7 : 0.0f;
        }
        for (int top_k : {1, 20, 64, 65, 128}) {
            for (float top_p : {0.6f, 0.95f, 1.0f}) {
                check(cudaMemcpy(probabilities.data, original.data(), original.size() * sizeof(float), cudaMemcpyHostToDevice));
                qwen::launch_topk_topp_filter_probs(probabilities.data, rows, vocabulary, top_k, top_p, scratch.data, nullptr);
                std::vector<float> actual(original.size());
                check(cudaMemcpy(actual.data(), probabilities.data, actual.size() * sizeof(float), cudaMemcpyDeviceToHost));
                for (int row = 0; row < rows; ++row) {
                    std::vector<int> indices(vocabulary);
                    std::iota(indices.begin(), indices.end(), 0);
                    auto value = [&](int token) { return original[row * vocabulary + token]; };
                    std::sort(indices.begin(), indices.end(), [&](int left, int right) {
                        return value(left) != value(right) ? value(left) > value(right) : left < right;
                    });
                    float total = 0.0f;
                    for (int index = 0; index < top_k; ++index) total += value(indices[index]);
                    float threshold = value(indices[top_k - 1]);
                    float cumulative = 0.0f;
                    if (top_p < 0.9999f) {
                        for (int index = 0; index < top_k; ++index) {
                            cumulative += value(indices[index]);
                            if (cumulative >= top_p * total) { threshold = value(indices[index]); break; }
                        }
                    }
                    float kept = 0.0f;
                    for (int index = 0; index < top_k; ++index)
                        if (value(indices[index]) >= threshold) kept += value(indices[index]);
                    std::vector<float> expected(vocabulary, 0.0f);
                    if (kept > 1e-30f) {
                        for (int index = 0; index < top_k; ++index)
                            if (value(indices[index]) >= threshold) expected[indices[index]] = value(indices[index]) * (1.0f / kept);
                    } else expected[0] = 1.0f;
                    for (int token = 0; token < vocabulary; ++token) {
                        float observed = actual[row * vocabulary + token];
                        if (!std::isfinite(observed) || (observed > 0) != (expected[token] > 0) ||
                            std::fabs(observed - expected[token]) > 1e-7f) {
                            std::fprintf(stderr, "sampling mismatch V=%d row=%d k=%d p=%g token=%d\n", vocabulary, row, top_k, top_p, token);
                            std::exit(1);
                        }
                    }
                }
            }
        }
    }
    std::puts("Sampling dense, tied, sparse, zero and partial tiles: PASS");
}

// Exercise both sides of the 8192-entry compaction limit. Dyadic inputs
// make the expected kept mass exact. The first 32 nonzero scores
// are strictly larger than every other score.
static void check_fallback() {
    constexpr int vocabulary = 248320;
    Buffer<float> probabilities(vocabulary), scratch(16384);
    std::vector<float> original(vocabulary), previous(vocabulary), actual(vocabulary);
    for (int count : {8192, 8193}) {
        std::fill(original.begin(), original.end(), 0.0f);
        // The high scores account for 8224/16384. Split the last
        // low score to obtain one extra positive without changing mass.
        for (int i = 0; i < count; ++i)
            original[i * 30] = (i < 32 ? 257 : 1) / 16384.0f;
        if (count == 8193)
            original[8191 * 30] = original[8192 * 30] = 0.5f / 16384;
        for (int k : {0, 65, 8191}) {
            for (float p : {0.5f, 0.999f}) {
                int kept = p == 0.5f ? 32 : (k == 0 ? 8192 : k);
                float mass = (8192 + kept - (count == 8193 && kept == 8192 ? 1 : 0)) / 16384.0f;
                for (int rep = 0; rep < 4; ++rep) {
                    check(cudaMemcpy(probabilities.data, original.data(), vocabulary * sizeof(float), cudaMemcpyHostToDevice));
                    qwen::launch_topk_topp_filter_probs(probabilities.data, 1, vocabulary, k, p, scratch.data, nullptr);
                    check(cudaMemcpy(actual.data(), probabilities.data, vocabulary * sizeof(float), cudaMemcpyDeviceToHost));
                    for (int i = 0; i < vocabulary; ++i) {
                        float expected = i < 30 * kept && original[i] >= 1.f / 16384
                            ? original[i] * (1.0f / mass) : 0.0f;
                        if (actual[i] != expected || (rep && previous[i] != actual[i])) {
                            std::fprintf(stderr, "fallback n=%d k=%d p=%g rep=%d id=%d expected %.9g actual %.9g\n",
                                         count, k, p, rep, i, expected, actual[i]);
                            std::exit(1);
                        }
                    }
                    previous = actual;
                }
            }
        }
    }
    std::puts("Fallback compact and full rows, tied boundaries and replays: PASS");
}

// Four exactly representable probabilities with exact sum 1. Subtracting
// p[1] from the rounded prefix p[0] + p[1] overestimates p[0] by 3 ULPs.
// The draw one ULP above p[0] must pick the second token in either scan.
static void check_cdf() {
    constexpr int vocabulary = 248320, chunk = vocabulary / 256;
    constexpr float delta = 0x1p-27f, first = 0.0625f + 5*delta;
    Buffer<float> rows(2*vocabulary), sums(256), prob(1), draw(1);
    Buffer<int32_t> token(1), fallback_idx(1);
    int32_t second = 1;
    check(cudaMemcpy(fallback_idx.data, &second, sizeof(second), cudaMemcpyHostToDevice));
    check(cudaMemset(rows.data, 0, vocabulary * sizeof(float)));
    auto exercise = [&](int start, int stride, const std::vector<float>& probs,
                        const std::vector<float>& draws) {
        std::vector<float> row(vocabulary);
        for (int i = 0; i < int(probs.size()); ++i) row[start+i*stride] = probs[i];
        check(cudaMemcpy(rows.data + vocabulary, row.data(), vocabulary*sizeof(float), cudaMemcpyHostToDevice));
        for (bool fallback : {false, true}) {
            for (float u : draws) {
                double cumulative = 0;
                int expected = -1;
                for (int i = 0; i < int(probs.size()); ++i) {
                    cumulative += probs[i];
                    if (cumulative >= u) { expected = start+i*stride; break; }
                }
                check(cudaMemcpy(draw.data, &u, sizeof(u), cudaMemcpyHostToDevice));
                qwen::launch_sample_from_probs(
                    fallback ? rows.data : rows.data + vocabulary, fallback ? rows.data : nullptr,
                    vocabulary, fallback ? 0.0f : u, fallback ? draw.data : nullptr,
                    token.data, prob.data, sums.data, nullptr, fallback ? fallback_idx.data : nullptr);
                int32_t id;
                float weight;
                check(cudaMemcpy(&id, token.data, sizeof(id), cudaMemcpyDeviceToHost));
                check(cudaMemcpy(&weight, prob.data, sizeof(weight), cudaMemcpyDeviceToHost));
                if (expected < 0 || id != expected || weight != row[expected]) {
                    std::fprintf(stderr, "CDF stride=%d fallback=%d u=%.9g expected=%d got=%d weight=%.9g\n",
                                 stride, int(fallback), u, expected, id, weight);
                    std::exit(1);
                }
            }
        }
    };
    // Adjacent tokens, successive 256-token tiles, and separate chunks.
    for (int stride : {1, 300, chunk})
        exercise(17, stride, {first, 0.5f, 0.125f - 5*delta, 0.3125f},
                 {first+delta, 0.0f, first, 0.625f, 1.0f});
    // These masses sum to one. The last positive entry's FP32 inclusive
    // scan ends at 1 - 2^-24 while the total rounds to one. Even when no
    // positive entry reaches the draw, the last positive must still win.
    for (int stride : {1, chunk})
        exercise(0, stride, {0.0625f - 9*delta, 0.5f - 12*delta, 0.125f,
                             0.25f - 12*delta, 0.0625f + 33*delta}, {1.0f});
    std::puts("Sampling CDF chunk, token, fallback and boundary draws: PASS");
}

// Keep the previous preparation and four full-warp reductions only for
// matched graph timings. The main tests independently check against T=1's CTA.
namespace qwen {
__global__ void original_gdn_prepare_kernel(
    const __nv_bfloat16* qkv, const __nv_bfloat16* gate_a, const __nv_bfloat16* gate_b,
    const float* decay_weight, const float* bias, int stride, float* workspace) {
    int head = blockIdx.x;
    int step = blockIdx.y;
    int index = threadIdx.x;
    int key_head = head / 3;
    const __nv_bfloat16* row = qkv + static_cast<int64_t>(step) * stride;
    float query = bf16_to_f32(row[key_head * 128 + index]);
    float key = bf16_to_f32(row[2048 + key_head * 128 + index]);
    auto norms = cuda_engines::block_sum_pair<128>(query * query, key * key);
    if (head % 3 == 0) {
        workspace[step * 4192 + key_head * 128 + index] = query * rsqrtf(norms.x + 1e-6f) * 0.08838834764831845f;
        workspace[step * 4192 + 2048 + key_head * 128 + index] = key * rsqrtf(norms.y + 1e-6f);
    }
    if (index == 0) {
        float time_delta = bf16_to_f32(gate_a[step * 48 + head]) + bias[head];
        float softplus = time_delta <= 20.0f ? log1pf(expf(time_delta)) : time_delta;
        workspace[step * 4192 + 4096 + head] = expf(-expf(decay_weight[head]) * softplus);
        workspace[step * 4192 + 4144 + head] = 1.0f / (1.0f + expf(-bf16_to_f32(gate_b[step * 48 + head])));
    }
}

__global__ void original_gdn_warp_kernel(
    const __nv_bfloat16* __restrict__ qkv_conv,
    const float* __restrict__ workspace,
    float* __restrict__ ssm_state,
    __nv_bfloat16* __restrict__ core_out,
    int steps, int qkv_stride,
    float* __restrict__ compact_decay,
    float* __restrict__ compact_knorm,
    float* __restrict__ compact_delta) {
    int lane = threadIdx.x & 31;
    int value_base = blockIdx.x * 16 + (threadIdx.x >> 5) * 4;
    int head = blockIdx.y;
    int key_head = head / 3;
    int64_t state_base = (static_cast<int64_t>(head) * 128 + value_base) * 128 + lane;
    float state[4][4];
#pragma unroll
    for (int value = 0; value < 4; ++value) {
#pragma unroll
        for (int part = 0; part < 4; ++part) state[value][part] = ssm_state[state_base + value * 128 + part * 32];
    }
    for (int step = 0; step < steps; ++step) {
        const __nv_bfloat16* row = qkv_conv + static_cast<int64_t>(step) * qkv_stride;
        float query[4], key[4];
#pragma unroll
        for (int part = 0; part < 4; ++part) {
            query[part] = workspace[step * 4192 + key_head * 128 + part * 32 + lane];
            key[part] = workspace[step * 4192 + 2048 + key_head * 128 + part * 32 + lane];
        }
        float decay = workspace[step * 4192 + 4096 + head];
        float beta = workspace[step * 4192 + 4144 + head];
        float partial[4][4];
        float delta[4];
#pragma unroll
        for (int value = 0; value < 4; ++value) {
#pragma unroll
            for (int part = 0; part < 4; ++part) {
                state[value][part] = __fmul_rn(state[value][part], decay);
                partial[value][part] = warp_reduce_sum(state[value][part] * key[part]);
            }
            float memory = __shfl_sync(0xffffffffu, partial[value][0] + partial[value][1] + partial[value][2] + partial[value][3], 0);
            delta[value] = (bf16_to_f32(row[4096 + head * 128 + value_base + value]) - memory) * beta;
        }
#pragma unroll
        for (int value = 0; value < 4; ++value) {
#pragma unroll
            for (int part = 0; part < 4; ++part) {
                state[value][part] = fmaf(delta[value], key[part], state[value][part]);
                partial[value][part] = warp_reduce_sum(state[value][part] * query[part]);
            }
            if (lane == 0) {
                core_out[step * 6144 + head * 128 + value_base + value] =
                    __float2bfloat16(partial[value][0] + partial[value][1] + partial[value][2] + partial[value][3]);
                if (compact_decay) compact_delta[step * 6144 + head * 128 + value_base + value] = delta[value];
            }
        }
        if (compact_decay && value_base == 0) {
            if (lane == 0) compact_decay[step * 48 + head] = decay;
            if (head % 3 == 0) {
#pragma unroll
                for (int part = 0; part < 4; ++part)
                    compact_knorm[(step * 16 + key_head) * 128 + part * 32 + lane] = key[part];
            }
        }
    }
    if (!compact_decay) {
#pragma unroll
        for (int value = 0; value < 4; ++value) {
#pragma unroll
            for (int part = 0; part < 4; ++part) ssm_state[state_base + value * 128 + part * 32] = state[value][part];
        }
    }
}
} // namespace qwen

// Check the two different reduction trees before BF16 rounding can hide a
// discrepancy. The full block uses one column per thread. Every candidate
// half-warp independently reduces all 128 columns.
__global__ void check_gdn_tree(const float* x, const float* y, float* old, float* result) {
    int tid = threadIdx.x, lane = tid & 31;
    x += blockIdx.x * 128;
    y += blockIdx.x * 128;
    auto norms = cuda_engines::block_sum_pair<128>(x[tid] * x[tid], y[tid] * y[tid]);
    __shared__ float part[4];
    float subtotal = qwen::warp_reduce_sum(x[tid] * y[tid]);
    if (!lane) part[tid >> 5] = subtotal;
    __syncthreads();
    int index = (blockIdx.x * 128 + tid) * 3;
    old[index] = part[0] + part[1] + part[2] + part[3];
    old[index+1] = rsqrtf(norms.x + 1e-6f);
    old[index+2] = rsqrtf(norms.y + 1e-6f);
    float2 a[4], b[4];
    for (int j = 0; j < 4; ++j) {
        int i = (lane % 16 / 4) * 32 + (lane % 4) * 2 + 8*j;
        a[j] = make_float2(x[i], x[i+1]); b[j] = make_float2(y[i], y[i+1]);
    }
    result[index] = qwen::gdn_warp_dot(a, b);
    result[index+1] = qwen::gdn_warp_inv_norm(a);
    result[index+2] = qwen::gdn_warp_inv_norm(b);
}

static void check_gdn_trees() {
    constexpr int groups = 256, n = groups * 128;
    Buffer<float> x(n), y(n), old(n * 3), result(n * 3);
    x.fill(0.8f, 41); y.fill(2.1f, 13);
    for (float edge : {-0.0f, 0x1p-149f, 0x1p-126f, 0x1p127f, INFINITY, NAN}) {
        std::vector<float> a(128, edge), b(128, 1.0f);
        a[16] = -edge; b[37] = -1.0f;
        check(cudaMemcpy(x.data, a.data(), 128*sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(y.data, b.data(), 128*sizeof(float), cudaMemcpyHostToDevice));
        check_gdn_tree<<<groups, 128>>>(x.data, y.data, old.data, result.data);
        old.equal(result, 3*n, "GDN dot and inverse norm");
    }
    std::puts("GDN FP32 dot, query/key norms and edge cases EXACT");
}

static void benchmark_gdn(bool prep = false) {
    // Rotate six independent 3-MiB states through the graph, as a single
    // repeated layer fits in L2 on the 3090. Reuse one temporary workspace.
    constexpr int stride = 16384, launches = 48, layers = 6, cells = 48 * 128 * 128;
    Buffer<__nv_bfloat16> qkv(8 * stride * layers), gate_a(8 * 48 * layers), gate_b(8 * 48 * layers);
    Buffer<__nv_bfloat16> core(8 * 6144 * layers), reference_core(8 * 6144 * layers);
    Buffer<float> decay_weight(48), bias(48), workspace(8 * 4192);
    Buffer<float> state(cells*layers), reference_state(cells*layers);
    Buffer<float> decay(8 * 48 * layers), reference_decay(8 * 48 * layers);
    Buffer<float> key(8 * 2048 * layers), reference_key(8 * 2048 * layers);
    Buffer<float> delta(8 * 6144 * layers), reference_delta(8 * 6144 * layers);
    gate_a.fill(2.0f, 59); gate_b.fill(2.0f, 61);
    decay_weight.fill(0.5f, 67); bias.fill(0.5f, 71);
    cudaStream_t stream;
    cudaEvent_t start, end;
    check(cudaStreamCreate(&stream));
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&end));
    struct Case { int rows; bool old_warp, compact; };
    // Solo verification used the previous warp implementation. Serial
    // decode, batched verification and short slot prefill used the CTA.
    for (auto [rows, old_warp, compact] : {
             Case{1, false, false}, Case{2, true, true}, Case{5, true, true}, Case{8, true, true},
             Case{4, false, true}, Case{5, false, true}, Case{6, false, true},
             Case{2, false, false}, Case{8, false, false}}) {
        // Isolate preparation by holding the downstream warp kernel fixed.
        // Skip T=1 (no preparation) and the duplicate T=5 control.
        if (prep && (rows == 1 || (rows == 5 && !old_warp))) continue;
        state.fill(0.5f, 79);
        reference_state.copy(state);
        cudaGraphExec_t exec[2]{};
        for (int tuned = 0; tuned < 2; ++tuned) {
            check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            for (int i = 0; i < launches; ++i) {
                int layer = i % layers, offset = layer * rows;
                auto* x = qkv.data + offset * stride;
                auto* a = gate_a.data + offset * 48;
                auto* b = gate_b.data + offset * 48;
                auto* s = (tuned ? state.data : reference_state.data) + layer * cells;
                auto* out = (tuned ? core.data : reference_core.data) + offset * 6144;
                auto* d = compact ? (tuned ? decay.data : reference_decay.data) + offset * 48 : nullptr;
                auto* k = compact ? (tuned ? key.data : reference_key.data) + offset * 2048 : nullptr;
                auto* dt = compact ? (tuned ? delta.data : reference_delta.data) + offset * 6144 : nullptr;
                if (tuned) {
                    qwen::launch_gated_deltanet_recurrent(x, a, b, decay_weight.data, bias.data,
                        s, out, rows, d, k, dt, stream, stride, workspace.data);
                } else if (prep || old_warp) {
                    qwen::original_gdn_prepare_kernel<<<dim3(48, rows), 128, 0, stream>>>(
                        x, a, b, decay_weight.data, bias.data, stride, workspace.data);
                    if (prep) {
                        qwen::gated_deltanet_recurrent_warp_kernel<false><<<dim3(8, 48), 128, 0, stream>>>(
                            x, nullptr, nullptr, nullptr, nullptr, s, out, workspace.data, rows, stride, d, k, dt);
                    } else {
                        qwen::original_gdn_warp_kernel<<<dim3(8, 48), 128, 0, stream>>>(
                            x, workspace.data, s, out, rows, stride, d, k, dt);
                    }
                } else {
                    qwen::gated_deltanet_recurrent_kernel<<<dim3(8, 48), 128, 0, stream>>>(
                        x, a, b, decay_weight.data, bias.data, s, out, rows, stride, d, k, dt);
                }
            }
            cudaGraph_t graph;
            check(cudaStreamEndCapture(stream, &graph));
            check(cudaGraphInstantiate(&exec[tuned], graph, nullptr, nullptr, 0));
            check(cudaGraphDestroy(graph));
        }
        for (int pair = 0; pair <= 10; ++pair) {
            qkv.fill(1.0f, 53 + pair);
            double us[2];
            for (int order = 0; order < 2; ++order) {
                int tuned = (pair + order) % 2;
                check(cudaEventRecord(start, stream));
                check(cudaGraphLaunch(exec[tuned], stream));
                check(cudaEventRecord(end, stream));
                check(cudaEventSynchronize(end));
                float ms;
                check(cudaEventElapsedTime(&ms, start, end));
                us[order] = ms * 1000.0 / launches;
            }
            reference_core.equal(core, layers * rows * 6144, "GDN graph output");
            if (compact) {
                reference_decay.equal(decay, layers * rows * 48, "GDN graph decay");
                reference_key.equal(key, layers * rows * 2048, "GDN graph key");
                reference_delta.equal(delta, layers * rows * 6144, "GDN graph delta");
            } else {
                reference_state.equal(state, state.count, "GDN graph state");
            }
            if (pair) for (int order = 0; order < 2; ++order)
                std::printf("%s rows=%d old_warp=%d compact=%d pair=%d order=%d tuned=%d calls=%d us=%.6f EXACT\n",
                            prep ? "gdn_prep" : "gdn", rows, prep ? 0 : old_warp, compact, pair, order,
                            (pair + order) % 2, launches, us[order]);
        }
        for (auto graph : exec) check(cudaGraphExecDestroy(graph));
    }
    check(cudaEventDestroy(end));
    check(cudaEventDestroy(start));
    check(cudaStreamDestroy(stream));
}

static void check_projections() {
    Buffer<__nv_bfloat16> input(16 * 5120), weight(5120), residual(8 * 5120), reference_residual(8 * 5120);
    Buffer<__nv_bfloat16> output(8 * 5120), reference_output(8 * 5120), projection_weight(48 * 5120);
    Buffer<__nv_bfloat16> paired_weight(48 * 5120), paired_output(16 * 48);
    input.fill(2.0f, 17); weight.fill(0.2f, 29); projection_weight.fill(0.5f, 37);
    paired_weight.fill(0.5f, 83);
    for (int rows = 1; rows <= 8; ++rows) {
        residual.fill(3.0f, 41); reference_residual.copy(residual);
        qwen::gemma_rmsnorm_kernel<0><<<rows, 256>>>(input.data, reinterpret_cast<uint16_t*>(weight.data), reference_output.data, 5120, 1e-6f);
        qwen::launch_gemma_rmsnorm(input.data, reinterpret_cast<uint16_t*>(weight.data), output.data, rows, 5120, 1e-6f, nullptr);
        reference_output.equal(output, rows * 5120, "norm");
        qwen::fused_add_gemma_rmsnorm_kernel<0><<<rows, 256>>>(input.data, reference_residual.data, reinterpret_cast<uint16_t*>(weight.data), reference_output.data, 5120, 1e-6f);
        qwen::launch_fused_add_gemma_rmsnorm(input.data, residual.data, reinterpret_cast<uint16_t*>(weight.data), output.data, rows, 5120, 1e-6f, nullptr);
        reference_output.equal(output, rows * 5120, "fused norm");
        reference_residual.equal(residual, rows * 5120, "residual");
        qwen::bf16_linear_small_m_kernel<8><<<12, 128>>>(input.data, reinterpret_cast<uint16_t*>(projection_weight.data), reference_output.data, 48, 5120);
        qwen::launch_bf16_linear(input.data, reinterpret_cast<uint16_t*>(projection_weight.data), output.data, rows, 48, 5120, nullptr);
        reference_output.equal(output, rows * 48, "projection");
        qwen::launch_gdn_projections(input.data, reinterpret_cast<uint16_t*>(projection_weight.data),
            reinterpret_cast<uint16_t*>(paired_weight.data), output.data, paired_output.data, rows, nullptr);
        reference_output.equal(output, rows * 48, "paired projection a");
        qwen::bf16_linear_small_m_kernel<8><<<12, 128>>>(input.data, reinterpret_cast<uint16_t*>(paired_weight.data), reference_output.data, 48, 5120);
        reference_output.equal(paired_output, rows * 48, "paired projection b");
    }
    for (int rows : {12, 15, 16}) {
        const auto* a = reinterpret_cast<uint16_t*>(projection_weight.data);
        const auto* b = reinterpret_cast<uint16_t*>(paired_weight.data);
        qwen::launch_gdn_projections(input.data, a, b, output.data, paired_output.data,
                                     rows, nullptr, /*batch_verify=*/true);
        for (const auto* w : {a, b}) {
            for (int i = 0; i < rows; ++i) {
                qwen::launch_bf16_linear(input.data + i * 5120, w, reference_output.data + i * 48,
                                         1, 48, 5120, nullptr);
            }
            reference_output.equal(w == a ? output : paired_output, rows * 48, "batch verifier projection");
        }
    }
    std::puts("Batch GDN projections M=12,15,16 vs T=1 EXACT");
}

static void check_gdn_recurrent(bool racecheck) {
    Buffer<__nv_bfloat16> qkv(8 * 16384), gate_a(8 * 48), gate_b(8 * 48), core(8 * 6144), reference_core(8 * 6144);
    constexpr int cells = 48 * 128 * 128;
    Buffer<float> decay_weight(48), bias(48), state(cells + 1), reference_state(cells + 1);
    Buffer<float> decay(8 * 48), reference_decay(8 * 48), key(8 * 2048 + 1), reference_key(8 * 2048 + 1);
    Buffer<float> delta(8 * 6144), reference_delta(8 * 6144);
    Buffer<float> workspace(8 * 4192 + 1);
    qkv.fill(1.0f, 53); gate_a.fill(2.0f, 59); gate_b.fill(2.0f, 61);
    decay_weight.fill(0.5f, 67); bias.fill(0.5f, 71);
    auto verify = [&](int rows, int stride, bool compact, int state_off, int key_off, int scratch_off) {
        state.fill(0.5f, 79); reference_state.copy(state);
        key.fill(0.5f, 83); reference_key.copy(key);
        qwen::gated_deltanet_recurrent_kernel<<<dim3(8, 48), 128>>>(
            qkv.data, gate_a.data, gate_b.data, decay_weight.data, bias.data, reference_state.data + state_off,
            reference_core.data, rows, stride, compact ? reference_decay.data : nullptr,
            compact ? reference_key.data + key_off : nullptr, compact ? reference_delta.data : nullptr);
        qwen::launch_gated_deltanet_recurrent(
            qkv.data, gate_a.data, gate_b.data, decay_weight.data, bias.data, state.data + state_off,
            core.data, rows, compact ? decay.data : nullptr, compact ? key.data + key_off : nullptr,
            compact ? delta.data : nullptr, nullptr, stride, workspace.data + scratch_off);
        reference_core.equal(core, rows * 6144, "GDN output");
        reference_state.equal(state, state.count, "GDN state");
        reference_key.equal(key, key.count, "GDN key");
        if (compact) {
            reference_decay.equal(decay, rows * 48, "GDN decay");
            reference_delta.equal(delta, rows * 6144, "GDN delta");
        }
    };
    if (racecheck) {
        // Cover the single-token path and both consumers of prepared rows.
        verify(1, 10240, false, 0, 0, 0);
        verify(2, 16384, false, 0, 0, 0);
        verify(8, 16384, true, 0, 0, 0);
        check(cudaDeviceSynchronize());
        std::puts("GDN single, prepared state and compact rows EXACT");
        return;
    }
    for (int stride : {10240, 16384}) {
        for (int rows = 1; rows <= 8; ++rows)
            for (bool compact : {false, true}) verify(rows, stride, compact, 0, 0, 0);
        // A one-float slice is valid for the scalar fallback only.
        verify(1, stride, false, 1, 0, 0);
        verify(8, stride, false, 1, 0, 0);
        verify(8, stride, true, 0, 1, 0);
        verify(8, stride, true, 0, 0, 1);
    }
    check(cudaDeviceSynchronize());
}

int main(int argc, char** argv) {
    if (argc == 2 && !std::strcmp(argv[1], "--bench-prep")) { benchmark_gdn(true); return 0; }
    if (argc == 2 && !std::strcmp(argv[1], "--bench-gdn")) { benchmark_gdn(); return 0; }
    if (argc == 2 && !std::strcmp(argv[1], "--cdf")) { check_cdf(); return 0; }
    if (argc == 2 && !std::strcmp(argv[1], "--racecheck")) {
        check_cdf();
        check_gdn_recurrent(true);
        return 0;
    }
    const bool bench = argc == 2 && !std::strcmp(argv[1], "--bench-pairs");
    if (argc > 1 && !bench) return 2;
    check_pair<128>(bench);
    check_pair<256>(bench);
    if (bench) return 0;
    check_sampling();
    check_fallback();
    check_cdf();
    check_gdn_trees();
    check_projections();
    check_gdn_recurrent(false);
    std::puts("Decode norms, projections, GDN outputs/state/compact T=1..8: bit-exact PASS");
    return 0;
}
