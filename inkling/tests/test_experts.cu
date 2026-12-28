// Compare every BF16 element for direct vs grouped GEMV and check MMA against
// a CPU oracle. Random MMA cases also emit DIGEST lines for cross-build checks.
#include "kernels.cuh"
#include "weights.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

namespace {
using B = __nv_bfloat16;
using C = inkling::InklingConfig;
constexpr int E = C::NUM_EXPERTS, K = C::TOPK, H = C::HIDDEN, I = C::INTER_SIZE;
constexpr int max_t = 512;

// Reuse one device allocation for both formats. W13 and W2 are consecutive.
template<int Experts, int Tokens>
struct Buffers {
    static constexpr int n13 = Experts * (2 * I) * H, nweights = n13 + Experts * H * I;
    uint8_t w[nweights], scale[nweights / 16];
    B x[Tokens * H], inter[Tokens * K * I], slots[Tokens * K * H], out[Tokens * H];
    float g13[Experts], g2[Experts], gamma[Tokens * K];
    int32_t ids[Tokens * K], sorted[Tokens * K], offsets[E + 1];
};
using Storage = Buffers<E, max_t>;
constexpr int nweights = Storage::nweights;
static_assert(sizeof(Storage) < 2'000'000'000);

void check(cudaError_t err) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "test_experts: %s\n", cudaGetErrorString(err));
        std::exit(1);
    }
}

__host__ __device__ uint32_t sample(uint32_t i) {
    uint32_t x = (i + 1) * 2654435761u;
    x = (x ^ (x >> 16)) * 2246822519u;
    return x ^ (x >> 13);
}

__global__ void fill(Storage* d, bool mx) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t v = sample(i);
    // All E2M1 nibbles and all finite E4M3 codes, including signed zeros.
    uint8_t b = v;
    d->w[i] = mx && (b & 127) == 127 ? b ^ 1 : b;
    if (i < nweights / (mx ? 32 : 16))
        d->scale[i] = mx ? 113 + ((v >> 8) & 7) : (v >> 8) & 63;
    if (i < max_t * H)
        d->x[i] = B(i % 257 == 0 ? -0.f : (int(v >> 16) - 32768) * 0x1p-17f);
    if (i < max_t * K) d->gamma[i] = 0.125f + float(v & 255) / 128.f;
    if (i < E) {
        d->g13[i] = 0.01f + 0.001f * (i % 13);
        d->g2[i] = 0.02f + 0.001f * (i % 7);
    }
}

enum Pattern { mixed, shared, distinct, prefill, repeated };
void route(Storage* d, int T, Pattern pattern) {
    int32_t ids[max_t * K];
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < K; ++k) {
            int s = (t + k) % K;
            int e = s;
            if (pattern == distinct) e = t * K + s;
            // Two hot experts, two alternating pairs and four singletons per token.
            if (pattern == mixed && s >= 2) e = s < 4 ? s + 2 * (t % 2) : s + 2 + 4 * t;
            if (pattern == prefill) e = int(sample(t) % E) + 17 * s;
            if (pattern == repeated) e = 0;
            ids[t * K + k] = (53 * e + E - 1) % E;
        }
    }
    check(cudaMemcpy(d->ids, ids, T * K * sizeof(int32_t), cudaMemcpyHostToDevice));
}

using Bits = std::vector<uint16_t>;
unsigned long long inspect(const char* name, const B* ptr, int rows, int cols, Bits& ref, bool direct) {
    Bits words(rows * cols);
    check(cudaMemcpy(words.data(), ptr, words.size() * sizeof(B), cudaMemcpyDeviceToHost));
    unsigned long long digest = 14695981039346656037ull;
    for (int i = 0; i < rows * cols; ++i) {
        if ((words[i] & 0x7f80) == 0x7f80 || (!ref.empty() && words[i] != ref[i])) {
            std::fprintf(stderr, "%s row=%d col=%d bits=%04x reference=%04x\n",
                         name, i / cols, i % cols, words[i], ref.empty() ? 0 : ref[i]);
            std::exit(1);
        }
        digest = (digest ^ words[i]) * 1099511628211ull;
    }
    if (direct) ref.swap(words);
    return digest;
}

template<class D>
void launch(D* d, bool mx, int T, bool direct, bool first) {
    auto* offsets = direct ? nullptr : d->offsets;
    auto* sorted = direct ? nullptr : d->sorted;
    auto* slots = direct ? nullptr : d->slots;
    constexpr int n13 = D::n13;
    if (first) {
        if (mx) inkling::launch_moe_mxfp8_w13_situ(d->x, d->w, d->scale, d->ids,
            d->gamma, offsets, sorted, d->inter, T, nullptr);
        else inkling::launch_moe_nvfp4_w13_situ(d->x, d->w, d->scale, d->g13, d->ids,
            d->gamma, offsets, sorted, d->inter, T, nullptr);
    } else {
        if (mx) inkling::launch_moe_mxfp8_w2_combine(d->inter, d->w + n13, d->scale + n13 / 32,
            d->ids, offsets, sorted, slots, d->out, T, nullptr);
        else inkling::launch_moe_nvfp4_w2_combine(d->inter, d->w + n13 / 2, d->scale + n13 / 16,
            d->g2, d->ids, offsets, sorted, slots, d->out, T, nullptr);
    }
}

// Direct and grouped W2 now share a reduction. Check the original FP32
// order independently with exactly representable activations and unit weights.
void exact_w2_order(bool mx) {
    constexpr int T = 8;
    using D = Buffers<1, T>;
    auto h = std::make_unique<D>();
    std::memset(h->w, mx ? 0x38 : 0x22, sizeof(h->w));
    std::memset(h->scale, mx ? 127 : 0x38, sizeof(h->scale));
    h->g13[0] = h->g2[0] = 1.f;
    const int G = mx ? 32 : 16;
    constexpr float big = 0x1p30f;
    // For each high XOR step, (big - big) + (1 + 1) must be 2.
    // Pairing adjacent nonzero groups first would round both ones away.
    for (int t = 0; t < 4; ++t) {
        auto* x = h->inter + t * K * I;
        int stride = G * (8 >> t);
        x[0] = big; x[stride] = 1.f; x[2 * stride] = -big; x[3 * stride] = 1.f;
    }
    auto* a = h->inter + 4 * K * I;  // Serial dot within one group.
    a[0] = big; a[1] = -big; a[2] = 1.f;
    auto* b = h->inter + 5 * K * I;  // Serial sum across slots.
    b[0] = big; b[I] = -big; b[2 * I] = 1.f;
    auto* c = h->inter + 6 * K * I;  // Slot 0 rounds 257 to 256 in BF16.
    c[0] = 256.f; c[1] = 1.f; c[I] = -256.f;
    auto* d = h->inter + 7 * K * I;  // K groups on the same original lane.
    d[0] = big; d[32 * G] = -big; d[(mx ? 16 : 64) * G] = 1.f;
    Bits expected(T * H), slots(T * K * H);
    constexpr float sums[T] = {2, 2, 2, 2, 1, 1, 0, 1};
    for (int i = 0; i < T * H; ++i) expected[i] = __bfloat16_as_ushort(B(sums[i / H]));
    constexpr float partial[T][K] = {{2}, {2}, {2}, {2}, {1}, {big, -big, 1}, {256, -256}, {1}};
    for (int i = 0; i < T * K * H; ++i)
        slots[i] = __bfloat16_as_ushort(B(partial[i / (K * H)][i / H % K]));

    D* gpu;
    check(cudaMalloc(&gpu, sizeof(D)));
    check(cudaMemcpy(gpu, h.get(), sizeof(D), cudaMemcpyHostToDevice));
    // All slots name expert 0. Build the real compact route list, then inject
    // these activations at the interface between the two projections.
    launch(gpu, mx, T, false, true);
    check(cudaMemcpy(gpu->inter, h->inter, sizeof(h->inter), cudaMemcpyHostToDevice));
    check(cudaMemset(gpu->slots, 0xff, sizeof(h->slots)));
    for (bool direct : {true, false}) {
        check(cudaMemset(gpu->out, 0xff, sizeof(h->out)));
        launch(gpu, mx, T, direct, false);
        check(cudaGetLastError());
        inspect("W2 order", gpu->out, T, H, expected, false);
        if (!direct) inspect("W2 slots", gpu->slots, T * K, H, slots, false);
    }
    check(cudaFree(gpu));
}

// One nonzero per weight row makes both dot products exact regardless of MMA
// summation order. Check every row and every W2 slot before the final combine.
template<int Experts, int T>
void exact_mma(bool mx) {
    using D = Buffers<Experts, T>;
    auto h = std::make_unique<D>();
    std::memset(h->scale, mx ? 125 : 0x28, sizeof(h->scale));
    for (int e = 0; e < Experts; ++e) {
        h->g13[e] = e % 2 ? 0.5f : 1.f;
        h->g2[e] = e % 2 ? 1.f : 0.5f;
    }
    struct Entry { int col; float value; };
    auto matrix = [&](int offset, int cols, const float* global) {
        std::vector<Entry> rows(Experts * H);
        for (int r = 0; r < Experts * H; ++r) {
            uint32_t v = sample(r + cols);
            int col = v % cols, i = offset + r * cols + col;
            bool neg = v & (1u << 29), two = v & (1u << 30), half = v & (1u << 31);
            if (mx) {
                h->w[i] = (neg ? 0x80 : 0) | (two ? 0x40 : 0x38);
                h->scale[i / 32] = half ? 126 : 127;
            } else {
                h->w[i / 2] = ((neg ? 8 : 0) | (two ? 4 : 2)) << (4 * (i & 1));
                h->scale[i / 16] = half ? 0x30 : 0x38;
            }
            float w = (neg ? -1.f : 1.f) * (two ? 2.f : 1.f) * (half ? 0.5f : 1.f);
            rows[r] = {col, w * (mx ? 1.f : global[r / H])};
        }
        return rows;
    };
    const auto w13 = matrix(0, H, h->g13);
    const auto w2 = matrix(D::n13, I, h->g2);
    for (int i = 0; i < T * H; ++i) {
        uint32_t v = sample(i);
        h->x[i] = B((v & 1 ? -1.f : 1.f) * (v & 2 ? 2.f : 1.f));
    }
    for (int ts = 0; ts < T * K; ++ts) {
        int t = ts / K, s = (ts + t) % K;
        // Ten experts receive 37, 19 or 18 rows. With two experts, repeat
        // IDs within each token to put 4*T-1 and 4*T+1 rows on either side
        // of a tile or grid-stride boundary.
        h->ids[ts] = Experts == 2 ? (ts == 0 || ts % 2) : s + (s >= 6 ? 2 * (t % 2) : 0);
        h->gamma[ts] = sample(ts) & 1 ? 0.5f : 1.f;
    }
    D* d;
    check(cudaMalloc(&d, sizeof(D)));
    check(cudaMemcpy(d, h.get(), sizeof(D), cudaMemcpyHostToDevice));
    check(cudaMemset(d->inter, 0xff, sizeof(d->inter)));
    check(cudaMemset(d->slots, 0xff, sizeof(d->slots)));
    check(cudaMemset(d->out, 0xff, sizeof(d->out)));
    launch(d, mx, T, false, true);
    launch(d, mx, T, false, false);
    check(cudaGetLastError());

    Bits inter(T * K * I), slots(T * K * H), out(T * H);
    std::vector<float> sums(T * H);
    for (int ts = 0; ts < T * K; ++ts) {
        int base = h->ids[ts] * H, t = ts / K;
        auto dot = [&](Entry w) { return w.value * float(h->x[t * H + w.col]); };
        for (int j = 0; j < I; ++j) {
            // |g| and |u| are powers of two from 1/4 to 4. Every SiTU result
            // is >2e-5 relative from a BF16 midpoint, even with the gate scale.
            double g = dot(w13[base + 2 * j]), u = dot(w13[base + 2 * j + 1]);
            double a = 4 * std::tanh(g / 4) / (1 + std::exp(-g));
            double b = 25 * std::tanh(u / 25);
            inter[ts * I + j] = __bfloat16_as_ushort(B(float(a * b * h->gamma[ts])));
        }
        for (int j = 0; j < H; ++j) {
            Entry w = w2[base + j];
            B value(w.value * float(__ushort_as_bfloat16(inter[ts * I + w.col])));
            slots[ts * H + j] = __bfloat16_as_ushort(value);
            sums[t * H + j] += float(value);
        }
    }
    for (int i = 0; i < T * H; ++i) out[i] = __bfloat16_as_ushort(B(sums[i]));
    inspect("MMA W13", d->inter, T * K, I, inter, false);
    inspect("MMA W2 slots", d->slots, T * K, H, slots, false);
    inspect("MMA W2", d->out, T, H, out, false);
    check(cudaFree(d));
    std::printf("MMA %s T=%d experts=%d CPU W13, W2 slots and combine EXACT\n",
                mx ? "MXFP8" : "NVFP4", T, Experts);
}

void run(Storage* d, bool mx, int T, Pattern pattern, bool bench) {
    const char* fmt = mx ? "MXFP8" : "NVFP4";
    const char* patterns[] = {"mixed", "shared", "distinct", "prefill", "repeated"};
    const char* label = patterns[pattern];
    route(d, T, pattern);
    Bits ref13, ref2;
    for (bool direct : {true, false}) {
        if (direct && (T == 1 || T >= 16)) continue;
        auto w13 = [&] { launch(d, mx, T, direct, true); };
        auto w2 = [&] { launch(d, mx, T, direct, false); };
        check(cudaMemset(d->inter, 0xff, T * K * I * sizeof(B)));
        check(cudaMemset(d->out, 0xff, T * H * sizeof(B)));
        if (!direct) check(cudaMemset(d->slots, 0xff, T * K * H * sizeof(B)));
        w13();
        w2();
        check(cudaGetLastError());
        auto h13 = inspect("W13", d->inter, T * K, I, ref13, direct);
        auto h2 = inspect("W2", d->out, T, H, ref2, direct);
        if (!direct) {
            std::printf("DIGEST %s T=%d route=%s W13=%016llx W2=%016llx %s\n",
                        fmt, T, label, h13, h2, T >= 16 ? "MMA" : T == 1 ? "direct" : "EXACT");
        }
        if (bench) {
            const int iters = T >= 128 ? 4 : 12;
            cudaEvent_t start, end;
            check(cudaEventCreate(&start));
            check(cudaEventCreate(&end));
            auto time_us = [&](auto launch) {
                check(cudaEventRecord(start));
                for (int i = 0; i < iters; ++i) launch();
                check(cudaEventRecord(end));
                check(cudaEventSynchronize(end));
                float ms;
                check(cudaEventElapsedTime(&ms, start, end));
                return 1000.f * ms / iters;
            };
            float us13 = time_us(w13);
            float us2 = time_us(w2);
            std::printf("BENCH %s T=%d route=%s path=%s iters=%d W13_us=%.3f W2_us=%.3f\n",
                        fmt, T, label, direct || T == 1 ? "direct" : T >= 16 ? "mma" : "grouped",
                        iters, us13, us2);
            check(cudaEventDestroy(start));
            check(cudaEventDestroy(end));
        }
    }
}
}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--large") == 0) {
        // Both the route count and the largest slot need more than 16 bits.
        for (bool mx : {false, true}) exact_mma<2, 8193>(mx);
        return 0;
    }
    bool bench = argc == 2 && std::strcmp(argv[1], "--bench") == 0;
    bool tiny = argc == 2 && std::strcmp(argv[1], "--tiny") == 0;
    if (argc != 1 && !bench && !tiny) return 2;
    for (bool mx : {false, true}) {
        exact_w2_order(mx);
        if (tiny) exact_mma<2, 16>(mx);
        else {
            exact_mma<10, 37>(mx);
            exact_mma<2, 256>(mx);
        }
    }
    if (tiny) return 0;
    Storage* d;
    check(cudaMalloc(&d, sizeof(Storage)));
    for (bool mx : {false, true}) {
        fill<<<nweights / (mx ? 1 : 2) / 256, 256>>>(d, mx);
        check(cudaGetLastError());
        for (int T : {1, 2, 3, 4, 5, 8, 15, 16, 128, 512}) {
            bool timed = bench && (T == 1 || T == 2 || T == 4 || T == 8 || T == 15 || T >= 128);
            run(d, mx, T, T >= 16 ? prefill : mixed, timed);
            if (T > 1 && T < 16) {
                run(d, mx, T, shared, timed && T == 8);
                run(d, mx, T, distinct, timed && T == 8);
                // All 120 routes target one expert. Exercise the longest job list
                // for a single expert, including repeated IDs within each token.
                if (T == 15) run(d, mx, T, repeated, false);
            }
        }
    }
    check(cudaFree(d));
}
