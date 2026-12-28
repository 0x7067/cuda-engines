// Compare the serving graphs with the general kernels forced by an identity
// page table. Use --paged-only with old kernels.o that require a page table.
// --bench prints comparable digest lines and paired CUDA event samples.
#include "kernels.cuh"
#include "weights.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <vector>

namespace {
using BF = __nv_bfloat16;
using C = inkling::InklingConfig;
constexpr int page = 16, ring = 1536, splits = 16, block = C::DRAFT_BLOCK_SIZE;
constexpr int draft_stride = C::Q_DIM + 2*C::KV_DIM;

#define CHECK(call) do { auto err = (call); if (err != cudaSuccess) { \
    std::fprintf(stderr, "line %d: %s\n", __LINE__, cudaGetErrorString(err)); std::exit(1); \
} } while (0)

template<class T> struct Buffer {
    T* p;
    explicit Buffer(size_t n) { CHECK(cudaMalloc(&p, n*sizeof(T))); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { cudaFree(p); }
};

struct Case {
    const char* name;
    int rows;
    bool local, target;
};

template<class T> struct Output {
    using Bits = std::conditional_t<sizeof(T) == 2, uint16_t, uint32_t>;
    static constexpr int guard = 64;
    int count;
    Buffer<T> buf;
    std::vector<Bits> expected, actual;

    explicit Output(int n) : count(n), buf(n + 2*guard), expected(n + 2*guard), actual(expected.size()) {}
    T* data() { return buf.p + guard; }
    void poison(cudaStream_t s) {
        CHECK(cudaMemsetAsync(buf.p, 0xff, actual.size()*sizeof(T), s));
    }
    void check(Case c, int n, const char* path, const char* field, bool reference, bool exceptional) {
        auto& bits = reference ? expected : actual;
        CHECK(cudaMemcpy(bits.data(), buf.p, bits.size()*sizeof(T), cudaMemcpyDeviceToHost));
        bool nonzero = false;
        const bool lse = count == c.rows*C::NUM_HEADS*splits;
        for (int i = -guard; i < count + guard; ++i) {
            auto v = bits[i+guard];
            bool ok = v == expected[i+guard];
            if (i < 0 || i >= count) ok = v == Bits(-1);
            else if (reference && exceptional) ok = v != Bits(-1);
            else if (reference) {
                if constexpr (std::is_same_v<T, BF>) {
                    ok = (v & 0x7f80) != 0x7f80;
                    nonzero |= (v & 0x7fff) != 0;
                    if (i % C::HEAD_DIM == C::HEAD_DIM - 1) {
                        ok &= nonzero;
                        nonzero = false;
                    }
                } else {
                    // Empty causal splits must write zero and -inf, even on a
                    // long-to-short replay. All other FP32 results are finite.
                    int s = lse ? i : i / C::HEAD_DIM;
                    int keys = n - c.rows + 1 + s / (C::NUM_HEADS*splits);
                    if (c.local) keys = std::min(keys, C::SLIDING_WINDOW);
                    bool empty = (s % splits) * ((keys+splits-1)/splits) >= keys;
                    ok = empty ? v == (lse ? 0xff800000u : 0u) : (v & 0x7f800000u) != 0x7f800000u;
                }
            }
            if (!ok) {
                std::fprintf(stderr, "%s T=%d L=%d %s invalid %s[%d] bits=%08x ref=%08x\n",
                             c.name, c.rows, n, path, field, i, unsigned(v), unsigned(expected[i+guard]));
                std::exit(1);
            }
        }
    }
    uint64_t digest(uint64_t h) const {
        for (int i = 0; i < count; ++i) h = (h ^ expected[i+guard]) * 1099511628211ull;
        return h;
    }
};

__device__ uint32_t mix(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    return x ^ (x >> 16);
}
__device__ float sample(uint32_t x) {
    return (int(mix(x) & 65535u) - 32768) * 0.0000471f;
}

__global__ void queries(BF* q, BF* bias, BF* gate, int rows, int stride, bool exceptional) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    // One head has ties at every maximum, including the first score.
    if (i < rows*stride)
        q[i] = __float2bfloat16_rn(i % stride < C::HEAD_DIM ? 0.f : sample(i + 339));
    if (i < rows*C::NUM_HEADS*C::REL_EXTENT) {
        int head = (i/C::REL_EXTENT) % C::NUM_HEADS;
        float b = head ? sample(i+37)*0.3f : 0.f;
        // Exercise exceptional scores both at the start and inside a split.
        int distance = i % C::REL_EXTENT;
        if (exceptional && (distance == C::SLIDING_WINDOW - 1 || distance == 9))
            b = head % 3 == 0 ? -INFINITY : head % 3 == 1 ? INFINITY : NAN;
        bias[i] = __float2bfloat16_rn(b);
    }
    if (i < rows*C::QKVR_DIM) gate[i] = __float2bfloat16_rn(sample(i+674));
}

__device__ uint32_t fp8(uint32_t x, int i) {
    // Keep seven heads near unit scale and include the full finite range on the last.
    if ((i & 255) < 224) return x & 0xbfbfbfbfu;
#pragma unroll
    for (int j = 0; j < 32; j += 8)
        if (((x >> j) & 127) == 127) x ^= 1u << j;
    return x;
}

__global__ void fill_ring(BF* k, BF* v, int n, bool target, int rows = block) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    int slot = i / C::KV_DIM, col = i % C::KV_DIM;
    int pos = n - 1 - ((n - 1 + ring - slot) % ring);
    if (pos < max(0, n - C::SLIDING_WINDOW - rows)) {
        k[i] = v[i] = __float2bfloat16_rn(NAN);
        return;
    }
    uint32_t j = pos*C::KV_DIM + col;
    // Keep the sink gate nonzero on the target's earliest causal rows.
    float scale = col >= 896 ? (target ? 8.f : 256.f) : col >= 768 ? 0.000031f : 1.f;
    k[i] = __float2bfloat16_rn(sample(j ^ 0x41db976u) * scale);
    v[i] = __float2bfloat16_rn(sample(j ^ 0xb038a1u));
}

__global__ void fill_global(uint32_t* k, uint32_t* v, __half* ks, __half* vs,
                            int n, int capacity, bool target) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (target && i < capacity*C::NUM_KV_HEADS) {
        bool active = i < n*C::NUM_KV_HEADS;
        ks[i] = __float2half_rn(active ? (11 + (mix(i+3) & 255)) / 503.f : NAN);
        vs[i] = __float2half_rn(active ? (31 + (mix(i+7) & 255)) / 349.f : NAN);
    }
    int stride = target ? C::KV_DIM/8 : C::KV_DIM/4;
    if (i >= capacity*stride) return;
    if (i >= n*stride) {
        k[i] = v[i] = 0xffffffffu;
        return;
    }
    uint32_t x = mix(i ^ 0x41db976u), y = mix(i ^ 0xb038a1u);
    k[i] = target ? x : fp8(x, i);
    v[i] = target ? y : fp8(y, i);
}

// One full query tile and one tail row span the end of the SWA ring.
// Pin the BF16 output of the original 32-key MMA path (aefb968, SM86).
// A tolerance test can miss a contracted QK scale plus relative bias.
void test_prefill() {
    constexpr int rows = 65, start = 1501, n = start + rows;
    constexpr int pages = (n + page - 1) / page, cap = pages * page;
    constexpr int global_words = cap*C::KV_DIM/8;
    constexpr int words = std::max(ring*C::KV_DIM/2, global_words);
    Buffer<BF> q(rows*C::Q_DIM), bias(rows*C::NUM_HEADS*C::REL_EXTENT), gate(rows*C::QKVR_DIM);
    Buffer<uint32_t> k(words), v(words);
    Buffer<__half> ks(cap*C::NUM_KV_HEADS), vs(cap*C::NUM_KV_HEADS);
    Output<BF> out(rows*C::Q_DIM);
    queries<<<rows*C::NUM_HEADS*C::REL_EXTENT/256,256>>>(q.p, bias.p, gate.p, rows, C::Q_DIM, false);
    auto check = [&](const char* name, bool local, const int32_t* pt, uint64_t expected) {
        out.poison(nullptr);
        inkling::launch_rel_attention(q.p, k.p, local ? nullptr : ks.p, v.p, local ? nullptr : vs.p,
            bias.p, gate.p, C::QKVR_DIM, gate.p+C::Q_DIM, C::QKVR_DIM, pt, page, ring,
            local, rows, start, out.data(), nullptr, nullptr, nullptr);
        CHECK(cudaGetLastError());
        out.check({name, rows, local, true}, n, "prefill", "output", true, false);
        auto h = out.digest(14695981039346656037ull);
        if (h != expected) {
            std::fprintf(stderr, "%s prefill digest=%016llx expected=%016llx\n", name,
                         (unsigned long long)h, (unsigned long long)expected);
            std::exit(1);
        }
    };
    fill_ring<<<ring*C::KV_DIM/256,256>>>(reinterpret_cast<BF*>(k.p), reinterpret_cast<BF*>(v.p), n, true, rows);
    check("swa", true, nullptr, 0xdb7ded88c212bc75ull);
    fill_global<<<(global_words+255)/256,256>>>(k.p, v.p, ks.p, vs.p, cap, cap, true);
    check("wht4", false, nullptr, 0xd73325aa9f0ff30full);
    Buffer<int32_t> table(pages);
    int32_t reversed[pages];
    for (int i = 0; i < pages; ++i) reversed[i] = pages - 1 - i;
    CHECK(cudaMemcpy(table.p, reversed, sizeof(reversed), cudaMemcpyHostToDevice));
    check("paged-wht4", false, table.p, 0xe81b473d4f7abdf9ull);
    std::puts("test_attention_replay prefill T=65 local + global + paged EXACT");
}

void time_pair(Case c, int n, cudaStream_t stream, cudaGraphExec_t* graphs, int paths) {
    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    int calls = c.local || n <= 1024 ? 12 : n <= 16384 ? 4 : 1;
    for (int pair = -1; pair < 6; ++pair) {
        for (int order = 0; order < paths; ++order) {
            int which = (pair + order + 1) % paths;
            CHECK(cudaEventRecord(start, stream));
            for (int j = 0; j < calls; ++j) CHECK(cudaGraphLaunch(graphs[which], stream));
            CHECK(cudaEventRecord(stop, stream));
            CHECK(cudaEventSynchronize(stop));
            float ms;
            CHECK(cudaEventElapsedTime(&ms, start, stop));
            if (pair >= 0)
                std::printf("attention case=%s T=%d L=%d pair=%d order=%d flat=%d calls=%d us=%.6f\n",
                            c.name, c.rows, n, pair, order, which, calls, ms*1000.0/calls);
        }
    }
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    std::fflush(stdout);
}

void run(Case c, bool small, bool bench, bool paged_only) {
    std::vector<int> lengths;
    if (small) {
        lengths = {8,40,49,89};
        if (c.target) lengths.insert(lengths.end(), {257,1033});
        if (c.local) lengths.insert(lengths.end(), {1537,2567});
    } else {
        lengths = {8,9,15,16,17,31,32,33,39,40,41,47,48,49,63,64,65,79,80,81,89,
                   127,128,129,255,256,257,511,512,513,1023,1024,1025,1031,1032,1033,
                   2047,2048,4096,8191,8192};
        if (c.local) lengths.insert(lengths.end(), {1535,1536,1537,1559,1560,1561,2567,2568,2569});
        if (bench) lengths.insert(lengths.end(), {16384,65536,524287,524288});
    }
    if (c.rows == 1) lengths.push_back(1);
    std::sort(lengths.begin(), lengths.end());
    const int capacity = lengths.back();
    lengths.push_back(9); // Replay the same graphs after the longest prefix.
    const int words = c.local ? ring*C::KV_DIM/2 : capacity*(c.target ? C::KV_DIM/8 : C::KV_DIM/4);
    const int stride = c.target ? C::Q_DIM : draft_stride;
    const int split_count = c.target ? c.rows*C::NUM_HEADS*splits : 0;
    Buffer<BF> q(c.rows*stride), bias(c.rows*C::NUM_HEADS*C::REL_EXTENT), gate(c.rows*C::QKVR_DIM);
    Buffer<uint32_t> k(words), v(words);
    const int scales = c.target && !c.local ? capacity*C::NUM_KV_HEADS : 1;
    Buffer<__half> ks(scales), vs(scales);
    Buffer<int32_t> pos(1), table((capacity+page-1)/page);
    Output<BF> out(c.rows*C::Q_DIM);
    Output<float> values(split_count*C::HEAD_DIM), lse(split_count);
    cudaStream_t stream;
    CHECK(cudaStreamCreate(&stream));
    std::vector<int32_t> pages((capacity+page-1)/page);
    for (int i = 0; i < int(pages.size()); ++i) pages[i] = i;
    CHECK(cudaMemcpy(table.p, pages.data(), pages.size()*sizeof(int32_t), cudaMemcpyHostToDevice));
    auto fill_queries = [&](bool exceptional) {
        queries<<<c.rows*C::NUM_HEADS*C::REL_EXTENT/256,256,0,stream>>>(q.p, bias.p, gate.p, c.rows, stride, exceptional);
    };
    fill_queries(false);
    CHECK(cudaStreamSynchronize(stream));

    auto launch = [&](bool flat, int immediate = 0) {
        auto* pt = flat ? nullptr : table.p;
        if (c.target) {
            inkling::launch_rel_attention(q.p, k.p, c.local ? nullptr : ks.p,
                v.p, c.local ? nullptr : vs.p, bias.p, gate.p, C::QKVR_DIM,
                gate.p+C::Q_DIM, C::QKVR_DIM, pt, page, ring, c.local, c.rows, 0, out.data(),
                values.data(), lse.data(), stream, pos.p);
        } else {
            inkling::launch_draft_block_attention(q.p, k.p, v.p, pt, page, ring, c.local,
                immediate, out.data(), stream, immediate ? nullptr : pos.p);
        }
    };
    const int paths = paged_only ? 1 : 2;
    cudaGraphExec_t graphs[2];
    for (int i = 0; i < paths; ++i) {
        cudaGraph_t graph;
        CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        launch(i);
        CHECK(cudaStreamEndCapture(stream, &graph));
        CHECK(cudaGraphInstantiate(&graphs[i], graph, nullptr, nullptr, 0));
        CHECK(cudaGraphDestroy(graph));
    }
    for (int n : lengths) {
        int anchor = n - c.rows;
        CHECK(cudaMemcpyAsync(pos.p, &anchor, sizeof(anchor), cudaMemcpyHostToDevice, stream));
        if (c.local)
            fill_ring<<<ring*C::KV_DIM/256,256,0,stream>>>(reinterpret_cast<BF*>(k.p), reinterpret_cast<BF*>(v.p), n, c.target);
        else
            fill_global<<<(words+255)/256,256,0,stream>>>(k.p, v.p, ks.p, vs.p, n, capacity, c.target);

        auto verify = [&](const char* path, bool ref, auto invoke, bool exceptional = false) {
            out.poison(stream);
            if (c.target) { values.poison(stream); lse.poison(stream); }
            invoke();
            CHECK(cudaGetLastError());
            CHECK(cudaStreamSynchronize(stream));
            out.check(c, n, path, "output", ref, exceptional);
            if (c.target) {
                values.check(c, n, path, "split", ref, exceptional);
                lse.check(c, n, path, "lse", ref, exceptional);
            }
        };
        verify("paged", true, [&] { launch(false); });
        verify("paged-graph", false, [&] { CHECK(cudaGraphLaunch(graphs[0], stream)); });
        if (!paged_only)
            verify("flat-graph", false, [&] { CHECK(cudaGraphLaunch(graphs[1], stream)); });
        if (!c.target)
            verify("immediate", false, [&] { launch(!paged_only, n); });
        if (c.target && c.local && n == 1033 && !paged_only) {
            fill_queries(true);
            verify("paged-nonfinite", true, [&] { launch(false); }, true);
            verify("flat-nonfinite", false, [&] { CHECK(cudaGraphLaunch(graphs[1], stream)); }, true);
            fill_queries(false);
        }
        if (bench && ((c.local && c.target && (n == 32 || n == 1559)) ||
                      n == 64 || n == 256 || n == 1024 || n == 4096 ||
                      n == 16384 || n == 65536 || n == 524288)) {
            auto h = lse.digest(values.digest(out.digest(14695981039346656037ull)));
            std::printf("digest case=%s T=%d L=%d bits=%016llx\n", c.name, c.rows, n, (unsigned long long)h);
            time_pair(c, n, stream, graphs, paths);
        }
    }
    for (int i = 0; i < paths; ++i) CHECK(cudaGraphExecDestroy(graphs[i]));
    CHECK(cudaStreamDestroy(stream));
    std::printf("test_attention_replay %s T=%d lengths=%zu paths=%d PASS\n", c.name, c.rows, lengths.size(), paths);
}
} // namespace

int main(int argc, char** argv) {
    bool small = false, bench = false, paged_only = false;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--small")) small = true;
        else if (!std::strcmp(argv[i], "--bench")) bench = true;
        else if (!std::strcmp(argv[i], "--paged-only")) paged_only = true;
        else {
            std::fprintf(stderr, "Usage: %s [--small | --bench] [--paged-only]\n", argv[0]);
            return 2;
        }
    }
    if (small && bench) return 2;
    if (!bench && !paged_only) test_prefill();
    const Case cases[] = {{"draft-bf16", block, true, false}, {"draft-fp8", block, false, false},
                          {"target-bf16", 1, true, true}, {"target-bf16", block, true, true},
                          {"target-wht4", 1, false, true}, {"target-wht4", block, false, true}};
    for (Case c : cases) run(c, small, bench, paged_only);
}
