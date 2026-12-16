// Link with kernels.o. Exercise the production selectors with identical scores,
// isolating selection and sparse attention from the indexer dot products.
#include "kernels.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <set>
#include <vector>

namespace qwen4 {
void launch_qsa_indexer_radix(const float*, const int32_t*, int, int, int, int,
                              int32_t*, int32_t*, cudaStream_t);
__global__ void qsa_indexer_topk_select_kernel(const float*, const int*, int, int,
                                               int, int, int*, int*);
}

using C = qwen4::ModelConfig;
using BF16 = __nv_bfloat16;
constexpr int K = C::IDX_BUDGET_BLOCKS, S = C::IDX_MAX_SELECTED;
constexpr int Q = C::ATTN_Q_DIM, KV = C::ATTN_KV_DIM;
static_assert(C::IDX_COMPRESS_RATIO == 4);

#define CHECK(call) do { auto err = (call); if (err != cudaSuccess) { \
    std::fprintf(stderr, "%d: %s\n", __LINE__, cudaGetErrorString(err)); std::exit(2); } } while (0)

template<class T> struct Buffer {
    T* p;
    explicit Buffer(size_t n) { CHECK(cudaMalloc(&p, n * sizeof(T))); }
    ~Buffer() { CHECK(cudaFree(p)); }
    Buffer(const Buffer&) = delete;
    void operator=(const Buffer&) = delete;
};

// The model produces ReLU sums. Exercise invalid scores separately, ranking
// them below all valid scores. Keep lower IDs on ties, including +/-0.
static float priority(float value) { return value >= 0 ? value : -1.f; }

static std::vector<int> reference(const std::vector<float>& scores) {
    std::vector<int> ids(scores.size());
    std::iota(ids.begin(), ids.end(), 0);
    if (int(ids.size()) <= K) return ids;
    std::stable_sort(ids.begin(), ids.end(), [&](int a, int b) {
        return priority(scores[a]) > priority(scores[b]);
    });
    ids.resize(K);
    float cutoff = priority(scores[ids.back()]);
    auto ties = std::find_if(ids.begin(), ids.end(), [&](int i) { return priority(scores[i]) == cutoff; });
    std::sort(ids.begin(), ties);
    return ids;
}

enum Pattern { Zero, Distinct, Plateau, Mixed, Infinite, Invalid };
static constexpr const char* names[] = {"zeros", "distinct", "plateau", "mixed", "infinite", "invalid"};
static bool probe(int len, Pattern pattern, int runs = 24) {
    const int n = len / 4;
    std::vector<float> scores(n);
    for (int i = 0; i < n; ++i) {
        if (pattern == Distinct) scores[i] = float((1259 * i + 389) % n);
        if (pattern == Plateau) scores[i] = i % 13 == 0 ? 2.f : i % 3 ? 1.f : 0.f;
        if (pattern == Mixed) {
            const float values[] = {NAN, -0.f, 0.f, INFINITY, -INFINITY, 0x1p-149f, -1.f};
            scores[i] = values[i % 7];
        }
        if (pattern == Infinite) scores[i] = i % 3 ? INFINITY : 0x1.fffffep127f;
        if (pattern == Invalid) scores[i] = i % 5 ? NAN : float(i);
    }
    const auto expected = reference(scores);
    const int blocks = int(expected.size()), count = 4 * blocks + len % 4;
    auto expected_set = expected;
    std::sort(expected_set.begin(), expected_set.end());
    auto multiset = [&](const std::vector<int>& ids) {
        std::vector<float> keys;
        for (int id : ids) keys.push_back(priority(scores[id]));
        std::sort(keys.begin(), keys.end());
        return keys;
    };
    const auto expected_keys = multiset(expected);
    std::vector<int> tokens;
    for (int id : expected) for (int j = 0; j < 4; ++j) tokens.push_back(4 * id + j);
    for (int i = 4 * n; i < len; ++i) tokens.push_back(i);

    Buffer<float> keys(n);
    Buffer<int> dst(S + 1), counts(1);
    CHECK(cudaMemcpy(keys.p, scores.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dst.p, tokens.data(), count * sizeof(int), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(counts.p, &count, sizeof(int), cudaMemcpyHostToDevice));

    // Uniform attention. Feature 0 detects any extra block. The other features
    // mix opposite signs with small values to expose FP32 reduction order.
    Buffer<BF16> q(Q), gate(Q), k(len * KV), v(len * KV), out(Q);
    CHECK(cudaMemset(q.p, 0, Q * sizeof(BF16)));
    CHECK(cudaMemset(gate.p, 0, Q * sizeof(BF16)));
    CHECK(cudaMemset(k.p, 0, len * KV * sizeof(BF16)));
    std::vector<BF16> values(len * KV, __float2bfloat16(0x1p-26f));
    for (int i = 0; i < len; ++i) values[i * KV] = __float2bfloat16(1.f);
    for (int i : tokens) values[i * KV] = __float2bfloat16(0.f);
    for (int d = 1; d < C::ATTN_HEAD_DIM; ++d) {
        values[4 * expected[2 * d % blocks] * KV + d] = __float2bfloat16(1.f);
        values[4 * expected[(2 * d + 1) % blocks] * KV + d] = __float2bfloat16(-1.f);
    }
    CHECK(cudaMemcpy(v.p, values.data(), values.size() * sizeof(BF16), cudaMemcpyHostToDevice));
    auto attention = [&] {
        qwen4::launch_qsa_sparse_gqa_bf16(q.p, gate.p, k.p, v.p, dst.p, counts.p, 1, S, out.p, nullptr);
        CHECK(cudaGetLastError());
        std::vector<uint16_t> result(Q);
        CHECK(cudaMemcpy(result.data(), out.p, Q * sizeof(BF16), cudaMemcpyDeviceToHost));
        return result;
    };
    const auto ref_out = attention();
    bool ok = true;
    for (bool radix : {false, true}) {
        int score_diff = 0, set_diff = 0, order_only = 0, attention_diff = 0;
        std::set<std::vector<int>> orders, sets;
        for (int run = 0; run < runs; ++run) {
            CHECK(cudaMemset(dst.p, 0xff, (S + 1) * sizeof(int)));
            CHECK(cudaMemset(counts.p, 0xff, sizeof(int)));
            if (radix)
                qwen4::launch_qsa_indexer_radix(keys.p, nullptr, len - 1, 1, K, n, dst.p, counts.p, nullptr);
            else
                qwen4::qsa_indexer_topk_select_kernel<<<1,256>>>(keys.p, nullptr, len - 1, 1, K, n, dst.p, counts.p);
            CHECK(cudaGetLastError());
            int got_count, got[S + 1];
            CHECK(cudaMemcpy(&got_count, counts.p, sizeof(int), cudaMemcpyDeviceToHost));
            CHECK(cudaMemcpy(got, dst.p, sizeof(got), cudaMemcpyDeviceToHost));
            std::vector<int> ids(blocks);
            bool valid = got_count == count && got[S] == -1;
            for (int i = 0; i < blocks; ++i) {
                ids[i] = got[4 * i] / 4;
                valid &= ids[i] >= 0 && ids[i] < n;
                for (int j = 0; j < 4; ++j) valid &= got[4 * i + j] == 4 * ids[i] + j;
            }
            for (int i = 4 * blocks; i < count; ++i) valid &= got[i] == tokens[i];
            auto sorted = ids;
            std::sort(sorted.begin(), sorted.end());
            if (!valid || std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end()) {
                std::fprintf(stderr, "Invalid block expansion, count, duplicate, tail or guard len=%d radix=%d run=%d\n",
                             len, radix, run);
                return false;
            }
            orders.insert(ids);
            sets.insert(sorted);
            score_diff += multiset(ids) != expected_keys;
            set_diff += sorted != expected_set;
            order_only += sorted == expected_set && ids != expected;
            attention_diff += attention() != ref_out;
        }
        std::printf("QSA %s len=%d %s runs=%d distinct_orders=%zu distinct_sets=%zu "
                    "score_multiset_diff=%d set_diff=%d order_only_diff=%d bf16_gqa_diff=%d\n",
                    radix ? "radix" : "binary", len,
                    names[pattern],
                    runs, orders.size(), sets.size(), score_diff, set_diff, order_only, attention_diff);
        ok &= !(score_diff || set_diff || order_only || attention_diff);
    }
    return ok;
}

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--racecheck") == 0)
        return probe(4098, Mixed, 1) && probe(16387, Plateau, 1) ? 0 : 1;
    if (argc != 1) return 2;
    bool ok = probe(2051, Zero);
    ok &= probe(2052, Zero);
    ok &= probe(8193, Distinct);
    ok &= probe(8194, Zero);
    ok &= probe(16387, Plateau);  // Also hits the 1024-thread radix dispatch.
    ok &= probe(4098, Mixed);
    ok &= probe(4098, Infinite);
    ok &= probe(4098, Invalid);
    return ok ? 0 : 1;
}
