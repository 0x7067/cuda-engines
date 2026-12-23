#include "../src/dflash2.cu"
#include <cassert>
#include <random>

template<class Value>
Value* upload(const std::vector<Value>& values) {
    Value* device = nullptr;
    assert(cudaMalloc(&device, values.size() * sizeof(Value)) == cudaSuccess);
    assert(cudaMemcpy(device, values.data(), values.size() * sizeof(Value), cudaMemcpyHostToDevice) == cudaSuccess);
    return device;
}

using BF = __nv_bfloat16;

void expect_bits(const char* what, const BF* device, const std::vector<BF>& expected) {
    std::vector<BF> got(expected.size());
    qwen::check_cuda(cudaMemcpy(got.data(), device, got.size() * sizeof(BF), cudaMemcpyDeviceToHost));
    if (!std::memcmp(got.data(), expected.data(), got.size() * sizeof(BF))) return;
    size_t i = 0;
    while (!std::memcmp(&got[i], &expected[i], sizeof(BF))) ++i;
    std::fprintf(stderr, "%s[%zu]: got %g, expected %g\n", what, i,
                 __bfloat162float(got[i]), __bfloat162float(expected[i]));
    throw std::runtime_error("DFlash BF16 mismatch");
}

void test_kv_projection(int k) {
    constexpr int q = 4096, kv = 1024, n = q + 2 * kv, max_rows = 1024;
    std::mt19937 rng(42);
    std::vector<uint32_t> packed(n * k / 8);
    std::vector<uint16_t> scales(n * k / 128);
    std::vector<BF> x(max_rows * k);
    for (auto& w : packed) w = rng();  // every nibble is a valid W4 code
    for (auto& s : scales) s = 0x1000 + rng() % 0x2400;  // positive finite FP16
    for (auto& v : x) v = __float2bfloat16((int(rng() % 4096) - 2048) / 2048.0f);

    // Unit weights on the first K tile. The full six-way split cancels +1
    // and -1 before adding 2^-27. An eight-way split loses it to rounding.
    std::fill_n(packed.data() + q * k / 8, 16 * k / 8, 0x99999999u);
    std::fill_n(scales.data() + q * k / 128, 16 * k / 128, 0x3c00);
    std::fill_n(x.data(), k, __float2bfloat16(0));
    x[0] = __float2bfloat16(1);
    x[k / 8] = __float2bfloat16(-1);
    x[k / 8 + 128] = __float2bfloat16(0x1p-27f);

    auto* weights = upload(packed);
    auto* scale = upload(scales);
    auto* input = upload(x);
    qwen::QuantLinear proj{weights, scale, n, k};
    BF *full = nullptr, *tail = nullptr;
    qwen::check_cuda(cudaMalloc(&full, max_rows * n * sizeof(BF)));
    qwen::check_cuda(cudaMalloc(&tail, max_rows * 2 * kv * sizeof(BF)));
    for (int m : {1, 8, 9, 16, 17, 32, 33, 65, max_rows}) {
        qwen::check_cuda(cudaMemset(full, 0xcd, m * n * sizeof(BF)));
        qwen::check_cuda(cudaMemset(tail, 0xab, m * 2 * kv * sizeof(BF)));
        qwen::linear_w4(input, proj, full, m, nullptr);
        qwen::linear_w4_kv(input, proj, tail, m, kv, nullptr);
        std::vector<BF> expected(m * 2 * kv);
        const size_t pitch = 2 * kv * sizeof(BF);
        qwen::check_cuda(cudaMemcpy2D(expected.data(), pitch, full + q, n * sizeof(BF),
                                      pitch, m, cudaMemcpyDeviceToHost));
        assert(__bfloat162float(expected[0]) == 0x1p-27f);
        expect_bits("KV projection", tail, expected);
    }
    cudaFree(weights); cudaFree(scale); cudaFree(input); cudaFree(full); cudaFree(tail);
}

void test_rope_ring() {
    constexpr int rows = 8, cap = 16, start = 29, q = 4096, kv = 1024, n = q + 2 * kv;
    // A power-of-two magnitude per head makes RMS normalization exact at
    // epsilon zero. Theta one makes every channel rotate by the position.
    std::mt19937 rng(271);
    std::vector<BF> full(rows * n), compact(rows * 2 * kv), qnorm(128), knorm(128);
    std::vector<BF> query(rows * q), blank(cap * kv, __float2bfloat16(117));
    auto keys = blank, values = blank;
    for (int i = 0; i < 128; ++i) {
        qnorm[i] = __float2bfloat16(i % 3 ? 1.0f : 2.0f);
        knorm[i] = __float2bfloat16(i % 5 ? 0.5f : 1.0f);
    }
    for (int r = 0; r < rows; ++r) {
        int slot = (start + r) % cap;
        double cs = std::cos(double(start + r)), sn = std::sin(double(start + r));
        for (int h = 0; h < q + kv; h += 128) {
            float rms = float(1 << (rng() % 4));
            const auto& norm = h < q ? qnorm : knorm;
            BF* dst = h < q ? query.data() + r * q + h : keys.data() + slot * kv + (h - q);
            for (int i = 0; i < 64; ++i) {
                float a = rng() & 1 ? 1.0f : -1.0f, b = rng() & 1 ? 1.0f : -1.0f;
                full[r * n + h + i] = __float2bfloat16(a * rms);
                full[r * n + h + i + 64] = __float2bfloat16(b * rms);
                a *= __bfloat162float(norm[i]);
                b *= __bfloat162float(norm[i+64]);
                dst[i] = __float2bfloat16(a * cs - b * sn);
                dst[i+64] = __float2bfloat16(b * cs + a * sn);
            }
        }
        for (int i = 0; i < kv; ++i)
            full[r * n + q + kv + i] = values[slot * kv + i] = __float2bfloat16(float(rng() % 1024));
        std::copy_n(full.data() + r * n + q, 2 * kv, compact.data() + r * 2 * kv);
    }
    auto* pos = upload(std::vector<int32_t>{start});
    auto* qn = upload(qnorm);
    auto* kn = upload(knorm);
    for (bool draft : {true, false}) {
        auto* input = upload(draft ? full : compact);
        auto* out = draft ? upload(std::vector<BF>(rows * q)) : nullptr;
        auto* kr = upload(blank);
        auto* vr = upload(blank);
        int heads = draft ? q / 128 : 0;
        qwen::dflash2_qk_rope_ring_kernel<<<dim3(heads + kv / 128, rows), 64>>>(
            input, out, draft ? qn : nullptr, kn, kr, vr, draft ? 0 : start,
            draft ? pos : nullptr, heads, kv / 128, cap, 1.0f, 0.0f);
        if (draft) expect_bits("RoPE query", out, query);
        expect_bits("RoPE key ring", kr, keys);
        expect_bits("value ring", vr, values);
        cudaFree(input); cudaFree(out); cudaFree(kr); cudaFree(vr);
    }
    cudaFree(pos); cudaFree(qn); cudaFree(kn);
}

void test_verify_penalties() {
    constexpr int vocab = 248320, rows = 8;
    const std::vector<int32_t> tokens{3, vocab-1, 3, 0, 100, 101, 0, 42};
    std::vector<BF> base(rows * vocab);
    for (int i = 0; i < rows * vocab; ++i) base[i] = __float2bfloat16(float(i % 5 - 2));
    qwen::DFlash2Drafter unloaded;
    auto* ids = upload(tokens);
    for (int count : {0, 1, 255, 256, 257, 8192, 65535}) {
        std::vector<int32_t> seen(count);
        for (int i = 0; i < count; ++i) seen[i] = 100 + i;
        if (count) seen.back() = vocab - 1;
        auto* prefix = count ? upload(seen) : nullptr;
        auto* logits = upload(base);
        unloaded.penalize_verify(logits, ids, rows, prefix, count, 2.0f, 0.75f, nullptr);
        // Only new tokens through this row are penalized. Always reading the
        // original score applies the penalty exactly once even on duplicates.
        auto expected = base;
        for (int row = 0; row < rows; ++row) {
            for (int j = 0; j <= row; ++j) {
                if (std::find(seen.begin(), seen.end(), tokens[j]) != seen.end()) continue;
                int idx = row * vocab + tokens[j];
                float v = __bfloat162float(base[idx]);
                expected[idx] = __float2bfloat16((v > 0 ? v / 2 : v * 2) - 0.75f);
            }
        }
        expect_bits("verify penalties", logits, expected);
        cudaFree(logits); cudaFree(prefix);
    }
    cudaFree(ids);
}

void test_attention(int position, bool causal) {
    constexpr int block_size = 8, window = 16, capacity = 32;
    std::vector<__nv_bfloat16> query(block_size * 128, __float2bfloat16(0));
    std::vector<__nv_bfloat16> keys(capacity * 128, __float2bfloat16(0));
    std::vector<__nv_bfloat16> values(capacity * 128, __float2bfloat16(-100));
    for (int token = std::max(0, position - window + 1); token < position + block_size; ++token)
        for (int channel = 0; channel < 128; ++channel)
            values[(token % capacity) * 128 + channel] = __float2bfloat16(float(token));
    auto* device_query = upload(query);
    auto* device_keys = upload(keys);
    auto* device_values = upload(values);
    auto* output = upload(query);
    qwen::dflash2_gqa_window_attn_kernel<<<dim3(1, block_size), 128>>>(
        device_query, device_keys, device_values, output, block_size, position, nullptr,
        window, capacity, 1, 1, causal);
    assert(cudaMemcpy(query.data(), output, query.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess);
    for (int row = 0; row < block_size; ++row) {
        int lower = std::max(0, position + row - window + 1);
        int upper = causal ? position + row : position + block_size - 1;
        float expected = __bfloat162float(__float2bfloat16((lower + upper) * 0.5f));
        for (int channel = 0; channel < 128; ++channel)
            assert(__bfloat162float(query[row * 128 + channel]) == expected);
    }
    cudaFree(device_query);
    cudaFree(device_keys);
    cudaFree(device_values);
    cudaFree(output);
}

void test_rejection() {
    constexpr int vocab = 248320;
    std::vector<float> target(3 * vocab, 0.0f);
    target[3] = 0.6f;
    target[4] = 0.4f;
    target[vocab + 3] = 0.2f;
    target[vocab + 4] = 0.8f;
    target[2 * vocab + 5] = 1.0f;
    std::vector<int32_t> candidates(32, -1);
    std::vector<float> probabilities(32, 0.0f);
    for (int row = 0; row < 2; ++row) {
        candidates[row * 16] = 3;
        candidates[row * 16 + 1] = 4;
        probabilities[row * 16] = 0.8f;
        probabilities[row * 16 + 1] = 0.2f;
    }
    auto* device_target = upload(target);
    auto* device_candidates = upload(candidates);
    auto* device_probabilities = upload(probabilities);
    auto* drafts = upload(std::vector<int32_t>{3, 3});
    auto* uniforms = upload(std::vector<float>{0.5f, 0.5f});
    auto* accepted = upload(std::vector<int32_t>{-1});
    auto* residual = upload(std::vector<float>(vocab));
    qwen::dflash_accept_kernel<<<1, 1>>>(device_target, drafts, device_candidates,
        device_probabilities, uniforms, 2, accepted);
    qwen::dflash_residual_kernel<<<970, 256>>>(device_target, device_candidates,
        device_probabilities, accepted, 2, residual);
    int32_t count = -1;
    assert(cudaMemcpy(&count, accepted, 4, cudaMemcpyDeviceToHost) == cudaSuccess);
    assert(count == 1);
    std::vector<float> result(vocab);
    assert(cudaMemcpy(result.data(), residual, vocab * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
    for (int token = 0; token < vocab; ++token)
        assert(std::abs(result[token] - (token == 4 ? 0.6f : 0.0f)) < 1e-6f);
    std::vector<float> all_accept{0.0f, 0.0f};
    cudaMemcpy(uniforms, all_accept.data(), 8, cudaMemcpyHostToDevice);
    qwen::dflash_accept_kernel<<<1, 1>>>(device_target, drafts, device_candidates,
        device_probabilities, uniforms, 2, accepted);
    qwen::dflash_residual_kernel<<<970, 256>>>(device_target, device_candidates,
        device_probabilities, accepted, 2, residual);
    assert(cudaMemcpy(&count, accepted, 4, cudaMemcpyDeviceToHost) == cudaSuccess);
    assert(count == 2);
    assert(cudaMemcpy(result.data(), residual, vocab * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
    for (int token = 0; token < vocab; ++token) assert(result[token] == (token == 5 ? 1.0f : 0.0f));
    cudaFree(device_target);
    cudaFree(device_candidates);
    cudaFree(device_probabilities);
    cudaFree(drafts);
    cudaFree(uniforms);
    cudaFree(accepted);
    cudaFree(residual);
}

bool test_accept_boundary() {
    // A rounded binary32 product ties the target on row 0. The exact product
    // is smaller. Row 1 is an actual tie and must be rejected.
    constexpr int vocab = 248320;
    std::vector<float> target(2 * vocab), probabilities(32);
    std::vector<int32_t> candidates(32, -1);
    for (int row = 0; row < 2; ++row) {
        target[row * vocab] = row == 0 ? 0.075f : 0.375f;
        target[row * vocab + 1] = 1.0f - target[row * vocab];
        candidates[row * 16] = 0;
        candidates[row * 16 + 1] = 1;
        probabilities[row * 16] = 0.75f;
        probabilities[row * 16 + 1] = 0.25f;
    }
    auto* p = upload(target);
    auto* ids = upload(candidates);
    auto* q = upload(probabilities);
    auto* drafts = upload(std::vector<int32_t>{0, 0});
    auto* draws = upload(std::vector<float>{0.1f, 0.5f});
    auto* accepted = upload(std::vector<int32_t>{-1});
    qwen::dflash_accept_kernel<<<1, 1>>>(p, drafts, ids, q, draws, 2, accepted);
    int32_t count = -1;
    assert(cudaMemcpy(&count, accepted, sizeof(count), cudaMemcpyDeviceToHost) == cudaSuccess);
    cudaFree(p); cudaFree(ids); cudaFree(q); cudaFree(drafts); cudaFree(draws); cudaFree(accepted);
    if (count != 1) std::fprintf(stderr, "DFlash acceptance boundary: got %d, expected 1\n", count);
    return count == 1;
}

void test_selector_projection() {
    constexpr int K = qwen::ModelConfig::HIDDEN_SIZE, N = qwen::DFlash2Config::selector_rank;
    constexpr int rows = 7;
    std::mt19937 rng(637);
    std::vector<BF> x(rows * K), w(N * K), expected((rows + 1) * N);
    // Mixed exponents make regrouping the dot products observable.
    for (auto* v : {&x, &w}) {
        for (auto& a : *v) {
            a = __float2bfloat16(std::ldexp(float(int(rng() % 511) - 255), int(rng() % 16) - 16));
        }
    }
    BF *dx = upload(x), *dw = upload(w);
    for (int m = 0; m < rows; ++m) {
        for (int n = 0; n < N; ++n) {
            float lanes[32] = {};
            for (int k = 0; k < K; k += 8) {
                float group = 0;
                for (int i = 0; i < 8; ++i)
                    group += __bfloat162float(x[m*K+k+i]) * __bfloat162float(w[n*K+k+i]);
                lanes[(k/8) & 31] += group;
            }
            for (int d = 16; d; d /= 2)
                for (int i = 0; i < d; ++i) lanes[i] += lanes[i+d];
            expected[m*N+n] = __float2bfloat16(lanes[0]);
        }
    }
    std::vector<BF> guarded(expected.size(), __float2bfloat16(-123.0f));
    BF* dy = upload(guarded);
    for (int m = 1; m <= rows; ++m) {
        qwen::selector_projection_kernel<<<dim3(N/8, m), 256>>>(dx, dw, dy);
        std::copy_n(expected.data(), m*N, guarded.data());
        expect_bits("selector projection and tail", dy, guarded);
    }
    cudaFree(dx); cudaFree(dw); cudaFree(dy);
    std::puts("DFlash2 selector projection 1..7 rows vs CPU and guards EXACT");
}

bool test_selector() {
    constexpr int rows = 7, vocab = 248320, k = 16, rank = 256;
    std::vector<__nv_bfloat16> logits(rows * vocab, __float2bfloat16(-INFINITY));
    // Twelve equal masses accumulate to 0.99999988f. The last four underflow.
    for (int i = 0; i < k; ++i) logits[i] = __float2bfloat16(i < 12 ? 0.0f : -1000.0f);
    logits[vocab] = logits[vocab + 1] = __float2bfloat16(0);  // exact CDF boundary
    logits[2 * vocab] = __float2bfloat16(NAN);
    logits[2 * vocab + 1] = logits[2 * vocab + 2] = __float2bfloat16(INFINITY);
    // Row 3 has no usable logit. Row 4 must preserve q(0) despite padding.
    logits[4 * vocab] = __float2bfloat16(1);
    logits[5 * vocab + 8] = __float2bfloat16(-2e30f);
    logits[6 * vocab] = __float2bfloat16(1);
    logits[6 * vocab + 1] = __float2bfloat16(0);
    std::vector<__nv_bfloat16> hidden(rows * rank, __float2bfloat16(0));
    std::vector<__nv_bfloat16> succ(k * rank, __float2bfloat16(0));
    hidden[6 * rank] = __float2bfloat16(1);
    succ[0] = __float2bfloat16(-2000);  // leading zero mass with a zero draw
    auto* head = upload(logits);
    auto* tmp_ids = upload(std::vector<int32_t>(rows * qwen::TOPK_BLOCKS * k));
    auto* tmp_vals = upload(std::vector<float>(rows * qwen::TOPK_BLOCKS * k));
    auto* ids = upload(std::vector<int32_t>(rows * k));
    auto* vals = upload(std::vector<float>(rows * k));
    auto* selh = upload(hidden);
    auto* pred_cb = upload(std::vector<__nv_bfloat16>(k * rank, __float2bfloat16(1)));
    auto* succ_cb = upload(succ);
    auto* anchor = upload(std::vector<int32_t>{0});
    auto* drafts = upload(std::vector<int32_t>(rows));
    auto* temp = upload(std::vector<float>{1, 0});
    auto* draws = upload(std::vector<float>{0x1.fffffep-1f, 0.5f, 0.75f, 0.75f, 0.5f, 0.5f, 0});
    auto* probs = upload(std::vector<float>(rows * k));
    qwen::dflash2_topk16_stage1_kernel<<<dim3(qwen::TOPK_BLOCKS, rows), 256>>>(head, tmp_ids, tmp_vals, vocab);
    qwen::dflash2_topk16_stage2_kernel<<<rows, 256>>>(tmp_ids, tmp_vals, ids, vals);
    bool ok = true;
    constexpr int expected[2][rows] = {{11, 0, 2, 0, 0, 8, 1}, {0, 0, 1, 0, 0, 8, 1}};
    for (int greedy = 0; greedy <= 1; ++greedy) {
        qwen::dflash2_candidate_path_kernel<<<1, 256>>>(ids, vals, selh, pred_cb, succ_cb,
            anchor, rows, k, rank, drafts, temp + greedy, draws, probs);
        int32_t got[rows];
        assert(cudaMemcpy(got, drafts, sizeof(got), cudaMemcpyDeviceToHost) == cudaSuccess);
        for (int r = 0; r < rows; ++r) {
            if (got[r] == expected[greedy][r]) continue;
            std::fprintf(stderr, "DFlash greedy=%d row=%d: got %d, expected %d\n",
                         greedy, r, got[r], expected[greedy][r]);
            ok = false;
        }
    }
    int32_t candidates[rows * k];
    float q[rows * k];
    assert(cudaMemcpy(candidates, ids, sizeof(candidates), cudaMemcpyDeviceToHost) == cudaSuccess);
    assert(cudaMemcpy(q, probs, sizeof(q), cudaMemcpyDeviceToHost) == cudaSuccess);
    for (int r = 0; r < rows; ++r) {
        float sum = 0, selected = 0;
        for (int i = r * k; i < (r + 1) * k; ++i) {
            sum += q[i];
            if (candidates[i] == expected[0][r]) selected = q[i];  // same lookup as rejection
        }
        if (std::abs(sum - 1.0f) < 1e-6f && selected > 0.0f) continue;
        std::fprintf(stderr, "DFlash row=%d: sum=%g q(selected)=%g\n", r, sum, selected);
        ok = false;
    }
    cudaFree(head); cudaFree(tmp_ids); cudaFree(tmp_vals); cudaFree(ids); cudaFree(vals);
    cudaFree(selh); cudaFree(pred_cb); cudaFree(succ_cb); cudaFree(anchor); cudaFree(drafts);
    cudaFree(temp); cudaFree(draws); cudaFree(probs);
    return ok;
}

int main() {
    test_kv_projection(5120); // DFlash2 hidden size
    test_kv_projection(4096);
    test_rope_ring();
    test_verify_penalties();
    test_selector_projection();
    std::puts("DFlash2 KV projection, RoPE rings and verifier penalties EXACT");
    for (int position : {0, 10, 40}) {
        test_attention(position, false);
        test_attention(position, true);
    }
    test_rejection();
    bool ok = test_accept_boundary();
    if (!test_selector() || !ok) return 1;
    std::puts("DFlash2 bidirectional/window/ring-wrap, selector and rejection tests PASS");
}

