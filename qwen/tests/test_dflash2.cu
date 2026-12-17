#include "../src/dflash2.cu"
#include <cassert>

template<class Value>
Value* upload(const std::vector<Value>& values) {
    Value* device = nullptr;
    assert(cudaMalloc(&device, values.size() * sizeof(Value)) == cudaSuccess);
    assert(cudaMemcpy(device, values.data(), values.size() * sizeof(Value), cudaMemcpyHostToDevice) == cudaSuccess);
    return device;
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
    for (int position : {0, 10, 40}) {
        test_attention(position, false);
        test_attention(position, true);
    }
    test_rejection();
    bool ok = test_accept_boundary();
    if (!test_selector() || !ok) return 1;
    std::puts("DFlash2 bidirectional/window/ring-wrap, selector and rejection tests PASS");
}

