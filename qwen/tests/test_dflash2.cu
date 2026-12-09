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

int main() {
    for (int position : {0, 10, 40}) {
        test_attention(position, false);
        test_attention(position, true);
    }
    test_rejection();
    std::puts("DFlash2 bidirectional/window/ring-wrap and rejection tests PASS");
}

