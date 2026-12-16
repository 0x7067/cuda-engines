#pragma once

#include "model.hpp"
#include "../../common/test_verifier.hpp"

#include <algorithm>
#include <memory>

namespace qwen {

// The same incremental kernel is used with no DFlash model loaded.
// Exercise all eight hypothetical prefixes, even rows a real draft
// would rarely reach. Check future IDs, duplicates and already-seen IDs.
inline void verify_penalty_rows() {
    using verifier_test::require;
    constexpr int V = ModelConfig::VOCAB_SIZE;
    constexpr int T = 8;
    constexpr int32_t ids[] = {1, 4, 2, 2, 1, 4, 3, 2, 5, V - 1};
    constexpr int prefix = 2;
    std::vector<__nv_bfloat16> host(size_t(T) * V);
    for (size_t i = 0; i < host.size(); ++i)
        host[i] = __float2bfloat16(i % 2 ? -8.0f : 8.0f);
    const size_t bytes = host.size() * sizeof(host[0]);
    void* buffer = nullptr;
    require(cudaMalloc(&buffer, bytes + sizeof(ids)) == cudaSuccess, "Penalty test allocation");
    std::unique_ptr<void, decltype(&cudaFree)> cleanup(buffer, &cudaFree);
    auto* logits = static_cast<__nv_bfloat16*>(buffer);
    auto* seen = reinterpret_cast<int32_t*>(logits + host.size());
    require(cudaMemcpy(logits, host.data(), bytes, cudaMemcpyHostToDevice) == cudaSuccess &&
            cudaMemcpy(seen, ids, sizeof(ids), cudaMemcpyHostToDevice) == cudaSuccess,
            "Penalty test upload");
    launch_apply_penalties_bf16(logits, T, V, seen, prefix, 2.0f, 1.0f, nullptr);
    DFlash2Drafter unloaded;
    unloaded.penalize_verify(logits, seen + prefix, T, seen, prefix, 2.0f, 1.0f, nullptr);
    require(cudaMemcpy(host.data(), logits, bytes, cudaMemcpyDeviceToHost) == cudaSuccess,
            "Penalty test download");
    for (int j = 0; j < T; ++j) {
        const auto* end = ids + prefix + j + 1;
        for (int k = 0; k < V; ++k) {
            const bool penalized = std::find(ids, end, k) != end;
            const float expected = k % 2 ? (penalized ? -17.0f : -8.0f)
                                         : (penalized ? 3.0f : 8.0f);
            if (__bfloat162float(host[size_t(j) * V + k]) != expected)
                throw std::runtime_error("Incorrect penalty prefix at row " + std::to_string(j));
        }
    }
    std::puts("Eight causal penalty rows EXACT");
}

inline void verify_penalty_history(QwenEngine& m, const std::vector<verifier_test::Tokens>& rows) {
    using verifier_test::Tokens;
    using verifier_test::require;
    verify_penalty_rows();
    require(!rows.empty() && rows.front().size() >= 64 && m.weights().mtp.loaded && !m.has_dflash2(),
            "Need a 64-token prompt and an MTP-only engine");
    for (bool suffix : {false, true}) {
        Tokens prompt(rows.front().begin(), rows.front().begin() + 64);
        if (suffix) prompt.assign(64, 198);
        GenParams p;
        p.temperature = 0.8f;
        p.top_k = 1;
        p.stop_on_eos = false;
        p.enable_prefix_cache = false;
        p.max_tokens = 2;
        // Force a fresh pending ID for MTP and a repeated 5-gram for suffix.
        p.presence_penalty = suffix ? -64.0f : 64.0f;
        p.repetition_penalty = 1.25f;
        Tokens expected, actual;
        m.generate(prompt, p, expected);
        const auto serial = m.last_logits();
        require(expected.size() == 2 &&
                (std::find(prompt.begin(), prompt.end(), expected[0]) != prompt.end()) == suffix,
                "Penalty fixture did not exercise the intended anchor");
        p.mtp_steps = suffix ? 0 : 5;
        p.spec_suffix = suffix;
        auto stats = m.generate(prompt, p, actual);
        require(suffix ? stats.spec_suffix_accepted > 0 : stats.draft_proposed == 5,
                "Penalty fixture missed the requested verifier");
        // With two outputs, row zero in either path is the prediction
        // after consuming the first token. A missing penalty may leave
        // top-1 unchanged, so compare the entire penalized row as well.
        const auto verified = m.last_logits();
        require(serial[expected[0]] == verified[expected[0]], "Wrong pending-token penalty");
        require(actual == expected && verified == serial, "Penalized verification differs from serial");
        std::printf("Sampled %s penalties and full target row EXACT\n", suffix ? "suffix" : "MTP");
    }
}

} // namespace qwen
