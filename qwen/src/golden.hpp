#pragma once

#include <cmath>
#include <cstdint>
#include <span>
#include <utility>

namespace qwen {

// The vLLM fixtures store a rounded log probability. Greedy token IDs
// are exact, log probabilities have an absolute tolerance in nats.
inline bool matches_golden_top1(std::span<const std::pair<int32_t, float>> top,
                                int32_t id, float logprob) {
    return !top.empty() && top.front().first == id && std::isfinite(top.front().second) &&
           std::fabs(top.front().second - logprob) <= 0.25f;
}

}  // namespace qwen
