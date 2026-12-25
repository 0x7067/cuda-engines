#pragma once

#include "model.hpp"
#include "tokenizer.hpp"
#include "vision.hpp"

#include <string>
#include <vector>

namespace qwen4 {

struct ServerConfig {
    std::string host = "0.0.0.0";
    int port = 8080;
    int max_inflight = 64;
    std::string model_name = "Qwen4-35B-A3B";
    std::string default_effort = "high";
    int default_mtp_steps = 1;
    int dflash2_drafts = 5;
    bool spec_suffix = false;
    bool reuse_prefix = false;
    int prefix_cache_slots = 16;
    size_t prefix_cache_max_mb = 2048;
    int default_reasoning_budget = 0;  // 0 = unlimited; >0 closes </think> after N thinking tokens
};

// Blocking OpenAI-compatible HTTP/1.1 + SSE server:
//   GET  /health
//   GET  /v1/models
//   POST /v1/chat/completions (streaming SSE + non-streaming, tools, reasoning_effort, vision)
bool run_http_server(Qwen4Model& model, const Tokenizer& tokenizer,
                     const VisionEncoder* vision, const ServerConfig& cfg,
                     const std::vector<Qwen4Model*>& extra_workers);

inline bool run_http_server(Qwen4Model& model, const Tokenizer& tokenizer,
                            const VisionEncoder* vision, const ServerConfig& cfg, Qwen4Model* second) {
    std::vector<Qwen4Model*> extras;
    if (second) extras.push_back(second);
    return run_http_server(model, tokenizer, vision, cfg, extras);
}

}  // namespace qwen4
