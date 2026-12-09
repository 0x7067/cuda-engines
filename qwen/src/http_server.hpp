#pragma once

#include "model.hpp"

#include <string>

namespace qwen {

struct ServerConfig {
    std::string host = "127.0.0.1";
    int vision_max_pixels = VisionConfig::DEFAULT_MAX_PIXELS;
    int port = 8000;
    int default_mtp_steps = 4;
    bool default_spec_suffix = false;
    int default_reasoning_budget = -1;
    // Negative sentinels mean "use official Qwen3.8 mode-aware defaults":
    //   Thinking:     temp=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0
    //   Non-thinking: temp=0.7, top_p=0.80, top_k=20, min_p=0.0, presence_penalty=1.5
    float default_temp = -1.0f;
    float default_top_p = -1.0f;
    int default_top_k = -1;
    float default_min_p = -1.0f;
    float default_presence_penalty = -1.0f;
    int default_max_tokens = 32768;
    bool default_think = false;
    std::string served_model_name = "qwen3.8-pi";
    std::string api_key;
};

int run_http_server(QwenEngine& engine, const ServerConfig& cfg);

}  // namespace qwen
