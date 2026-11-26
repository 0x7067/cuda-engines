#pragma once

#include "model.hpp"

#include <string>

namespace qwen {

int run_http_server(QwenEngine& engine, const std::string& host, int port,
                    int default_mtp_steps);

}  // namespace qwen
