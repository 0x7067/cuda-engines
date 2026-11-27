#pragma once

#include "model.hpp"

#include <string>

namespace inkling {

struct ServerConfig {
    std::string host = "127.0.0.1";
    int port = 5804;
    std::string model_name = "inkling-2-mini-unbound";
    int default_reasoning_budget = 4096;
};

int run_http_server(InklingModel& model, const ServerConfig& cfg);

}  // namespace inkling
