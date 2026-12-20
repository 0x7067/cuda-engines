#pragma once
#include "glimmer/weights/weights.hpp"
#include <future>

namespace resident {
// The four target shards and the single assistant shard are independent.
// Neither model reaches CUDA until both constructors finish validation.
struct Models {
    glimmer::Weights target, assistant;
    static Models load(const std::string& root) {
        auto assistant = std::async(std::launch::async, [&root] {
            return glimmer::Weights(root + "/packed-int4-assistant", true);
        });
        return {glimmer::Weights(root + "/packed-int4", false), assistant.get()};
    }
};
}
