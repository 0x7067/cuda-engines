#include "safetensors.hpp"

#include <cassert>
#include <iostream>

int main(int argc, char** argv) {
    std::string dir = (argc > 1)
        ? argv[1]
        : "/data/development/llama-serving/inkling-2-mini/vllm-ed40e7da625f594fc9c4990f5f66be24873c22d7";

    inkling::SafetensorsLoader loader;
    if (!loader.open_model_dir(dir, false)) {
        std::cerr << "Failed opening model dir: " << dir << "\n";
        return 1;
    }
    assert(loader.open_single_file(dir + "/mtp.safetensors", "mtp."));

    assert(loader.find("model.llm.embed.weight") != nullptr);
    assert(loader.find("model.llm.layers.0.mlp.experts.w13_weight")->dtype == inkling::DType::U8);
    assert(loader.find("model.llm.layers.0.mlp.experts.w13_weight_scale")->dtype == inkling::DType::F8_E4M3);
    assert(loader.find("model.llm.layers.20.mlp.experts.w13_weight")->dtype == inkling::DType::F8_E4M3);
    assert(loader.find("model.llm.layers.20.mlp.experts.w13_weight_scale")->dtype == inkling::DType::U8);
    assert(loader.find("mtp.markov_head.markov_w1.weight") != nullptr);

    std::cout << "test_loader PASS (" << loader.num_tensors() << " total tensors)\n";
    return 0;
}
