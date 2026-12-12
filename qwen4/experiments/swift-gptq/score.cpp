// Offline teacher forcing. Override only this process's device allocations.
#include "model.hpp"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace fs = std::filesystem;
using namespace qwen4;

static void upload(std::ifstream& in, const void* device, size_t bytes) {
    std::vector<char> data(bytes);
    in.read(data.data(), bytes);
    if (!in || cudaMemcpy(const_cast<void*>(device), data.data(), bytes,
                          cudaMemcpyHostToDevice) != cudaSuccess)
        throw std::runtime_error("Failed to apply expert weights");
}

int main(int argc, char** argv) try {
    if (argc != 3 && !(argc == 4 && std::string(argv[3]) == "--routed"))
        throw std::runtime_error("Usage: score QBin EVAL_DIR [--routed]");
    const fs::path root(argv[2]);
    constexpr int length = 128;
    std::vector<int32_t> ids(length);
    std::ifstream tokens(root / "tokens.i32", std::ios::binary);
    tokens.read(reinterpret_cast<char*>(ids.data()), length * sizeof(int32_t));
    if (!tokens || tokens.peek() != EOF) throw std::runtime_error("Invalid token file");
    for (auto id : ids)
        if (id < 0 || id >= ModelConfig::VOCAB_SIZE) throw std::runtime_error("Invalid token");
    ModelWeights weights;
    if (!weights.load_from_qbin(argv[1], false)) return 1;
    Qwen4Model model;
    if (!model.init(weights, 512, 128, KvCacheMode::WHT4, true)) return 1;
    auto score = [&](const char* file) {
        model.reset_state();
        std::ofstream output(root / file, std::ios::binary);
        std::vector<float> logits;
        for (int i = 0; i < length - 1; ++i) {
            model.forward_tokens(&ids[i], 1, &logits);
            if (logits.size() != ModelConfig::VOCAB_SIZE || cudaGetLastError() != cudaSuccess)
                throw std::runtime_error("Invalid logits");
            output.write(reinterpret_cast<char*>(logits.data()), logits.size() * sizeof(float));
        }
        output.close();
        if (!output) throw std::runtime_error("Logit write failed");
    };
    score("rtn.f32");
    std::ifstream in(root / "shared.w4", std::ios::binary);
    for (const auto& layer : weights.layers) {
        for (auto proj : {layer.moe.shared_gate_proj, layer.moe.shared_up_proj, layer.moe.shared_down_proj}) {
            size_t count = size_t(proj.N) * proj.K;
            if (count != 512 * 2048) throw std::runtime_error("Unexpected shared projection");
            upload(in, proj.packed, count / 2);
            upload(in, proj.scale, count / 128 * sizeof(uint16_t));
        }
    }
    if (in.peek() != EOF) throw std::runtime_error("Trailing weight data");
    score("gptq.f32");
    if (argc == 4) {
        constexpr size_t count = size_t(ModelConfig::NUM_EXPERTS) * 2 *
                                 ModelConfig::MOE_INTERM_SIZE * ModelConfig::HIDDEN_SIZE;
        for (int i = 0; i < ModelConfig::NUM_LAYERS; ++i) {
            const auto& moe = weights.layers.at(i).moe;
            std::ifstream file(root / ("routed-" + std::to_string(i) + ".w4"), std::ios::binary);
            upload(file, moe.experts_gate_up_packed, count / 2);
            upload(file, moe.experts_gate_up_scale, count / 128 * sizeof(uint16_t));
            if (file.peek() != EOF) throw std::runtime_error("Trailing routed data");
        }
        score("combined.f32");
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
