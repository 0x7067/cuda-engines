#pragma once
#include "weights.hpp"
#include <cuda_runtime.h>
#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace qwen4 {
// The model owns the original pack. Keep this overlay alive for both workers.
class SwiftDenseOverlay {
    static void check(bool ok, const char* what) {
        if (!ok) throw std::runtime_error(what);
    }
    std::vector<void*> memory;
public:
    SwiftDenseOverlay() = default;
    SwiftDenseOverlay(const SwiftDenseOverlay&) = delete;
    SwiftDenseOverlay& operator=(const SwiftDenseOverlay&) = delete;
    std::vector<LayerWeights> layers;
    ~SwiftDenseOverlay() { for (auto ptr : memory) cudaFree(ptr); }

    void load(const std::filesystem::path& path, const std::vector<LayerWeights>& original) {
        layers = original;
        std::ifstream file(path, std::ios::binary);
        char magic[8];
        file.read(magic, 8);
        check(file && std::string(magic, 8) == "SWIFTW8\x01", "Invalid dense overlay");
        auto upload = [&](size_t size) {
            std::vector<char> bytes(size);
            file.read(bytes.data(), size);
            check(bool(file), "Incomplete dense weight");
            void* ptr = nullptr;
            check(cudaMalloc(&ptr, size) == cudaSuccess, "Insufficient overlay memory");
            memory.push_back(ptr);
            check(cudaMemcpy(ptr, bytes.data(), size, cudaMemcpyHostToDevice) == cudaSuccess, "Upload failed");
            return ptr;
        };
        auto read = [&](QuantLinear& q) {
            uint32_t count;
            file.read(reinterpret_cast<char*>(&count), sizeof(count));
            check(file && count == uint32_t(q.N * q.K), "Wrong projection shape");
            q.packed = static_cast<uint32_t*>(upload(count));
            q.scale = static_cast<uint16_t*>(upload(count / 128 * 2));
        };
        for (auto& l : layers) {
            if (l.is_full) {
                read(l.full.q_proj); read(l.full.k_proj); read(l.full.v_proj); read(l.full.o_proj);
            } else {
                read(l.lin.in_proj_qkv); read(l.lin.in_proj_z); read(l.lin.out_proj);
            }
            l.shared_w8 = l.attention_w8 = true;
            l.moe.shared_gate_proj.N *= 2;
            read(l.moe.shared_gate_proj);
            read(l.moe.shared_down_proj);
        }
        check(file.peek() == EOF, "Unexpected data after weights");
    }
};

} // namespace qwen4
