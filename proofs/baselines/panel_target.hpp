// Shared eager, forced-input observer for isolated and unmodified historical builds.
#pragma once
#include "model.hpp"
#include "kernels.cuh"
#include "../../common/test_verifier.hpp"
#include <bit>
#include <chrono>
#include <iostream>
#include <string>
#include <type_traits>

namespace {
using namespace verifier_test;
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

void checked(cudaError_t err) {
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
}

struct Target {
#ifdef PANEL_QWEN
    qwen::QwenEngine model;
    static constexpr int vocab = qwen::ModelConfig::VOCAB_SIZE;
    static constexpr const char* mode = "bf16";
    template<class Engine>
    static bool load_qbin(Engine& engine, const std::string& path) {
        if constexpr (requires { engine.kv_type(); }) {
            using KV = decltype(engine.kv_type());
            return engine.init_from_qbin(path, 4096, false, false, KV::BF16);
        } else {
            // 8ac3c87 only supports BF16. Reject a new optional argument here.
            using Legacy = bool (Engine::*)(const std::string&, int, bool, bool);
            static_assert(std::is_same_v<decltype(&Engine::init_from_qbin), Legacy>);
            return engine.init_from_qbin(path, 4096, false, false);
        }
    }
    void load(const char* path, const char*) {
#ifdef ORIGINAL_LAYOUT
        // 0a349f0 also predates configurable KV.
        using Legacy = bool (qwen::QwenEngine::*)(const std::string&, int, bool, bool);
        static_assert(std::is_same_v<decltype(&qwen::QwenEngine::init_from_safetensors), Legacy>);
        require(model.init_from_safetensors(path, 4096, false, false), "Source load failed");
#else
        require(load_qbin(model, path), "QBIN load failed");
#endif
    }
    void reset(int) { model.reset_state(); }
    void step(const int32_t* ids, int n, int pos) {
        require(model.cur_pos() == pos, "Wrong sequence length");
        model.forward_tokens(ids, n, true);
    }
    int pick() {
        qwen::launch_argmax_bf16(model.d_logits_, 1, vocab, model.d_argmax_out_,
                                  model.d_argmax_vals_, model.d_argmax_idxs_, model.stream_);
        return read(model.d_argmax_out_);
    }
    void scores(std::vector<float>& out) {
        Row raw(vocab);
        checked(cudaMemcpyAsync(raw.data(), model.d_logits_, raw.size()*sizeof(uint16_t),
                                cudaMemcpyDeviceToHost, model.stream_));
        checked(cudaStreamSynchronize(model.stream_));
        for (int i = 0; i < vocab; ++i)
            out[i] = std::bit_cast<float>(static_cast<uint32_t>(raw[i]) << 16);
    }
#else
    inkling::InklingModel model;
    static constexpr int vocab = inkling::InklingConfig::UNPADDED_VOCAB_SIZE;
#ifdef ORIGINAL_LAYOUT
    static constexpr const char* mode = "fp8";
#else
    static constexpr const char* mode = "wht4-swa-bf16";
#endif
    void load(const char* path, const char* tokenizer) {
        require(model.init(path, tokenizer, 4096, false, 4096, 0), "IBIN load failed");
    }
    void reset(int n) {
        model.reset_sequence();
        require(model.ensure_pages_for_len(n), "Page allocation failed");
    }
    // The observer is also compiled against archived engines that only
    // distinguished the final row (false) from every row (true).
    template<class Engine>
    static void last_row(Engine& engine, const int32_t* ids, int n, int pos) {
        if constexpr (requires { Engine::Logits::Last; })
            engine.forward_target(ids, n, pos, Engine::Logits::Last);
        else
            engine.forward_target(ids, n, pos, false);
    }
    void step(const int32_t* ids, int n, int pos) {
        last_row(model, ids, n, pos);
    }
    int pick() {
        inkling::launch_argmax_f32(model.ws_logits_, model.d_argmax_, 1, vocab,
                                   inkling::InklingConfig::VOCAB_SIZE, model.stream_);
        return read(model.d_argmax_);
    }
    void scores(std::vector<float>& out) {
        checked(cudaMemcpyAsync(out.data(), model.ws_logits_, out.size()*sizeof(float),
                                cudaMemcpyDeviceToHost, model.stream_));
        checked(cudaStreamSynchronize(model.stream_));
    }
#endif
    int read(const int32_t* device) {
        int32_t token = -1;
        checked(cudaGetLastError());
        checked(cudaMemcpyAsync(&token, device, sizeof(token), cudaMemcpyDeviceToHost, model.stream_));
        checked(cudaStreamSynchronize(model.stream_));
        require(token >= 0 && token < vocab, "Invalid winner");
        return token;
    }
};

int64_t elapsed(Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
}

}  // namespace
