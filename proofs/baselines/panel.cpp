// Replay the same fixed forced panel against older Qwen and Inkling builds.
// Only this observer TU uses -fno-access-control to read private score buffers.
// The model, kernels and loader compile unmodified. No serving or tokenization.
#include "model.hpp"
#include "kernels.cuh"
#include "../../common/test_verifier.hpp"
#include <bit>
#include <chrono>
#include <iostream>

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
    void load(const char* path, const char*) {
#ifdef ORIGINAL_LAYOUT
        require(model.init_from_safetensors(path, 4096, false, false), "Source load failed");
#else
        require(model.init_from_qbin(path, 4096, false, false), "QBIN load failed");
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
    void step(const int32_t* ids, int n, int pos) {
        model.forward_target(ids, n, pos, false);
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

void observe(Target& target, const std::vector<Tokens>& panel, const fs::path& file,
             bool archive, bool prefixes) {
    Tokens reference;
    // By default, fail on the first mismatch. A historical build may be
    // nonrepeatable. Keep every different sequence in the archival record.
    auto report = [&](const Tokens& observed) {
        if (observed != reference) {
            require(archive, "Changed prediction on repeat");
            std::cout << " CHANGED";
            for (int id : observed) std::cout << ' ' << id;
        }
        std::cout << std::endl;
    };
    for (int run = 0; run <= 5; ++run) {
        Tokens choices;
        choices.reserve(132);
        int64_t pp = 0, td = 0;
        int prefix = 0;
        for (const auto& ids : panel) {
            const int n = int(ids.size()) - 33;
            prefix += n;
            target.reset(int(ids.size()));
            checked(cudaDeviceSynchronize());
            auto start = Clock::now();
            target.step(ids.data(), n, 0);
            choices.push_back(target.pick());
            pp += elapsed(start);
            start = Clock::now();
            for (int i = n; i < n + 32; ++i) {
                target.step(&ids[i], 1, i);
                choices.push_back(target.pick());
            }
            td += elapsed(start);
        }
        if (run == 0) {
            reference = choices;
            std::cout << "panel " << target.mode << ' ' << prefix << " 128";
            for (int id : reference) std::cout << ' ' << id;
            std::cout << std::endl;
        } else {
            std::cout << "repeat " << run << " prefill_ns " << pp
                      << " decode_ns " << td;
            if (choices == reference) std::cout << " EXACT";
            report(choices);
        }
    }
    std::ofstream out(file, std::ios::binary);
    std::vector<float> row(target.vocab);
    std::ofstream pre;
    if (prefixes) {
        auto prefix_file = fs::path(file).replace_extension(".prefix");
        require(!fs::exists(prefix_file), "Refusing to overwrite prefix scores");
        pre.open(prefix_file, std::ios::binary);
    }
    auto save = [&](std::ofstream& stream) {
        target.scores(row);
        require(std::all_of(row.begin(), row.end(), [](float x){ return std::isfinite(x); }),
                "Nonfinite scores");
        stream.write(reinterpret_cast<const char*>(row.data()), row.size()*sizeof(float));
    };
    Tokens observed;
    for (const auto& ids : panel) {
        const int n = int(ids.size()) - 33;
        target.reset(int(ids.size()));
        target.step(ids.data(), n, 0);
        observed.push_back(target.pick());
        if (prefixes) save(pre);
        for (int i = n; i < n+32; ++i) {
            target.step(&ids[i], 1, i);
            observed.push_back(target.pick());
            save(out);
        }
    }
    out.close();
    if (prefixes) {
        pre.close();
        require(bool(pre), "Prefix score write failed");
    }
    require(bool(out) && observed.size() == reference.size(), "Incomplete panel");
    std::cout << "captured 128 rows " << target.vocab;
    report(observed);
}
}  // namespace

int main(int argc, char** argv) try {
    const bool archive = argc == 6 && std::string(argv[5]) == "--archive";
    const bool prefixes = argc == 6 && std::string(argv[5]) == "--prefix";
    require(argc == 5 || archive || prefixes,
            "Usage: revision PACK TOKENIZER_OR_DASH PANEL_IDS OUTPUT.panel [--archive|--prefix]");
    require(!fs::exists(argv[4]), "Refusing to overwrite panel");
    Target target;
    const auto panel = load_panel(argv[3], target.vocab);
    target.load(argv[1], argv[2]);
    observe(target, panel, argv[4], archive, prefixes);
    return 0;
} catch (const std::exception& e) {
    std::cerr << "Panel failed – " << e.what() << '\n';
    return 1;
}
