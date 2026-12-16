// One test driver for QBN4 revisions back to the in-tree import.
// Use public forward_tokens only. Time no logit transfers or file writes.
#include "model.hpp"
#include "../../common/test_verifier.hpp"
#include <chrono>
#include <iostream>
#include <utility>

namespace {
using namespace qwen4;
using namespace verifier_test;
using Clock = std::chrono::steady_clock;

void sync_gpu() {
    require(cudaGetLastError() == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess,
            "CUDA error during replay");
}

struct Reader {
    Qwen4Model& model;
    static constexpr int vocab = ModelConfig::VOCAB_SIZE;
    void begin(const int32_t* ids, int n) {
        model.reset_state();
        if (n) model.forward_tokens(ids, n);
        sync_gpu();
    }
    std::vector<float> forward(int32_t token) {
        std::vector<float> row;
        model.forward_tokens(&token, 1, &row);
        sync_gpu();
        return row;
    }
};

template<typename F>
int64_t nanos(F run) {
    sync_gpu();
    const auto start = Clock::now();
    run();
    sync_gpu();
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
}

// Two independent cold prefixes per iteration, with the model resident.
// Each decode input is forced so one differing selection cannot change
// the workload for the rest of the run. No prefix reuse across samples.
void sample(Qwen4Model& model, const Tokens& input, const std::string& mode) {
    Tokens reference;
    for (int run = 0; run <= 5; ++run) {
        Tokens predictions(input.size());
        model.reset_state();
        auto prefill = nanos([&] {
            predictions.back() = model.forward_tokens(input.data(), int(input.size()));
        });
        model.reset_state();
        auto decode = nanos([&] {
            for (size_t i = 0; i+1 < input.size(); ++i)
                predictions[i] = model.forward_tokens(&input[i], 1);
        });
        for (auto token : predictions)
            require(token >= 0 && token < Reader::vocab, "Invalid prediction");
        if (!run) {
            reference = predictions;
            std::cout << mode << " decode_ids";
            for (size_t i = 0; i+1 < input.size(); ++i) std::cout << ' ' << predictions[i];
            std::cout << " prefill_id " << predictions.back() << std::endl;
        } else {
            require(reference == predictions, "Nonrepeatable token selection");
            std::cout << mode << " repeat " << run << " prefill_ns " << prefill
                      << " decode_ns " << decode << " EXACT" << std::endl;
        }
    }
}

void prefix_scores(Qwen4Model& model, const Tokens& input, const std::filesystem::path& file) {
    require(!std::filesystem::exists(file), "Refusing to overwrite prefix scores");
    std::vector<float> scores;
    model.reset_state();
    model.forward_tokens(input.data(), int(input.size()), &scores);
    sync_gpu();
    require(scores.size() == Reader::vocab &&
            std::all_of(scores.begin(), scores.end(), [](float x){ return std::isfinite(x); }),
            "Bad prefix scores");
    std::ofstream out(file, std::ios::binary);
    out.write(reinterpret_cast<const char*>(scores.data()), scores.size()*sizeof(float));
    out.close();
    require(bool(out), "Prefix score write failed");
}
}  // namespace

int main(int argc, char** argv) try {
    using namespace qwen4;
    using namespace verifier_test;
    const bool prefixes = argc == 5 && std::string(argv[4]) == "--prefix";
    require(argc == 4 || prefixes, "Usage: revision PACK.qbin PANEL_IDS TRACE_DIR [--prefix]");
    const auto panel = load_panel(argv[2], Reader::vocab);
    const auto ids = trace_inputs(argv[3], Reader::vocab);
    ModelWeights weights;
    require(weights.load_from_qbin(argv[1], false), "QBN4 load failed");
    using K = KvCacheMode;
    for (const auto& [name, mode] : {std::pair{"bf16", K::BF16}, {"wht4", K::WHT4}}) {
        Qwen4Model model;
        require(model.init(weights, 512, 128, mode), "Model init failed");
        sample(model, ids, name);
        Reader driver{model};
        capture(driver, ids, panel, argv[3], name);
        if (prefixes) prefix_scores(model, ids, std::filesystem::path(argv[3]) / (std::string(name)+".prefix"));
    }
    sync_gpu();
    return 0;
} catch (const std::exception& e) {
    std::cerr << "Revision replay failed – " << e.what() << '\n';
    return 1;
}
