#include "model.hpp"
#include "../../common/test_verifier.hpp"

namespace qwen4 {
using namespace verifier_test;

struct VerifierTest {
    Qwen4Model& m;
    static constexpr int vocab = ModelConfig::VOCAB_SIZE;

    bool stop(int id) const { return id == ModelConfig::EOS_TOKEN_ID; }

    void begin(const int32_t* ids, int n) {
        m.reset_state();
        if (n) m.forward_tokens(ids, n);
        require(m.state_.cur_pos == n, "Prefix failed");
    }

    std::vector<float> forward(int32_t id) {
        std::vector<float> logits;
        m.forward_tokens(&id, 1, &logits);
        require(cudaGetLastError() == cudaSuccess, "Forward failed");
        return logits;
    }

    Tokens step(const Tokens& ids) {
        const int pos = m.state_.cur_pos;
        auto emitted = m.verify_draft_tokens_greedy(ids[0], Tokens(ids.begin()+1, ids.end()));
        require(m.state_.cur_pos == pos + int(emitted.size()), "Wrong committed length");
        return emitted;
    }

    Row read(int i) {
        Row row(vocab);
        require(cudaGetLastError() == cudaSuccess &&
                cudaMemcpyAsync(row.data(), m.d_logits_ + i*vocab, vocab * sizeof(uint16_t),
                                cudaMemcpyDeviceToHost, m.stream_) == cudaSuccess &&
                cudaStreamSynchronize(m.stream_) == cudaSuccess, "Failed to read verifier row");
        return row;
    }
};
}  // namespace qwen4

int main(int argc, char** argv) try {
    using namespace qwen4;
    using namespace verifier_test;
    const bool codecs = argc >= 5 && std::string(argv[argc-2]) == "--codecs";
    int positional = codecs ? argc-2 : argc;
    require(positional == 3 || positional == 4,
            "Usage: test_verifier PACK.qbin PANEL_IDS [dense.w8] [--codecs EVAL_DIR]");
    const bool dense = positional == 4;
    auto rows = load_panel(argv[2], ModelConfig::VOCAB_SIZE);
    auto ids = codecs ? trace_inputs(argv[argc-1], ModelConfig::VOCAB_SIZE) : Tokens{};
    ModelWeights weights;
    require(weights.load_from_qbin(argv[1], false, dense ? argv[3] : ""), "Weight load failed");
    using K = KvCacheMode;
    using Mode = std::pair<K, std::string>;
    auto modes = codecs ? std::vector<Mode>{{K::INT8,"int8"}, {K::WHT4,"wht4"}, {K::K8V4,"k8v4"}}
                        : std::vector<Mode>{{K::K8V5,"k8v5"}, {K::BF16,"bf16"}};
    for (const auto& [kv, name] : modes) {
        std::printf("Qwen4 %s Radix QSA ctx=4096\n", name.c_str());
        {
            Qwen4Model model;
            require(model.init(weights, 4096, 128, kv, true), "Init failed");
            VerifierTest driver{model};
            exercise(driver, rows);
        }
        if (codecs) {
            // Use the original sweep's context allocation for the logit comparison.
            Qwen4Model trace;
            require(trace.init(weights, 512, 128, kv, true), "Trace init failed");
            VerifierTest reader{trace};
            capture(reader, ids, rows, argv[argc-1], (dense ? "dense8-" : "kv-") + name);
        }
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
}
