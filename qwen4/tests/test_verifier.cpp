#include "model.hpp"
#include "../../common/test_verifier.hpp"
#include <chrono>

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

    // Only the test changes the two dispatch policies. All cases share
    // weights and allocations. Discard state before every prefill.
    void prefill_controls(const std::filesystem::path& root, const std::string& mode,
                          const Tokens& ids, const std::vector<Tokens>& panel) {
        struct Policy {
            const char* tag;
            bool chunkwise;
            bool mma;
        };
        constexpr Policy policies[] = {
            {"both", false, false}, {"recurrent", false, true},
            {"routes", true, false}, {"latest", true, true}
        };
        auto select = [&](const Policy& policy) {
            m.chunkwise_gdn_ = policy.chunkwise;
            m.tensor_prefill_ = policy.mma;
            m.reset_state();
            require(cudaStreamSynchronize(m.stream_) == cudaSuccess, "Reset failed");
        };
        require(m.chunkwise_gdn_ && m.tensor_prefill_, "Unexpected default policy");
        const auto dest = root / mode;
        require(std::filesystem::create_directory(dest), "Need a fresh capture path");
        for (const auto& p : policies)
            require(std::filesystem::create_directory(dest / p.tag), "Bad output path");
        std::ofstream log(dest / "times.txt");
        for (int n : {31, 32, 44, 64, 128}) {
            int32_t ref[4];
            for (int j = 0; j < 4; ++j) {
                const auto& p = policies[j];
                select(p);
                std::vector<float> row;
                ref[j] = m.forward_tokens(ids.data(), n, &row);
                require(cudaGetLastError() == cudaSuccess && m.state_.cur_pos == n &&
                        row.size() == vocab && std::all_of(row.begin(), row.end(),
                        [](float x){ return std::isfinite(x); }) &&
                        ref[j] == std::max_element(row.begin(), row.end()) - row.begin(),
                        "Invalid prefill capture");
                std::ofstream out(dest / p.tag / (std::to_string(n) + ".prefix"), std::ios::binary);
                out.write(reinterpret_cast<const char*>(row.data()), row.size() * sizeof(float));
                out.close();
                require(bool(out), "Prefill write failed");
            }
            // Rotate the starting policy and reverse the order after four
            // rounds. Each policy occurs twice in each slot.
            using Clock = std::chrono::steady_clock;
            for (int run = 0; run < 8; ++run) {
                for (int slot = 0; slot < 4; ++slot) {
                    int j = (run + (run < 4 ? slot : 3 - slot)) % 4;
                    select(policies[j]);
                    const auto start = Clock::now();
                    int32_t winner = m.forward_tokens(ids.data(), n);
                    const auto end = Clock::now();  // forward_tokens waits for the device ID
                    require(cudaGetLastError() == cudaSuccess && m.state_.cur_pos == n &&
                            winner == ref[j], "Prefill choice changed");
                    auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
                    log << mode << ' ' << n << ' ' << run << ' ' << slot << ' ' << policies[j].tag
                        << ' ' << winner << ' ' << ns << " EXACT\n";
                }
            }
        }
        log.close();
        require(bool(log), "Timing write failed");
        // Repeat the archived Swift panel and serial trace independently of the timers.
        for (const auto& p : policies) {
            select(p);
            capture(*this, ids, panel, dest / p.tag, "kv-" + mode);
        }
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
    const std::string test = argc >= 5 ? argv[argc-2] : "";
    const bool all = test == "--all-kv";
    const bool codecs = test == "--codecs" || all;
    const bool prefill = test == "--prefill-bf16" || test == "--prefill-k8v5";
    int positional = (codecs || prefill) ? argc-2 : argc;
    require(positional == 3 || positional == 4,
            "Usage: test_verifier PACK.qbin PANEL_IDS [dense.w8] [--codecs|--all-kv|--prefill-bf16|--prefill-k8v5 EVAL_DIR]");
    const bool dense = positional == 4;
    auto rows = load_panel(argv[2], ModelConfig::VOCAB_SIZE);
    auto ids = (codecs || prefill) ? trace_inputs(argv[argc-1], ModelConfig::VOCAB_SIZE) : Tokens{};
    ModelWeights weights;
    require(weights.load_from_qbin(argv[1], false, dense ? argv[3] : ""), "Weight load failed");
    using K = KvCacheMode;
    if (prefill) {
        Qwen4Model model;
        auto kv = test == "--prefill-bf16" ? K::BF16 : K::K8V5;
        require(model.init(weights, 512, 128, kv, true), "Prefill init failed");
        VerifierTest{model}.prefill_controls(argv[argc-1], test.substr(10), ids, rows);
        return 0;
    }
    using Mode = std::pair<K, std::string>;
    // One pack load for a full recheck. Each mode still gets a fresh
    // verifier and a separate model at the trace context size.
    std::vector<Mode> modes;
    if (!codecs || all)
        modes.insert(modes.end(), {{K::K8V5,"k8v5"}, {K::BF16,"bf16"}});
    if (codecs)
        modes.insert(modes.end(), {{K::INT8,"int8"}, {K::WHT4,"wht4"}, {K::K8V4,"k8v4"}});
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
