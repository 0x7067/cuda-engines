// Test-only comparison of the opt-in Qwen4 Tensor Core verifier. A changed
// greedy choice is a recorded counterexample, never a successful parity gate.
#include "model.hpp"
#include "tokenizer.hpp"
#include "generation.hpp"
#include "../../common/test_verifier.hpp"
#include <array>
#include <bit>
#include <chrono>
#include <limits>
#include <map>
#include <utility>

namespace qwen4 {
using namespace verifier_test;
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
constexpr int vocab = ModelConfig::VOCAB_SIZE, limit = 128, depth = 4;
static_assert(std::endian::native == std::endian::little && sizeof(float) == 4);
constexpr const char* names[] = {"chat", "code", "math", "pt", "json", "count"};
struct Trial {
    Tokens prompt, serial, fast;
};
using Runs = std::map<std::string, Trial>;

static Runs inputs(const char* path) {
    std::ifstream f(path);
    Runs trials;
    std::string line;
    while (std::getline(f, line)) {
        std::istringstream row(line);
        std::string pack, name, mode;
        require(bool(row >> pack >> name >> mode), "Malformed history");
        if (pack != "swift" || (mode != "prompt" && mode != "serial")) continue;
        auto& trial = trials[name];
        auto& dest = mode == "prompt" ? trial.prompt : trial.serial;
        require(dest.empty(), "Duplicate prompt or continuation");
        int32_t id;
        while (row >> id) {
            require(id >= 0 && id < vocab, "Invalid ID");
            dest.push_back(id);
        }
        require(row.eof() && (mode == "prompt" ? !dest.empty() && dest.size() <= 128 : dest.size() == 192),
                "Malformed Swift IDs");
        if (mode == "serial") dest.resize(limit);
    }
    require(f.eof() && trials.size() == std::size(names), "Incomplete file");
    for (auto name : names)
        require(!trials.at(name).prompt.empty() && trials.at(name).serial.size() == limit, "Missing trial");
    return trials;
}

static void check(cudaError_t code) {
    if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}

static float value(uint16_t score) { return std::bit_cast<float>(uint32_t(score) << 16); }

struct VerifierTest {
    Qwen4Model& m;
    // Park each verifier graph separately because the policy controls
    // capture, not replay. Neither the drafter nor decoding changes.
    cudaGraph_t graph[depth+2]{};
    cudaGraphExec_t exec[depth+2]{};

    explicit VerifierTest(Qwen4Model& model) : m(model) {}
    VerifierTest(const VerifierTest&) = delete;
    ~VerifierTest() {
        cudaStreamSynchronize(m.stream_);
        for (int i=2; i<=depth+1; ++i) {
            if (exec[i]) cudaGraphExecDestroy(exec[i]);
            if (graph[i]) cudaGraphDestroy(graph[i]);
        }
    }
    void sync() {
        check(cudaGetLastError());
        check(cudaStreamSynchronize(m.stream_));
    }
    void select(bool fast) {
        sync();
        if (fast == m.fast_verify_) return;
        for (int i=2; i<=depth+1; ++i) {
            std::swap(exec[i], m.verify_graphs_[true][i].exec);
            std::swap(graph[i], m.verify_graphs_[true][i].graph);
        }
        m.fast_verify_ = fast;
    }
    Row read(int slot, int id) {
        Row row(vocab);
        check(cudaMemcpyAsync(row.data(), m.d_logits_ + slot*vocab, vocab*sizeof(uint16_t),
                              cudaMemcpyDeviceToHost, m.stream_));
        sync();
        float best = -std::numeric_limits<float>::infinity();
        int winner = -1;
        for (int i=0; i<vocab; ++i) {
            float score = value(row[i]);
            if (!std::isfinite(score)) throw std::runtime_error("Nonfinite logit");
            if (score > best) { winner = i; best = score; }
        }
        require(winner == id, "GPU ID differs from readback");
        return row;
    }

    long long run(const Tokens& prompt, Tokens& out, int& steps, std::vector<Row>* capture = nullptr) {
        m.reset_state();
        m.reset_sampling_seen();
        out.clear();
        out.reserve(limit);
        auto cur = m.forward_tokens(prompt.data(), int(prompt.size()));
        out.push_back(cur);
        if (capture) capture->push_back(read(0, cur));
        sync();
        const auto start = Clock::now();
        while (int(out.size()) < limit) {
            const int d = std::min(depth, draft_limit(limit - int(out.size())));
            Tokens ids = d ? m.decode_step_dflash2_greedy(cur, d)
                           : Tokens{m.forward_tokens(&cur, 1)};
            ++steps;
            require(!ids.empty() && int(ids.size()) <= d + 1, "Invalid verification length");
            for (size_t j=0; j<ids.size(); ++j) {
                cur = ids[j];
                if (capture) capture->push_back(read(int(j), cur));
                out.push_back(cur);
            }
        }
        sync();
        const auto end = Clock::now();
        require(out.size() == limit && std::all_of(out.begin(), out.end(), [](int id) {
            return id >= 0 && id < vocab && id != Tokenizer::TOK_IM_END && id != ModelConfig::EOS_TOKEN_ID;
        }), "Unexpected stop or bad token");
        return std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    }

    void warm(const char* name, Trial& trial, const fs::path& dest) {
        Tokens ids;
        std::vector<Row> normal, fast;
        int steps = 0;
        select(false);
        run(trial.prompt, ids, steps, &normal);
        require(ids == trial.serial, "Default DFlash disagrees with serial greedy reference");
        select(true);
        run(trial.prompt, trial.fast, steps, &fast);
        require(exec[depth+1] && m.verify_graphs_[true][depth+1].exec &&
                exec[depth+1] != m.verify_graphs_[true][depth+1].exec, "Missing distinct verifier graphs");
        require(normal[0] == fast[0], "Prefill drifted");
        const int common = int(std::mismatch(ids.begin(), ids.end(), trial.fast.begin()).first - ids.begin());
        const int sameHistory = std::min(common + 1, limit);
        int identical = 0, firstScore = -1;
        for (int i=0; i<sameHistory; ++i) {
            if (normal[i] == fast[i]) ++identical;
            else if (firstScore == -1) firstScore = i;
        }
        if (common < limit) {
            std::ofstream f(dest / (std::string(name) + ".first"), std::ios::binary);
            for (auto row : {&normal[common], &fast[common]}) {
                std::vector<float> buf(vocab);
                std::transform(row->begin(), row->end(), buf.begin(), value);
                f.write(reinterpret_cast<const char*>(buf.data()), sizeof(float)*vocab);
            }
            f.close();
            require(bool(f), "Write failed");
        }
        std::printf("fast_ids name=%s common=%d same_history=%d identical=%d first_score=%d ids=",
                    name, common, sameHistory, identical, firstScore);
        for (int i=0; i<limit; ++i) std::printf("%s%d", i ? "," : "", trial.fast[i]);
        std::puts("");
        std::fflush(stdout);
    }
};

static void compare(int argc, char** argv) {
    require(argc == 6, "test_fast_verify PACK.qbin DENSE.w8 DF2_DIR CONTINUATIONS.tokens NEW_DIR");
    auto trials = inputs(argv[4]);
    const fs::path dest(argv[5]);
    require(fs::create_directory(dest), "Expected a fresh output directory");
    ModelWeights w;
    require(w.load_from_qbin(argv[1], false, argv[2]) && !w.mtp.loaded && w.vocab_size == vocab,
            "Swift load failed");
    DFlash2Drafter draft;
    require(draft.load(argv[3], 512, true), "DFlash load failed");
    Qwen4Model model;
    require(model.init(w, 8192, 512, KvCacheMode::K8V5, true) && model.attach_dflash2(&draft),
            "Model init failed");
    VerifierTest probe(model);
    for (auto name : names) probe.warm(name, trials.at(name), dest);
    for (int pair=1; pair<=5; ++pair) {
        for (int order=0; order<2; ++order) {
            const bool fast = (pair+order)%2 == 0;
            probe.select(fast);
            int steps = 0;
            long long ns = 0;
            for (auto name : names) {
                auto& trial = trials.at(name);
                Tokens ids;
                ns += probe.run(trial.prompt, ids, steps);
                require(ids == (fast ? trial.fast : trial.serial), "Unstable sequence");
            }
            std::printf("fast_verify pair=%d order=%d fast=%d tokens=%zu steps=%d ns=%lld\n",
                        pair, order, int(fast), std::size(names)*(limit-1), steps, ns);
            std::fflush(stdout);
        }
    }
}
} // namespace qwen4

int main(int argc, char** argv) try {
    qwen4::compare(argc, argv);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "fast_verify failure: %s\n", e.what());
    return 1;
}
