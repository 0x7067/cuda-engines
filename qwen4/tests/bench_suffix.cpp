// Single active text request with the two static K8V5 workers of Unbound v1.4.
// Replay the server's suffix policy, including the post-miss cooldown.
#include "generation.hpp"
#include "model.hpp"
#include "tokenizer.hpp"
#include "../../common/test_verifier.hpp"

#include <array>
#include <chrono>
#include <cinttypes>

namespace qwen4 {
using verifier_test::Tokens;
using verifier_test::require;
using Clock = std::chrono::steady_clock;
constexpr int output = 128, vocab = ModelConfig::VOCAB_SIZE;

struct Case {
    std::string name;
    Tokens prompt, serial;
};

static std::array<Case, 3> read_cases(const char* path) {
    std::array<Case, 3> cases{{{"chat", {}, {}}, {"code", {}, {}}, {"math", {}, {}}}};
    std::ifstream stream(path);
    std::string line;
    while (std::getline(stream, line)) {
        std::istringstream row(line);
        std::string model, name, kind;
        require(bool(row >> model >> name >> kind), "Invalid control header");
        if (model != "unbound" || (kind != "prompt" && kind != "serial")) continue;
        auto it = std::find_if(cases.begin(), cases.end(), [&](const Case& c) { return name == c.name; });
        require(it != cases.end(), "Unknown Unbound control");
        auto& ids = kind == "prompt" ? it->prompt : it->serial;
        require(ids.empty(), "Duplicate control");
        for (int id; row >> id;) {
            require(0 <= id && id < vocab, "Invalid ID");
            ids.push_back(id);
        }
        require(row.eof() && !ids.empty() && ids.size() <= 512, "Invalid control");
    }
    require(stream.eof() && !stream.bad(), "Control read failed");
    for (const auto& c : cases)
        require(!c.prompt.empty() && c.serial.size() == output, "Missing control");
    return cases;
}

struct Trial {
    struct Verification { int offset, proposed, accepted; };
    std::vector<Verification> events;
    Tokens ids;
    uint64_t rng = 42;
    int64_t ns = 0;

    void write(int pass, int order, bool suffix, const std::string& name) const {
        std::printf("suffix_trial %d %d %d %s %" PRId64 " %" PRIu64 " %zu", pass, order,
                    int(suffix), name.c_str(), ns, rng, events.size());
        for (auto e : events) std::printf(" %d,%d,%d", e.offset, e.proposed, e.accepted);
        for (auto id : ids) std::printf(" %d", id);
        std::putchar('\n');
    }
};

static Trial generate(Qwen4Model& m, const Tokens& prompt, bool suffix, bool sample) {
    Trial t;
    t.ids.reserve(output);
    t.events.reserve(output);
    Qwen4Model::SuffixMatcher matcher;
    Tokens proposals;
    int cooldown = 0;
    SamplingParams sp;
    sp.temperature = sample ? 1.f : 0.f;
    sp.top_k = 20;
    sp.top_p = 0.95f;
    m.reset_state();
    m.reset_sampling_seen();
    int32_t cur = m.forward_tokens(prompt.data(), int(prompt.size()));
    require(cur >= 0, "Prefill failed");
    if (sample) cur = m.sample_last_logits_gpu(sp, {}, t.rng);
    auto emit = [&](int32_t id) {
        if (id < 0 || id >= vocab || id == Tokenizer::TOK_ENDOFTEXT || id == Tokenizer::TOK_IM_END)
            throw std::runtime_error("Invalid token or early stop");
        t.ids.push_back(cur = id);
        if (suffix) matcher.push(cur);
        if (sample) m.mark_sampling_seen(cur);
    };
    // The first output comes from prefill. Include the cost of indexing the prompt.
    const auto start = Clock::now();
    if (suffix) matcher.reset(prompt);
    emit(cur);
    while (int(t.ids.size()) < output) {
        int offset = int(t.ids.size());
        int depth = draft_limit(output - offset);
        if (suffix && !cooldown && matcher.propose(cur, depth, depth, proposals)) {
            auto batch = sample ? m.verify_draft_tokens_sampled(cur, proposals, sp, t.ids, t.rng)
                                : m.verify_draft_tokens_greedy(cur, proposals);
            if (batch.empty() || batch.size() > proposals.size() + 1 || int(proposals.size()) > depth)
                throw std::runtime_error("Invalid verified block");
            if (batch.size() < 3) cooldown = 8;
            t.events.push_back({offset, int(proposals.size()), int(batch.size()) - 1});
            for (auto id : batch) emit(id);
        } else {
            if (cooldown) --cooldown;
            emit(sample ? m.forward_token_and_sample(cur, sp, t.ids, t.rng) : m.forward_tokens(&cur, 1));
        }
    }
    t.ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
    require(t.ns > 0 && cudaGetLastError() == cudaSuccess, "Invalid timing or CUDA error");
    return t;
}
} // namespace qwen4

int main(int argc, char** argv) try {
    using namespace qwen4;
    require(argc == 3, "Usage: bench_suffix UNBOUND.qbin continuations.tokens");
    const auto cases = read_cases(argv[2]);
    ModelWeights w;
    require(w.load_from_qbin(argv[1], false) && !w.mtp.loaded && w.vocab_size == vocab &&
            w.num_layers == ModelConfig::NUM_LAYERS, "Full Unbound pack required");
    Qwen4Model active, standby;
    for (auto m : {&active, &standby})
        require(m->init(w, 262144, 512, KvCacheMode::K8V5, false) && !m->dflash2() &&
                !m->uses_paged_kv() && !m->state().has_mtp, "Static text worker init failed");
    std::array<Trial, 3> sampled;
    // Pass zero warms both paths. Pass seven only checks sampled output and RNG.
    for (int pass = 0; pass <= 7; ++pass) {
        bool sample = pass == 7;
        for (int order = 0; order < 2; ++order) {
            const bool suffix = sample ? order == 1 : order != (pass % 2);
            size_t count = 0;
            for (size_t i = 0; i < cases.size(); ++i) {
                const auto& c = cases[i];
                const auto t = generate(active, c.prompt, suffix, sample);
                t.write(pass, order, suffix, c.name);
                count += t.events.size();
                if (!sample) require(t.ids == c.serial && t.rng == 42, "Greedy drift");
                else if (!suffix) sampled[i] = t;
                else require(t.ids == sampled[i].ids && t.rng == sampled[i].rng, "Sampling drift");
            }
            require((count > 0) == suffix, "Unexpected suffix coverage");
        }
    }
    require(cudaDeviceSynchronize() == cudaSuccess, "CUDA synchronization failed");
    std::puts("suffix_parity EXACT");
    return std::fflush(stdout) == 0 && !std::ferror(stdout) ? 0 : 1;
} catch (const std::exception& ex) {
    std::fprintf(stderr, "Suffix replay failed: %s\n", ex.what());
    return 1;
}
