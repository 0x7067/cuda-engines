// Full-pack greedy verification across QSA's first sparse row. One cold
// prefill per cache format, then independent restores of that exact prefix.
#include "model.hpp"
#include "tokenizer.hpp"
#include "../../common/test_verifier.hpp"
#include <bit>
#include <limits>

namespace qwen4 {
using verifier_test::require;
using verifier_test::Row;
using verifier_test::Tokens;
constexpr int prefix = 2050, steps = 11, vocab = ModelConfig::VOCAB_SIZE;
constexpr int group = ModelConfig::IDX_COMPRESS_RATIO;
static_assert(group == 4 && prefix + 2 == (ModelConfig::IDX_BUDGET_BLOCKS + 1) * group);

static Tokens chat(const char* path) {
    static_assert(std::endian::native == std::endian::little);
    Tokens ids(prefix);
    std::ifstream f(path, std::ios::binary);
    f.read(reinterpret_cast<char*>(ids.data()), ids.size() * sizeof(int32_t));
    require(f && f.peek() == EOF && !f.bad(), "Expected 2050 little-endian i32 tokens");
    for (int id : ids) require(id >= 0 && id < vocab, "Invalid prompt token");
    auto end = std::find(ids.begin(), ids.end(), Tokenizer::TOK_IM_END);
    require(std::find(ids.begin(), end, Tokenizer::TOK_IM_START) != end &&
            std::find(end, ids.end(), Tokenizer::TOK_IM_START) != ids.end(), "Expected a rendered chat");
    return ids;
}

// Strict improvement in token order implements lowest-ID tie breaking.
// Checking the exact BF16 row and winner against this reference also
// checks every tied score during verification and resumed decoding.
static bool check_winner(const Row& logits, int id, const std::string& tag) {
    require(id != Tokenizer::TOK_IM_END && id != Tokenizer::TOK_ENDOFTEXT, "Early stop " + tag);
    float best = -std::numeric_limits<float>::infinity();
    int winner = -1, ties = 0;
    for (int i = 0; i < vocab; ++i) {
        float x = std::bit_cast<float>(uint32_t(logits[i]) << 16);
        if (!std::isfinite(x)) throw std::runtime_error("Nonfinite reference logits " + tag);
        if (x > best) {
            best = x;
            winner = i;
            ties = 1;
        } else if (x == best) {
            ++ties;
        }
    }
    require(id == winner, "Incorrect greedy winner " + tag);
    return ties > 1;
}

struct VerifierTest {
    Qwen4Model& m;

    Row read(int slot) const {
        Row row(vocab);
        require(cudaGetLastError() == cudaSuccess &&
                cudaMemcpyAsync(row.data(), m.d_logits_ + slot * vocab, row.size() * sizeof(uint16_t),
                                cudaMemcpyDeviceToHost, m.stream_) == cudaSuccess &&
                cudaStreamSynchronize(m.stream_) == cudaSuccess, "Cannot read BF16 logits");
        return row;
    }

    void run(const Tokens& prompt, const std::string& mode, std::ofstream& trace) {
        require(m.radix_qsa_ && !m.fast_verify_ && !m.state().has_mtp, "Wrong verification policy");
        m.reset_state();
        Tokens seq{m.forward_tokens(prompt.data(), prefix)};
        require(m.state().cur_pos == prefix, "Incomplete prefill " + mode);
        check_winner(read(0), seq.front(), mode + " pending");
        Qwen4StateSnapshot snapshot;
        require(m.capture_state_snapshot(snapshot), "Snapshot failed " + mode);
        auto restore = [&] {
            require(m.restore_state_snapshot(snapshot) && m.state().cur_pos == prefix,
                    "Restore failed " + mode);
        };

        // The cold serial continuation has never been restored or verified.
        std::vector<Row> cold;
        int tied = 0;
        for (int i = 0; i < steps; ++i) {
            int id = m.forward_tokens(&seq.back(), 1);
            require(m.state().cur_pos == prefix + i + 1, "Cold position mismatch " + mode);
            cold.push_back(read(0));
            tied += check_winner(cold.back(), id, mode + " cold row=" + std::to_string(i));
            seq.push_back(id);
        }
        auto compare = [&](int row, int slot, const std::string& tag) {
            auto got = read(slot);
            const auto& ref = cold.at(row);
            auto diff = std::mismatch(ref.begin(), ref.end(), got.begin());
            if (diff.first == ref.end()) return;
            std::fprintf(stderr, "%s row=%d vocab_id=%td cold=%04x actual=%04x\n",
                         tag.c_str(), row, diff.first - ref.begin(), unsigned(*diff.first), unsigned(*diff.second));
            throw std::runtime_error("BF16 logits differ");
        };
        auto serial = [&](int i, const std::string& tag) {
            int id = m.forward_tokens(&seq.at(i), 1);
            require(m.state().cur_pos == prefix + i + 1 && id == seq.at(i + 1),
                    "Serial position or ID mismatch " + tag + " row=" + std::to_string(i));
            compare(i, 0, tag);
        };
        restore();
        for (int i = 0; i < steps; ++i) serial(i, mode + " restored");

        // Cross the first sparse row in both directions using the sampled
        // graphs, too. Force the same inputs as the greedy path so that
        // every raw logit is comparable even when sampling chooses another ID.
        Tokens sampled;
        uint64_t final_rng = 0;
        for (int pass = 0; pass < 2; ++pass) {
            restore();
            m.reset_sampling_seen();
            uint64_t rng = 42;
            Tokens history;
            for (int i = 0; i < steps; ++i) {
                SamplingParams sp;
                sp.temperature = 1.0f;
                sp.top_p = 0.95f;
                sp.top_k = i % 2 ? 20 : 40;
                sp.presence_penalty = i % 3 ? 0.1f : 0.0f;
                history.push_back(seq[i]);
                m.mark_sampling_seen(seq[i]);
                int id = m.forward_token_and_sample(seq[i], sp, history, rng);
                require(id >= 0 && id < vocab && m.state().cur_pos == prefix + i + 1,
                        "Sampled decode failed " + mode);
                compare(i, 0, mode + " sampled");
                if (!pass) sampled.push_back(id);
                else require(id == sampled.at(i), "Sampled ID changed after restore " + mode);
            }
            if (!pass) final_rng = rng;
            else require(final_rng == rng, "Sampled RNG changed after restore " + mode);
        }
        if (trace.is_open()) {
            for (const auto& row : cold)
                trace.write(reinterpret_cast<const char*>(row.data()), row.size() * sizeof(row[0]));
            trace.write(reinterpret_cast<const char*>(sampled.data()), sampled.size() * sizeof(sampled[0]));
            trace.write(reinterpret_cast<const char*>(&final_rng), sizeof(final_rng));
            require(bool(trace), "Failed to record sparse control");
        }

        int cases = 0, rejected = 0, verified = 0, resumed = 0;
        for (int width = 2; width <= 8; ++width) {
            for (int keep = 1; keep <= width; ++keep) {
                const auto tag = mode + " width=" + std::to_string(width) + " keep=" + std::to_string(keep);
                restore();
                Tokens drafts(seq.begin() + 1, seq.begin() + width);
                // Poison every unused input starting at the first wrong draft.
                // The correction itself is the last of the kept decisions.
                for (int i = keep - 1; i < width - 1; ++i) drafts[i] = drafts[i] == 0 ? 1 : 0;
                auto out = m.verify_draft_tokens_greedy(seq.front(), drafts);
                require(m.state().cur_pos == prefix + keep &&
                        out == Tokens(seq.begin() + 1, seq.begin() + 1 + keep),
                        "Verification length or ID mismatch " + tag);
                for (int i = 0; i < keep; ++i) compare(i, i, tag);
                verified += keep;
                ++cases;
                rejected += keep < width;

                // Close the next complete block even if the commit ended on
                // a boundary. Check one more row after closure (2..5 rows).
                int extra = group - (prefix + keep) % group + 1;
                for (int i = keep; i < keep + extra; ++i) serial(i, tag);
                resumed += extra;
            }
        }
        require(cases == 35 && rejected == 28 && verified == 119 && resumed == 122, "Incomplete sweep");
        std::printf("sparse_verifier kv=%s ctx=4096 chunk=128 radix=1 prefix=%d widths=2..8 "
                    "cases=%d full=%d rejected=%d restored=%d verified=%d resumed=%d checked=%d "
                    "vocab=%d cold_tied_rows=%d pending=%d greedy=",
                    mode.c_str(), prefix, cases, cases - rejected, rejected, steps, verified, resumed,
                    steps + verified + resumed, vocab, tied, seq.front());
        for (int i = 1; i <= steps; ++i) std::printf("%s%d", i == 1 ? "" : ",", seq[i]);
        std::printf(" EXACT\n");
    }
};
}  // namespace qwen4

int main(int argc, char** argv) try {
    using namespace qwen4;
    using K = KvCacheMode;
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    std::ofstream trace;
    if (argc >= 5 && std::string(argv[argc-2]) == "--record") {
        require(!std::filesystem::exists(argv[argc-1]), "Need a fresh sparse trace path");
        trace.open(argv[argc-1], std::ios::binary);
        require(bool(trace), "Cannot create sparse trace");
        argc -= 2;
    }
    require(argc == 3 || argc == 4, "Usage: test_sparse_verifier PACK.qbin PROMPT.i32 [dense.w8] [--record FILE]");
    auto prompt = chat(argv[2]);
    ModelWeights w;
    require(w.load_from_qbin(argv[1], false, argc == 4 ? argv[3] : "") && w.vocab_size == vocab,
            "Weight load or vocabulary mismatch");
    constexpr std::pair<K, const char*> modes[] = {
        {K::K8V5, "k8v5"}, {K::BF16, "bf16"}, {K::INT8, "int8"}, {K::WHT4, "wht4"}, {K::K8V4, "k8v4"}};
    for (auto [kv, name] : modes) {
        Qwen4Model m;
        require(m.init(w, 4096, 128, kv, true), "Model init failed");
        VerifierTest{m}.run(prompt, name, trace);
    }
    if (trace.is_open()) {
        trace.close();
        require(bool(trace), "Sparse trace close failed");
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "Sparse verifier failed: %s\n", e.what());
    return 1;
}
