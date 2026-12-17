// Paired end-to-end greedy decode with the production binary and radix QSA selectors.
#include "model.hpp"
#include "tokenizer.hpp"
#include "../../common/test_verifier.hpp"

#include <array>
#include <bit>
#include <chrono>
#include <cstring>
#include <limits>
#include <map>
#include <utility>

namespace qwen4 {
namespace fs = std::filesystem;
using verifier_test::Tokens;
using verifier_test::require;
using Clock = std::chrono::steady_clock;
using M = ModelConfig;

constexpr int steps = 64, chunk = 512, vocab = M::VOCAB_SIZE;
constexpr size_t score_count = size_t(steps + 1) * vocab;
static_assert(vocab == 248320 && std::endian::native == std::endian::little);
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

static Tokens read_prompt(const fs::path& path) {
    require(fs::is_regular_file(path), "Expected a regular prompt file");
    const auto bytes = fs::file_size(path);
    require(bytes == 4096 * sizeof(int32_t) || bytes == 16384 * sizeof(int32_t),
            "Need exactly 4096 or 16384 little-endian int32 prompt IDs");
    Tokens ids(bytes / sizeof(int32_t));
    std::ifstream file(path, std::ios::binary);
    file.read(reinterpret_cast<char*>(ids.data()), bytes);
    require(file && file.peek() == EOF && file.eof() && !file.bad(), "Prompt read failed");
    for (int32_t id : ids) require(id >= 0 && id < vocab, "Prompt ID outside vocabulary");
    return ids;
}

static void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

using Ids = std::array<int32_t, steps + 1>;
struct Trace {
    Ids ids{};
    Qwen4StateSnapshot prefix;
    std::vector<float> scores;

    void record(bool radix, int row, int32_t id, const std::vector<float>& logits) {
        const auto where = " radix=" + std::to_string(radix) + " row=" + std::to_string(row);
        require(logits.size() == vocab && std::all_of(logits.begin(), logits.end(),
                [](float v) { return std::isfinite(v); }), "Invalid score row" + where);
        // max_element returns the first maximum, including ties at signed zero.
        const int winner = int(std::max_element(logits.begin(), logits.end()) - logits.begin());
        require(winner == id, "GPU argmax drift" + where + " gpu=" + std::to_string(id) +
                " cpu=" + std::to_string(winner));
        require(id != Tokenizer::TOK_ENDOFTEXT && id != Tokenizer::TOK_IM_END,
                "Early chat stop" + where);
        ids[row] = id;
        scores.insert(scores.end(), logits.begin(), logits.end());
    }

    void save(bool radix, const fs::path& dir) const {
        require(scores.size() == score_count, "Incomplete trace");
        const auto path = dir / (radix ? "radix.f32" : "binary.f32");
        FILE* out = std::fopen(path.c_str(), "wbx");
        require(out != nullptr, "Cannot create " + path.string());
        const auto wrote = std::fwrite(scores.data(), sizeof(float), scores.size(), out);
        const int closed = std::fclose(out);
        require(wrote == score_count && !closed && fs::file_size(path) == score_count * sizeof(float),
                "Score write failed for " + path.string());
        std::printf("qsa_ids radix=%d", int(radix));
        for (int id : ids) std::printf(" %d", id);
        std::putchar('\n');
    }
};

static void compare(const Trace& a, const Trace& b) {
    if (std::memcmp(a.scores.data(), b.scores.data(), score_count * sizeof(float))) {
        for (size_t i = 0; i < score_count; ++i) {
            const auto x = std::bit_cast<uint32_t>(a.scores[i]);
            const auto y = std::bit_cast<uint32_t>(b.scores[i]);
            if (x != y) {
                std::fprintf(stderr, "QSA score drift row=%zu token=%zu binary=%08x radix=%08x\n",
                             i / vocab, i % vocab, x, y);
                throw std::runtime_error("Selector scores differ");
            }
        }
    }
    require(a.ids == b.ids, "Selector predictions differ");
    const auto& x = a.prefix;
    const auto& y = b.prefix;
    require(x.cur_pos == y.cur_pos && x.rope_delta == y.rope_delta &&
            x.num_linear == y.num_linear && x.total_full == y.total_full && x.kv_mode == y.kv_mode &&
            x.ple_ctx_host[0] == y.ple_ctx_host[0] && x.ple_ctx_host[1] == y.ple_ctx_host[1] &&
            x.gdn_conv == y.gdn_conv && x.gdn_ssm == y.gdn_ssm && x.ple_conv == y.ple_conv &&
            x.k_cache == y.k_cache && x.v_cache == y.v_cache &&
            x.k_scale == y.k_scale && x.v_scale == y.v_scale &&
            x.idx_compressed_k == y.idx_compressed_k && x.idx_tail_k == y.idx_tail_k &&
            x.idx_tail_pos == y.idx_tail_pos && x.last_hc_hidden == y.last_hc_hidden,
            "Independent prefill snapshots differ");
}

struct VerifierTest {
    Qwen4Model& m;
    // The model owns the selected pair of handles and destroys it at teardown.
    // Every prompt starts beyond the dense prefix and uses greedy decoding.
    Qwen4Model::DecodeGraph& active;
    Qwen4Model::DecodeGraph parked;

    explicit VerifierTest(Qwen4Model& model) : m(model), active(m.decode_graphs_[false][false]) {}
    VerifierTest(const VerifierTest&) = delete;
    ~VerifierTest() {
        cudaStreamSynchronize(m.stream_);
        if (parked.exec) cudaGraphExecDestroy(parked.exec);
        if (parked.graph) cudaGraphDestroy(parked.graph);
    }

    void sync() const {
        check(cudaGetLastError());
        check(cudaStreamSynchronize(m.stream_));
    }

    void select(bool radix) {
        sync();
        if (m.radix_qsa_ == radix) return;
        std::swap(parked, active);
        m.radix_qsa_ = radix;
    }

    // Independent handles alone would also pass if both paths captured the
    // same selector. Exactly one kernel per QSA layer must be substituted.
    void check_graphs() const {
        sync();
        require(parked.graph && parked.exec && active.graph && active.exec &&
                parked.graph != active.graph && parked.exec != active.exec,
                "Missing or aliased selector graphs");
        std::map<void*, int> diff;
        for (auto graph : {parked.graph, active.graph}) {
            size_t count = 0;
            check(cudaGraphGetNodes(graph, nullptr, &count));
            std::vector<cudaGraphNode_t> nodes(count);
            check(cudaGraphGetNodes(graph, nodes.data(), &count));
            for (auto node : nodes) {
                cudaGraphNodeType type;
                check(cudaGraphNodeGetType(node, &type));
                if (type != cudaGraphNodeTypeKernel) continue;
                cudaKernelNodeParams params{};
                check(cudaGraphKernelNodeGetParams(node, &params));
                diff[params.func] += graph == parked.graph ? -1 : 1;
            }
        }
        int removed = 0, added = 0;
        for (auto [func, n] : diff) {
            if (!n) continue;
            require(func && (n == -M::NUM_FULL || n == M::NUM_FULL), "Unexpected graph change");
            if (n < 0) ++removed;
            else ++added;
        }
        require(removed == 1 && added == 1, "Expected one distinct selector per QSA layer");
    }

    Trace capture(bool radix, const Tokens& prompt) {
        select(radix);
        require(!active.graph && !active.exec, "Expected an uncaptured decode graph");
        Trace result;
        result.scores.reserve(score_count);
        std::vector<float> logits;
        const int n = int(prompt.size());
        m.reset_state();
        int32_t id = m.forward_tokens(prompt.data(), n, &logits);
        sync();
        result.record(radix, 0, id, logits);
        require(m.capture_state_snapshot(result.prefix) && result.prefix.cur_pos == n,
                "Prefill snapshot failed");
        for (int row = 1; row <= steps; ++row) {
            logits.clear();
            id = m.forward_tokens(&id, 1, &logits);
            sync();
            result.record(radix, row, id, logits);
        }
        require(m.state_.cur_pos == n + steps && active.graph && active.exec,
                "Incomplete greedy decode");
        return result;
    }

    void time(const Trace& reference, int pair, int order) {
        const int radix = (pair + order) % 2;
        select(radix);
        const auto exec = active.exec;
        require(exec && m.restore_state_snapshot(reference.prefix), "Decode restore failed");
        Ids ids{reference.ids[0]};
        sync();
        const auto begin = Clock::now();
        for (int i = 1; i <= steps; ++i) {
            ids[i] = m.forward_tokens(&ids[i-1], 1);
            if (unsigned(ids[i]) >= vocab) throw std::runtime_error("Invalid decode ID");
        }
        sync();
        const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - begin).count();
        const int n = reference.prefix.cur_pos;
        require(ns > 0 && m.state_.cur_pos == n + steps && active.exec == exec,
                "Timed path changed graph or decode length");
        if (ids != reference.ids) {
            const auto row = std::mismatch(ids.begin(), ids.end(), reference.ids.begin()).first - ids.begin();
            std::fprintf(stderr, "QSA ID drift pair=%d order=%d radix=%d row=%td got=%d expected=%d\n",
                         pair, order, radix, row, ids[row], reference.ids[row]);
            throw std::runtime_error("Timed decode differs from score trace");
        }
        std::printf("qsa_decode prefix=%d steps=%d pair=%d order=%d radix=%d ns=%lld EXACT\n",
                    n, steps, pair, order, radix, static_cast<long long>(ns));
    }
};
}  // namespace qwen4

int main(int argc, char** argv) try {
    using namespace qwen4;
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    require(argc == 4, "Usage: bench_qsa_decode PACK.qbin PROMPT.i32 NEW_DIR");
    const auto prompt = read_prompt(argv[2]);
    const int n = int(prompt.size());
    require(fs::is_regular_file(argv[1]) && fs::file_size(argv[1]) > 0, "Missing model pack");
    const fs::path dest(argv[3]);
    require(fs::create_directory(dest), "Need a fresh output directory");
    require(fs::space(dest).available >= 2 * score_count * sizeof(float), "No room for score files");

    ModelWeights weights;
    require(weights.load_from_qbin(argv[1], false) && !weights.mtp.loaded &&
            weights.vocab_size == vocab && weights.num_layers == M::NUM_LAYERS, "QBN4 load failed");
    Qwen4Model model;
    require(model.init(weights, n + steps, chunk, KvCacheMode::K8V5, false) &&
            model.state().num_full == M::NUM_FULL && n / M::IDX_COMPRESS_RATIO > M::IDX_BUDGET_BLOCKS,
            "Expected full Qwen4 model and sparse context");
    VerifierTest bench(model);
    auto binary = bench.capture(false, prompt);
    binary.save(false, dest);
    {
        auto radix = bench.capture(true, prompt);
        radix.save(true, dest);
        compare(binary, radix);
        bench.check_graphs();
    }
    for (int pair = 1; pair <= 5; ++pair)
        for (int order = 0; order < 2; ++order) bench.time(binary, pair, order);
    return std::fflush(stdout) == 0 && !std::ferror(stdout) ? 0 : 1;
} catch (const std::exception& e) {
    std::fprintf(stderr, "QSA benchmark failed: %s\n", e.what());
    return 1;
}
