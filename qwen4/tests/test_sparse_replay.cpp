// Full-pack QSA rollout check. Compile ONLY the test's copy of model.cu with
// -Dlaunch_qsa_sparse_gqa_wht4=observed_sparse_gqa_wht4. Link this file and
// that object against the normal kernels, weights, dflash2 and vision objects.
#include "kernels.cuh"
#include "model.hpp"
#include "tokenizer.hpp"
#include "../../common/test_verifier.hpp"
#include <bit>
#include <chrono>
#include <cstring>

namespace qwen4 {
using verifier_test::require;
using verifier_test::Tokens;
using Clock = std::chrono::steady_clock;
using M = ModelConfig;
constexpr int prefix = 2050, width = 8, ctx = 2064, steps = ctx - prefix, chunk = 128;
constexpr int stride = ctx / 4, budget = M::IDX_BUDGET_BLOCKS;
constexpr int S = M::IDX_MAX_SELECTED, Q = M::ATTN_Q_DIM;
static_assert(M::IDX_COMPRESS_RATIO == 4 && ctx % 4 == 0 && prefix + width <= ctx);
constexpr const char* phases[] = {"cold", "restored", "accept7", "reject2"};
constexpr const char* cases[] = {"repeat", "code", "portuguese", "json"};

// The repeated trace is an unconditional kernel stress test and can
// continue past EOS. The other prompts are rendered as single user turns.
// Require their pending token and all 14 decisions to precede either EOS.
static bool chat = false;

static void check_stop(const Tokens& ids) {
    if (chat) for (int id : ids)
        require(id != Tokenizer::TOK_ENDOFTEXT && id != Tokenizer::TOK_IM_END,
                "Early chat stop in sparse workload");
}

static Tokens chat_input(Tokenizer& tok, int test, int length = prefix) {
    const char* requests[] = {
        "",
        "Write a Python program to parse these readings, validate the fields and compute the median "
        "reading for each station. Include a unit test and explain the complexity.",
        "Explique em português como comparar as estações abaixo. Analise os valores extremos, "
        "a mediana de cada estação e o efeito de leituras ausentes. Use exemplos numéricos.",
        "Convert the following sensor records to a JSON array of objects with keys id, station "
        "and reading. Include every record in the original order. Return only JSON."
    };
    ChatFormatOptions mode;
    mode.reasoning_effort = test == 3 ? "off" : "high";
    std::string body = std::string(requests[test]) + "\n\nid,station,reading\n";
    auto render = [&](const std::string& content) {
        return tok.encode_chat_tokens({{"user", content}}, mode);
    };
    // Keep complete CSV lines. Pad the column separator below the header
    // with one-token dashes until the rendered length is the test boundary.
    // Each new record introduces several tokens. Search complete lines
    // to avoid repeatedly tokenizing the whole 16K prompt.
    std::string data;
    std::vector<size_t> ends{0};
    for (int i = 0; i < length; ++i) {
        data += std::to_string(i) + "," + char('A' + (i*7 + test)%19) + "," +
                std::to_string((i*97 + 23*test)%997) + "\n";
        ends.push_back(data.size());
    }
    int lo = 0, hi = length;
    while (hi - lo > 1) {
        int mid = (lo + hi) / 2;
        if (render(body + data.substr(0, ends[mid])).size() >= size_t(length)) hi = mid;
        else lo = mid;
    }
    data.resize(ends[lo]);
    std::string divider;
    for (int n = 0; n < 32; ++n) {
        auto ids = render(body + divider + "\n" + data);
        if (ids.size() == size_t(length)) return ids;
        divider += " -";
    }
    throw std::runtime_error("Could not reach the QSA boundary with this tokenizer");
}

void launch_qsa_indexer_radix(const float*, const int32_t*, int, int, int, int,
                              int32_t*, int32_t*, cudaStream_t);

static void check(cudaError_t code) {
    if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}

struct Selection {
    int counts[width], ids[width * S];
    alignas(16) uint16_t out[width * Q];
};

struct Layer {
    int position;
    float scores[width * stride];
    Selection binary, radix;
};

// One record per full layer. The hook runs at capture time. Copies and the
// shadow selector run on the model stream at every graph launch, using the
// same device position, score bits, K8V5 cache, query, gate and split layout.
struct VerifierTest {
    static inline VerifierTest* active = nullptr;
    static inline int plain_calls = 0;
    Qwen4Model& m;
    Layer* device;
    std::vector<Layer> host;
    int visits[width + 1][2] = {}; // graph width, dense prefix

    explicit VerifierTest(Qwen4Model& model) : m(model), host(m.state_.num_full) {
        require(!active && !m.radix_qsa_ && !m.decode_graphs_[false][false].graph &&
                !m.decode_graphs_[false][true].graph && !m.verify_graphs_[false][width].graph &&
                !m.verify_graphs_[true][width].graph &&
                m.state_.max_blocks == stride && !host.empty(), "Expected fresh binary graphs");
        device = static_cast<Layer*>(m.alloc_scratch(host.size() * sizeof(Layer)));
        require(device != nullptr, "No capture space");
        check(cudaMemsetAsync(device, 0, host.size() * sizeof(Layer), m.stream_));
        active = this;
    }
    ~VerifierTest() { active = nullptr; }

    Layer* record(const uint8_t* k, const uint8_t* v, const uint16_t* ks, const uint16_t* vs,
                  int rows, const int* ids, const int* counts, __nv_bfloat16* out, cudaStream_t stream) {
        const auto& state = m.state_;
        require(rows == 1 || rows == width, "Unexpected graph shape");
        int i = visits[rows][state.cur_pos + rows <= S]++;
        require(i < state.num_full && stream == m.stream_ &&
                k == static_cast<uint8_t*>(state.k_cache) + i * state.kv_layer_bytes_k &&
                v == static_cast<uint8_t*>(state.v_cache) + i * state.kv_layer_bytes_v &&
                ks == state.k_scale + i * state.kv_layer_scale_elems &&
                vs == state.v_scale + i * state.kv_layer_scale_elems &&
                ids == m.d_idx_sel_ && counts == m.d_idx_nsel_ && out == m.d_attn_out_,
                "Wrong layer or workspace in QSA graph");
        auto* r = device + i;
        auto copy = [stream](auto* dst, const auto* src, int n) {
            check(cudaMemcpyAsync(dst, src, n * sizeof(*dst), cudaMemcpyDeviceToDevice, stream));
        };
        // Attention reuses the score workspace. Save scores before its launch.
        copy(&r->position, m.d_cur_pos_, 1);
        copy(r->scores, m.d_moe_accum_, rows * stride);
        copy(r->binary.ids, ids, rows * S);
        copy(r->binary.counts, counts, rows);
        launch_qsa_indexer_radix(r->scores, &r->position, 0, rows, budget, stride,
                                 r->radix.ids, r->radix.counts, stream);
        return r;
    }

    void read(int rows, int pos) {
        check(cudaGetLastError());
        require(visits[rows][pos + rows <= S] == int(host.size()), "Missing QSA hook in test model object");
        check(cudaMemcpyAsync(host.data(), device, host.size() * sizeof(Layer),
                              cudaMemcpyDeviceToHost, m.stream_));
        check(cudaStreamSynchronize(m.stream_));
        for (const auto& r : host) require(r.position == pos, "Wrong replay position");
    }
};

void observed_sparse_gqa_wht4(const __nv_bfloat16* q, const __nv_bfloat16* gate,
    const uint8_t* k, const uint8_t* v, const uint16_t* ks, const uint16_t* vs,
    const int32_t* ids, const int32_t* counts, int rows, int sel_stride, __nv_bfloat16* out,
    cudaStream_t stream, const int32_t* table, float* scratch, KvCacheMode mode) {
    auto launch = [&](const int* list, const int* sizes, __nv_bfloat16* result) {
        launch_qsa_sparse_gqa_wht4(q, gate, k, v, ks, vs, list, sizes, rows, sel_stride,
                                   result, stream, table, scratch, mode);
    };
    if (!VerifierTest::active) {
        ++VerifierTest::plain_calls;
        return launch(ids, counts, out);
    }
    require(mode == KvCacheMode::K8V5 && sel_stride == S && scratch && !table, "Unexpected GQA mode");
    auto* r = VerifierTest::active->record(k, v, ks, vs, rows, ids, counts, out, stream);
    launch(ids, counts, out);
    check(cudaMemcpyAsync(r->binary.out, out, rows * Q * sizeof(*out), cudaMemcpyDeviceToDevice, stream));
    // The first split merge has finished before the shadow run reuses scratch.
    launch(r->radix.ids, r->radix.counts, reinterpret_cast<__nv_bfloat16*>(r->radix.out));
}

static Tokens blocks(const Selection& s, int row, int len) {
    int n = len / 4, keep = std::min(n, budget);
    require(s.counts[row] == 4 * keep + len % 4, "Wrong selected count");
    const int* ids = s.ids + row * S;
    Tokens result(keep);
    bool seen[stride] = {};
    for (int i = 0; i < keep; ++i) {
        int b = ids[4 * i] / 4;
        require(b >= 0 && b < n && !seen[b], "Invalid or repeated block");
        seen[b] = true;
        result[i] = b;
        for (int j = 0; j < 4; ++j) require(ids[4 * i + j] == 4 * b + j, "Wrong block expansion");
    }
    for (int j = 0; j < len % 4; ++j) require(ids[4 * keep + j] == 4 * n + j, "Wrong tail");
    return result;
}

struct Stats {
    int rows = 0, scored = 0, ties = 0, sets = 0, order_only = 0, bf_rows = 0, elements = 0;
    int cold_scores = 0, cold_ids = 0, cold_bf = 0;
    float peak = 0;
    bool report(int phase) const {
        std::printf("QSA %s rows=%d scored=%d cutoff_ties=%d set_diff=%d order_only=%d "
                    "bf16_rows=%d bf16_elements=%d max_abs=%.9g vs_cold_scores=%d vs_cold_ids=%d vs_cold_bf16=%d\n",
                    phases[phase], rows, scored, ties, sets, order_only, bf_rows, elements,
                    peak, cold_scores, cold_ids, cold_bf);
        return !(sets || order_only || bf_rows || cold_scores || cold_ids || cold_bf);
    }
};

struct Evidence {
    struct Row {
        std::vector<float> scores;
        Tokens ids;
        std::vector<uint16_t> out;
    };
    std::vector<Row> cold;
    std::ofstream file;
    Stats stats;
    explicit Evidence(int layers, const char* path) : cold(layers * steps) {
        if (path) {
            require(std::filesystem::create_directory(path), "Need a fresh output directory");
            file.open(std::filesystem::path(path) / "rows.bin", std::ios::binary);
            require(bool(file), "Cannot open evidence");
        }
    }

    void inspect(const Layer& r, int phase, int row, int fi, int layers) {
        const int len = r.position + row + 1, layer = (fi + 1) * M::FULL_INTERVAL - 1;
        const int n = len / 4, scored = n > budget ? n : 0;
        auto a = blocks(r.binary, row, len), b = blocks(r.radix, row, len);
        auto* scores = r.scores + row * stride;
        auto* x = r.binary.out + row * Q;
        auto* y = r.radix.out + row * Q;
        Tokens expected;
        float cutoff = 0;
        int ties = 0, need = 0;
        if (scored) {
            std::vector<float> sorted(scores, scores + n);
            for (float v : sorted) require(std::isfinite(v) && v >= 0, "Invalid score");
            std::sort(sorted.begin(), sorted.end(), std::greater<float>());
            cutoff = sorted[budget - 1];
            std::vector<float> chosen;
            for (int id : a) chosen.push_back(scores[id]);
            std::sort(chosen.begin(), chosen.end(), std::greater<float>());
            require(std::equal(chosen.begin(), chosen.end(), sorted.begin()), "Wrong top score multiset");
            for (int i = 0; i < n; ++i) if (scores[i] > cutoff) expected.push_back(i);
            need = budget - int(expected.size());
            for (int i = 0; i < n; ++i) if (scores[i] == cutoff) {
                ++ties;
                if (int(expected.size()) < budget) expected.push_back(i);
            }
        } else {
            // No scores are written on the last dense row.
            for (int i = 0; i < n; ++i) expected.push_back(i);
        }
        require(expected == b, "Radix disagrees with the CPU order");
        auto sa = a, sb = b;
        std::sort(sa.begin(), sa.end());
        std::sort(sb.begin(), sb.end());
        int changed = 0, first = -1;
        for (int i = 0; i < Q; ++i) {
            auto as_float = [](uint16_t bits) { return std::bit_cast<float>(uint32_t(bits) << 16); };
            float delta = std::abs(as_float(x[i]) - as_float(y[i]));
            require(std::isfinite(delta), "Nonfinite attention");
            if (x[i] != y[i]) {
                if (!changed++) first = i;
                stats.peak = std::max(stats.peak, delta);
            }
        }
        if ((len == 2052 && !fi) || (changed && !stats.bf_rows) ||
            (sa != sb && !stats.sets) || (ties > need && !stats.ties)) {
            int j = int(std::mismatch(a.begin(), a.end(), b.begin()).first - a.begin());
            std::printf("example %s len=%d layer=%d score0=%.9g cutoff=%.9g tied=%d take=%d "
                        "same_set=%d", phases[phase], len, layer, scored ? scores[0] : 0,
                        cutoff, ties, need, sa == sb);
            if (j < int(a.size())) std::printf(" block[%d]=%d/%d", j, a[j], b[j]);
            if (first >= 0) std::printf(" bf16[%d]=%04x/%04x", first, x[first], y[first]);
            std::printf("\n");
        }
        ++stats.rows;
        stats.scored += scored != 0;
        stats.ties += ties > need;
        stats.sets += sa != sb;
        stats.order_only += sa == sb && a != b;
        stats.bf_rows += changed != 0;
        stats.elements += changed;
        auto& ref = cold.at((len - prefix - 1) * layers + fi);
        if (!phase) ref = {{scores, scores + scored}, a, {x, x + Q}};
        else {
            stats.cold_scores += !std::equal(scores, scores + scored, ref.scores.begin(), ref.scores.end());
            stats.cold_ids += ref.ids != a;
            stats.cold_bf += !std::equal(x, x + Q, ref.out.begin(), ref.out.end());
        }
        if (file.is_open()) {
            // Little-endian records: five i32 fields, scored f32, two lists
            // of complete block IDs (binary, radix), then two BF16[4096].
            int32_t header[] = {phase, len, layer, scored, int(a.size())};
            auto write = [&](const auto* p, size_t count) {
                file.write(reinterpret_cast<const char*>(p), count * sizeof(*p));
            };
            write(header, 5);
            write(scores, scored);
            write(a.data(), a.size());
            write(b.data(), b.size());
            write(x, Q);
            write(y, Q);
        }
    }
};

static double milliseconds(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

static void restore(Qwen4Model& m, const Qwen4StateSnapshot& snap) {
    require(m.restore_state_snapshot(snap) && m.state().cur_pos == prefix, "Restore failed");
    check(cudaGetLastError());
}

static void print_ids(const char* name, const Tokens& ids) {
    std::printf("%s greedy=", name);
    for (int id : ids) std::printf("%d,", id);
    std::printf("\n");
    check_stop(ids);
}

// Compare the entire continuation after a rejection. Only committed inputs
// are comparable with the cold trace. Later verifier rows used a wrong draft.
static Tokens replay(Qwen4Model& m, int first, int phase, const Tokens& serial,
                     bool& ok, VerifierTest* hook = nullptr, Evidence* evidence = nullptr) {
    Tokens out;
    auto collect = [&](int rows, int start, int committed) {
        require(m.state().cur_pos == start + committed, "Wrong committed length");
        if (!hook) return;
        hook->read(rows, start);
        int layers = int(hook->host.size());
        for (int j = 0; j < committed; ++j) for (int i = 0; i < layers; ++i)
            evidence->inspect(hook->host[i], phase, j, i, layers);
    };
    if (phase >= 2) {
        Tokens drafts(serial.begin(), serial.begin() + width - 1);
        if (phase == 3) drafts[2] ^= 1;
        out = m.verify_draft_tokens_greedy(first, drafts);
        require(!out.empty() && int(out.size()) <= width, "Bad verification batch");
        const int expected = phase == 2 ? width : 3;
        std::printf("%s committed=%zu expected=%d\n", phases[phase], out.size(), expected);
        ok &= int(out.size()) == expected;
        collect(width, prefix, int(out.size()));
    }
    while (int(out.size()) < steps) {
        int pos = m.state().cur_pos;
        int id = out.empty() ? first : out.back();
        out.push_back(m.forward_tokens(&id, 1));
        collect(1, pos, 1);
    }
    check(cudaGetLastError());
    require(m.state().cur_pos == ctx, "Short replay");
    return out;
}

// Use a fresh model so no captured copies or shadow kernels can be replayed.
// Warm the graph first, restore outside each sample, time all model layers
// through the final device-to-host greedy ID. No readback of activations here.
static bool control(ModelWeights& w, const Qwen4StateSnapshot& snap, bool radix,
                    int first, const Tokens& reference) {
    Qwen4Model m;
    require(!VerifierTest::active && m.init(w, ctx, chunk, KvCacheMode::K8V5, radix), "Control init failed");
    const char* name = radix ? "radix" : "binary";
    const int calls = VerifierTest::plain_calls;
    bool ok = true;
    restore(m, snap);
    auto serial = replay(m, first, 1, {}, ok);
    print_ids(name, serial);
    ok &= serial == reference;
    static_assert(prefix < S && S < ctx);
    require(VerifierTest::plain_calls == calls + 2 * m.state().num_full,
            "Expected one dense and one sparse decode graph");
    std::vector<double> times;
    Tokens actual(steps);
    int drift = 0;
    for (int run = 0; run < 5; ++run) {
        restore(m, snap);
        int id = first;
        const auto start = Clock::now();
        for (auto& next : actual) {
            next = m.forward_tokens(&id, 1);
            id = next;
        }
        times.push_back(milliseconds(start));
        check(cudaGetLastError());
        check_stop(actual);
        print_ids((std::string(name) + "_time" + std::to_string(run + 1)).c_str(), actual);
        require(m.state().cur_pos == ctx, "Short timing run");
        drift += actual != serial;
    }
    std::printf("%s decode_tokens=%d ms=", name, steps);
    for (double t : times) std::printf("%.3f,", t);
    std::sort(times.begin(), times.end());
    std::printf(" median_ms=%.3f tok_s=%.3f repeat_drift=%d vs_cold=%s\n",
                times[2], steps * 1000 / times[2], drift, serial == reference ? "EXACT" : "DIFF");
    ok &= drift == 0;
    for (int phase : {2, 3}) {
        restore(m, snap);
        auto verified = replay(m, first, phase, serial, ok);
        std::printf("%s %s vs_serial=%s\n", name, phases[phase], verified == serial ? "EXACT" : "DIFF");
        if (verified != serial) print_ids(phases[phase], verified);
        ok &= verified == serial;
    }
    require(VerifierTest::plain_calls == calls + 3 * m.state().num_full, "Unexpected graph recapture");
    return ok;
}

static bool run(ModelWeights& w, const Tokens& prompt, const char* output) {
    bool ok = true;
    Qwen4StateSnapshot snap;
    Tokens serial;
    int first;
    {
        Qwen4Model m;
        require(m.init(w, ctx, chunk, KvCacheMode::K8V5, false), "Model init failed");
        std::printf("K8V5 ctx=%d chunk=%d prefix=%d full_layers=%d greedy verifier_width=%d\n",
                    ctx, chunk, prefix, m.state().num_full, width);
        m.reset_state();
        const auto start = Clock::now();
        first = m.forward_tokens(prompt.data(), prefix);
        std::printf("dense_prefix_ms=%.3f pending=%d\n", milliseconds(start), first);
        check(cudaGetLastError());
        require(first >= 0 && first < w.vocab_size && m.state().cur_pos == prefix &&
                m.capture_state_snapshot(snap), "Prefix or snapshot failed");
        check_stop({first});
        VerifierTest hook(m);
        Evidence evidence(m.state().num_full, output);
        for (int phase = 0; phase < 4; ++phase) {
            if (phase) restore(m, snap);
            evidence.stats = {};
            auto ids = replay(m, first, phase, serial, ok, &hook, &evidence);
            print_ids(phases[phase], ids);
            if (!phase) {
                serial = ids;
                for (int id : serial) require(id >= 0 && id < w.vocab_size, "Invalid greedy ID");
                require(std::find(ids.begin(), ids.begin() + width - 1, M::EOS_TOKEN_ID) ==
                        ids.begin() + width - 1, "Early EOS prevents full acceptance");
            }
            require(evidence.stats.rows == m.state().num_full * steps &&
                    evidence.stats.scored == m.state().num_full * (steps - 1), "Incomplete coverage");
            ok &= evidence.stats.report(phase);
            ok &= ids == serial;
        }
        if (evidence.file.is_open()) {
            evidence.file.close();
            require(bool(evidence.file), "Evidence write failed");
        }
    }
    for (bool radix : {false, true}) ok &= control(w, snap, radix, first, serial);
    return ok;
}

}  // namespace qwen4

int main(int argc, char** argv) try {
    using namespace qwen4;
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    if (argc == 4 && std::string(argv[1]) == "--long-prompts") {
        Tokenizer tok;
        require(tok.load_from_json_file(argv[2]), "Tokenizer failed");
        require(std::filesystem::create_directory(argv[3]), "Need a fresh prompt directory");
        for (int n : {4096, 16384}) {
            auto ids = chat_input(tok, 1, n);
            auto dest = std::filesystem::path(argv[3]) / (std::to_string(n) + ".i32");
            std::ofstream f(dest, std::ios::binary);
            f.write(reinterpret_cast<const char*>(ids.data()), n * sizeof(int32_t));
            f.close();
            require(bool(f), "Failed to record long prompt");
        }
        return 0;
    }
    const bool export_ids = argc == 3 && std::string(argv[1]) == "--prompts";
    const bool suite = argc == 5;
    require(argc == 3 || argc == 4 || suite,
            "Usage: test_sparse_replay PACK.qbin TRACE_DIR [NEW_EVIDENCE_DIR [TOKENIZER]] "
            "or test_sparse_replay --prompts TOKENIZER or --long-prompts TOKENIZER NEW_DIR");
    std::vector<Tokens> prompts(1);
    if (suite || export_ids) {
        Tokenizer tok;
        require(tok.load_from_json_file(argv[export_ids ? 2 : 4]), "Tokenizer failed");
        for (int i = 1; i <= 3; ++i) {
            prompts.push_back(chat_input(tok, i));
            if (export_ids) print_ids(cases[i], prompts.back());
        }
        if (export_ids) return 0;
    }
    auto seed = verifier_test::trace_inputs(argv[2], M::VOCAB_SIZE);
    for (int i = 0; i < prefix; ++i) prompts[0].push_back(seed[i % seed.size()]);
    if (suite) require(std::filesystem::create_directory(argv[3]), "Need a fresh evidence root");
    ModelWeights w;
    auto start = Clock::now();
    require(w.load_from_qbin(argv[1], false), "Weight load failed");
    std::printf("load_ms=%.3f seed_tokens=%zu PLE=%s\n", milliseconds(start), seed.size(),
                w.layers.at(w.ple_layer_idx).ple.table_is_w4 ? "W4" : "W8");
    bool ok = true;
    for (size_t i = 0; i < prompts.size(); ++i) {
        chat = i > 0;
        std::printf("case=%s stop_check=%d\n", cases[i], chat);
        const auto dest = suite ? (std::filesystem::path(argv[3]) / cases[i]).string() :
                                  argc == 4 ? std::string(argv[3]) : std::string();
        bool exact = run(w, prompts[i], dest.empty() ? nullptr : dest.c_str());
        if (!dest.empty()) {
            std::ofstream f(std::filesystem::path(dest) / "prompt.i32", std::ios::binary);
            f.write(reinterpret_cast<const char*>(prompts[i].data()), prefix * sizeof(int32_t));
            f.close();
            require(bool(f), "Failed to record prompt");
        }
        ok &= exact;
    }
    std::printf("sparse_replay=%s\n", ok ? "EXACT" : "DIFF");
    return ok ? 0 : 1;
} catch (const std::exception& e) {
    std::fprintf(stderr, "Sparse replay failed: %s\n", e.what());
    return 2;
}
