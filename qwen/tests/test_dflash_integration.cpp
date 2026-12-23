#include "model.hpp"
#include "../../common/bench_tokens.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string_view>

namespace qwen {

struct VerifierTest {
    static void snapshots(QwenEngine& m);
    static bool warm(const QwenEngine& m) {
        return m.graph_t1_ && m.graph_ver_sample_[8] && m.graph_ver_sample_[7] && m.graph_ver_sample_[5];
    }
    static bool cold(const QwenEngine& m) {
        if (m.graph_t1_) return false;
        for (int i = 0; i <= m.MAX_T_VER; ++i)
            if (m.graph_ver_sample_[i] || m.graph_ver_greedy_[i]) return false;
        return true;
    }
    static bool detached(const QwenEngine& m) {
        return !m.has_dflash2() && !m.d_df_taps_ && !m.dflash2_.weight_bytes();
    }
    static auto rejection_row(const QwenEngine& m) { return m.read_logits_row(1); }
    static auto rings(const QwenEngine& m) {
        std::vector<uint8_t> bytes(m.dflash2_.ring_bytes());
        m.dflash2_.snapshot_rings(bytes.data(), cudaMemcpyDeviceToHost, m.stream_);
        if (cudaStreamSynchronize(m.stream_) != cudaSuccess)
            throw std::runtime_error("DFlash ring snapshot failed");
        return bytes;
    }
};

} // namespace qwen

namespace {

// Use the same comparison driver with engines predating the batching option.
template<class Engine>
Engine single_engine() {
    if constexpr (requires { Engine::Batching::Single; })
        return Engine(Engine::Batching::Single);
    else
        return Engine();
}

using Tokens = std::vector<int32_t>;
struct Run {
    Tokens ids;
    qwen::GenStats stats;
};

bool same_acceptance(const qwen::GenStats& a, const qwen::GenStats& b) {
    return a.draft_accepted == b.draft_accepted && a.draft_proposed == b.draft_proposed &&
           std::ranges::equal(a.draft_accepted_per_pos, b.draft_accepted_per_pos) &&
           std::ranges::equal(a.draft_proposed_per_pos, b.draft_proposed_per_pos) &&
           a.spec_suffix_steps == b.spec_suffix_steps &&
           a.spec_suffix_accepted == b.spec_suffix_accepted &&
           a.spec_suffix_proposed == b.spec_suffix_proposed;
}

void check_late_attach(qwen::QwenEngine& engine, const char* path) {
    using Check = qwen::VerifierTest;
    qwen::GenParams p;
    p.max_tokens = 3;
    p.stop_on_eos = false;
    p.enable_prefix_cache = false;
    p.temperature = 0.8f;
    p.top_k = 20;
    p.top_p = 0.95f;
    p.min_p = 0.02f;
    p.repetition_penalty = 1.25f;
    // BF16 rounds both seen logits to the same value. The first draws
    // (0.357, 0.305, 0.744) pick 198, accept 198, then reject 198 for 220.
    p.presence_penalty = -0x1p20f;
    p.seed = 17;
    Tokens ids;
    const Tokens expected{198, 198, 220};
    std::vector<float> serial[8];
    auto partial = [&](int k) {
        // One matching five-gram. Clip K=4 at the context boundary and
        // K=6 at the end of the matched continuation, leaving a slot free.
        Tokens input(engine.max_ctx() - (k == 4 ? 5 : 8), 198);
        input[input.size() - 4] = input[input.size() - (k == 6 ? 11 : 12)] = 220;
        if (!engine.has_dflash2()) {
            p.spec_suffix = false;
            engine.generate(input, p, ids);
            if (ids != expected) throw std::runtime_error("Unexpected serial sample");
            serial[k] = engine.last_logits();
        }
        p.spec_suffix = true;
        const auto s = engine.generate_concurrent(input, p, ids);
        if (ids != expected || s.draft_proposed || s.spec_suffix_steps != 1 ||
            s.spec_suffix_proposed != k || s.spec_suffix_accepted != 1 ||
            engine.cur_pos() != int(input.size()) + 2 || Check::rejection_row(engine) != serial[k])
            throw std::runtime_error("Sampled suffix partial rejection differs from serial decode");
        if (engine.has_dflash2()) {
            // Replay only the committed prefix without graph capture. Compare
            // every ring byte, including positions touched by rejected drafts.
            const auto speculative = Check::rings(engine);
            engine.reset_state();
            engine.forward_tokens(input.data(), int(input.size()), false);
            engine.forward_tokens(expected.data(), 2, false);
            if (Check::rings(engine) != speculative)
                throw std::runtime_error("DFlash partial commit wrote incorrect KV history");
        }
    };
    for (int k : {7, 6, 4}) partial(k);
    qwen::GenParams cached;
    cached.max_tokens = 1;
    cached.enable_prefix_cache = true;
    engine.generate_concurrent(Tokens(64, 198), cached, ids);
    if (!Check::warm(engine) || !engine.cur_pos() || !engine.prefix_cache_count())
        throw std::runtime_error("Late attachment requires warm graphs and a cached prefix");
    if (!engine.load_dflash2(path) || !Check::cold(engine) || engine.cur_pos() ||
        engine.prefix_cache_count() || engine.metrics_snapshot().kv_blocks_used ||
        engine.max_batch_slots() != 1)
        throw std::runtime_error("DFlash attachment failed to invalidate target state");
    for (int k : {4, 6, 7}) partial(k);
    std::puts("DFlash late attach PASS (sampled suffix 1/7, 1/6 and 1/4, rejection rows and rings EXACT)");
}

void check_target_reload(qwen::QwenEngine& engine, const char* pack, const char* draft) {
    using Check = qwen::VerifierTest;
    qwen::GenParams p;
    p.max_tokens = 8;
    p.stop_on_eos = false;
    const Tokens prompt(64, 198);
    Tokens expected, got;
    // Leave a scheduler, draft captures and a checkpoint on the old runtime.
    const auto before = engine.generate_concurrent(prompt, p, expected);
    if (!before.draft_proposed || expected.size() != 8 || !engine.prefix_cache_count())
        throw std::runtime_error("Missing DFlash state before target reload");
    if (!engine.init_from_qbin(pack, 128, true, false, qwen::KvCacheType::WHT4, 1) ||
        !Check::detached(engine) || !Check::cold(engine) || engine.weights().mtp.loaded ||
        engine.cur_pos() || engine.prefix_cache_count() || engine.metrics_snapshot().kv_blocks_used)
        throw std::runtime_error("Target reload retained prior runtime state");
    const auto serial = engine.generate_concurrent(prompt, p, got);
    if (serial.cached_tokens || serial.draft_proposed || got != expected)
        throw std::runtime_error("Target reload changed greedy output");
    if (engine.load_dflash2(pack) || !Check::detached(engine) || !engine.load_dflash2(draft))
        throw std::runtime_error("DFlash retry after invalid pack failed");
    const auto after = engine.generate_concurrent(prompt, p, got);
    if (after.cached_tokens || got != expected || !same_acceptance(before, after))
        throw std::runtime_error("Reattached DFlash changed output or acceptance");
    if (engine.init_from_qbin(draft, 128, true, false) || !Check::detached(engine) ||
        engine.load_dflash2(draft))
        throw std::runtime_error("Failed target reload left DFlash enabled or attachable");
    std::puts("DFlash target reload PASS (greedy IDs and reattached acceptance EXACT)");
}

} // namespace

void qwen::VerifierTest::snapshots(QwenEngine& m) {
    using Clock = std::chrono::steady_clock;
    auto ms = [](auto start, auto end) {
        return std::chrono::duration<double, std::milli>(end - start).count();
    };
    auto check = [](cudaError_t error) {
        if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
    };
    auto finish = [&] {
        m.wait_ckpt_inflight();
        check(cudaStreamSynchronize(m.stream_));
    };
    auto current = [&] {
        for (const auto& ck : m.prefix_checkpoints_)
            if (ck.tokens == m.active_tokens_) return ck.id;
        throw std::runtime_error("Missing DFlash checkpoint for active tokens");
    };
    // Read the live device state independently of the checkpoint's host layout.
    constexpr size_t conv = ModelConfig::NUM_LINEAR * 10240ULL * 3 * sizeof(__nv_bfloat16);
    constexpr size_t ssm = ModelConfig::NUM_LINEAR * 48ULL * 128 * 128 * sizeof(float);
    constexpr size_t hidden = 5120 * sizeof(__nv_bfloat16);
    auto read = [&](std::vector<uint8_t>& bytes) {
        finish();
        bytes.resize(conv + ssm + hidden + m.dflash2_.ring_bytes());
        auto* out = bytes.data();
        auto copy = [&](const void* src, size_t size) {
            check(cudaMemcpyAsync(out, src, size, cudaMemcpyDeviceToHost, m.stream_));
            out += size;
        };
        copy(m.conv_state_buf_, conv);
        copy(m.ssm_state_buf_, ssm);
        copy(m.d_cur_last_hid_, hidden);
        m.dflash2_.snapshot_rings(out, cudaMemcpyDeviceToHost, m.stream_);
        check(cudaStreamSynchronize(m.stream_));
    };
    struct Save { uint64_t id; double submit, ready; };
    auto save = [&](bool keep) {
        const auto start = Clock::now();
        m.save_prefix_checkpoint(m.active_tokens_, false, keep);
        const auto queued = Clock::now();
        finish();
        const auto done = Clock::now();
        return Save{current(), ms(start, queued), ms(start, done)};
    };
    auto restore = [&](uint64_t id) {
        m.reset_state();
        check(cudaMemsetAsync(m.d_cur_last_hid_, 0xa5, hidden, m.stream_));
        finish();
        const auto start = Clock::now();
        m.restore_prefix_checkpoint(id);
        finish();
        const double elapsed = ms(start, Clock::now());
        if (current() != id || m.cur_pos() != int(m.active_tokens_.size()))
            throw std::runtime_error("Wrong DFlash checkpoint restored");
        return elapsed;
    };

    std::string text;
    for (int i = 0; i < 256; ++i)
        text += "Item " + std::to_string(i) +
                ". Read the next group of files and list the paths that changed since the previous revision.\n";
    const auto corpus = m.tokenizer().encode(text, true);
    GenParams p;
    p.max_tokens = 8;
    p.stop_on_eos = false;
    constexpr int trials = 7;
    auto median = [](auto values) {
        std::ranges::sort(values);
        return values[values.size() / 2];
    };
    std::vector<uint8_t> source, restored, generated;
    for (int n : {64, 1024, 2113, 4096}) {
        if (int(corpus.size()) < n + 11) throw std::runtime_error("Short DFlash fixture");
        const Tokens prompt(corpus.begin(), corpus.begin() + n + 11);
        m.clear_prefix_cache();
        m.reset_state();
        m.forward_tokens(prompt.data(), n - 1, false);
        const auto base = save(true);
        m.forward_tokens(prompt.data() + n - 1, 1, false);
        read(source);
        Tokens live, resumed;
        const auto before = m.generate(prompt, p, live);
        const auto logits = m.last_logits();
        read(generated);
        if (before.cached_tokens != n || !before.draft_proposed || live.size() != size_t(p.max_tokens))
            throw std::runtime_error("Uninterrupted DFlash continuation failed");
        restore(current());
        read(restored);
        if (restored != generated) throw std::runtime_error("Generated DFlash state changed on restore");

        // The pinned n-1 prefix forces a fresh last KV page on every replay.
        // Warm up by evicting the generated tip, then replace the same key
        // with new page epochs. Identical-page cache hits would skip the DMA.
        std::array<double, trials> submit{}, ready{}, load{}, roundtrip{};
        uint64_t previous = current();
        for (int i = -1; i < trials; ++i) {
            restore(base.id);
            m.forward_tokens(prompt.data() + n - 1, 1, false);
            const auto tip = save(false);
            if (tip.id == previous) throw std::runtime_error("DFlash benchmark skipped checkpoint save");
            previous = tip.id;
            const double elapsed = restore(tip.id);
            read(restored);
            if (restored != source) throw std::runtime_error("DFlash prefix state changed on restore");
            if (i >= 0) {
                submit[i] = tip.submit;
                ready[i] = tip.ready;
                load[i] = elapsed;
                roundtrip[i] = tip.ready + elapsed;
            }
        }
        m.reset_state();
        const auto after = m.generate(prompt, p, resumed);
        const auto replay = m.last_logits();
        read(restored);
        if (after.cached_tokens != n || resumed != live || !same_acceptance(before, after) ||
            restored != generated || std::memcmp(logits.data(), replay.data(), logits.size() * sizeof(float)))
            throw std::runtime_error("DFlash continuation changed after checkpoint restore");
        std::printf("DFlash snapshots n=%d bytes=%zu trials=%d digest=%016llx accepted=%d/%d EXACT "
                    "first_n=%d first_submit_ms=%.3f first_ready_ms=%.3f "
                    "submit_p50_ms=%.3f ready_p50_ms=%.3f restore_p50_ms=%.3f pair_p50_ms=%.3f\n",
                    n, source.size(), trials, cuda_engines::token_digest(live),
                    before.draft_accepted, before.draft_proposed, n - 1, base.submit, base.ready,
                    median(submit), median(ready), median(load), median(roundtrip));
    }
}

int main(int argc, char** argv) {
    const bool late = argc == 4 && std::string_view(argv[3]) == "--late";
    const bool snapshots = argc == 4 && std::string_view(argv[3]) == "--snapshots";
    const bool edges = late || (argc == 4 && std::string_view(argv[3]) == "--edges");
    if (argc != 3 && !edges && !snapshots) {
        std::fprintf(stderr, "Usage: test_dflash_integration PACK.qbin DFLASH.dfbin [--edges|--late|--snapshots]\n");
        return 2;
    }
    auto engine = late ? qwen::QwenEngine() : single_engine<qwen::QwenEngine>();
    // Exercise dropping optional MTP weights on the --late target reload.
    const int ctx = snapshots ? 8192 : edges ? 128 : 262144;
    const int slots = snapshots ? 2 : late ? 1 : edges ? 0 : 4;
    if (!engine.init_from_qbin(argv[1], ctx, true, late, qwen::KvCacheType::WHT4, slots)) return 1;
    if (late) check_late_attach(engine, argv[2]);
    else if (!engine.load_dflash2(argv[2])) return 1;
    if (snapshots) {
        qwen::VerifierTest::snapshots(engine);
        return 0;
    }
    auto other = engine.tokenizer().encode(engine.tokenizer().format_chat(
        {{"user", "Explain binary search and give its Python implementation."}}, false, true), true);
    auto run = [&](const char* name, const Tokens& input, const qwen::GenParams& p,
                   bool suffix_only = false) {
        if (input.size() + size_t(p.max_tokens) > size_t(engine.max_ctx()))
            throw std::runtime_error("DFlash fixture exceeds context");
        Run r;
        r.stats = engine.generate(input, p, r.ids);
        const auto& s = r.stats;
        if (engine.cur_pos() > engine.max_ctx())
            throw std::runtime_error("DFlash commit exceeds context");
        if (r.ids.size() != size_t(p.max_tokens) || s.gen_tokens != p.max_tokens)
            throw std::runtime_error("DFlash output length mismatch");
        if (p.temperature > 0 && (s.cached_tokens != 0 ||
            (suffix_only ? s.spec_suffix_accepted == 0 : s.draft_proposed == 0)))
            throw std::runtime_error("DFlash sampled graph replay failed");
        for (int32_t token : r.ids) {
            if (token < 0 || token >= qwen::ModelConfig::VOCAB_SIZE)
                throw std::runtime_error("DFlash emitted invalid token");
        }
        std::printf("DFlash %s seed=%llu temp=%g top_k=%d top_p=%g min_p=%g presence=%g "
                    "repetition=%g tokens=%d digest=%016llx accepted=%d/%d suffix=%d/%d "
                    "suffix_steps=%d cached=%d\n",
                    name, static_cast<unsigned long long>(p.seed), p.temperature, p.top_k, p.top_p,
                    p.min_p, p.presence_penalty, p.repetition_penalty, s.gen_tokens,
                    cuda_engines::token_digest(r.ids), s.draft_accepted, s.draft_proposed,
                    s.spec_suffix_accepted, s.spec_suffix_proposed, s.spec_suffix_steps, s.cached_tokens);
        return r;
    };
    qwen::GenParams params;
    params.seed = 42;
    params.stop_on_eos = false;
    if (edges) {
        // Two outputs force exactly one verification. The pending anchor and
        // K proposals occupy every remaining slot, including the last KV page.
        params.max_tokens = 2;
        params.enable_prefix_cache = false;
        auto check_width = [&](const char* name, const Tokens& input, const qwen::GenParams& p) {
            const int k = engine.max_ctx() - int(input.size()) - 1;
            const auto result = run(name, input, p);
            const auto& s = result.stats;
            if (s.draft_proposed != k || s.spec_suffix_steps != 0 ||
                engine.cur_pos() != int(input.size()) + 1 + s.draft_accepted)
                throw std::runtime_error("DFlash wrong tail draft or commit length");
            for (int i = 0; i < 8; ++i)
                if (s.draft_proposed_per_pos[i] != int(i < k))
                    throw std::runtime_error("DFlash wrong tail proposal positions");
            return result;
        };
        auto point = params;
        point.temperature = 0.6f;
        point.top_k = 1;
        for (int k : {7, 1, 2, 7}) {
            Tokens input(engine.max_ctx() - k - 1, 198);
            if (other.size() > input.size()) throw std::runtime_error("DFlash tail prompt too long");
            std::copy(other.begin(), other.end(), input.end() - other.size());
            const auto greedy = check_width("edge_greedy", input, params);
            if (check_width("edge_top1", input, point).ids != greedy.ids)
                throw std::runtime_error("DFlash tail top-k 1 differs from greedy");
        }

        // As in penalty_history.hpp, the only seen token gets a large boost.
        // A repeated five-gram offers four suffix proposals. Use the same
        // verifier width for DFlash and suffix to compare the full anchor row.
        const Tokens repeated(engine.max_ctx() - 5, 198);
        params.temperature = 0.8f;
        params.top_k = 20;
        params.top_p = 0.95f;
        params.min_p = 0.02f;
        params.presence_penalty = -64.0f;
        params.repetition_penalty = 1.25f;
        const auto control = check_width("edge_penalties", repeated, params);
        const auto anchor = engine.last_logits();
        params.spec_suffix = true;
        params.max_tokens = 5;
        const auto suffix = run("edge_suffix", repeated, params, true);
        if (suffix.stats.draft_proposed != 0 || suffix.stats.spec_suffix_steps != 1 ||
            suffix.stats.spec_suffix_proposed != 4 || suffix.stats.spec_suffix_accepted != 4 ||
            control.ids != Tokens(2, 198) || suffix.ids != Tokens(5, 198) ||
            engine.cur_pos() != engine.max_ctx() || engine.last_logits() != anchor)
            throw std::runtime_error("DFlash sampled suffix penalties or final commit mismatch");
        std::puts("DFlash edges PASS (K=7,1,2,7 and penalized suffix 4/4, anchor row EXACT)");
        if (late) check_target_reload(engine, argv[1], argv[2]);
        return 0;
    }

    std::string context;
    for (int paragraph = 0; paragraph < 240; ++paragraph)
        context += "Reference: files are grouped by their SHA-256 digest. Read files in bounded chunks.\n";
    auto prompt = engine.tokenizer().encode(engine.tokenizer().format_chat(
        {{"user", context + "Write the Python function for computing a file digest."}}, false, true), true);
    params.max_tokens = 64;
    params.spec_suffix = true;
    const auto first = run("greedy_initial", prompt, params);
    const auto alternate = run("greedy_control", other, params);
    const auto cached = run("greedy_restore", prompt, params);
    if (first.ids != cached.ids || cached.stats.cached_tokens <= 0 || prompt.size() <= 2048)
        throw std::runtime_error("DFlash prefix restore or ring-wrap parity failed");
    std::printf("DFlash prefix restore: %d cached of %zu prompt tokens; 64/64 EXACT\n",
                cached.stats.cached_tokens, prompt.size());
    params.enable_prefix_cache = false;
    params.temperature = 0.6f;
    params.top_p = 0.95f;
    params.top_k = 20;
    params.presence_penalty = 1.5f;
    const auto initial = run("sample_initial", other, params);
    auto changed = params;
    changed.temperature = 0.9f;
    run("sample_hot", other, changed);
    changed.top_k = 96;
    changed.top_p = 0.83f;
    changed.min_p = 0.02f;
    changed.presence_penalty = 0.75f;
    changed.repetition_penalty = 1.15f;
    run("sample_filtered", other, changed);

    // Remain on the sampled path, but collapse its distribution to the greedy token.
    auto point = params;
    point.top_k = 1;
    point.top_p = 1.0f;
    point.presence_penalty = 0;
    if (run("sample_top1", other, point).ids != alternate.ids)
        throw std::runtime_error("DFlash top-k 1 differs from greedy");

    const auto replay = run("sample_replay", other, params);
    if (initial.ids != replay.ids || !same_acceptance(initial.stats, replay.stats))
        throw std::runtime_error("DFlash fixed-seed replay changed output or acceptance");
    std::printf("DFlash integration PASS (initial prompt=%d)\n", first.stats.prompt_tokens);
}

