#include "../../common/utf8.hpp"
#include "generation.hpp"
#include "http_server.hpp"
#include "model.hpp"
#include "tokenizer.hpp"
#include "vision.hpp"
#include "weights.hpp"
#include "../../common/bench_tokens.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <future>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace qwen4;

// Verification may fail before launch (empty) or in the one-token fallback (-1).
static bool valid_step(const std::vector<int32_t>& tokens) {
    return !tokens.empty() && std::all_of(tokens.begin(), tokens.end(), [](int32_t t) { return t >= 0; });
}

static int inference_error(const char* operation) {
    fprintf(stderr, "%s failed. Check --ctx and --paged-kv-tokens.\n", operation);
    return 1;
}

// Cross the first sparse row (2,052 tokens) inside a verification graph.
// Feed known greedy drafts, then force a rejection to check rollback as well.
static bool check_sparse_replay(Qwen4Model& model, bool boundaries = false) {
    constexpr int width = 8;
    const int prefix = ModelConfig::IDX_MAX_SELECTED - (boundaries ? width : 1);
    std::vector<int32_t> prompt(prefix);
    for (int i = 0; i < prefix; ++i) prompt[i] = 100 + i;
    model.reset_state();
    int32_t first = model.forward_tokens(prompt.data(), prompt.size());
    if (first < 0) return false;
    Qwen4StateSnapshot snap;
    if (!model.capture_state_snapshot(snap)) return false;
    std::vector<int32_t> expected;
    int32_t token = first;
    for (int i = 0; i < 16; ++i) {
        token = model.forward_tokens(&token, 1);
        if (token < 0) return false;
        expected.push_back(token);
        if (token == ModelConfig::EOS_TOKEN_ID) break;
    }
    if (expected.size() < (boundaries ? 16 : 8)) return false;
    // Synthetic weights cannot emit EOS. Replay the last dense span, first
    // mixed span, fully sparse span and the earlier dense graph after restore.
    for (int offset : {0, 1, 8, 0}) {
      for (int reject : {7, 2}) {
        if (!model.restore_state_snapshot(snap)) return false;
        int32_t current = first;
        for (int i = 0; i < offset; ++i) {
            current = model.forward_tokens(&current, 1);
            if (current != expected[i]) return false;
        }
        auto begin = expected.begin() + offset;
        std::vector<int32_t> drafts(begin, begin + 7);
        if (reject < 7) drafts[reject] ^= 1;
        auto actual = model.verify_draft_tokens_greedy(current, drafts);
        if (!valid_step(actual) || actual.size() != static_cast<size_t>(reject + 1)) return false;
        while (offset + actual.size() < expected.size()) {
            const int32_t next = model.forward_tokens(&actual.back(), 1);
            if (next < 0) return false;
            actual.push_back(next);
        }
        if (!std::equal(actual.begin(), actual.end(), begin, expected.end())) return false;
      }
      if (!boundaries) break;
    }
    return true;
}

static int run_self_test() {
    printf("=== Qwen4-35B-A3B End-to-End Self-Test ===\n");
    ModelWeights w;
    if (!w.init_synthetic(/*num_layers=*/4, /*num_experts=*/16, /*vocab_size=*/4096,
                          /*ple_rows_per_head=*/64, /*load_mtp=*/true)) {
        fprintf(stderr, "Failed to init synthetic weights\n");
        return 1;
    }
    printf("Synthetic weights: VRAM=%.1f MiB, Host UVA=%.1f MiB\n",
           static_cast<double>(w.vram_bytes) / (1024.0 * 1024.0),
           static_cast<double>(w.host_uva_bytes) / (1024.0 * 1024.0));

    const std::vector<int32_t> prompt = {12, 34, 56, 78, 90, 123, 234, 345, 456};
    const char* mode_names[] = {"bf16", "int8", "wht4", "k8v4", "k8v5"};
    const KvCacheMode modes[] = {KvCacheMode::BF16, KvCacheMode::INT8, KvCacheMode::WHT4, KvCacheMode::K8V4, KvCacheMode::K8V5};

    for (int m = 0; m < static_cast<int>(std::size(modes)); ++m) {
        Qwen4Model model;
        if (!model.init(w, /*max_seq=*/256, /*max_chunk=*/32, modes[m])) {
            fprintf(stderr, "Model init failed for kv_mode=%s\n", mode_names[m]);
            return 1;
        }

        // 1. Single-shot prefill of all 9 tokens
        std::vector<float> logits_prefill;
        int32_t tok_prefill = model.forward_tokens(prompt.data(), static_cast<int>(prompt.size()), &logits_prefill);
        if (tok_prefill < 0) return inference_error("Self-test prefill");

        // 2. Token-by-token streaming decode of the same 9 tokens
        model.reset_state();
        std::vector<float> logits_stream;
        int32_t tok_stream = -1;
        for (size_t i = 0; i < prompt.size(); ++i) {
            tok_stream = model.forward_tokens(&prompt[i], 1, (i + 1 == prompt.size()) ? &logits_stream : nullptr);
            if (tok_stream < 0) return inference_error("Self-test decode");
        }

        if (logits_prefill.empty() || logits_stream.size() != logits_prefill.size()) {
            fprintf(stderr, "Missing or inconsistent logits for kv_mode=%s\n", mode_names[m]);
            return 1;
        }
        float max_diff = 0.0f;
        for (size_t i = 0; i < logits_prefill.size(); ++i) {
            if (!std::isfinite(logits_prefill[i]) || !std::isfinite(logits_stream[i])) {
                fprintf(stderr, "FAIL: non-finite logit at %zu for kv_mode=%s\n", i, mode_names[m]);
                return 1;
            }
            max_diff = std::max(max_diff, std::fabs(logits_prefill[i] - logits_stream[i]));
        }

        // 3. Bit-exact MTP=0 vs MTP=3 speculative decode (12 tokens, exercising rollback of GDN/PLE/QSA!)
        model.reset_state();
        int32_t t0 = model.forward_tokens(prompt.data(), static_cast<int>(prompt.size()));
        if (t0 < 0) return inference_error("Self-test prefill");
        std::vector<int32_t> seq_base = {t0};
        for (int s = 1; s < 12; ++s) {
            t0 = model.forward_tokens(&t0, 1);
            if (t0 < 0) return inference_error("Self-test decode");
            seq_base.push_back(t0);
        }

        model.reset_state();
        int32_t tm = model.forward_tokens(prompt.data(), static_cast<int>(prompt.size()));
        if (tm < 0) return inference_error("Self-test MTP prefill");
        std::vector<int32_t> seq_mtp = {tm};
        while (seq_mtp.size() < 12) {
            auto emitted = model.decode_step_mtp_greedy(tm, /*num_draft=*/3);
            if (!valid_step(emitted)) return inference_error("Self-test MTP decode");
            for (int32_t tok : emitted) {
                if (seq_mtp.size() < 12) seq_mtp.push_back(tok);
            }
            tm = emitted.back();
        }
        bool mtp_exact = (seq_base == seq_mtp);

        // 4. Bit-exact prefix state snapshot save/restore round-trip
        model.reset_state();
        if (model.forward_tokens(prompt.data(), 5) < 0) return inference_error("Self-test prefix");
        Qwen4StateSnapshot snap;
        bool snap_ok = model.capture_state_snapshot(snap) &&
                       snap.total_bytes() == model.state().snapshot_bytes(snap.cur_pos);
        // Compare identical chunk shapes to isolate restore from prefill rounding.
        std::vector<float> logits_split;
        int32_t tok_split = model.forward_tokens(prompt.data() + 5, static_cast<int>(prompt.size() - 5), &logits_split);
        if (tok_split < 0) return inference_error("Self-test split prefill");
        model.reset_state();
        snap_ok = snap_ok && model.restore_state_snapshot(snap);
        std::vector<float> logits_snap;
        int32_t tok_snap = model.forward_tokens(prompt.data() + 5, static_cast<int>(prompt.size() - 5), &logits_snap);
        if (tok_snap < 0) return inference_error("Self-test restored prefill");
        float snap_diff = 0.0f;
        if (snap_ok && logits_snap.size() == logits_prefill.size()) {
            for (size_t i = 0; i < logits_snap.size(); ++i) {
                snap_diff = std::max(snap_diff, std::fabs(logits_snap[i] - logits_prefill[i]));
            }
        } else {
            snap_ok = false;
        }
        bool snap_exact = snap_ok && tok_snap == tok_split && logits_split.size() == logits_snap.size() &&
                          std::memcmp(logits_split.data(), logits_snap.data(), logits_snap.size() * sizeof(float)) == 0;
        bool split_ok = tok_snap == tok_prefill && snap_diff <= 0.05f &&
                        std::all_of(logits_snap.begin(), logits_snap.end(), [](float x) { return std::isfinite(x); });

        printf("  [kv=%-4s] prefill_tok=%4d stream_tok=%4d max_logit_diff=%.5f mtp3_12tok=%s split_diff=%.5f restore=%s ",
               mode_names[m], tok_prefill, tok_stream, max_diff, mtp_exact ? "EXACT" : "MISMATCH", snap_diff, snap_exact ? "EXACT" : "MISMATCH");
        if (tok_prefill != tok_stream || max_diff > 0.05f || !mtp_exact || !snap_exact || !split_ok) {
            printf("FAIL\n");
            if (!mtp_exact) {
                for (size_t i = 0; i < seq_base.size(); ++i) {
                    if (seq_base[i] != seq_mtp[i]) {
                        fprintf(stderr, "    first mismatch at step %zu: base=%d mtp=%d\n", i, seq_base[i], seq_mtp[i]);
                        break;
                    }
                }
            }
            return 1;
        }
        printf("PASS\n");
    }

    Qwen4Model sparse;
    if (!sparse.init(w, 2112, 128, KvCacheMode::WHT4, true) || !check_sparse_replay(sparse, true)) {
        fprintf(stderr, "Radix sparse verification or rollback mismatch\n");
        return 1;
    }
    printf("  Radix QSA sparse verification, restore and rollback: EXACT\n");
    printf("QWEN4 SELF-TEST PASSED!\n");
    return 0;
}

static void print_usage(const char* prog) {
    printf("Usage: %s [options]\n"
           "  --self-test                 Run synthetic 4-layer end-to-end verification (BF16/INT8/WHT4 + MTP)\n"
           "  --model <dir> --pack <out>  Pack Qwen/Qwen4-35B-A3B BF16 safetensors to .qbin v1\n"
           "  --model <dir> --pack-vision <out.vbin>  Pack Qwen4 ViT weights to .vbin\n"
           "  --ple-quant <w4|w8>         PLE n-gram table quantization for --pack (default: w4 = 9.8 GiB)\n"
           "  --qbin <path>               Load packed .qbin v1 weights\n"
           "  --vision-host <path.vbin>   Stream BF16 vision layers from pinned host memory\n"
           "  --vision <path.vbin>        Load packed .vbin vision encoder weights\n"
           "  --tokenizer <path>          Load tokenizer.json (from tokenizer-compat/tokenizer.json)\n"
           "  --serve                     Run OpenAI-compatible HTTP/SSE server (/v1/chat/completions)\n"
           "  --parallel-text             Serve two full-context requests using shared weights (requires --mtp 0)\n"
           "  --reuse-prefix              Enable multi-slot LRU prefix cache (--serve --mtp 0)\n"
           "  --prefix-cache-slots <N>    Max host-RAM prefix snapshot slots (default: 16)\n"
           "  --prefix-cache-mb <MB>      Max host-RAM prefix cache budget in MiB (default: 2048)\n"
           "  --reasoning-budget <N>      Force </think> after N thinking tokens (default: 0 = unlimited)\n"
           "  --host <addr>               Server bind host (default: 0.0.0.0)\n"
           "  --served-model-name <name>  Model ID returned by HTTP endpoints\n"
           "  --max-inflight <N>          Maximum admitted connections (default: 64)\n"
           "  --port <port>               Server port (default: 8080)\n"
           "  --prompt <text>             Generate response for a user prompt (uses Qwen4 chat encoder)\n"
           "  --sample                    Sample --prompt with chat defaults (otherwise greedy)\n"
           "  --seed <N>                  Unsigned sampling seed (default: clock)\n"
           "  --effort <xhigh|high|low|off>  Reasoning effort (default: high)\n"
           "  --mtp <0..7>                Number of MTP speculative draft steps (default: 1)\n"
           "  --dflash2 <dir>             Load DFlash 2 drafter dir (config.json + model.safetensors)\n"
           "  --dflash2-shortlist         Score only the first 98304 IDs for draft proposals\n"
           "  --dflash2-drafts <1..7>     Most drafts verified per step. The drafter's confidence picks how many (default: 5)\n"
           "  --max-tokens <N>            Max generated tokens (default: 512)\n"
           "  --ctx <N>                   Max context length (default: 32768)\n"
           "  --swift-dense-w8 <path>     Swift W8 projection overlay for the matching W4 pack\n"
           "  --swift-peer-w8 <path>      Second resident Swift overlay, with half the workers\n"
           "  --peer-model-name <name>    Second HTTP model ID. Both IDs must be explicit and distinct\n"
           "  --host-table <path>         Keep the PLE table in this /dev/shm file for the next start\n"
           "  --kv-cache <bf16|int8|wht4|k8v4|k8v5> KV cache format (default: int8)\n"
           "  --bench <N>                 Run N decode steps benchmark on loaded model\n"
           "  --profile                   Run CUDA-event per-component profiling breakdown\n"
           "  --tensor-prefill            Compatibility flag. Eligible batches already use Tensor Cores.\n"
           "  --prefill-chunk <N>         Prefill chunk size (64..2048, multiple of 64, default 512)\n"
           "  --parallel-workers <N>      Number of concurrent text workers (1..8, requires --serve --mtp 0)\n"
           "  --paged-kv-tokens <M>       Share one paged KV pool of M tokens across all workers (0 = static)\n"
           "  --fast-verify               Use Tensor Core verification. Rounding and generated tokens may change.\n"
           "  --radix-qsa                 Use deterministic radix selection for sparse attention\n"
           "  --bench-suite               Run single-load full benchmark suite (prefill, decode, MTP 0..4)\n",
           prog);
}

int main(int argc, char** argv) {
    bool self_test = false;
    bool ple_w4 = true;
    bool serve = false;
    bool sample = false, has_seed = false;
    uint64_t seed = 0;
    int parallel_workers = 1;
    int prefill_chunk = 512;
    int paged_kv_tokens = 0;
    bool fast_verify = false;
    bool reuse_prefix = false;
    bool spec_suffix = false;
    bool do_profile = false;
    bool radix_qsa = false, tensor_prefill = false;
    bool do_bench_suite = false;
    bool vision_host = false;
    std::string dense_path, table_path, model_dir, pack_out, pack_vision_out, qbin_path, vision_path, tokenizer_path, prompt_text, dflash2_dir;
    std::string effort = "high", served_name, peer_path, peer_name;
    std::string host = "0.0.0.0";
    int port = 8080;
    int max_inflight = ServerConfig{}.max_inflight;
    int ctx = 32768;
    int bench_steps = 0;
    int mtp_steps = ServerConfig{}.default_mtp_steps;
    int dflash2_drafts = 5;
    bool dflash2_shortlist = false;
    int max_tokens = 512;
    int prefix_cache_slots = 16;
    size_t prefix_cache_max_mb = 2048;
    int reasoning_budget = 0;
    KvCacheMode kv_mode = KvCacheMode::INT8;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--self-test") {
            self_test = true;
        } else if (arg == "--serve") {
            serve = true;
        } else if (arg == "--swift-dense-w8" && i + 1 < argc) {
            dense_path = argv[++i];
        } else if (arg == "--swift-peer-w8" && i + 1 < argc) {
            peer_path = argv[++i];
        } else if (arg == "--peer-model-name" && i + 1 < argc) {
            peer_name = argv[++i];
        } else if (arg == "--host-table" && i + 1 < argc) {
            table_path = argv[++i];
        } else if (arg == "--parallel-text") {
            parallel_workers = std::max(parallel_workers, 2);
        } else if (arg == "--parallel-workers" && i + 1 < argc) {
            parallel_workers = std::atoi(argv[++i]);
        } else if (arg == "--prefill-chunk" && i + 1 < argc) {
            prefill_chunk = std::atoi(argv[++i]);
        } else if (arg == "--paged-kv-tokens" && i + 1 < argc) {
            paged_kv_tokens = std::atoi(argv[++i]);
        } else if (arg == "--fast-verify") {
            fast_verify = true;
        } else if (arg == "--reuse-prefix") {
            reuse_prefix = true;
        } else if (arg == "--spec-suffix") {
            spec_suffix = true;
        } else if (arg == "--prefix-cache-slots" && i + 1 < argc) {
            prefix_cache_slots = std::atoi(argv[++i]);
        } else if (arg == "--prefix-cache-mb" && i + 1 < argc) {
            prefix_cache_max_mb = static_cast<size_t>(std::strtoull(argv[++i], nullptr, 10));
        } else if (arg == "--reasoning-budget" && i + 1 < argc) {
            reasoning_budget = std::atoi(argv[++i]);
        } else if (arg == "--host" && i + 1 < argc) {
            host = argv[++i];
        } else if (arg == "--served-model-name" && i + 1 < argc) {
            served_name = argv[++i];
        } else if (arg == "--max-inflight") {
            const char* value = i + 1 < argc ? argv[++i] : "";
            const char* end = value + std::strlen(value);
            auto result = std::from_chars(value, end, max_inflight);
            if (result.ec != std::errc{} || result.ptr != end || max_inflight < 1) {
                fprintf(stderr, "--max-inflight requires an integer >= 1\n");
                return 1;
            }
        } else if (arg == "--port" && i + 1 < argc) {
            port = std::atoi(argv[++i]);
        } else if ((arg == "--vision" || arg == "--vision-host") && i + 1 < argc) {
            vision_host = arg == "--vision-host";
            vision_path = argv[++i];
        } else if (arg == "--model" && i + 1 < argc) {
            model_dir = argv[++i];
        } else if (arg == "--pack" && i + 1 < argc) {
            pack_out = argv[++i];
        } else if (arg == "--pack-vision" && i + 1 < argc) {
            pack_vision_out = argv[++i];
        } else if (arg == "--ple-quant" && i + 1 < argc) {
            std::string q = argv[++i];
            if (q == "w4") ple_w4 = true;
            else if (q == "w8") ple_w4 = false;
            else { fprintf(stderr, "Unknown --ple-quant: %s\n", q.c_str()); return 1; }
        } else if (arg == "--qbin" && i + 1 < argc) {
            qbin_path = argv[++i];
        } else if (arg == "--tokenizer" && i + 1 < argc) {
            tokenizer_path = argv[++i];
        } else if (arg == "--prompt" && i + 1 < argc) {
            prompt_text = argv[++i];
        } else if (arg == "--sample") {
            sample = true;
        } else if (arg == "--seed" && i + 1 < argc) {
            const char* value = argv[++i];
            const char* end = value + std::strlen(value);
            auto result = std::from_chars(value, end, seed);
            if (result.ec != std::errc{} || result.ptr != end) {
                fprintf(stderr, "--seed requires an unsigned integer\n");
                return 1;
            }
            has_seed = true;
        } else if (arg == "--effort" && i + 1 < argc) {
            effort = argv[++i];
        } else if (arg == "--mtp" && i + 1 < argc) {
            mtp_steps = std::atoi(argv[++i]);
        } else if (arg == "--dflash2" && i + 1 < argc) {
            dflash2_dir = argv[++i];
        } else if (arg == "--dflash2-shortlist") {
            dflash2_shortlist = true;
        } else if (arg == "--dflash2-drafts" && i + 1 < argc) {
            dflash2_drafts = std::atoi(argv[++i]);
        } else if (arg == "--max-tokens" && i + 1 < argc) {
            max_tokens = std::atoi(argv[++i]);
        } else if (arg == "--ctx" && i + 1 < argc) {
            ctx = std::atoi(argv[++i]);
        } else if (arg == "--kv-cache" && i + 1 < argc) {
            std::string m = argv[++i];
            if (m == "bf16") kv_mode = KvCacheMode::BF16;
            else if (m == "int8") kv_mode = KvCacheMode::INT8;
            else if (m == "k8v4") kv_mode = KvCacheMode::K8V4;
            else if (m == "k8v5") kv_mode = KvCacheMode::K8V5;
            else if (m == "wht4") kv_mode = KvCacheMode::WHT4;
            else { fprintf(stderr, "Unknown --kv-cache: %s\n", m.c_str()); return 1; }
        } else if (arg == "--bench" && i + 1 < argc) {
            bench_steps = std::atoi(argv[++i]);
        } else if (arg == "--profile") {
            do_profile = true;
        } else if (arg == "--tensor-prefill") {
            tensor_prefill = true;
        } else if (arg == "--radix-qsa") {
            radix_qsa = true;
        } else if (arg == "--bench-suite") {
            do_bench_suite = true;
        } else if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else {
            fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
            print_usage(argv[0]);
            return 1;
        }
    }

    if (has_seed && !sample) {
        fprintf(stderr, "--seed requires --sample\n");
        return 1;
    }
    if (sample && (prompt_text.empty() || serve || self_test || do_bench_suite ||
                   bench_steps || do_profile || !pack_out.empty() || !pack_vision_out.empty())) {
        fprintf(stderr, "--sample is only for --prompt generation\n");
        return 1;
    }
    if (dflash2_drafts < 1 || dflash2_drafts > 7) {
        fprintf(stderr, "--dflash2-drafts must be between 1 and 7\n");
        return 1;
    }
    if (dflash2_shortlist && dflash2_dir.empty()) {
        fprintf(stderr, "--dflash2-shortlist requires --dflash2\n");
        return 1;
    }
    if (!dense_path.empty() && (qbin_path.empty() || mtp_steps != 0 ||
                                 (do_bench_suite && (serve || !prompt_text.empty())))) {
        fprintf(stderr, "Swift W8 requires matching --qbin and --mtp 0. Run --bench-suite separately.\n");
        return 1;
    }
    if (parallel_workers < 1 || parallel_workers > Qwen4Model::MAX_BATCH_DECODE) {
        fprintf(stderr, "--parallel-workers must be between 1 and %d\n", Qwen4Model::MAX_BATCH_DECODE);
        return 1;
    }
    if ((!peer_path.empty() || !peer_name.empty()) &&
        (!serve || peer_path.empty() || dense_path.empty() || served_name.empty() ||
         peer_name.empty() || served_name == peer_name || parallel_workers % 2 || paged_kv_tokens <= 0)) {
        fprintf(stderr, "Swift peer requires --serve, both W8 overlays, two distinct model IDs, "
                        "even --parallel-workers and positive --paged-kv-tokens\n");
        return 1;
    }
    if (!peer_path.empty() && reuse_prefix && (prefix_cache_slots < 2 || prefix_cache_max_mb < 2)) {
        fprintf(stderr, "Swift peer splits --reuse-prefix across both profiles. Provide at least two slots and 2 MiB.\n");
        return 1;
    }
    if (prefill_chunk < 64 || prefill_chunk > 2048 || (prefill_chunk % 64) != 0) {
        fprintf(stderr, "--prefill-chunk must be between 64 and 2048 and a multiple of 64\n");
        return 1;
    }
    if (parallel_workers > 1 && (!serve || mtp_steps != 0)) {
        fprintf(stderr, "--parallel-text / --parallel-workers > 1 requires --serve --mtp 0\n");
        return 1;
    }
    if (reuse_prefix && (!serve || mtp_steps != 0)) {
        fprintf(stderr, "--reuse-prefix requires --serve --mtp 0\n");
        return 1;
    }
    if (self_test) {
        return run_self_test();
    }

    if (!model_dir.empty() && !pack_vision_out.empty()) {
        return VisionEncoder::pack_from_hf(model_dir, pack_vision_out) ? 0 : 1;
    }

    if (!model_dir.empty() && !pack_out.empty()) {
        return ModelWeights::pack_to_qbin(model_dir, pack_out, ple_w4) ? 0 : 1;
    }

    if (!qbin_path.empty()) {
        if (ctx <= 0 || (bench_steps > 0 && bench_steps >= ctx)) {
            fprintf(stderr, "Context must be positive and accommodate BOS plus benchmark steps\n");
            return 1;
        }
        ModelWeights w;
        // Both CLI generation and HTTP serving use the process-wide draft depth.
        const bool load_mtp = ((do_profile || do_bench_suite) && dense_path.empty()) || (mtp_steps > 0 && !sample && (serve || !prompt_text.empty()));
        // The small files load next to the pack, which takes seconds.
        DFlash2Drafter dflash2;
        VisionEncoder vision;
        Tokenizer tok;
        std::future<bool> dflash2_ready, vision_ready, tok_ready;
        if (!dflash2_dir.empty())
            dflash2_ready = std::async(std::launch::async, [&] {
                return dflash2.load(dflash2_dir, /*max_commit_chunk=*/prefill_chunk, dflash2_shortlist);
            });
        if (!vision_path.empty())
            vision_ready = std::async(std::launch::async, [&] { return vision.load_vbin(vision_path, vision_host); });
        if (serve && !tokenizer_path.empty())
            tok_ready = std::async(std::launch::async, [&] { return tok.load_from_json_file(tokenizer_path); });
        if (!w.load_from_qbin(qbin_path, load_mtp, dense_path, table_path)) return 1;
        ModelWeights peer;
        if (!peer_path.empty() && !peer.load_swift_peer(w, peer_path)) {
            fprintf(stderr, "Failed to load a distinct Swift peer from %s\n", peer_path.c_str());
            return 1;
        }
        PagedKvPool kv_pool;
        PagedKvPool* kv_pool_ptr = nullptr;
        if (paged_kv_tokens > 0) {
            int n_full = 0;
            for (int l = 0; l < w.num_layers; ++l) if (w.layers[l].is_full) ++n_full;
            if (!kv_pool.init(paged_kv_tokens, n_full + (w.mtp.loaded ? 1 : 0), kv_mode)) {
                fprintf(stderr, "Failed to allocate shared PagedKvPool for %d tokens\n", paged_kv_tokens);
                return 1;
            }
            kv_pool_ptr = &kv_pool;
        }
        Qwen4Model model;
        if (!model.init(w, ctx, prefill_chunk, kv_mode, radix_qsa, tensor_prefill, kv_pool_ptr, fast_verify)) return 1;

        if (!dflash2_dir.empty()) {
            if (!dflash2_ready.get()) {
                fprintf(stderr, "Failed to load DFlash 2 drafter from %s\n", dflash2_dir.c_str());
                return 1;
            }
            if (!model.attach_dflash2(&dflash2)) {
                fprintf(stderr, "Failed to allocate DFlash 2 target taps\n");
                return 1;
            }
        }

        const VisionEncoder* vision_ptr = nullptr;
        if (!vision_path.empty()) {
            if (!vision_ready.get()) {
                fprintf(stderr, "Failed to load vision weights from %s\n", vision_path.c_str());
                return 1;
            }
            vision_ptr = &vision;
        }

        if (serve) {
            if (tokenizer_path.empty()) {
                fprintf(stderr, "--serve requires --tokenizer <path/to/tokenizer.json>\n");
                return 1;
            }
            if (!tok_ready.get()) {
                fprintf(stderr, "Failed to load tokenizer from %s\n", tokenizer_path.c_str());
                return 1;
            }
            ServerConfig scfg;
            if (!served_name.empty()) scfg.model_name = served_name;
            scfg.default_effort = effort;
            scfg.host = host;
            scfg.port = port;
            scfg.max_inflight = max_inflight;
            scfg.default_mtp_steps = mtp_steps;
            scfg.dflash2_drafts = dflash2_drafts;
            scfg.spec_suffix = spec_suffix;
            scfg.reuse_prefix = reuse_prefix;
            scfg.prefix_cache_slots = prefix_cache_slots;
            scfg.prefix_cache_max_mb = prefix_cache_max_mb;
            scfg.default_reasoning_budget = reasoning_budget;
            std::vector<std::unique_ptr<Qwen4Model>> extra_models;
            std::vector<std::unique_ptr<DFlash2Drafter>> extra_drafts;
            std::vector<Qwen4Model*> workers{&model}, peer_workers;
            for (int wi = 1; wi < parallel_workers; ++wi) {
                auto wm = std::make_unique<Qwen4Model>();
                const bool is_peer = !peer_name.empty() && wi >= parallel_workers / 2;
                if (!wm->init(is_peer ? peer : w, ctx, prefill_chunk, kv_mode, radix_qsa, tensor_prefill, kv_pool_ptr, fast_verify) ||
                    cudaGetLastError() != cudaSuccess) {
                    fprintf(stderr, "Failed to allocate text worker %d/%d at context %d\n", wi + 1, parallel_workers, ctx);
                    return 1;
                }
                if (dflash2.loaded()) {
                    auto wd = std::make_unique<DFlash2Drafter>();
                    if (!wd->init_worker(dflash2) || !wm->attach_dflash2(wd.get())) {
                        fprintf(stderr, "Failed to initialize DFlash 2 worker %d/%d\n", wi + 1, parallel_workers);
                        return 1;
                    }
                    extra_drafts.push_back(std::move(wd));
                }
                (is_peer ? peer_workers : workers).push_back(wm.get());
                extra_models.push_back(std::move(wm));
            }
            return run_http_server(tok, vision_ptr, scfg, workers, peer_name, peer_workers) ? 0 : 1;
        }

        if (!prompt_text.empty()) {
            if (tokenizer_path.empty()) {
                fprintf(stderr, "--prompt requires --tokenizer <path/to/tokenizer.json>\n");
                return 1;
            }
            Tokenizer tok;
            if (!tok.load_from_json_file(tokenizer_path)) {
                fprintf(stderr, "Failed to load tokenizer from %s\n", tokenizer_path.c_str());
                return 1;
            }
            ChatFormatOptions opts;
            opts.reasoning_effort = effort;
            opts.add_generation_prompt = true;
            auto prompt_ids = tok.encode_chat_tokens({{"user", prompt_text}}, opts);

            max_tokens = completion_limit(ctx, prompt_ids.size(), max_tokens);
            if (max_tokens <= 0) {
                fprintf(stderr, "Need a positive token limit and room for generation in context\n");
                return 1;
            }

            const auto sp = chat_sampling_defaults(Tokenizer::normalize_reasoning_effort(opts) != "off");
            uint64_t rng = has_seed ? seed : static_cast<uint64_t>(
                std::chrono::steady_clock::now().time_since_epoch().count());
            std::vector<int32_t> history;
            if (sample) model.reset_sampling_seen();
            auto t_prefill0 = std::chrono::steady_clock::now();
            int32_t cur = model.forward_tokens(prompt_ids.data(), static_cast<int>(prompt_ids.size()));
            if (sample && cur >= 0) cur = model.sample_last_logits_gpu(sp, history, rng);
            auto t_prefill1 = std::chrono::steady_clock::now();
            if (cur < 0) return inference_error("Prompt prefill");

            engines::Utf8Stream utf8;
            int generated = 0;
            int steps = 0;
            DraftSchedule schedule(dflash2.loaded() ? dflash2_drafts : 0);
            Qwen4Model::SuffixMatcher suffix_matcher;
            std::vector<int32_t> suffix_drafts;
            int suffix_cooldown = 0;
            if (spec_suffix) suffix_matcher.reset(prompt_ids);
            auto t_gen0 = std::chrono::steady_clock::now();
            auto emit_token = [&](int32_t id) {
                std::string piece = utf8.push(tok.decode_token_bytes(id, /*skip_special=*/false));
                if (!piece.empty()) { fwrite(piece.data(), 1, piece.size(), stdout); fflush(stdout); }
                if (spec_suffix) suffix_matcher.push(id);
                if (sample) {
                    history.push_back(id);
                    model.mark_sampling_seen(id);
                }
                ++generated;
            };
            while (generated < max_tokens && !tok.is_eos(cur)) {
                emit_token(cur);
                if (generated >= max_tokens) break;
                const int depth = draft_limit(max_tokens - generated);
                std::vector<int32_t> emitted;
                ++steps;
                if (spec_suffix && suffix_cooldown == 0 &&
                    suffix_matcher.propose(cur, depth, depth, suffix_drafts)) {
                    emitted = sample
                        ? model.verify_draft_tokens_sampled(cur, suffix_drafts, sp, history, rng)
                        : model.verify_draft_tokens_greedy(cur, suffix_drafts);
                    if (emitted.size() < 3) suffix_cooldown = 8;
                } else {
                    if (suffix_cooldown > 0) --suffix_cooldown;
                    if (int drafts = schedule.next(depth)) {
                        emitted = sample
                            ? model.decode_step_dflash2_sampled(cur, drafts, sp, history, rng, &schedule)
                            : model.decode_step_dflash2_greedy(cur, drafts, &schedule);
                        schedule.observe(static_cast<int>(emitted.size()));
                    } else if (depth && !dflash2.loaded() && mtp_steps > 0 && w.mtp.loaded) {
                        emitted = model.decode_step_mtp_greedy(cur, std::min(depth, mtp_steps));
                    } else {
                        cur = sample ? model.forward_token_and_sample(cur, sp, history, rng)
                                     : model.forward_tokens(&cur, 1);
                        if (cur < 0) return inference_error("Prompt decode");
                        continue;
                    }
                }
                if (!valid_step(emitted)) return inference_error("Prompt verification");
                cur = emitted.back();
                for (size_t i = 0; i + 1 < emitted.size(); ++i) {
                    if (tok.is_eos(emitted[i])) { cur = emitted[i]; break; }
                    emit_token(emitted[i]);
                }
            }
            std::string tail = utf8.flush();
            if (!tail.empty()) fwrite(tail.data(), 1, tail.size(), stdout);
            printf("\n");
            auto t_gen1 = std::chrono::steady_clock::now();
            double pre_ms = std::chrono::duration<double, std::milli>(t_prefill1 - t_prefill0).count();
            double gen_s = std::chrono::duration<double>(t_gen1 - t_gen0).count();
            fprintf(stderr, "[prefill: %zu tok in %.1f ms (%.1f tok/s) | decode: %d tok in %.2f s (%.1f tok/s, %.2f tok/step)]\n",
                    prompt_ids.size(), pre_ms, 1000.0 * prompt_ids.size() / std::max(pre_ms, 1e-3),
                    generated, gen_s, generated / std::max(gen_s, 1e-6),
                    steps > 0 ? static_cast<double>(generated) / steps : 1.0);
            return 0;
        }

        if (do_profile) {
            // The profiler uses fixed spans and directly indexes physical KV rows.
            const int sparse_target = (ctx >= 16384 + prefill_chunk + 16) ? 16384 : 3000;
            const int pos = std::min(sparse_target, ctx - prefill_chunk - 16);
            const int rows = std::max({64 + 8, pos + prefill_chunk, prefill_chunk});
            if (pos < 0 || ctx < rows || model.state().kv_capacity < rows) {
                fprintf(stderr, "--profile needs at least %d context and physical KV rows\n", rows);
                return 1;
            }
            model.profile_breakdown(pos);
        }

        if (do_bench_suite) {
            bool suite_ok = true;
            printf("\n================ QWEN4 BENCHMARK SUITE ================\n");
            // 1. Prefill + decode benchmarks (including long-context 16k/32k/64k/128k when ctx allows)
            for (int pp : {128, 1024, 4096, 16384, 32768, 65536, 131072}) {
                if (pp + 16 >= ctx) continue;
                std::vector<int32_t> ptoks(pp);
                for (int i = 0; i < pp; ++i) ptoks[i] = 1000 + (i % 5000);
                model.reset_state();
                // Warmup 16 tokens if pp==128
                if (pp == 128) {
                    if (model.forward_tokens(ptoks.data(), 16) < 0) return inference_error("Benchmark warmup");
                    model.reset_state();
                }
                auto t0 = std::chrono::steady_clock::now();
                int32_t last = model.forward_tokens(ptoks.data(), pp);
                auto t1 = std::chrono::steady_clock::now();
                if (last < 0) return inference_error("Benchmark prefill");
                double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                printf("  PREFILL pp=%-6d : %8.2f ms (%8.1f tok/s) [tok=%d]\n",
                       pp, ms, 1000.0 * pp / std::max(ms, 1e-3), last);

                if ((pp == 128 || pp == 4096 || pp == 16384 || pp == 32768 || pp == 65536 || pp == 131072) && pp + 129 <= ctx) {
                    constexpr int tg = 128;
                    int32_t decoded[tg];
                    int32_t cur = last;
                    cur = model.forward_tokens(&cur, 1);  // warmup decode graph
                    if (cur < 0) return inference_error("Benchmark decode warmup");
                    auto d0 = std::chrono::steady_clock::now();
                    for (int s = 0; s < tg; ++s) {
                        cur = model.forward_tokens(&cur, 1);
                        if (cur < 0) return inference_error("Benchmark decode");
                        decoded[s] = cur;
                    }
                    auto d1 = std::chrono::steady_clock::now();
                    double dms = std::chrono::duration<double, std::milli>(d1 - d0).count();
                    printf("  DECODE  ctx=%-6d tg=%d (mtp=0) : %7.2f ms (%6.2f ms/tok, %6.1f tok/s) [tok=%d] hash=%016llx\n",
                           pp, tg, dms, dms / tg, 1000.0 * tg / std::max(dms, 1e-3), cur,
                           cuda_engines::token_digest(decoded));
                }
            }

            if (radix_qsa && ctx >= 2066) {
                bool exact = check_sparse_replay(model);
                printf("  Radix QSA sparse verification, restore and rollback: %s\n",
                       exact ? "EXACT" : "MISMATCH!");
                suite_ok = suite_ok && exact;
            }

            // 2. Real prompt MTP sweep (0..4) with exact greedy token parity check
            if (!tokenizer_path.empty()) {
                Tokenizer tok;
                if (tok.load_from_json_file(tokenizer_path)) {
                    const char* names[3] = {"chat", "code", "math"};
                    const char* prompts[3] = {
                        "Explain in two sentences why MoE transformers are fast at inference.",
                        "Write a Python function that merges two sorted lists without modifying either input. Explain its time complexity.",
                        "What is the sum of the first 75 positive odd numbers? Prove the formula you use."
                    };
                    ChatFormatOptions opts;
                    opts.reasoning_effort = effort;
                    opts.add_generation_prompt = true;
                    for (int pi = 0; pi < 3; ++pi) {
                        auto pids = tok.encode_chat_tokens({{"user", prompts[pi]}}, opts);
                        if (completion_limit(ctx, pids.size(), 128) != 128) {
                            fprintf(stderr, "Insufficient context for %s parity benchmark\n", names[pi]);
                            return 1;
                        }
                        std::vector<int32_t> base_out;
                        for (int depth = 0; depth <= 4; ++depth) {
                            if (depth > 0 && !w.mtp.loaded) break;
                            model.reset_state();
                            int32_t cur = model.forward_tokens(pids.data(), static_cast<int>(pids.size()));
                            if (cur < 0) return inference_error("MTP benchmark prefill");
                            std::vector<int32_t> seq;
                            int steps = 0;
                            auto g0 = std::chrono::steady_clock::now();
                            while (static_cast<int>(seq.size()) < 128 && !tok.is_eos(cur)) {
                                seq.push_back(cur);
                                if (static_cast<int>(seq.size()) >= 128) break;
                                if (depth > 0) {
                                    auto em = model.decode_step_mtp_greedy(cur, std::min(depth, draft_limit(128 - static_cast<int>(seq.size()))));
                                    if (!valid_step(em)) return inference_error("MTP benchmark verification");
                                    ++steps;
                                    cur = em.back();
                                    for (size_t k = 0; k + 1 < em.size() && static_cast<int>(seq.size()) < 128; ++k) {
                                        if (tok.is_eos(em[k])) { cur = em[k]; break; }
                                        seq.push_back(em[k]);
                                    }
                                } else {
                                    cur = model.forward_tokens(&cur, 1);
                                    if (cur < 0) return inference_error("Serial benchmark decode");
                                    ++steps;
                                }
                            }
                            auto g1 = std::chrono::steady_clock::now();
                            double gs = std::chrono::duration<double>(g1 - g0).count();
                            bool exact = true;
                            if (depth == 0) base_out = seq;
                            else exact = (seq == base_out);
                            suite_ok = suite_ok && exact;
                            printf("  MTP %-4s depth=%d : %3zu tok in %5.2fs (%6.1f tok/s, %4.2f tok/step) parity=%s hash=%016llx\n",
                                   names[pi], depth, seq.size(), gs, seq.size() / std::max(gs, 1e-6),
                                   steps > 0 ? static_cast<double>(seq.size()) / steps : 1.0,
                                   exact ? "EXACT" : "MISMATCH!", cuda_engines::token_digest(seq));
                        }
                        if (dflash2.loaded()) {
                            for (int df_d : {1, 2, 3, 4, 7, 0}) {  // 0 is the adaptive schedule
                                DraftSchedule schedule(dflash2_drafts);
                                model.reset_state();
                                int32_t cur = model.forward_tokens(pids.data(), static_cast<int>(pids.size()));
                                if (cur < 0) return inference_error("DFlash 2 benchmark prefill");
                                std::vector<int32_t> seq;
                                int steps = 0;
                                auto g0 = std::chrono::steady_clock::now();
                                while (static_cast<int>(seq.size()) < 128 && !tok.is_eos(cur)) {
                                    seq.push_back(cur);
                                    if (static_cast<int>(seq.size()) >= 128) break;
                                    const int limit = draft_limit(128 - static_cast<int>(seq.size()));
                                    std::vector<int32_t> em;
                                    if (df_d) {
                                        em = model.decode_step_dflash2_greedy(cur, std::min(df_d, limit));
                                    } else if (const int drafts = schedule.next(limit)) {
                                        em = model.decode_step_dflash2_greedy(cur, drafts, &schedule);
                                        schedule.observe(static_cast<int>(em.size()));
                                    } else {
                                        em = {model.forward_tokens(&cur, 1)};
                                    }
                                    if (!valid_step(em)) return inference_error("DFlash 2 benchmark verification");
                                    ++steps;
                                    cur = em.back();
                                    for (size_t k = 0; k + 1 < em.size() && static_cast<int>(seq.size()) < 128; ++k) {
                                        if (tok.is_eos(em[k])) { cur = em[k]; break; }
                                        seq.push_back(em[k]);
                                    }
                                }
                                auto g1 = std::chrono::steady_clock::now();
                                double gs = std::chrono::duration<double>(g1 - g0).count();
                                bool exact = (seq == base_out);
                                suite_ok = suite_ok && exact;
                                printf("  DF2 %-4s draft=%s : %3zu tok in %5.2fs (%6.1f tok/s, %4.2f tok/step) parity=%s hash=%016llx\n",
                                       names[pi], df_d ? std::to_string(df_d).c_str() : "auto", seq.size(), gs, seq.size() / std::max(gs, 1e-6),
                                       steps > 0 ? static_cast<double>(seq.size()) / steps : 1.0,
                                       exact ? "EXACT" : "MISMATCH!", cuda_engines::token_digest(seq));
                            }
                        }
                    }
                } else {
                    fprintf(stderr, "Failed to load benchmark tokenizer: %s\n", tokenizer_path.c_str());
                    suite_ok = false;
                }
            }
            printf("=======================================================\n");
            return suite_ok ? 0 : 1;
        }

        if (bench_steps > 0) {
            model.reset_state();
            int32_t tok = ModelConfig::BOS_TOKEN_ID;
            tok = model.forward_tokens(&tok, 1);
            if (tok < 0) return inference_error("Benchmark BOS prefill");
            DraftSchedule schedule(dflash2.loaded() ? dflash2_drafts : 0);
            int steps = 0;
            auto t0 = std::chrono::steady_clock::now();
            for (int generated = 0; generated < bench_steps; ++steps) {
                if (int drafts = schedule.next(draft_limit(bench_steps - generated))) {
                    auto batch = model.decode_step_dflash2_greedy(tok, drafts, &schedule);
                    if (!valid_step(batch)) return inference_error("DFlash 2 benchmark verification");
                    generated += static_cast<int>(batch.size());
                    schedule.observe(static_cast<int>(batch.size()));
                    tok = batch.back();
                } else {
                    tok = model.forward_tokens(&tok, 1);
                    if (tok < 0) return inference_error("Benchmark decode");
                    ++generated;
                }
            }
            auto t1 = std::chrono::steady_clock::now();
            double sec = std::chrono::duration<double>(t1 - t0).count();
            printf("Bench: %d decode steps in %.3f s (%.2f tok/s, %.2f ms/tok, last_tok=%d)\n",
                   bench_steps, sec, bench_steps / sec, 1000.0 * sec / bench_steps, tok);
            if (dflash2.loaded())
                printf("DFlash 2: %d target passes, %.2f tokens/pass\n", steps, double(bench_steps) / steps);
        }
        return 0;
    }

    print_usage(argv[0]);
    return 0;
}
