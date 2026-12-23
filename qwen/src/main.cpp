#include "golden.hpp"
#include "http_server.hpp"
#include "model.hpp"
#include <fstream>
#include "tokenizer.hpp"
#include "../../common/bench_tokens.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <iostream>
#include <string>
#include <vector>

namespace {

void print_usage(const char* prog) {
    std::printf(
        "Usage: %s [options]\n"
        "  --model <dir>               Load safetensors model directory\n"
        "  --qbin <file>               Load pre-packed .qbin engine file\n"
        "  --pack <out.qbin>           Pack --model safetensors into .qbin v2 and exit\n"
        "  --pack-vision <dir> <vbin>  Pack BF16 vision weights and exit\n"
        "  --vision <vbin>             Load native image encoder\n"
        "  --vision-max-pixels <N>     Smart-resize pixel ceiling (default 1048576)\n"
        "  --draft-vocab <file>        Optional mtp_draft_vocab_ids.pt when packing Cyber/custom models\n"
        "  --ctx <N>                   Max context tokens (default: 32768; e.g. 262144)\n"
        "  --kv-cache <bf16|int8|wht4> KV cache precision (default: wht4 if ctx>196608, int8 if ctx>98304, else bf16)\n"
        "  --prefix-cache-slots <N>    Max prefix GDN checkpoints in pinned RAM (default: 16)\n"
        "  --host-kv-gb <F>            Pinned host-RAM KV spill budget in GiB (default: 0)\n"
        "  --embed-uva <0|1>           Keep embed_tokens in UVA host RAM (default: 1)\n"
        "  --dflash2 <file.dfbin>      Use W4A16 DFlash 2 speculative decoding\n"
        "  --tokens-out <path>        Save generated token IDs for exact comparison\n"
        "  --pack-dflash2 <dir> <out>  Pack DFlash 2 BF16 safetensors to W4A16\n"
        "  --mtp <0..7>                Speculative decoding MTP steps (default: 0)\n"
        "  --spec-suffix               Enable lossless hybrid suffix/n-gram speculation\n"
        "  --prompt <text>             Run single prompt\n"
        "  --max-tokens <N>            Max generated tokens (default: 256)\n"
        "  --temp <F>                  Sampling temperature (default: 0.0)\n"
        "  --top-p <F>                 Top-p nucleus filter (default: 1.0)\n"
        "  --top-k <N>                 Top-k filter (default: -1)\n"
        "  --min-p <F>                 Min-p relative threshold (default: 0.0)\n"
        "  --think                     Enable <think> reasoning by default\n"
        "  --reasoning-budget <N>      Force close </think> after N thinking tokens (default: -1)\n"
        "  --chat                      Interactive REPL (multi-turn prefix cached)\n"
        "  --serve                     Start OpenAI-compatible HTTP server\n"
        "  --host <ip>                 HTTP bind IP (default: 127.0.0.1)\n"
        "  --port <N>                  HTTP port (default: 8000)\n"
        "  --served-model-name <name>  Model ID reported by /v1/models (default: qwen3.8-pi)\n"
        "  --default-temp <F>          HTTP default temperature when omitted (default: 0.0)\n"
        "  --default-top-p <F>         HTTP default top_p when omitted (default: 1.0)\n"
        "  --default-max-tokens <N>    HTTP default max_tokens when omitted (default: 16384)\n"
        "  --api-key <key>             Optional Bearer API token required for HTTP POST/models\n"
        "  --verify-golden             Check Pi vLLM token fixtures and first logprob (abs <= 0.25)\n"
        "  --bench                     Run prefill & decode throughput benchmark\n"
        "  --self-test                 CPU/appliance sanity self-test (no GPU required)\n",
        prog);
}

int run_self_test() {
    int dev_count = 0;
    cudaError_t err = cudaGetDeviceCount(&dev_count);
    std::printf("qwen-cuda self-test: ok (cuda devices=%d, status=%s)\n",
                dev_count, cudaGetErrorString(err));
    return 0;
}

int run_verify_golden(qwen::QwenEngine& engine, int mtp_steps) {
    struct Golden {
        const char* name;
        const char* prompt;
        std::vector<int32_t> expected_prompt;
        std::vector<int32_t> expected_gen_prefix;
        bool full_exact;
        int max_tokens;
        int32_t top1_id;
        float top1_logprob;
    };

    std::vector<Golden> suite = {
        {
            "math_2plus2",
            "<|im_start|>user\nWhat is 2 + 2? Answer with just the number.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
            {248045, 846, 198, 3710, 369, 220, 17, 478, 220, 17, 30, 21134, 440, 1066, 279, 1324, 13, 248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271},
            {19, 248046},
            true,
            16,
            19,
            -0.0007177f,
        },
        {
            "python_fib",
            "<|im_start|>user\nWrite a 5-line Python fibonacci function.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
            {248045, 846, 198, 7734, 264, 220, 20, 8187, 12654, 73111, 709, 13, 248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271},
            {71093, 12305, 198, 727, 15336, 1393, 1590, 198, 262, 264, 11, 292, 283, 220, 15, 11, 220, 16, 198, 262, 364, 696, 303, 2020, 1393, 1590, 198, 285, 264, 11, 292, 283, 292, 11, 264, 478, 292, 198, 262, 460, 264, 198, 71093, 248046},
            true,
            64,
            71093,
            -0.5755f,
        },
        {
            "gpu_warp",
            "<|im_start|>user\nExplain what a GPU warp is in two sentences.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
            {248045, 846, 198, 814, 20139, 1092, 264, 21966, 44776, 369, 303, 1330, 22157, 13, 248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271},
            {32, 21966, 44776, 369, 264, 1809, 314, 220, 18, 17, 14145, 421, 513, 13145, 321},
            false,
            48,
            32,
            -0.01684f,
        },
    };

    int failures = 0;
    for (const auto& g : suite) {
        engine.reset_state();
        auto ptoks = engine.tokenizer().encode(g.prompt, true);
        if (ptoks != g.expected_prompt) {
            std::printf("FAIL [%s] prompt tokens mismatch\n", g.name);
            ++failures;
            continue;
        }

        engine.forward_tokens(ptoks.data(), static_cast<int>(ptoks.size()), true, false);
        auto top5 = engine.top_logprobs(5, 0);
        std::printf("[%s] 1st-tok top5:", g.name);
        for (auto [id, lp] : top5) std::printf(" %d:%.4f", id, lp);
        std::printf(" (expected %d:%.4f)\n", g.top1_id, g.top1_logprob);

        if (!qwen::matches_golden_top1(top5, g.top1_id, g.top1_logprob)) {
            std::printf("FAIL [%s] first token or logprob mismatch\n", g.name);
            ++failures;
            continue;
        }

        engine.reset_state();
        qwen::GenParams gp;
        gp.max_tokens = g.max_tokens;
        gp.temperature = 0.0f;
        gp.mtp_steps = mtp_steps;
        gp.enable_prefix_cache = false;
        std::vector<int32_t> out;
        auto st = engine.generate(ptoks, gp, out, nullptr);

        bool match = true;
        if (g.full_exact) {
            match = (out == g.expected_gen_prefix);
        } else {
            if (out.size() < g.expected_gen_prefix.size()) match = false;
            else {
                for (size_t i = 0; i < g.expected_gen_prefix.size(); ++i) {
                    if (out[i] != g.expected_gen_prefix[i]) { match = false; break; }
                }
            }
        }
        std::string txt = engine.tokenizer().decode(out, true);
        if (!match) {
            ++failures;
            std::printf("FAIL [%s] generated tokens mismatch (got %zu):\n  got: ", g.name, out.size());
            for (int32_t x : out) std::printf("%d ", x);
            std::printf("\n  text: %s\n", txt.c_str());
        } else {
            double dec_tps = (st.gen_tokens > 1 && st.decode_ms > 0)
                ? (st.gen_tokens - 1) * 1000.0 / st.decode_ms : 0.0;
            std::printf("PASS [%s] (%d gen tok, prefill=%.1fms, decode=%.1fms, %.1f tok/s, draft=%d/%d)\n  text: %s\n",
                        g.name, st.gen_tokens, st.prefill_ms, st.decode_ms, dec_tps,
                        st.draft_accepted, st.draft_proposed, txt.c_str());
        }
    }
    return failures == 0 ? 0 : 1;
}

int run_bench(qwen::QwenEngine& engine, int mtp_steps, float temp, bool spec_suffix,
              float top_p, int top_k, float min_p) {
    std::printf("=== Benchmark (ctx=%d, kv=%s, mtp=%d, suffix=%s, temp=%.2f, fused=%s, uva=%s) ===\n",
                engine.max_ctx(),
                qwen::kv_cache_type_name(engine.kv_type()),
                mtp_steps, spec_suffix ? "on" : "off", temp,
                engine.weights().has_fused_qkv ? "yes" : "no",
                engine.weights().embed_is_uva ? "yes" : "no");

    for (int pp_len : {128, 512, 1024, 2048}) {
        engine.reset_state();
        std::vector<int32_t> prompt(pp_len, 220);
        prompt[0] = 248045;
        qwen::GenParams gp;
        gp.max_tokens = 128;
        gp.temperature = temp;
        gp.top_p = top_p;
        gp.top_k = top_k;
        gp.min_p = min_p;
        gp.mtp_steps = mtp_steps;
        gp.spec_suffix = spec_suffix;
        gp.stop_on_eos = false;
        gp.enable_prefix_cache = false;
        std::vector<int32_t> out;
        auto st = engine.generate(prompt, gp, out, nullptr);
        double pp_tps = pp_len * 1000.0 / st.prefill_ms;
        double tg_tps = (st.gen_tokens - 1) * 1000.0 / st.decode_ms;
        std::printf("pp=%4d tg=%3d | prefill=%.1f ms (%.1f tok/s) | decode=%.1f ms (%.1f tok/s) | draft=%d/%d",
                    pp_len, st.gen_tokens, st.prefill_ms, pp_tps, st.decode_ms, tg_tps,
                    st.draft_accepted, st.draft_proposed);
        if (mtp_steps > 0 || engine.has_dflash2()) {
            std::printf(" pos=[");
            for (int d = 0; d < (engine.has_dflash2() ? 7 : mtp_steps) && d < 7; ++d) {
                if (d > 0) std::printf(" ");
                std::printf("%d/%d", st.draft_accepted_per_pos[d], st.draft_proposed_per_pos[d]);
            }
            std::printf("]");
        }
        std::printf(" hash=%016llx\n", cuda_engines::token_digest(out));
    }
    return 0;
}

int run_repl(qwen::QwenEngine& engine, int mtp_steps, bool spec_suffix, int reasoning_budget,
             float temp, float top_p, int top_k, float min_p, bool think) {
    std::printf("qwen-cuda REPL (ctx=%d, kv=%s, mtp=%d, suffix=%s, temp=%.2f, think=%s, budget=%d)\n"
                "Commands: /clear, /think, /nothink, /temp <v>, /stats, /quit\n",
                engine.max_ctx(),
                engine.kv_type() == qwen::KvCacheType::INT8 ? "int8" : "bf16",
                mtp_steps, spec_suffix ? "on" : "off", temp, think ? "on" : "off", reasoning_budget);
    std::vector<qwen::ChatMessage> history;
    qwen::GenStats last_st{};

    while (true) {
        std::printf("\n> ");
        std::fflush(stdout);
        std::string line;
        if (!std::getline(std::cin, line)) break;
        if (line.empty()) continue;
        if (line == "/quit" || line == "/exit") break;
        if (line == "/clear" || line == "/reset") {
            history.clear();
            engine.reset_state();
            std::printf("[cleared]\n");
            continue;
        }
        if (line == "/think") { think = true; std::printf("[think=on]\n"); continue; }
        if (line == "/nothink") { think = false; std::printf("[think=off]\n"); continue; }
        if (line.rfind("/temp ", 0) == 0) {
            const float value = std::strtof(line.c_str() + 6, nullptr);
            if (!qwen::GenParams::valid_temperature(value)) {
                std::fprintf(stderr, "Invalid sampling temperature or reciprocal\n");
                continue;
            }
            temp = value;
            std::printf("[temp=%.2f]\n", temp);
            continue;
        }
        if (line == "/stats") {
            double tg = last_st.decode_ms > 0 ? (last_st.gen_tokens - 1) * 1000.0 / last_st.decode_ms : 0;
            std::printf("last: prompt=%d (cached=%d) gen=%d prefill=%.1fms decode=%.1fms (%.1f tok/s) draft=%d/%d pos=%d/%d\n",
                        last_st.prompt_tokens, last_st.cached_tokens, last_st.gen_tokens,
                        last_st.prefill_ms, last_st.decode_ms, tg,
                        last_st.draft_accepted, last_st.draft_proposed,
                        engine.cur_pos(), engine.max_ctx());
            continue;
        }

        history.push_back({"user", line});
        qwen::ChatFormatOptions cf_opts;
        cf_opts.enable_thinking = think;
        cf_opts.add_generation_prompt = true;
        cf_opts.preserve_thinking = think;
        std::string prompt = engine.tokenizer().format_chat_ex(history, cf_opts);
        auto ptoks = engine.tokenizer().encode(prompt, true);

        qwen::GenParams gp;
        gp.max_tokens = 2048;
        gp.temperature = temp;
        gp.top_p = top_p;
        gp.top_k = top_k;
        gp.min_p = min_p;
        gp.mtp_steps = mtp_steps;
        gp.spec_suffix = spec_suffix;
        gp.reasoning_budget = reasoning_budget;
        gp.start_in_thinking = think;
        gp.seed = static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
        std::vector<int32_t> out_toks;
        std::string reply;
        last_st = engine.generate(ptoks, gp, out_toks,
            [&](int32_t, const std::string& piece) -> bool {
                std::fwrite(piece.data(), 1, piece.size(), stdout);
                std::fflush(stdout);
                reply += piece;
                return true;
            });
        std::printf("\n");
        history.push_back({"assistant", reply});
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    std::string model_dir;
    std::string qbin_path;
    std::string pack_out, vision_path;
    std::string draft_vocab_path;
    std::string prompt_text;
    qwen::ServerConfig srv_cfg;
    std::string kv_cache_arg;
    int prefix_cache_slots = 16;
    double host_kv_gb = 0.0;
    int ctx = 32768;
    int embed_uva = 1;
    std::string dflash2_path;
    std::string tokens_out;
    int mtp_steps = 0;
    bool spec_suffix = false;
    int reasoning_budget = -1;
    int max_tokens = 256;
    float temp = 0.0f;
    float top_p = 1.0f;
    int top_k = -1;
    float min_p = 0.0f;
    bool think = false;
    bool do_chat = false;
    bool do_serve = false;
    bool do_verify = false;
    bool do_bench = false;
    bool do_self_test = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next_val = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", flag);
                std::exit(1);
            }
            return argv[++i];
        };
        auto next_float = [&](const char* flag) {
            const auto raw = next_val(flag);
            char* end;
            const float value = std::strtof(raw.c_str(), &end);
            if (end == raw.c_str() || *end || !std::isfinite(value)) {
                std::fprintf(stderr, "Expected a finite number for %s\n", flag);
                std::exit(1);
            }
            return value;
        };
        if (a == "--help" || a == "-h") { print_usage(argv[0]); return 0; }
        else if (a == "--model") model_dir = next_val("--model");
        else if (a == "--qbin") qbin_path = next_val("--qbin");
        else if (a == "--dflash2") dflash2_path = next_val("--dflash2");
        else if (a == "--tokens-out") tokens_out = next_val("--tokens-out");
        else if (a == "--pack-dflash2") {
            auto dir = next_val("--pack-dflash2");
            auto path = next_val("--pack-dflash2");
            return qwen::DFlash2Drafter::pack(dir, path) ? 0 : 1;
        }
        else if (a == "--pack-vision") {
            auto dir = next_val("--pack-vision");
            auto path = next_val("--pack-vision");
            return qwen::VisionEncoder::pack_from_hf(dir,path) ? 0 : 1;
        }
        else if (a == "--vision") vision_path = next_val("--vision");
        else if (a == "--vision-max-pixels") {
            const auto arg = next_val("--vision-max-pixels");
            char* end;
            long n = std::strtol(arg.c_str(),&end,10);
            if (*end || n < 65536 || n > 100000000) {
                std::fprintf(stderr,"--vision-max-pixels must be between 65536 and 100000000\n");
                return 1;
            }
            srv_cfg.vision_max_pixels = int(n);
        }
        else if (a == "--pack") pack_out = next_val("--pack");
        else if (a == "--draft-vocab") draft_vocab_path = next_val("--draft-vocab");
        else if (a == "--ctx") ctx = std::atoi(next_val("--ctx").c_str());
        else if (a == "--kv-cache") kv_cache_arg = next_val("--kv-cache");
        else if (a == "--prefix-cache-slots") prefix_cache_slots = std::atoi(next_val("--prefix-cache-slots").c_str());
        else if (a == "--host-kv-gb") host_kv_gb = std::strtod(next_val("--host-kv-gb").c_str(), nullptr);
        else if (a == "--embed-uva") embed_uva = std::atoi(next_val("--embed-uva").c_str());
        else if (a == "--mtp") mtp_steps = std::atoi(next_val("--mtp").c_str());
        else if (a == "--spec-suffix") { spec_suffix = true; srv_cfg.default_spec_suffix = true; }
        else if (a == "--prompt") prompt_text = next_val("--prompt");
        else if (a == "--max-tokens") max_tokens = std::atoi(next_val("--max-tokens").c_str());
        else if (a == "--temp") temp = next_float("--temp");
        else if (a == "--top-p") top_p = next_float("--top-p");
        else if (a == "--top-k") top_k = std::atoi(next_val("--top-k").c_str());
        else if (a == "--min-p") min_p = next_float("--min-p");
        else if (a == "--think") { think = true; srv_cfg.default_think = true; }
        else if (a == "--reasoning-budget") {
            reasoning_budget = std::atoi(next_val("--reasoning-budget").c_str());
            srv_cfg.default_reasoning_budget = reasoning_budget;
        }
        else if (a == "--chat") do_chat = true;
        else if (a == "--serve") do_serve = true;
        else if (a == "--host") srv_cfg.host = next_val("--host");
        else if (a == "--port") srv_cfg.port = std::atoi(next_val("--port").c_str());
        else if (a == "--served-model-name") srv_cfg.served_model_name = next_val("--served-model-name");
        else if (a == "--default-temp") srv_cfg.default_temp = next_float("--default-temp");
        else if (a == "--default-top-p") srv_cfg.default_top_p = next_float("--default-top-p");
        else if (a == "--default-top-k") srv_cfg.default_top_k = std::atoi(next_val("--default-top-k").c_str());
        else if (a == "--default-min-p") srv_cfg.default_min_p = next_float("--default-min-p");
        else if (a == "--default-presence-penalty") srv_cfg.default_presence_penalty = next_float("--default-presence-penalty");
        else if (a == "--default-max-tokens") srv_cfg.default_max_tokens = std::atoi(next_val("--default-max-tokens").c_str());
        else if (a == "--api-key") srv_cfg.api_key = next_val("--api-key");
        else if (a == "--verify-golden") do_verify = true;
        else if (a == "--bench") do_bench = true;
        else if (a == "--self-test") do_self_test = true;
        else {
            std::fprintf(stderr, "Unknown arg: %s\n", a.c_str());
            return 1;
        }
    }

    if (!qwen::GenParams::valid_temperature(temp) || !qwen::GenParams::valid_temperature(srv_cfg.default_temp)) {
        std::fprintf(stderr, "Invalid sampling temperature or reciprocal\n");
        return 1;
    }
    if (do_self_test) return run_self_test();

    if (!pack_out.empty()) {
        if (model_dir.empty()) {
            std::fprintf(stderr, "--pack requires --model <dir>\n");
            return 1;
        }
        qwen::Tokenizer tok;
        if (!tok.load_from_json_file(model_dir + "/tokenizer.json")) return 1;
        auto tblob = tok.serialize_binary();
        qwen::ModelWeights w;
        return w.pack_to_qbin(model_dir, pack_out, tblob, draft_vocab_path) ? 0 : 1;
    }

    qwen::KvCacheType kv_type = (ctx > 196608) ? qwen::KvCacheType::WHT4
                              : (ctx > 98304)  ? qwen::KvCacheType::INT8
                                               : qwen::KvCacheType::BF16;
    if (!kv_cache_arg.empty()) {
        if (kv_cache_arg == "wht4") kv_type = qwen::KvCacheType::WHT4;
        else if (kv_cache_arg == "int8") kv_type = qwen::KvCacheType::INT8;
        else if (kv_cache_arg == "bf16") kv_type = qwen::KvCacheType::BF16;
        else {
            std::fprintf(stderr, "Invalid --kv-cache: %s (expected bf16, int8, or wht4)\n", kv_cache_arg.c_str());
            return 1;
        }
    }

    // Only HTTP can submit concurrent requests. DFlash has one set of draft rings.
    const bool batch = do_serve && !do_verify && !do_bench && dflash2_path.empty();
    using Batching = qwen::QwenEngine::Batching;
    qwen::QwenEngine engine(batch ? Batching::Automatic : Batching::Single);
    if (!vision_path.empty() && !engine.load_vision(vision_path)) {
        std::fprintf(stderr,"Could not load vision weights from %s\n",vision_path.c_str());
        return 1;
    }
    bool load_mtp = (mtp_steps > 0 && dflash2_path.empty());
    auto t0 = std::chrono::steady_clock::now();
    bool ok = false;
    if (!qbin_path.empty()) {
        ok = engine.init_from_qbin(qbin_path, ctx, embed_uva != 0, load_mtp, kv_type,
                                   prefix_cache_slots, host_kv_gb);
    } else if (!model_dir.empty()) {
        ok = engine.init_from_safetensors(model_dir, ctx, embed_uva != 0, load_mtp, kv_type,
                                          prefix_cache_slots, host_kv_gb);
    } else {
        print_usage(argv[0]);
        return 1;
    }
    if (!ok) return 1;
    if (!dflash2_path.empty() && !engine.load_dflash2(dflash2_path)) return 1;

    double init_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "Engine ready in %.2f s\n", init_s);
    size_t free_bytes = 0, total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess)
        std::fprintf(stderr, "GPU memory used: %.1f MiB / %.1f MiB\n",
                     (total_bytes - free_bytes) / 1048576.0, total_bytes / 1048576.0);

    if (do_verify) return run_verify_golden(engine, mtp_steps);
    if (do_bench) return run_bench(engine, mtp_steps, temp, spec_suffix, top_p, top_k, min_p);
    if (do_serve) {
        srv_cfg.default_mtp_steps = mtp_steps;
        return qwen::run_http_server(engine, srv_cfg);
    }
    if (do_chat) return run_repl(engine, mtp_steps, spec_suffix, reasoning_budget, temp, top_p, top_k, min_p, think);

    if (!prompt_text.empty()) {
        std::string formatted = engine.tokenizer().format_chat({{"user", prompt_text}}, think, true);
        auto ptoks = engine.tokenizer().encode(formatted, true);
        qwen::GenParams gp;
        gp.max_tokens = max_tokens;
        gp.temperature = temp;
        gp.top_p = top_p;
        gp.top_k = top_k;
        gp.min_p = min_p;
        gp.mtp_steps = mtp_steps;
        gp.spec_suffix = spec_suffix;
        gp.reasoning_budget = reasoning_budget;
        gp.start_in_thinking = think;
        std::vector<int32_t> out;
        auto st = engine.generate(ptoks, gp, out,
            [](int32_t, const std::string& piece) -> bool {
                std::fwrite(piece.data(), 1, piece.size(), stdout);
                std::fflush(stdout);
                return true;
            });
        std::printf("\n[prompt=%d gen=%d prefill=%.1fms decode=%.1fms (%.1f tok/s) draft=%d/%d]\n",
                    st.prompt_tokens, st.gen_tokens, st.prefill_ms, st.decode_ms,
                    (st.gen_tokens > 1 && st.decode_ms > 0) ? (st.gen_tokens - 1) * 1000.0 / st.decode_ms : 0.0,
                    st.draft_accepted, st.draft_proposed);
        if (!tokens_out.empty()) {
            std::ofstream token_file(tokens_out);
            for (int32_t token : out) token_file << token << '\n';
            token_file.close();
            if (!token_file) throw std::runtime_error("Cannot write token IDs: " + tokens_out);
        }
        if (engine.has_dflash2() || mtp_steps > 0) {
            std::printf("positions:");
            for (int position = 0; position < (engine.has_dflash2() ? 7 : mtp_steps); ++position)
                std::printf(" %d/%d", st.draft_accepted_per_pos[position], st.draft_proposed_per_pos[position]);
            std::printf("; suffix=%d/%d\n", st.spec_suffix_accepted, st.spec_suffix_proposed);
        }
        return 0;
    }

    print_usage(argv[0]);
    return 0;
}
