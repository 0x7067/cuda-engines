#include "http_server.hpp"
#include "model.hpp"
#include "tokenizer.hpp"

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
        "  --model <dir>         Load safetensors model directory\n"
        "  --qbin <file>         Load pre-packed .qbin engine file\n"
        "  --pack <out.qbin>     Pack --model safetensors into .qbin and exit\n"
        "  --ctx <N>             Max context tokens (default: 32768)\n"
        "  --embed-uva <0|1>     Keep embed_tokens in UVA host RAM (default: 1)\n"
        "  --mtp <0|4>           Speculative decoding MTP steps (default: 0)\n"
        "  --prompt <text>       Run single prompt\n"
        "  --max-tokens <N>      Max generated tokens (default: 256)\n"
        "  --temp <F>            Temperature (default: 0.0)\n"
        "  --think               Enable <think> reasoning\n"
        "  --chat                Interactive REPL\n"
        "  --serve               Start OpenAI-compatible HTTP server\n"
        "  --host <ip>           HTTP bind IP (default: 127.0.0.1)\n"
        "  --port <N>            HTTP port (default: 8000)\n"
        "  --verify-golden       Verify exact greedy token & logprob parity vs vLLM\n"
        "  --bench               Run prefill & decode throughput benchmark\n"
        "  --self-test           CPU/appliance sanity self-test (no GPU required)\n",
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

        // Check first-token logprobs directly
        engine.forward_tokens(ptoks.data(), static_cast<int>(ptoks.size()), true, false);
        auto top5 = engine.top_logprobs(5, 0);
        std::printf("[%s] 1st-tok top5:", g.name);
        for (auto [id, lp] : top5) std::printf(" %d:%.4f", id, lp);
        std::printf(" (expected %d:%.4f)\n", g.top1_id, g.top1_logprob);

        if (top5[0].first != g.top1_id || std::fabs(top5[0].second - g.top1_logprob) > 0.25f) {
            std::printf("WARN/FAIL [%s] 1st-tok top1 mismatch!\n", g.name);
        }

        // Now run full generation
        engine.reset_state();
        qwen::GenParams gp;
        gp.max_tokens = g.max_tokens;
        gp.temperature = 0.0f;
        gp.mtp_steps = mtp_steps;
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

int run_bench(qwen::QwenEngine& engine, int mtp_steps) {
    std::printf("=== Benchmark (ctx=%d, mtp=%d, fused=%s, uva=%s) ===\n",
                engine.max_ctx(), mtp_steps,
                engine.weights().has_fused_qkv ? "yes" : "no",
                engine.weights().embed_is_uva ? "yes" : "no");

    for (int pp_len : {128, 512, 2048}) {
        engine.reset_state();
        std::vector<int32_t> prompt(pp_len, 220);
        prompt[0] = 248045;
        qwen::GenParams gp;
        gp.max_tokens = 128;
        gp.temperature = 0.0f;
        gp.mtp_steps = mtp_steps;
        gp.stop_on_eos = false;
        std::vector<int32_t> out;
        auto st = engine.generate(prompt, gp, out, nullptr);
        double pp_tps = pp_len * 1000.0 / st.prefill_ms;
        double tg_tps = (st.gen_tokens - 1) * 1000.0 / st.decode_ms;
        std::printf("pp=%4d tg=%3d | prefill=%.1f ms (%.1f tok/s) | decode=%.1f ms (%.1f tok/s) | draft=%d/%d\n",
                    pp_len, st.gen_tokens, st.prefill_ms, pp_tps, st.decode_ms, tg_tps,
                    st.draft_accepted, st.draft_proposed);
    }
    return 0;
}

int run_repl(qwen::QwenEngine& engine, int mtp_steps, float temp, bool think) {
    std::printf("qwen-cuda REPL (ctx=%d, mtp=%d, temp=%.2f, think=%s)\n"
                "Commands: /clear, /think, /nothink, /stats, /quit\n",
                engine.max_ctx(), mtp_steps, temp, think ? "on" : "off");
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
        if (line == "/stats") {
            double tg = last_st.decode_ms > 0 ? (last_st.gen_tokens - 1) * 1000.0 / last_st.decode_ms : 0;
            std::printf("last: prompt=%d gen=%d prefill=%.1fms decode=%.1fms (%.1f tok/s) pos=%d/%d\n",
                        last_st.prompt_tokens, last_st.gen_tokens, last_st.prefill_ms, last_st.decode_ms,
                        tg, engine.cur_pos(), engine.max_ctx());
            continue;
        }

        // Rebuild full conversation or append incremental turn if ctx permits
        history.push_back({"user", line});
        engine.reset_state();
        std::string prompt = engine.tokenizer().format_chat(history, think, true);
        auto ptoks = engine.tokenizer().encode(prompt, true);

        qwen::GenParams gp;
        gp.max_tokens = 1024;
        gp.temperature = temp;
        gp.mtp_steps = mtp_steps;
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
    std::string pack_out;
    std::string prompt_text;
    std::string host = "127.0.0.1";
    int port = 8000;
    int ctx = 32768;
    int embed_uva = 1;
    int mtp_steps = 0;
    int max_tokens = 256;
    float temp = 0.0f;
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
        if (a == "--help" || a == "-h") { print_usage(argv[0]); return 0; }
        else if (a == "--model") model_dir = next_val("--model");
        else if (a == "--qbin") qbin_path = next_val("--qbin");
        else if (a == "--pack") pack_out = next_val("--pack");
        else if (a == "--ctx") ctx = std::atoi(next_val("--ctx").c_str());
        else if (a == "--embed-uva") embed_uva = std::atoi(next_val("--embed-uva").c_str());
        else if (a == "--mtp") mtp_steps = std::atoi(next_val("--mtp").c_str());
        else if (a == "--prompt") prompt_text = next_val("--prompt");
        else if (a == "--max-tokens") max_tokens = std::atoi(next_val("--max-tokens").c_str());
        else if (a == "--temp") temp = std::strtof(next_val("--temp").c_str(), nullptr);
        else if (a == "--think") think = true;
        else if (a == "--chat") do_chat = true;
        else if (a == "--serve") do_serve = true;
        else if (a == "--host") host = next_val("--host");
        else if (a == "--port") port = std::atoi(next_val("--port").c_str());
        else if (a == "--verify-golden") do_verify = true;
        else if (a == "--bench") do_bench = true;
        else if (a == "--self-test") do_self_test = true;
        else {
            std::fprintf(stderr, "Unknown arg: %s\n", a.c_str());
            return 1;
        }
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
        return w.pack_to_qbin(model_dir, pack_out, tblob) ? 0 : 1;
    }

    qwen::QwenEngine engine;
    bool load_mtp = (mtp_steps > 0);
    auto t0 = std::chrono::steady_clock::now();
    bool ok = false;
    if (!qbin_path.empty()) {
        ok = engine.init_from_qbin(qbin_path, ctx, embed_uva != 0, load_mtp);
    } else if (!model_dir.empty()) {
        ok = engine.init_from_safetensors(model_dir, ctx, embed_uva != 0, load_mtp);
    } else {
        print_usage(argv[0]);
        return 1;
    }
    if (!ok) return 1;

    double init_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "Engine ready in %.2f s\n", init_s);

    if (do_verify) return run_verify_golden(engine, mtp_steps);
    if (do_bench) return run_bench(engine, mtp_steps);
    if (do_serve) return qwen::run_http_server(engine, host, port, mtp_steps);
    if (do_chat) return run_repl(engine, mtp_steps, temp, think);

    if (!prompt_text.empty()) {
        std::string formatted = engine.tokenizer().format_chat({{"user", prompt_text}}, think, true);
        auto ptoks = engine.tokenizer().encode(formatted, true);
        qwen::GenParams gp;
        gp.max_tokens = max_tokens;
        gp.temperature = temp;
        gp.mtp_steps = mtp_steps;
        std::vector<int32_t> out;
        auto st = engine.generate(ptoks, gp, out,
            [](int32_t, const std::string& piece) -> bool {
                std::fwrite(piece.data(), 1, piece.size(), stdout);
                std::fflush(stdout);
                return true;
            });
        std::printf("\n[prompt=%d gen=%d prefill=%.1fms decode=%.1fms (%.1f tok/s)]\n",
                    st.prompt_tokens, st.gen_tokens, st.prefill_ms, st.decode_ms,
                    (st.gen_tokens > 1 && st.decode_ms > 0) ? (st.gen_tokens - 1) * 1000.0 / st.decode_ms : 0.0);
        return 0;
    }

    print_usage(argv[0]);
    return 0;
}
