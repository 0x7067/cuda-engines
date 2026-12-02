#include "http_server.hpp"
#include "model.hpp"
#include "parsers.hpp"
#include "tokenizer.hpp"
#include "vision.hpp"
#include "weights.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>

namespace {

void print_usage(const char* prog) {
    std::fprintf(stderr,
        "Usage:\n"
        "  %s --pack <hf_dir> <out.ibin>\n"
        "  %s --model <file.ibin> --tokenizer <tokenizer.json> [options]\n"
        "Options:\n"
        "  --host <ip>                Bind host (default 127.0.0.1)\n"
        "  --port <port>              Bind port (default 5804)\n"
        "  --model-name <name>        Served OpenAI model id (default inkling-2-mini-unbound)\n"
        "  --max-model-len <N>        Max context tokens (default 262144)\n"
        "  --host-kv-mb <MB>          Host-RAM multi-session prefix cache budget in MiB (default 12288)\n"
        "  --reasoning-budget <N>     Default thinking token budget (default 4096, 0=unlimited)\n"
        "  --lora <dir|safetensors>   Merge PEFT LoRA adapter into BF16 attention weights at load\n"
        "  --lora-scale <S>           Override LoRA scale (default: alpha/r from adapter_config.json)\n"
        "  --no-dspark                Disable DSpark speculative decoding\n"
        "  --prompt <text>            Single-shot CLI completion instead of HTTP server\n"
        "  --max-tokens <N>           Max tokens for --prompt (default 128)\n"
        "  --temperature <T>          Temperature for --prompt (default 0.0)\n"
        "  --reasoning-effort <E>     Reasoning effort for --prompt (default 0.9)\n"
        "  --self-test                Run CPU self-test\n",
        prog, prog);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage(argv[0]);
        return 1;
    }

    std::string pack_hf, pack_out;
    std::string pack_vis_hf, pack_vis_out;
    std::string model_path, tok_path, lora_path;
    std::string prompt, image_path;
    inkling::ServerConfig scfg;
    int max_model_len = 262144;
    size_t host_kv_mb = 12288;
    float lora_scale = 0.0f;
    int cli_max_tokens = 128;
    float cli_temp = 0.0f;
    double cli_effort = 0.9;
    bool enable_dspark = true;
    bool self_test = false;
    bool run_bench = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", flag);
                std::exit(1);
            }
            return argv[++i];
        };
        if (a == "--pack") {
            if (i + 2 >= argc) {
                std::fprintf(stderr, "--pack requires <hf_dir> <out.ibin>\n");
                return 1;
            }
            pack_hf = argv[++i];
            pack_out = argv[++i];
        } else if (a == "--pack-vision") {
            if (i + 2 >= argc) {
                std::fprintf(stderr, "--pack-vision requires <hf_dir> <out.vbin>\n");
                return 1;
            }
            pack_vis_hf = argv[++i];
            pack_vis_out = argv[++i];
        } else if (a == "--image") {
            image_path = need("--image");
        } else if (a == "--model") {
            model_path = need("--model");
        } else if (a == "--tokenizer") {
            tok_path = need("--tokenizer");
        } else if (a == "--host") {
            scfg.host = need("--host");
        } else if (a == "--port") {
            scfg.port = std::atoi(need("--port").c_str());
        } else if (a == "--model-name") {
            scfg.model_name = need("--model-name");
        } else if (a == "--max-model-len") {
            max_model_len = std::atoi(need("--max-model-len").c_str());
        } else if (a == "--host-kv-mb") {
            host_kv_mb = static_cast<size_t>(std::strtoull(need("--host-kv-mb").c_str(), nullptr, 10));
        } else if (a == "--reasoning-budget") {
            scfg.default_reasoning_budget = std::atoi(need("--reasoning-budget").c_str());
        } else if (a == "--lora") {
            lora_path = need("--lora");
        } else if (a == "--lora-scale") {
            lora_scale = std::strtof(need("--lora-scale").c_str(), nullptr);
        } else if (a == "--no-dspark") {
            enable_dspark = false;
        } else if (a == "--prompt") {
            prompt = need("--prompt");
        } else if (a == "--max-tokens") {
            cli_max_tokens = std::atoi(need("--max-tokens").c_str());
        } else if (a == "--temperature") {
            cli_temp = std::strtof(need("--temperature").c_str(), nullptr);
        } else if (a == "--reasoning-effort") {
            cli_effort = std::strtod(need("--reasoning-effort").c_str(), nullptr);
        } else if (a == "--self-test") {
            self_test = true;
        } else if (a == "--bench") {
            run_bench = true;
        } else if (a == "-h" || a == "--help") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", a.c_str());
            return 1;
        }
    }

    if (self_test) {
        std::printf("inkling-cuda self-test: config HIDDEN=%d LAYERS=%d VISITS=%d EXPERTS=%d OK\n",
                    inkling::InklingConfig::HIDDEN, inkling::InklingConfig::NUM_LAYERS,
                    inkling::InklingConfig::NUM_VISITS, inkling::InklingConfig::NUM_EXPERTS);
        return 0;
    }

    if (!pack_hf.empty()) {
        return inkling::InklingWeights::pack_from_hf(pack_hf, pack_out) ? 0 : 1;
    }
    if (!pack_vis_hf.empty()) {
        return inkling::VisionEncoder::pack_from_hf(pack_vis_hf, pack_vis_out) ? 0 : 1;
    }

    if (model_path.empty() || tok_path.empty()) {
        std::fprintf(stderr, "Must specify --model and --tokenizer\n");
        return 1;
    }

    inkling::InklingModel model;
    if (!model.init(model_path, tok_path, max_model_len, enable_dspark, scfg.default_reasoning_budget, host_kv_mb, lora_path, lora_scale)) {
        std::fprintf(stderr, "Model initialization failed\n");
        return 1;
    }

    if (run_bench) {
        model.run_profile_bench();
        return 0;
    }

    if (!prompt.empty()) {
        std::vector<inkling::ChatMessage> msgs;
        std::vector<inkling::PreprocessedImage> images;
        inkling::ChatMessage u;
        u.role = "user";
        if (!image_path.empty()) {
            inkling::PreprocessedImage img;
            std::string ierr;
            if (!inkling::decode_and_preprocess_image_url(image_path, img, ierr)) {
                std::fprintf(stderr, "Image error: %s\n", ierr.c_str());
                return 1;
            }
            u.parts.push_back({true, "", img.num_tokens()});
            u.parts.push_back({false, prompt, 0});
            images.push_back(std::move(img));
        } else {
            u.content = prompt;
        }
        msgs.push_back(u);
        inkling::RenderOptions ropts;
        ropts.reasoning_effort = cli_effort;
        auto pids = model.tokenizer().render_chat_messages(msgs, nullptr, ropts);

        inkling::GenerateParams gp;
        gp.max_tokens = cli_max_tokens;
        gp.temperature = cli_temp;
        gp.reasoning_budget = scfg.default_reasoning_budget;
        gp.use_dspark = enable_dspark;

        auto res = model.generate(pids, gp, nullptr, images.empty() ? nullptr : &images);
        inkling::InklingStreamParser parser(model.tokenizer(), false, "cli");
        for (int32_t id : res.token_ids) parser.feed_token(id);
        parser.finish();

        if (!parser.reasoning().empty()) {
            std::printf("[THINKING]\n%s\n[/THINKING]\n", parser.reasoning().c_str());
        }
        std::printf("[CONTENT]\n%s\n", parser.content().c_str());
        double prefill_tps = res.prefill_ms > 0 ? (res.prompt_tokens * 1000.0 / res.prefill_ms) : 0.0;
        double decode_tps = res.decode_ms > 0 ? (res.completion_tokens * 1000.0 / res.decode_ms) : 0.0;
        std::fprintf(stderr,
                     "[bench] prompt=%d (%.1f ms, %.1f tok/s) gen=%d (%.1f ms, %.1f tok/s) dspark=%d/%d\n",
                     res.prompt_tokens, res.prefill_ms, prefill_tps,
                     res.completion_tokens, res.decode_ms, decode_tps,
                     res.dspark_accepted_tokens, res.dspark_draft_tokens);
        return 0;
    }

    return inkling::run_http_server(model, scfg);
}
