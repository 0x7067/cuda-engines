#include "model.hpp"
#include <cstdio>
#include <stdexcept>

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    qwen::QwenEngine engine;
    if (!engine.init_from_qbin(argv[1], 262144, true, false, qwen::KvCacheType::WHT4, 4) ||
        !engine.load_dflash2(argv[2])) return 1;
    std::string context;
    for (int paragraph = 0; paragraph < 240; ++paragraph)
        context += "Reference: files are grouped by their SHA-256 digest. Read files in bounded chunks.\n";
    auto prompt = engine.tokenizer().encode(engine.tokenizer().format_chat(
        {{"user", context + "Write the Python function for computing a file digest."}}, false, true), true);
    auto other = engine.tokenizer().encode(engine.tokenizer().format_chat(
        {{"user", "Explain binary search and give its Python implementation."}}, false, true), true);
    qwen::GenParams params;
    params.max_tokens = 64;
    params.stop_on_eos = false;
    params.spec_suffix = true;
    std::vector<int32_t> expected, alternate, restored;
    auto first = engine.generate(prompt, params, expected);
    engine.generate(other, params, alternate);
    auto cached = engine.generate(prompt, params, restored);
    if (expected != restored || cached.cached_tokens <= 0 || prompt.size() <= 2048)
        throw std::runtime_error("DFlash prefix restore or ring-wrap parity failed");
    std::printf("DFlash prefix restore: %d cached of %zu prompt tokens; 64/64 EXACT\n",
                cached.cached_tokens, prompt.size());
    params.enable_prefix_cache = false;
    params.temperature = 0.6f;
    params.top_p = 0.95f;
    params.top_k = 20;
    params.presence_penalty = 1.5f;
    for (float temperature : {0.6f, 0.9f, 0.6f}) {
        params.temperature = temperature;
        std::vector<int32_t> sampled;
        auto stats = engine.generate(other, params, sampled);
        if (sampled.size() != 64 || stats.draft_proposed == 0)
            throw std::runtime_error("DFlash sampled graph replay failed");
        for (int32_t token : sampled)
            if (token < 0 || token >= qwen::ModelConfig::VOCAB_SIZE)
                throw std::runtime_error("DFlash emitted invalid token");
        std::printf("DFlash sampled temp=%.1f: 64 tokens, accepted=%d/%d\n",
                    temperature, stats.draft_accepted, stats.draft_proposed);
    }
    std::printf("DFlash integration PASS (initial prompt=%d)\n", first.prompt_tokens);
}

