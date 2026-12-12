#include "swift_dense.hpp"
// Single-process, single-model quantization sweep. All overlays are device-only.
#include "model.hpp"
#include "tokenizer.hpp"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace qwen4;
using Clock = std::chrono::steady_clock;
namespace fs = std::filesystem;

static void check(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}

static void score(Qwen4Model& model, const fs::path& root, const std::string& name,
                  const std::vector<int32_t>& ids, Tokenizer& tokenizer, bool panel) {
    std::ofstream output(root / (name + ".f32"), std::ios::binary);
    std::vector<float> logits;
    auto step = [&](int32_t id) {
        model.forward_tokens(&id, 1, &logits);
        check(logits.size() == ModelConfig::VOCAB_SIZE && cudaGetLastError() == cudaSuccess, "Logit failure");
        output.write(reinterpret_cast<char*>(logits.data()), logits.size() * sizeof(float));
    };
    model.reset_state();
    for (size_t i = 0; i+1 < ids.size(); ++i) step(ids[i]);
    output.close();
    check(bool(output), "Logit output failed");
    if (panel) {
        output.open(root / (name + ".panel"), std::ios::binary);
        // Generate the same forced continuation in every mode.
        for (const auto& [question, answer] : std::vector<std::pair<std::string, std::string>>{
            {"Implement a stable merge of sorted lists in Python.", "def merge(a, b):\n    i = j = 0\n    out = []\n    while i < len(a) and j < len(b):\n        if a[i] <= b[j]:\n            out.append(a[i])"},
            {"Call weather(city,date) for Recife on December 19, 2026. Return JSON.", R"({"name":"weather","arguments":{"city":"Recife","date":"2026-12-19","units":"celsius","language":"pt-BR","include_forecast":true,"include_hourly":false}})"},
            {"Explique a diferença entre média e mediana.", "A média é a soma dos valores dividida pela quantidade de observações. A mediana é o valor central quando os dados estão em ordem crescente. Por exemplo, na sequência 1, 3, 11, a mediana é 3."},
            {"Find the sum of the first 60 odd numbers. Explain.", "Pair consecutive squares: (n + 1)^2 - n^2 = 2n + 1. Summing from n = 0 to n = 59 cancels every intermediate square, leaving 60^2 = 3600."}}) {
            ChatFormatOptions opts;
            opts.reasoning_effort = "off";
            auto prompt = tokenizer.encode_chat_tokens({{"user",question}}, opts);
            auto text = tokenizer.encode(answer);
            check(text.size() >= 32, "Panel needs 32 forced tokens");
            model.reset_state();
            model.forward_tokens(prompt.data(), prompt.size()-1);
            step(prompt.back());
            for (int i = 0; i < 31; ++i) step(text[i]);
        }
        output.close();
        check(bool(output), "Panel output failed");
    }
    std::vector<double> rates;
    for (int j=0; j<3; ++j) {
        model.reset_state();
        model.forward_tokens(ids.data(), ids.size());
        auto begin = Clock::now();
        for (auto id : ids) model.forward_tokens(&id, 1);
        rates.push_back(ids.size() / std::chrono::duration<double>(Clock::now()-begin).count());
    }
    std::sort(rates.begin(), rates.end());
    std::cout << name << " forced decode tok/s " << rates[1] << std::endl;
}

static void recall(Qwen4Model& model, Tokenizer& tok, const std::string& name) {
    // Extend one document. Probe without committing questions into later contexts.
    model.reset_state();
    auto initial = tok.encode("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nInventory records follow.\n");
    model.forward_tokens(initial.data(), initial.size());
    int pos = initial.size(), row = 0;
    for (int limit : {32768, 131072, 262144}) {
        std::vector<int32_t> data;
        std::string label = "orchid-" + std::to_string(limit);
        std::string value = std::to_string(100000 + (limit * 2713) % 900000);
        auto needle = tok.encode("The inventory code for " + label + " is " + value + ".\n");
        data.insert(data.end(),needle.begin(),needle.end());
        while (pos + int(data.size()) < limit-160) {
            auto record = tok.encode("Item " + std::to_string(row) + " has inventory code " +
                                     std::to_string((row*7919) % 1000000) + " in warehouse " +
                                     std::to_string(row%43) + ".\n");
            data.insert(data.end(), record.begin(), record.end());
            ++row;
        }
        auto begin = Clock::now();
        int32_t greedy = model.forward_tokens(data.data(), data.size());
        initial.insert(initial.end(), data.begin(), data.end());
        auto secs = std::chrono::duration<double>(Clock::now()-begin).count();
        pos += data.size();
        model.remember_prompt(initial, greedy);
        auto question = tok.encode("What is the inventory code for " + label +
                                   "? Reply only with the six digits.<|im_end|>\n<|im_start|>assistant\n<think></think>");
        check(pos + question.size() + 16 <= 262144, "Context overflow");
        int32_t t = model.forward_tokens(question.data(), question.size());
        std::string response;
        for (int j=0; j<16 && t!=Tokenizer::TOK_IM_END && t!=Tokenizer::TOK_ENDOFTEXT; ++j) {
            response += tok.decode_token_bytes(t);
            t = model.forward_tokens(&t,1);
        }
        std::cout << name << " pos=" << pos << " chunk_pp=" << data.size()/secs
                  << " expected=" << value << " response=[" << response << "]" << std::endl;
        check(model.replay_prompt(initial, greedy), "Restore failed");
    }
}

int main(int argc, char** argv) try {
    const bool qualify = argc == 5 && std::string(argv[4]) == "--qualify";
    const bool verify = qualify || (argc == 5 && std::string(argv[4]) == "--check-dense");
    check(argc == 4 || verify || (argc == 5 && std::string(argv[4]) == "--long"),
          "Usage: sweep_swift QBIN EVAL_DIR TOKENIZER [--long|--check-dense|--qualify]");
    fs::path root(argv[2]);
    Tokenizer tok;
    check(tok.load_from_json_file(argv[3]), "Tokenizer failed");
    std::vector<int32_t> ids(128);
    std::ifstream tokens(root/"tokens.i32", std::ios::binary);
    tokens.read(reinterpret_cast<char*>(ids.data()), ids.size()*4);
    check(tokens && tokens.peek()==EOF, "Invalid trace");
    for (auto t: ids) check(t>=0 && t<ModelConfig::VOCAB_SIZE, "Invalid token");
    ModelWeights w;
    check(w.load_from_qbin(argv[1], false, verify ? (root/"dense.w8").string() : ""), "Weight load failed");
    auto original = w.layers;
    using K = KvCacheMode;
    auto run = [&](const std::string& name, K mode, bool panel) {
        Qwen4Model m;
        check(m.init(w,512,128,mode,true) && cudaGetLastError()==cudaSuccess, "Init failed");
        score(m,root,name,ids,tok,panel);
    };
    if (verify) {
        // Compare directly with the previous run without overwriting its results.
        std::vector<float> logits, expected(ModelConfig::VOCAB_SIZE);
        for (auto mode : {K::INT8, K::WHT4, K::K8V4, K::K8V5}) {
            std::string name = mode == K::INT8 ? "dense8-int8" : mode == K::WHT4 ? "dense8" :
                               mode == K::K8V4 ? "dense8-k8v4" : "dense8-k8v5";
            std::ifstream ref(root / (name + ".f32"), std::ios::binary);
            Qwen4Model m;
            check(m.init(w,512,128,mode,true) && cudaGetLastError()==cudaSuccess, "Init failed");
            m.reset_state();
            for (size_t i = 0; i + 1 < ids.size(); ++i) {
                size_t bytes = expected.size() * sizeof(float);
                ref.read(reinterpret_cast<char*>(expected.data()), bytes);
                check(bool(ref), "Missing or truncated " + name + " reference");
                m.forward_tokens(&ids[i], 1, &logits);
                check(cudaGetLastError() == cudaSuccess && logits.size() == expected.size() &&
                      std::memcmp(logits.data(), expected.data(), bytes) == 0,
                      name + " logit mismatch at position " + std::to_string(i));
            }
            check(ref.peek() == EOF, "Trailing reference bytes");
            std::cout << name << " 127 full-vocabulary rows EXACT" << std::endl;
        }
        if (qualify) {
            // Check the serving footprint without a second load of the base
            // pack. Both workers retain their prompt and capture both graphs.
            Qwen4Model workers[2];
            for (auto& m : workers)
                check(m.init(w, 262144, 512, K::K8V5, true), "Dual K8V5 allocation failed");
            constexpr int boundary = 2048;
            std::vector<int32_t> prompt;
            for (int i = 0; i < boundary + 31; ++i) prompt.push_back(ids[i % ids.size()]);
            std::vector<float> previous;
            for (auto& m : workers) {
                std::vector<float> current;
                m.prefill_prefix(prompt.data(), boundary);
                m.remember_chunk(prompt);
                int32_t token = m.forward_tokens(prompt.data() + boundary, prompt.size() - boundary, &current);
                check(current.size() == ModelConfig::VOCAB_SIZE, "Missing logits");
                if (!previous.empty()) check(previous == current, "Worker prefill mismatch");
                previous = std::move(current);
                m.remember_prompt(prompt, token);
                int32_t next = m.forward_tokens(&token, 1), replay = -1;
                check(m.replay_prompt(prompt, replay) && replay == token &&
                      m.forward_tokens(&replay, 1) == next, "Resident replay mismatch");
                SamplingParams sp;
                sp.temperature = 1.0f;
                uint64_t seed = 42;
                m.reset_sampling_seen();
                auto sampled = m.forward_token_and_sample(next, sp, {token, next}, seed);
                check(sampled >= 0 && sampled < ModelConfig::VOCAB_SIZE &&
                      cudaDeviceSynchronize() == cudaSuccess && cudaGetLastError() == cudaSuccess,
                      "Sampling failed");
                check(m.replay_chunk(prompt) && m.state().cur_pos == boundary, "Lost aligned prefix");
                m.forward_tokens(prompt.data() + boundary, prompt.size() - boundary, &current);
                check(previous == current, "Chunk replay mismatch");
            }
            size_t free, total;
            check(cudaMemGetInfo(&free, &total) == cudaSuccess, "VRAM query failed");
            std::cout << "Dual K8V5 262144 prefill and replay EXACT, greedy + sampled graphs, "
                      << (free >> 20) << "/" << (total >> 20) << " MiB free" << std::endl;
        }
        return 0;
    }
    run("kv-bf16", K::BF16, true);
    run("kv-int8", K::INT8, true);
    run("kv-wht4", K::WHT4, true);
    run("kv-k8v4", K::K8V4, true);
    run("kv-k8v5", K::K8V5, true);
    SwiftDenseOverlay dense;
    dense.load(root/"dense.w8",original);
    auto select = [&](bool shared, bool gdn, bool qsa) {
        w.layers = original;
        for (size_t i=0;i<w.layers.size();++i) {
            auto& l=w.layers[i];
            if (shared) { l.moe=dense.layers[i].moe; l.shared_w8=true; }
            if (l.is_full ? qsa : gdn) {
                l.lin=dense.layers[i].lin; l.full=dense.layers[i].full;
                l.attention_w8=true;
            }
        }
    };
    select(true,false,false); run("shared8",K::WHT4,false);
    select(false,true,false); run("gdn8",K::WHT4,false);
    select(false,false,true); run("qsa8",K::WHT4,false);
    select(true,true,true); run("dense8",K::WHT4,false);
    run("dense8-int8",K::INT8,false);
    run("dense8-k8v4",K::K8V4,false);
    run("dense8-k8v5",K::K8V5,false);
    if (argc==5) {
        w.layers=original;
        for (auto mode : {K::K8V4,K::WHT4}) {
            Qwen4Model m;
            check(m.init(w,262144,512,mode,true) && cudaGetLastError()==cudaSuccess, "Long init failed");
            recall(m,tok,mode==K::K8V4 ? "k8v4" : "wht4");
        }
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
