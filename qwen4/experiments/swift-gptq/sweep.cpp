#include "swift_dense.hpp"
#include "../../../common/test_continuations.hpp"
// Single-process, single-model quantization sweep. All overlays are device-only.
#include "generation.hpp"
#include "model.hpp"
#include "tokenizer.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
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

// Export the exact forced prefixes to the independent CPU reference.
static std::vector<std::vector<int32_t>> panel_inputs(Tokenizer& tokenizer) {
    std::vector<std::vector<int32_t>> rows;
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
        check(prompt.size() > 1, "Empty panel prompt");
        prompt.insert(prompt.end(), text.begin(), text.begin()+32);
        rows.push_back(std::move(prompt));
    }
    return rows;
}

static void score(Qwen4Model& model, const fs::path& root, const std::string& name,
                  const std::vector<int32_t>& ids, Tokenizer& tokenizer, bool panel) {
    std::ofstream output(root / (name + ".f32"), std::ios::binary);
    std::vector<float> logits;
    auto step = [&](int32_t id) {
        model.forward_tokens(&id, 1, &logits);
        check(logits.size() == ModelConfig::VOCAB_SIZE && cudaGetLastError() == cudaSuccess &&
              std::all_of(logits.begin(), logits.end(), [](float x) { return std::isfinite(x); }),
              "Logit failure");
        output.write(reinterpret_cast<char*>(logits.data()), logits.size() * sizeof(float));
    };
    model.reset_state();
    for (size_t i = 0; i+1 < ids.size(); ++i) step(ids[i]);
    output.close();
    check(bool(output), "Logit output failed");
    if (panel) {
        output.open(root / (name + ".panel"), std::ios::binary);
        for (const auto& row : panel_inputs(tokenizer)) {
            size_t prefix = row.size()-32;
            model.reset_state();
            model.forward_tokens(row.data(), prefix-1);
            for (size_t i = prefix-1; i+1 < row.size(); ++i) step(row[i]);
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

// Evaluate the actual short draft policy against a separate, drafter-free
// target. Share the Swift weights and release the control state before
// allocating the two serving workers, so the whole test needs one load.
struct DraftRun {
    std::vector<int32_t> ids;
    uint64_t rng = 42;
    int verified = 0, emitted = 0;
    double rate = 0;
};

struct Trial {
    const char* name;
    const char* question;
    const char* effort;
};

static constexpr Trial trials[] = {
    {"chat", "Explain in two sentences why MoE transformers are fast at inference.", "xhigh"},
    {"code", "Write a Python function that merges two sorted lists without modifying either input. Explain its time complexity.", "xhigh"},
    {"math", "What is the sum of the first 75 positive odd numbers? Prove the formula you use.", "xhigh"},
    {"pt", "Explique em português a diferença entre média e mediana, com três exemplos concretos.", "off"},
    {"json", "Output an array of 20 JSON objects with id, city, country, population. No prose.", "off"},
    {"count", "List every integer from 1 to 601 separated by commas. Start with 1.", "off"}
};

static std::vector<int32_t> render(const Tokenizer& tok, const Trial& trial) {
    ChatFormatOptions opts;
    opts.reasoning_effort = trial.effort;
    opts.add_generation_prompt = true;
    return tok.encode_chat_tokens({{"user", trial.question}}, opts);
}

static DraftRun generate(Qwen4Model& m, const Tokenizer& tok, const Trial& trial,
                         bool sample, int limit, bool suffix = false, int mtp = 0) {
    auto prompt = render(tok, trial);
    m.reset_state();
    m.reset_sampling_seen();
    DraftRun result;
    SamplingParams sp;
    sp.temperature = sample ? 1.f : 0.f;
    int32_t cur = m.forward_tokens(prompt.data(), prompt.size());
    if (sample) cur = m.sample_last_logits_gpu(sp, {}, result.rng);
    result.ids.push_back(cur);
    if (sample) m.mark_sampling_seen(cur);
    DraftSchedule schedule(2);
    Qwen4Model::SuffixMatcher matcher;
    std::vector<int32_t> proposals;
    int cooldown = 0;
    auto start = Clock::now();
    if (suffix) {
        matcher.reset(prompt);
        matcher.push(cur);
    }
    while (int(result.ids.size()) < limit && !tok.is_eos(cur)) {
        const int depth = draft_limit(limit - int(result.ids.size()));
        const int drafts = m.dflash2() ? schedule.next(depth) : 0;
        const bool match = suffix && !cooldown && matcher.propose(cur, depth, depth, proposals);
        if (drafts || match || mtp) {
            std::vector<int32_t> batch;
            if (mtp) {
                batch = m.decode_step_mtp_greedy(cur, std::min(mtp, depth));
            } else if (match) {
                batch = sample
                    ? m.verify_draft_tokens_sampled(cur, proposals, sp, result.ids, result.rng)
                    : m.verify_draft_tokens_greedy(cur, proposals);
                if (batch.size() < 3) cooldown = 8;
            } else {
                batch = sample
                    ? m.decode_step_dflash2_sampled(cur, drafts, sp, result.ids, result.rng)
                    : m.decode_step_dflash2_greedy(cur, drafts);
                schedule.observe(int(batch.size()));
            }
            check(!batch.empty(), "Empty verification result");
            ++result.verified;
            result.emitted += batch.size();
            for (auto id : batch) {
                result.ids.push_back(cur = id);
                if (suffix) matcher.push(cur);
                if (sample) m.mark_sampling_seen(cur);
                if (tok.is_eos(cur)) break;
            }
        } else {
            if (cooldown) --cooldown;
            cur = sample ? m.forward_token_and_sample(cur, sp, result.ids, result.rng)
                         : m.forward_tokens(&cur, 1);
            result.ids.push_back(cur);
            if (suffix) matcher.push(cur);
            if (sample) m.mark_sampling_seen(cur);
        }
    }
    result.rate = (result.ids.size() - 1) / std::chrono::duration<double>(Clock::now() - start).count();
    check(cudaGetLastError() == cudaSuccess && int(result.ids.size()) <= limit, "Bad draft generation");
    return result;
}

// Untimed evidence for the same greedy workloads as --bench-suite and
// --qualify. Score download can alter scheduling. Compare the ordinary
// production path with the instrumented serial history as well.
static void continuations(const ModelWeights& w, const Tokenizer& tok,
                          const fs::path& dir, const char* dflash) {
    const int count = dflash ? 6 : 3, limit = dflash ? 192 : 128;
    Continuations out(dir, ModelConfig::VOCAB_SIZE);
    std::vector<DraftRun> serial;
    int suffix_checks = 0;
    {
        Qwen4Model m;
        check(m.init(w, dflash ? 262144 : 8192, 512, KvCacheMode::K8V5, true),
              "Target allocation failed");
        for (int i = 0; i < count; ++i) {
            Trial t = trials[i];
            if (!dflash) t.effort = "high";
            const auto prompt = render(tok, t);
            const auto& ref = serial.emplace_back(generate(m, tok, t, false, limit));
            check(int(ref.ids.size()) == limit, "Unexpected stop in greedy workload");
            out.record(t.name, "prompt", prompt);
            out.record(t.name, "serial", ref.ids);
            m.reset_state();
            m.reset_sampling_seen();
            std::vector<float> logits;
            for (int j = 0; j < limit; ++j) {
                auto id = j ? m.forward_tokens(&ref.ids[j-1], 1, &logits)
                            : m.forward_tokens(prompt.data(), int(prompt.size()), &logits);
                check(id == ref.ids[j] && cudaGetLastError() == cudaSuccess, "Serial readback changed ID");
                out.scores(logits.data(), int(logits.size()), id);
            }
            if (dflash) {
                auto suffix = generate(m, tok, t, false, limit, true);
                check(suffix.ids == ref.ids && suffix.rng == ref.rng, "Suffix mismatch");
                suffix_checks += suffix.verified;
                out.record(t.name, "suffix", suffix.ids);
            } else {
                for (int depth = 1; depth <= 4; ++depth) {
                    auto test = generate(m, tok, t, false, limit, false, depth);
                    check(test.verified && test.ids == ref.ids, "MTP mismatch");
                    out.record(t.name, ("mtp" + std::to_string(depth)).c_str(), test.ids);
                }
            }
        }
    }
    if (dflash) {
        check(suffix_checks > 0, "No suffix verification");
        DFlash2Drafter draft;
        Qwen4Model m;
        check(draft.load(dflash, 512, true) && m.init(w, 262144, 512, KvCacheMode::K8V5, true)
              && m.attach_dflash2(&draft), "Failed to attach DFlash");
        for (int i = 0; i < count; ++i) {
            auto test = generate(m, tok, trials[i], false, limit);
            check(test.verified && test.ids == serial[i].ids && test.rng == serial[i].rng, "DFlash mismatch");
            out.record(trials[i].name, "dflash", test.ids);
        }
    }
    out.finish(count * limit);
    std::printf("Greedy replay %d x %d IDs and serial choices EXACT\n", count, limit);
}

static std::vector<DraftRun> draft_baseline(const ModelWeights& w, const Tokenizer& tok) {
    Qwen4Model control;
    check(control.init(w, 262144, 512, KvCacheMode::K8V5, true), "Control allocation failed");
    std::vector<DraftRun> baseline;
    for (bool sampled : {false, true}) {
        generate(control, tok, trials[0], sampled, 8);
        for (const auto& trial : trials) {
            const auto& ref = baseline.emplace_back(generate(control, tok, trial, sampled, 192));
            auto suffix = generate(control, tok, trial, sampled, 192, true);
            check(suffix.ids == ref.ids && suffix.rng == ref.rng, std::string(trial.name) + " suffix mismatch");
            std::printf("%-5s %-7s suffix EXACT %5.1f tok/s  %d verifies\n", trial.name,
                        sampled ? "sampled" : "greedy", suffix.rate, suffix.verified);
            std::fflush(stdout);
        }
    }
    return baseline;
}

static void compare_drafts(Qwen4Model& m, const Tokenizer& tok, const std::vector<DraftRun>& baseline) {
    size_t i = 0;
    for (bool sampled : {false, true}) {
        generate(m, tok, trials[0], sampled, 8);
        for (const auto& trial : trials) {
            const auto& ref = baseline[i++];
            auto test = generate(m, tok, trial, sampled, 192);
            const auto label = std::string(trial.name) + (sampled ? " sampled" : " greedy");
            auto mismatch = std::mismatch(ref.ids.begin(), ref.ids.end(), test.ids.begin(), test.ids.end());
            check(ref.ids == test.ids && ref.rng == test.rng && test.verified,
                  label + " draft mismatch at " + std::to_string(mismatch.first - ref.ids.begin()));
            std::printf("%-14s %3zu IDs + RNG EXACT  target %5.1f  DFlash %5.1f tok/s  %d steps %.2f tok/verify\n",
                        label.c_str(), test.ids.size(), ref.rate, test.rate, test.verified,
                        double(test.emitted) / test.verified);
            std::fflush(stdout);
        }
    }
}

int main(int argc, char** argv) try {
    if (argc == 3 && std::string(argv[1]) == "--panel-ids") {
        Tokenizer tok;
        check(tok.load_from_json_file(argv[2]), "Tokenizer failed");
        for (auto& row : panel_inputs(tok)) {
            for (size_t i = 0; i < row.size(); ++i) std::cout << (i ? " " : "") << row[i];
            std::cout << '\n';
        }
        return 0;
    }
    const bool trace_dense = argc == 5 && std::string(argv[4]) == "--trace-dense";
    const bool trace = trace_dense || (argc == 5 && std::string(argv[4]) == "--trace");
    const bool qualify = (argc == 5 || argc == 6) && std::string(argv[4]) == "--qualify";
    const bool with_draft = qualify && argc == 6;
    const bool verify = qualify || (argc == 5 && std::string(argv[4]) == "--check-dense");
    const bool decode = (argc == 5 || argc == 7) && std::string(argv[4]) == "--continuations";
    check(argc == 4 || verify || trace || decode || (argc == 5 && std::string(argv[4]) == "--long"),
          "Usage: sweep_swift QBIN EVAL_DIR TOKENIZER [--trace|--trace-dense|--long|--check-dense|--qualify [DF2_DIR]|--continuations [DENSE_W8 DF2_DIR]] or sweep_swift --panel-ids TOKENIZER");
    fs::path root(argv[2]);
    Tokenizer tok;
    check(tok.load_from_json_file(argv[3]), "Tokenizer failed");
    if (decode) {
        ModelWeights target;
        bool swift = argc == 7;
        check(target.load_from_qbin(argv[1], !swift, swift ? argv[5] : "") &&
              (swift || target.mtp.loaded), "Missing weights or MTP");
        continuations(target, tok, root, swift ? argv[6] : nullptr);
        return 0;
    }
    std::vector<int32_t> ids(128);
    std::ifstream tokens(root/"tokens.i32", std::ios::binary);
    tokens.read(reinterpret_cast<char*>(ids.data()), ids.size()*4);
    check(tokens && tokens.peek()==EOF, "Invalid trace");
    for (auto t: ids) check(t>=0 && t<ModelConfig::VOCAB_SIZE, "Invalid token");
    ModelWeights w;
    check(w.load_from_qbin(argv[1], false, (verify || trace_dense) ? (root/"dense.w8").string() : ""), "Weight load failed");
    auto original = w.layers;
    using K = KvCacheMode;
    auto run = [&](const std::string& name, K mode, bool panel) {
        Qwen4Model m;
        check(m.init(w,512,128,mode,true) && cudaGetLastError()==cudaSuccess, "Init failed");
        score(m,root,name,ids,tok,panel);
    };
    if (trace) {
        const std::string prefix = trace_dense ? "dense8-" : "kv-";
        for (auto suffix : {"k8v5", "bf16"}) {
            check(!fs::exists(root/(prefix+suffix+".f32")) && !fs::exists(root/(prefix+suffix+".panel")),
                  "Refusing to overwrite existing trace");
        }
        run(prefix+"k8v5", K::K8V5, true);
        run(prefix+"bf16", K::BF16, true);
        return 0;
    }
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
            std::vector<DraftRun> baseline;
            DFlash2Drafter drafts[2];
            if (with_draft) {
                std::cout << "Measuring Swift without a drafter" << std::endl;
                baseline = draft_baseline(w, tok);
                check(drafts[0].load(argv[5], 512, true) && drafts[1].init_worker(drafts[0]),
                      "DFlash shared allocation failed");
            }
            Qwen4Model workers[2];
            for (auto& m : workers)
                check(m.init(w, 262144, 512, K::K8V5, true), "Dual K8V5 allocation failed");
            if (with_draft)
                for (int i = 0; i < 2; ++i)
                    check(workers[i].attach_dflash2(&drafts[i]), "DFlash taps failed");
            constexpr int boundary = 2560;
            std::vector<int32_t> prompt;
            for (int i = 0; i < boundary + 31; ++i) prompt.push_back(ids[i % ids.size()]);
            std::vector<float> previous;
            for (auto& m : workers) {
                std::vector<float> current;
                m.prefill_prefix(prompt.data(), boundary);
                m.remember_chunk(prompt);
                Qwen4StateSnapshot aligned;
                if (with_draft)
                    check(m.capture_state_snapshot(aligned) && !aligned.draft_rings.empty() &&
                          aligned.total_bytes() == m.snapshot_bytes(boundary), "Draft snapshot size");
                int32_t token = m.forward_tokens(prompt.data() + boundary, prompt.size() - boundary, &current);
                check(current.size() == ModelConfig::VOCAB_SIZE, "Missing logits");
                if (!previous.empty()) check(previous == current, "Worker prefill mismatch");
                previous = std::move(current);
                m.remember_prompt(prompt, token);
                Qwen4StateSnapshot exact;
                if (with_draft) check(m.capture_state_snapshot(exact), "Exact snapshot");
                int32_t next = m.forward_tokens(&token, 1), replay = -1;
                if (with_draft) {
                    auto proposed = m.decode_step_dflash2_greedy(next, 2);
                    check(!proposed.empty() && m.replay_prompt(prompt, replay), "Draft replay");
                    Qwen4StateSnapshot saved;
                    check(m.capture_state_snapshot(saved) && saved.draft_rings == exact.draft_rings,
                          "Exact draft rings differ");
                }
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
                if (with_draft) {
                    Qwen4StateSnapshot saved;
                    check(m.capture_state_snapshot(saved) && saved.draft_rings == aligned.draft_rings,
                          "Aligned draft rings differ");
                    m.reset_state();
                    check(m.restore_state_snapshot(aligned) && m.capture_state_snapshot(saved) &&
                          saved.draft_rings == aligned.draft_rings, "Host draft rings differ");
                }
                m.forward_tokens(prompt.data() + boundary, prompt.size() - boundary, &current);
                check(previous == current, "Chunk replay mismatch");
            }
            if (with_draft) {
                std::cout << "Both workers, exact, aligned and host draft rings EXACT" << std::endl;
                compare_drafts(workers[0], tok, baseline);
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
