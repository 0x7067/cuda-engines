// Replay the same fixed forced panel against older Qwen and Inkling builds.
// Only this observer TU uses -fno-access-control to read private score buffers.
// The model, kernels and loader compile unmodified. No serving or tokenization.
#include "panel_target.hpp"

namespace {
void observe(Target& target, const std::vector<Tokens>& panel, const fs::path& file,
             bool archive, bool prefixes) {
    Tokens reference;
    // By default, fail on the first mismatch. A historical build may be
    // nonrepeatable. Keep every different sequence in the archival record.
    auto report = [&](const Tokens& observed) {
        if (observed != reference) {
            require(archive, "Changed prediction on repeat");
            std::cout << " CHANGED";
            for (int id : observed) std::cout << ' ' << id;
        }
        std::cout << std::endl;
    };
    for (int run = 0; run <= 5; ++run) {
        Tokens choices;
        choices.reserve(132);
        int64_t pp = 0, td = 0;
        int prefix = 0;
        for (const auto& ids : panel) {
            const int n = int(ids.size()) - 33;
            prefix += n;
            target.reset(int(ids.size()));
            checked(cudaDeviceSynchronize());
            auto start = Clock::now();
            target.step(ids.data(), n, 0);
            choices.push_back(target.pick());
            pp += elapsed(start);
            start = Clock::now();
            for (int i = n; i < n + 32; ++i) {
                target.step(&ids[i], 1, i);
                choices.push_back(target.pick());
            }
            td += elapsed(start);
        }
        if (run == 0) {
            reference = choices;
            std::cout << "panel " << target.mode << ' ' << prefix << " 128";
            for (int id : reference) std::cout << ' ' << id;
            std::cout << std::endl;
        } else {
            std::cout << "repeat " << run << " prefill_ns " << pp
                      << " decode_ns " << td;
            if (choices == reference) std::cout << " EXACT";
            report(choices);
        }
    }
    std::ofstream out(file, std::ios::binary);
    std::vector<float> row(target.vocab);
    std::ofstream pre;
    if (prefixes) {
        auto prefix_file = fs::path(file).replace_extension(".prefix");
        require(!fs::exists(prefix_file), "Refusing to overwrite prefix scores");
        pre.open(prefix_file, std::ios::binary);
    }
    auto save = [&](std::ofstream& stream) {
        target.scores(row);
        require(std::all_of(row.begin(), row.end(), [](float x){ return std::isfinite(x); }),
                "Nonfinite scores");
        stream.write(reinterpret_cast<const char*>(row.data()), row.size()*sizeof(float));
    };
    Tokens observed;
    for (const auto& ids : panel) {
        const int n = int(ids.size()) - 33;
        target.reset(int(ids.size()));
        target.step(ids.data(), n, 0);
        observed.push_back(target.pick());
        if (prefixes) save(pre);
        for (int i = n; i < n+32; ++i) {
            target.step(&ids[i], 1, i);
            observed.push_back(target.pick());
            save(out);
        }
    }
    out.close();
    if (prefixes) {
        pre.close();
        require(bool(pre), "Prefix score write failed");
    }
    require(bool(out) && observed.size() == reference.size(), "Incomplete panel");
    std::cout << "captured 128 rows " << target.vocab;
    report(observed);
}
}  // namespace

int main(int argc, char** argv) try {
    const bool archive = argc == 6 && std::string(argv[5]) == "--archive";
    const bool prefixes = argc == 6 && std::string(argv[5]) == "--prefix";
    require(argc == 5 || archive || prefixes,
            "Usage: revision PACK TOKENIZER_OR_DASH PANEL_IDS OUTPUT.panel [--archive|--prefix]");
    require(!fs::exists(argv[4]), "Refusing to overwrite panel");
    Target target;
    const auto panel = load_panel(argv[3], target.vocab);
    target.load(argv[1], argv[2]);
    observe(target, panel, argv[4], archive, prefixes);
    return 0;
} catch (const std::exception& e) {
    std::cerr << "Panel failed – " << e.what() << '\n';
    return 1;
}
