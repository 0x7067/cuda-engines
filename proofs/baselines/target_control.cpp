// Qwen 3f00280 only. Keep the weights, buffers and prompt execution
// fixed while changing two independent T=1 launch decisions.
#include "panel_target.hpp"

namespace qwen { extern unsigned panel_decode_mask; }

namespace {
// Every mask appears in every slot. Every ordered pair occurs once
// consecutively within a block of four. Bit 0 is specialized RMSNorm,
// bit 1 is the combined A/B projection.
constexpr unsigned order[4][4] = {
    {0,1,3,2}, {1,2,0,3}, {2,3,1,0}, {3,0,2,1}
};

Tokens replay(Target& target, const std::vector<Tokens>& panel, unsigned mask,
              int round, const fs::path& output) {
    qwen::panel_decode_mask = mask;
    const bool warm = round == 0;
    const auto name = output / std::to_string(mask);
    std::ofstream prefix, decode;
    std::vector<float> row;
    if (warm) {
        prefix.open(name.string() + ".prefix", std::ios::binary);
        decode.open(name.string() + ".panel", std::ios::binary);
        row.resize(Target::vocab);
    }
    auto save = [&](std::ofstream& stream) {
        target.scores(row);
        require(std::all_of(row.begin(), row.end(), [](float x){ return std::isfinite(x); }),
                "Nonfinite scores");
        stream.write(reinterpret_cast<const char*>(row.data()), row.size()*sizeof(float));
    };
    Tokens choices;
    choices.reserve(132);
    int64_t td = 0;
    for (const auto& ids : panel) {
        const int n = int(ids.size()) - 33;
        target.reset(int(ids.size()));
        checked(cudaDeviceSynchronize());
        target.step(ids.data(), n, 0);
        choices.push_back(target.pick());
        if (warm) save(prefix);
        auto start = Clock::now();
        for (int i = n; i < n+32; ++i) {
            target.step(&ids[i], 1, i);
            choices.push_back(target.pick());
            if (warm) save(decode);
        }
        td += elapsed(start);
    }
    require(choices.size() == 132, "Incomplete panel");
    if (warm) {
        prefix.close();
        decode.close();
        require(bool(prefix) && bool(decode), "Score write failed");
    }
    // Include the actual IDs in every record, even when a check fails.
    std::cout << "target round " << round << " mask " << mask
              << " decode_ns " << (warm ? 0 : td) << " ids";
    for (int id : choices) std::cout << ' ' << id;
    std::cout << std::endl;
    return choices;
}
}  // namespace

int main(int argc, char** argv) try {
    require(argc == 5, "Usage: revision PACK PANEL_IDS OUTPUT_DIR forward|reverse");
    const fs::path output = argv[3];
    const std::string direction = argv[4];
    require(direction == "forward" || direction == "reverse", "Invalid run order");
    const bool reverse = direction == "reverse";
    const auto panel = load_panel(argv[2], Target::vocab);
    require(fs::create_directory(output), "Refusing to overwrite a recording");
    Target target;
    target.load(argv[1], "-");
    Tokens reference;
    for (int round = 0; round <= 4; ++round) {
        for (int i = 0; i < 4; ++i) {
            const int j = reverse ? 3-i : i;
            const unsigned mask = round == 0 ? j : order[reverse ? 4-round : round-1][j];
            auto choices = replay(target, panel, mask, round, output);
            if (reference.empty()) reference = choices;
            require(choices == reference, "Different prediction under isolated dispatch");
        }
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << "Target control failed – " << e.what() << '\n';
    return 1;
}
