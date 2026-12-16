#pragma once

// Test-only driver. The first token is pending. A correction commits the
// input at that row, not the wrong proposal or the rest of the block.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace verifier_test {
using Tokens = std::vector<int32_t>;
using Row = std::vector<uint16_t>;

inline void require(bool ok, const std::string& reason) {
    if (!ok) throw std::runtime_error(reason);
}

inline std::vector<Tokens> load_panel(const char* path, int vocab) {
    std::ifstream input(path);
    std::string line;
    std::vector<Tokens> rows;
    while (std::getline(input, line)) {
        std::istringstream stream(line);
        auto& row = rows.emplace_back();
        for (int32_t id; stream >> id;) {
            require(id >= 0 && id < vocab, "Invalid token ID");
            row.push_back(id);
        }
        require(stream.eof() && row.size() > 33 && row.size() <= 128, "Invalid panel row");
    }
    require(input.eof() && rows.size() == 4, "Expected four prompts");
    return rows;
}

// Keep the trace, prompt prefill and forced answer offsets identical across
// cache formats. The 128th input is a target, so only 127 rows are written.
inline Tokens trace_inputs(const std::filesystem::path& root, int vocab) {
    Tokens ids(128);
    std::ifstream input(root/"tokens.i32", std::ios::binary);
    input.read(reinterpret_cast<char*>(ids.data()), ids.size()*sizeof(int32_t));
    require(input && input.peek() == EOF, "Bad trace");
    for (auto id : ids) require(id >= 0 && id < vocab, "Invalid trace ID");
    return ids;
}

template<class Driver>
void capture(Driver& model, const Tokens& ids, const std::vector<Tokens>& panel,
             const std::filesystem::path& root, const std::string& name) {
    auto trace = root/(name + ".f32"), answers = root/(name + ".panel");
    require(!std::filesystem::exists(trace) && !std::filesystem::exists(answers),
            "Refusing to overwrite " + name);
    auto score = [&](const Tokens& input, size_t first, std::ofstream& file) {
        model.begin(input.data(), int(first));
        for (size_t i = first; i+1 < input.size(); ++i) {
            auto logits = model.forward(input[i]);
            require(logits.size() == model.vocab &&
                    std::all_of(logits.begin(), logits.end(), [](float x){ return std::isfinite(x); }),
                    "Invalid logit row");
            file.write(reinterpret_cast<const char*>(logits.data()), logits.size()*sizeof(float));
        }
    };
    std::ofstream file(trace, std::ios::binary);
    score(ids, 0, file);
    file.close();
    require(bool(file), "Trace write failed");
    file.open(answers, std::ios::binary);
    for (const auto& row : panel) score(row, row.size()-33, file);
    file.close();
    require(bool(file), "Panel write failed");
    std::printf("%s 127 + 128 full vocabulary logit rows\n", name.c_str());
}

// A full accepted block at each width, then force a disagreement in each
// of the seven draft positions at width eight. Check the committed rows
// and two more serial rows, so a correct pick cannot hide stale state.
template<class Driver>
void exercise(Driver& model, const std::vector<Tokens>& panel) {
    constexpr int width = 8;
    int checked = 0, complete = 0, cases = 0;
    for (size_t p = 0; p < panel.size(); ++p) {
        const auto& row = panel[p];
        const int first = int(row.size()) - 33;
        Tokens seq{row[first]};
        model.begin(row.data(), first);
        std::vector<Row> serial;
        int usable = width;
        for (int i = 0; i < width + 2; ++i) {
            auto out = model.step({seq.back()});
            require(out.size() == 1 && out[0] >= 0 && out[0] < model.vocab, "Bad serial token");
            serial.push_back(model.read(0));
            const auto& logits = serial.back();
            require(std::none_of(logits.begin(), logits.end(), [](uint16_t x) {
                return (x & 0x7f80) == 0x7f80;
            }), "Non-finite serial logits");
            seq.push_back(out[0]);
            if (model.stop(out[0])) usable = std::min(usable, i + 1);
        }
        if (usable == width) ++complete;
        for (int w = 2; w <= width; ++w) {
            int keep = (w == width) ? 1 : w;
            for (; keep <= std::min(usable, w); ++keep) {
                ++cases;
                const auto tag = "prompt=" + std::to_string(p) + " width=" + std::to_string(w)
                               + " keep=" + std::to_string(keep);
                model.begin(row.data(), first);
                Tokens input(seq.begin(), seq.begin() + w);
                if (keep < w) input[keep] = (input[keep] + 1) % model.vocab;
                auto out = model.step(input);
                require(out == Tokens(seq.begin() + 1, seq.begin() + keep + 1),
                        "Wrong verified IDs at " + tag);
                auto compare = [&](int expected, int slot) {
                    Row got = model.read(slot);
                    const Row& ref = serial[expected];
                    auto diff = std::mismatch(ref.begin(), ref.end(), got.begin(), got.end());
                    if (diff.first != ref.end()) {
                        auto index = diff.first - ref.begin();
                        std::fprintf(stderr, "logits %s row=%d token=%td serial=%04x actual=%04x\n",
                                     tag.c_str(), expected, index, int(ref[index]), int(got[index]));
                        throw std::runtime_error("Non-identical BF16 verifier row");
                    }
                    ++checked;
                };
                for (int i = 0; i < keep; ++i) compare(i, i);
                for (int i = keep; i < keep + 2; ++i) {
                    require(model.step({seq[i]}) == Tokens{seq[i+1]}, "Wrong rollback ID at " + tag);
                    compare(i, 0);
                }
            }
        }
    }
    require(complete > 0, "No prompt exercised the full acceptance range");
    std::printf("Verifier widths 2..8, keep 1..8, two continuation rows EXACT "
                "cases=%d rows=%d vocab=%d\n", cases, checked, model.vocab);
}
}  // namespace verifier_test
