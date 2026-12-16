#include "tokenizer.hpp"

#include <chrono>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

struct TestCase {
    const char* name;
    const char* text;
    std::vector<int32_t> expected;
};

int main(int argc, char** argv) {
    std::string tok_path = argc > 1
        ? argv[1]
        : "/srv/llama-nvme/production-models/text/Qwen3.8-27B-pi-merged-W4A16-AutoRound/tokenizer.json";

    qwen::Tokenizer tok;
    auto t0 = std::chrono::steady_clock::now();
    if (!tok.load_from_json_file(tok_path)) {
        std::fprintf(stderr, "Failed to load %s\n", tok_path.c_str());
        return 1;
    }
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::printf("Loaded tokenizer (%zu vocab entries) in %.1f ms\n", tok.vocab_size(), ms);

    const std::vector<TestCase> cases = {
        {
            "golden_prompt_1",
            "<|im_start|>user\nWhat is 2 + 2? Answer with just the number.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
            {248045, 846, 198, 3710, 369, 220, 17, 478, 220, 17, 30, 21134, 440, 1066, 279, 1324, 13, 248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271},
        },
        {
            "golden_prompt_2",
            "<|im_start|>user\nWrite a 5-line Python fibonacci function.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
            {248045, 846, 198, 7734, 264, 220, 20, 8187, 12654, 73111, 709, 13, 248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271},
        },
        {
            "golden_prompt_3",
            "<|im_start|>user\nExplain what a GPU warp is in two sentences.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
            {248045, 846, 198, 814, 20139, 1092, 264, 21966, 44776, 369, 303, 1330, 22157, 13, 248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271},
        },
        {
            "digits_spaces_crlf_tabs",
            "Hello, world! I'm testing 12345 and   multiple   spaces.\n\nNewline\r\nCRLF\t\ttabs!?!\n",
            {9419, 11, 1814, 0, 353, 2688, 7262, 220, 16, 17, 18, 19, 20, 321, 256, 5081, 256, 12258, 13, 271, 3446, 1021, 317, 34, 77874, 197, 3139, 3325, 0, 25153, 198},
        },
        {
            "unicode_multilingual_emoji",
            "Caf\xc3\xa9 r\xc3\xa9sum\xc3\xa9 na\xc3\xafve \xe2\x80\x94 em-dash \xe2\x80\xa2 bullet \xf0\x9f\x9a\x80 rocket \xe4\xb8\xad\xe6\x96\x87\xe6\xb5\x8b\xe8\xaf\x95 \xe6\x97\xa5\xe6\x9c\xac\xe8\xaa\x9e\xe3\x83\x86\xe3\x82\xb9\xe3\x83\x88 \xd0\x9a\xd0\xb8\xd1\x80\xd0\xb8\xd0\xbb\xd0\xbb\xd0\xb8\xd1\x86\xd0\xb0",
            {34, 2492, 933, 238976, 91603, 571, 1892, 945, 1676, 956, 7061, 16916, 10838, 248, 222, 23542, 220, 99986, 99449, 220, 247359, 181801, 155132, 175740, 168314},
        },
        {
            "indent_code",
            "    indented   code:\n    x = a[0] + b's // comment\n   \nend",
            {262, 1214, 15397, 256, 1970, 25, 198, 262, 830, 283, 264, 58, 15, 60, 478, 292, 579, 434, 3847, 56963, 400},
        },
        {
            "contractions_case",
            "Don't stop! WE'RE HERE, she'll go, he'd run, I've seen.",
            {7751, 914, 2842, 0, 19076, 90902, 18667, 11, 1292, 3172, 708, 11, 551, 4035, 1542, 11, 353, 2908, 3753, 13},
        },
    };

    int failures = 0;
    for (const auto& tc : cases) {
        auto got = tok.encode(tc.text, true);
        if (got != tc.expected) {
            ++failures;
            std::printf("FAIL [%s]: got %zu tokens, expected %zu\n  got:      ",
                        tc.name, got.size(), tc.expected.size());
            for (int32_t x : got) std::printf("%d ", x);
            std::printf("\n  expected: ");
            for (int32_t x : tc.expected) std::printf("%d ", x);
            std::printf("\n");
        } else {
            std::string dec = tok.decode(got, false);
            if (dec != tc.text) {
                ++failures;
                std::printf("FAIL decode roundtrip [%s]\n", tc.name);
            } else {
                std::printf("PASS [%s] (%zu tokens)\n", tc.name, got.size());
            }
        }
    }

    // Verify golden prompt 2 completion decode + binary roundtrip
    std::vector<int32_t> fib_gen = {
        71093, 12305, 198, 727, 15336, 1393, 1590, 198, 262, 264, 11, 292,
        283, 220, 15, 11, 220, 16, 198, 262, 364, 696, 303, 2020, 1393, 1590,
        198, 285, 264, 11, 292, 283, 292, 11, 264, 478, 292, 198, 262, 460,
        264, 198, 71093, 248046
    };
    std::string fib_text = tok.decode(fib_gen, true);
    std::string expected_fib = "```python\ndef fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n```";
    if (fib_text != expected_fib) {
        ++failures;
        std::printf("FAIL fib decode:\ngot:\n%s\nexp:\n%s\n", fib_text.c_str(), expected_fib.c_str());
    } else {
        std::printf("PASS [golden_fib_decode]\n");
    }

    // Binary serialize/reload check
    auto bin = tok.serialize_binary();
    if (argc > 2) {
        // Little-endian .qbin v2 embeds the serialized tokenizer separately
        // from the Marlin arena. Compare all pieces, flags and merge entries.
        std::ifstream pack(argv[2], std::ios::binary);
        uint32_t header[4]{};
        uint64_t offset = 0, size = 0;
        pack.read(reinterpret_cast<char*>(header), sizeof(header));
        pack.read(reinterpret_cast<char*>(&offset), sizeof(offset));
        pack.read(reinterpret_cast<char*>(&size), sizeof(size));
        std::vector<uint8_t> data(bin.size());
        if (!pack || header[0] != 0x4e425151u || header[1] != 2 || size != bin.size() ||
            !pack.seekg(offset).read(reinterpret_cast<char*>(data.data()), data.size()) || data != bin) {
            std::fprintf(stderr, "FAIL tokenizer in %s differs from %s\n", argv[2], tok_path.c_str());
            return 1;
        }
        std::printf("PASS [packed_tokenizer] %zu bytes\n", data.size());
    }
    qwen::Tokenizer tok2;
    if (!tok2.load_from_binary(bin.data(), bin.size())) {
        ++failures;
        std::printf("FAIL binary reload\n");
    } else {
        for (const auto& tc : cases) {
            if (tok2.encode(tc.text, true) != tc.expected) {
                ++failures;
                std::printf("FAIL binary [%s]\n", tc.name);
            }
        }
        std::printf("PASS [binary_roundtrip] (%.2f MiB)\n", bin.size() / (1024.0 * 1024.0));
    }

    // Chat format check against prompt 1
    std::string formatted = tok.format_chat({{"user", "What is 2 + 2? Answer with just the number."}}, false, true);
    if (formatted != cases[0].text) {
        ++failures;
        std::printf("FAIL format_chat mismatch\n");
    } else {
        std::printf("PASS [format_chat]\n");
    }

    return failures == 0 ? 0 : 1;
}
