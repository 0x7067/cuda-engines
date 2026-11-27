#include "tokenizer.hpp"

#include <cassert>
#include <iostream>
#include <vector>

int main(int argc, char** argv) {
    std::string tok_path = (argc > 1)
        ? argv[1]
        : "/data/development/llama-serving/inkling-2-mini/unbound-v3-14d5c3e1ced6140d2f150feb74e4c60f65be7bf5/tokenizer.json";

    inkling::Tokenizer tok;
    if (!tok.load(tok_path)) {
        std::cerr << "Failed to load tokenizer: " << tok_path << "\n";
        return 1;
    }

    struct Case {
        const char* text;
        std::vector<int32_t> expected;
    };
    std::vector<Case> cases = {
        {"Hello, world!", {32269, 11, 150770, 0}},
        {"Thinking effort level: 0.9", {34182, 279, 154554, 150628, 25, 220, 15, 13, 24}},
        {"The quick brown fox jumps over the lazy dog. 1234567890",
         {371, 157021, 161319, 220, 32329, 160581, 82, 150053, 149876, 161703, 153350, 13, 220, 70904, 81554, 91927, 15}},
        {"Don't can't I've we're they'll it's O'Brien",
         {3158, 6, 83, 149951, 6, 83, 149904, 6, 290, 149961, 6, 261, 150051, 6, 359, 149921, 6, 82, 149979, 6, 42243}},
        {"def foo(x: int) -> str:\n    return f\"val={x + 42}\"\n",
         {1719, 173339, 7, 87, 25, 150167, 8, 197005, 150366, 25, 198, 149862, 150583, 149983, 1, 793, 28, 90, 87, 196986, 220, 68872, 92, 1, 198}},
        {"HTTPServer SSLContext camelCase PascalCase ALLCAPS123",
         {146005, 52861, 199073, 41739, 220, 39907, 4474, 170720, 4474, 198269, 146083, 145881, 50, 70904}},
        {"   multiple   spaces\n\n\ttabs\r\nwindows",
         {149859, 151389, 149859, 156465, 68014, 197, 4338, 82, 68247, 81437}},
        {"https://example.com/a/b/c?x=1&y=2",
         {68713, 25, 145055, 1805, 13, 376, 14, 64, 14, 65, 14, 66, 30, 87, 28, 16, 5, 88, 28, 17}},
        {"Olá mundo! 日本語テスト 🚀",
         {34805, 5156, 151700, 0, 220, 90626, 22912, 2804, 3527, 3529, 220, 108185}},
        {"<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|><|message_user|><|content_text|>What is 2+2?<|end_message|>",
         {200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15, 13, 24, 200010, 200000, 200004, 1775, 149884, 220, 17, 10, 17, 30, 200010}},
    };

    int failures = 0;
    for (size_t i = 0; i < cases.size(); ++i) {
        auto got = tok.encode(cases[i].text, true);
        if (got != cases[i].expected) {
            std::cerr << "MISMATCH on case " << i << ": " << cases[i].text << "\n  got (" << got.size() << "):";
            for (auto x : got) std::cerr << " " << x;
            std::cerr << "\n  exp (" << cases[i].expected.size() << "):";
            for (auto x : cases[i].expected) std::cerr << " " << x;
            std::cerr << "\n";
            ++failures;
        }
    }
    if (failures > 0) return 1;

    // Chat rendering test
    std::vector<inkling::ChatMessage> msgs;
    inkling::ChatMessage u;
    u.role = "user";
    u.content = "What is 2+2?";
    msgs.push_back(u);
    inkling::RenderOptions opts;
    opts.reasoning_effort = 0.9;
    auto prompt = tok.render_chat_messages(msgs, nullptr, opts);
    assert(prompt == cases.back().expected);

    std::cout << "test_tokenizer BITWISE-EXACT HF PARITY PASS (10/10 cases)\n";
    return 0;
}
