// CPU-only conformance checks for the three native tokenizers. Optional timings
// use real tokenizer files and exclude loading, input construction and checks.
#include "../qwen/src/tokenizer.hpp"
#include "../qwen4/src/tokenizer.hpp"
#include "../inkling/src/tokenizer.hpp"
#include "bpe.hpp"
#include "json.hpp"
#include "completion.hpp"
#include "utf8.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using IDs = std::vector<int32_t>;

// Some merges outrank the rules that create their inputs. Applying a newly
// available rule before finishing the current round changes e.g. "aaaaa".
constexpr auto vocab = R"({
  "model":{"vocab":{
    "a":1,"b":2,"c":3,"aa":4,"aaa":5,"aaaa":6,"ab":7,"aba":8,"abab":9,
    "bc":10,"ca":11,"bab":12,"cb":13,"cc":14,"cba":15,"bca":16,"ccc":17,
    "<":18,">":19,"!":20,"Ā":21,"Ċ":22,"Ġ":23,"Ã":24,"©":25,"ÿ":26
  },"merges":[["aa","a"],"ab a","b ab","cb a","aa aa","ab ab","bc a",
              "a a","a b","b c","c a","c b","c c"]},
  "added_tokens":[{"id":40,"content":"<a>","special":true},
                  {"id":41,"content":"<a><b>","special":true},
                  {"id":42,"content":"!<a>","special":true}]
})";

// Independent reference for a single lowercase chunk longer than any piece.
// Try rules in rank order and rebuild the whole sequence after each round.
IDs reference(std::string_view text) {
    struct Rule { int32_t a, b, out; };
    constexpr Rule rules[] = {
        {4,1,5}, {7,1,8}, {2,7,12}, {13,1,15}, {4,4,6}, {7,7,9}, {10,1,16},
        {1,1,4}, {1,2,7}, {2,3,10}, {3,1,11}, {3,2,13}, {3,3,14}
    };
    IDs ids;
    for (char c : text) ids.push_back(c - 'a' + 1);
    IDs next;
    for (;;) {
        for (auto [a, b, out] : rules) {
            next.clear();
            for (size_t i = 0; i < ids.size();) {
                if (ids[i] == a && i + 1 < ids.size() && ids[i+1] == b) {
                    next.push_back(out);
                    i += 2;
                } else {
                    next.push_back(ids[i++]);
                }
            }
            if (next.size() < ids.size()) break;
        }
        if (next.size() == ids.size()) return ids;
        ids.swap(next);
    }
}

void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

void utf8_cases() {
    engines::Utf8Stream stream;
    const std::string sample = "café 中文 👋";
    for (size_t i = 0; i <= sample.size(); ++i) {
        auto result = stream.push(sample.substr(0, i));
        result += stream.push(sample.substr(i));
        check(result == sample && stream.flush().empty(), "UTF-8 token split");
    }
    check(stream.push("x\xf0\x9f") == "x" && stream.flush() == "�" && stream.flush().empty(),
          "generation ends inside a character");
    check(stream.push("\xe2\x82").empty() && stream.push("A\x80") == "�A�",
          "recover after an incomplete character");
    check(stream.push("\xc0\x80\xe0\x80\x80") == "�����" &&
          stream.push("\xed\xa0\x80") == "���" &&
          stream.push("\xf4\x90\x80\x80") == "����", "invalid Unicode scalars");
    check(stream.push("\xe2").empty(), "buffer leading byte");
    stream.reset();
    check(stream.push("hello") == "hello", "no pending bytes across requests");
}

void json_cases() {
    auto limit = [](const char* json) { return engines::requested_tokens(engines::parse_json(json), 100); };
    check(limit("{}") == 100 && limit(R"({"max_tokens":7,"max_completion_tokens":null})") == 7 &&
          limit(R"({"max_tokens":7,"max_completion_tokens":3})") == 3 &&
          limit(R"({"max_tokens":4294967296})") == std::numeric_limits<int>::max(),
          "completion limit precedence and narrowing");
    // The general JSON reader still builds objects in order and retains duplicates.
    const auto root = engines::parse_json(
        R"({"a":[{},[],null,false,1.5,"\ud83d\udc4b"],"\u0061":2})");
    check(root.obj_val.size() == 2 && root.at("a").arr_val.size() == 6 &&
          root.at("a").arr_val[5].as_string() == "\xf0\x9f\x91\x8b" &&
          root.obj_val.back().second.as_int() == 2, "JSON object traversal");
}

template<class Tokenizer>
void loader_cases(Tokenizer& tok) {
    // The first section wins. Process all vocab entries in source order and
    // resolve merges against the final map, including added-token overrides.
    check(tok.load_from_json_bytes(R"({
      "ignored":{"nested":[true,null,{"model":{}},3.25]},
      "\u006dodel":{
        "merges":[{},["a"],"ignored",["a","\u0062"],"b c",["a","b","extra"]],
        "vocab":{"a":1.0,"\u0061":9,"b":2,"c":3,"ab":4,"bc":5,"\u0100":6,"\\":7},
        "vocab":{},"merges":[]
      },
      "model":{},
      "added_tokens":[{"content":"\u003ct\u003e","special":true,"id":8,"id":11},
                      {"special":false,"id":10,"content":"b"}],
      "added_tokens":[]
    })"), "out-of-order JSON");
    check(tok.decode({9,6,7}) == std::string("a\0\\", 3), "escaped pieces and duplicate keys");
    check(tok.encode("a<t>b") == IDs{1,8,10} && tok.decode({8,10}, true) == "b",
          "added token order, escaping and ID override");
    if constexpr (requires { tok.serialize_binary(); }) {
        check(tok.encode("abc", false) == IDs{1,5}, "Qwen last duplicate merge wins");
    } else {
        check(tok.encode("abc", false) == IDs{4,3}, "Inkling first duplicate merge wins");
    }

    for (const char* broken : {
        R"({})",
        R"({"model":{"vocab":{}}})",
        R"({"model":{"merges":[]}})",
        R"({"model":{"vocab":[],"merges":[]}})",
        R"({"model":{"vocab":{},"merges":{}}})",
        R"({"model":{"vocab":{},"merges":[["a",]]}})",
        R"({"model":{"vocab":{"\u0xx0":0},"merges":[]}})",
        R"({"model":{"vocab":{},"merges":[]},"extra":[1,]})",
        R"({"model":{"vocab":{},"merges":[]},"added_tokens":[{"id":2,"content":"c"}]})",
        R"({"model":{"vocab":{"a":-},"merges":[]}})",
        R"({"model":{"vocab":{"a":1.5},"merges":[]}})",
        R"({"model":{"vocab":{"a":1e},"merges":[]}})",
        R"({"model":{"vocab":{"a":1e400},"merges":[]}})",
        R"({"model":{"vocab":{"a":2147483647},"merges":[]}})"
    }) {
        bool rejected = false;
        try { tok.load_from_json_bytes(broken); }
        catch (const std::runtime_error&) { rejected = true; }
        check(rejected, "malformed tokenizer JSON accepted");
        check(tok.encode("a<t>b") == IDs{1,8,10}, "malformed reload changed tokenizer");
    }
}

void signed_spans() {
    // The first sparse merge switches to the heap. A lower-ranked rule
    // that becomes possible in a later round produces a signed token.
    auto lookup = [](int32_t a, int32_t b, uint32_t& rank, int32_t& result) {
        if (a == 1 && b == 2) { rank = 1; result = 3; }
        else if (a == 4 && b == 5) { rank = 2; result = 6; }
        else if (a == 3 && b == 6) { rank = 0; result = -1; }
        else if (a == -1 && b == 7) { rank = 3; result = 8; }
        else return false;
        return true;
    };
    for (bool negative : {false, true}) {
        IDs ids(128, 0);
        ids[24] = negative ? -2 : 0;
        ids.insert(ids.end(), {1,2,4,5,7,4,5,3,4,5});
        IDs expected(ids.begin(), ids.begin()+128);
        expected.insert(expected.end(), {8,6,-1});
        ids.resize(engines::bpe::merge(ids.data(), ids.size(), lookup));
        check(ids == expected, "signed token at a span boundary");
    }
}

template<class Tokenizer>
void cases(const Tokenizer& tok) {
    check(tok.encode("").empty(), "empty input");
    check(tok.encode("ccc") == IDs{17}, "whole vocabulary piece without merge");
    check(tok.encode("azb") == IDs{1,0,2}, "missing byte");
    const std::string_view raw("\0\n \xc3\xa9\xff", 6);
    check(tok.encode(raw) == IDs{21,22,23,24,25,26} && tok.decode(tok.encode(raw)) == raw,
          "NUL, whitespace, UTF-8 and invalid byte");
    check(tok.encode("a<a><b><a>b", true) == IDs{1,41,40,2}, "longest added token");
    check(tok.encode("a<a><b><a>b", false) == IDs{1,18,1,19,18,2,19,18,1,19,2},
          "literal added token");
    if constexpr (requires { tok.serialize_binary(); }) {
        check(tok.encode("b!<a>b", true) == IDs{2,42,2}, "Qwen added token starting with !");
    }
    std::mt19937 rng(234);
    for (int n : {5, 15, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 1025, 8193, 32769}) {
        std::string text(n, 'a');
        for (int trial = 0; trial < 5; ++trial) {
            if (trial == 1) for (int i = 1; i < n; i += 2) text[i] = 'b';
            if (trial >= 2) for (char& c : text) c = char('a' + rng() % 3);
            const IDs expected = reference(text);
            for (bool special : {false, true}) {
                if (tok.encode(text, special) != expected) {
                    std::fprintf(stderr, "length=%d trial=%d parse_special=%d\n", n, trial, special);
                    throw std::runtime_error("ranked merge mismatch");
                }
            }
        }
    }
}

template<class Tokenizer>
void test(const char* name) {
    Tokenizer tok;
    loader_cases(tok);
    check(tok.load_from_json_bytes(vocab), "fixture load");
    cases(tok);
    auto reload = [&] {
        check(tok.load_from_json_bytes(R"({"model":{"vocab":{"a":9,"b":8},"merges":[]}})"),
              "replacement fixture load");
        check(tok.encode("aab") == IDs{9,9,8}, "stale byte IDs or merge rules");
        check(tok.encode("<a>") == IDs{0,9,0}, "stale added token");
    };
    if constexpr (requires { tok.serialize_binary(); }) {
        auto bytes = tok.serialize_binary();
        reload();
        check(tok.load_from_binary(bytes.data(), bytes.size()), "binary reload");
        cases(tok);
    }
    reload();
    check(tok.load_from_json_bytes(vocab), "restore JSON fixture");
    check(tok.encode("a<a>b") == IDs{1,40,2}, "restore added tokens");
    std::printf("%s tokenizer PASS\n", name);
}

template<class Tokenizer>
void benchmark(const char* engine, const char* path) {
    Tokenizer tok;
    if constexpr (requires { tok.load(path); }) check(tok.load(path), path);
    else check(tok.load_from_json_file(path), path);

    auto measure = [&](const char* name, const std::string& input, bool special) {
        const IDs expected = tok.encode(input, special);
        check(!expected.empty() && tok.decode(expected) == input, "real input round trip");
        uint64_t hash = 14695981039346656037ULL;
        for (auto id : expected) hash = (hash ^ uint32_t(id)) * 1099511628211ULL;
        std::array<int64_t, 7> times;
        for (auto& ns : times) {
            const auto start = std::chrono::steady_clock::now();
            auto ids = tok.encode(input, special);
            const auto end = std::chrono::steady_clock::now();
            check(ids == expected, "inconsistent token IDs");
            ns = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
        }
        std::printf("%s %s special=%d bytes=%zu ids=%zu hash=%016" PRIx64 " ns=",
                    engine, name, special, input.size(), expected.size(), hash);
        for (auto ns : times) std::printf(" %" PRId64, ns);
        std::sort(times.begin(), times.end());
        std::printf(" median=%" PRId64 "\n", times[times.size()/2]);
    };
    std::string code, identifier, cjk;
    for (int i = 0; i < 512; ++i)
        code += "Don't modify either list. Return a sorted copy.\n"
                "def merge(a, b):\n    return sorted(a + b)  # O(n log n)\n";
    std::mt19937 rng(234);
    for (int i = 0; i < 4096; ++i) identifier += char('a' + rng() % 26);
    for (int i = 0; i < 2048; ++i) engines::detail::append_utf8(cjk, 0x4e00 + rng() % 0x5200);
    for (bool special : {false, true}) {
        measure("text_code", code, special);
        measure("identifier", identifier, special);
        measure("cjk", cjk, special);
    }
}
}  // namespace

int main(int argc, char** argv) try {
    if (argc != 1 && (argc != 5 || std::string_view(argv[1]) != "--bench")) {
        std::fprintf(stderr, "Usage: %s [--bench QWEN.json QWEN4.json INKLING.json]\n", argv[0]);
        return 2;
    }
    json_cases();
    utf8_cases();
    signed_spans();
    test<qwen::Tokenizer>("qwen");
    test<qwen4::Tokenizer>("qwen4");
    test<inkling::Tokenizer>("inkling");
    if (argc == 5) {
        benchmark<qwen::Tokenizer>("qwen", argv[2]);
        benchmark<qwen4::Tokenizer>("qwen4", argv[3]);
        benchmark<inkling::Tokenizer>("inkling", argv[4]);
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "Tokenizer test failed: %s\n", e.what());
    return 1;
}
