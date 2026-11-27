#include "json.hpp"
#include "parsers.hpp"
#include "tokenizer.hpp"

#include <cassert>
#include <cstdio>
#include <string>
#include <vector>

namespace {

int test_stop_filter() {
    qwen::StopSequenceFilter f({"<|endoftext|>", "\nUser:"});
    std::string a, b, c;
    bool m1 = f.push("Hello world\n", a);
    assert(!m1);
    bool m2 = f.push("Us", b);
    assert(!m2);
    bool m3 = f.push("er: ignored tail", c);
    assert(m3);
    std::string combined = a + b + c + f.flush();
    if (combined != "Hello world") {
        std::fprintf(stderr, "FAIL stop_filter: got '%s'\n", combined.c_str());
        return 1;
    }
    std::printf("PASS [stop_sequence_filter]\n");
    return 0;
}

int test_reasoning_parser() {
    qwen::ReasoningStreamParser p(/*start_in_thinking=*/true);
    std::string r_all, c_all;
    const char* chunks[] = {"Let me think", " deeply.</th", "ink>\n\nThe answer", " is 42."};
    for (const char* ck : chunks) {
        std::string r, c;
        p.push(ck, r, c);
        r_all += r;
        c_all += c;
    }
    std::string rt, ct;
    p.flush(rt, ct);
    r_all += rt;
    c_all += ct;
    if (r_all != "Let me think deeply." || c_all != "The answer is 42.") {
        std::fprintf(stderr, "FAIL reasoning_parser: r='%s' c='%s'\n", r_all.c_str(), c_all.c_str());
        return 1;
    }
    std::printf("PASS [reasoning_stream_parser]\n");
    return 0;
}

int test_qwen_xml_tool_parser() {
    auto tj = qwen::parse_json(R"([
        {"type":"function","function":{"name":"read_file","parameters":{"type":"object","properties":{"path":{"type":"string"},"offset":{"type":"integer"},"recursive":{"type":"boolean"}}}}}
    ])");
    auto schemas = qwen::extract_tool_schemas(&tj);
    qwen::QwenXmlToolParser tp(schemas, "call_1");

    const std::string xml =
        "Sure, checking now.\n"
        "<tool_call>\n"
        "<function=read_file>\n"
        "<parameter=path>\n"
        "/tmp/foo.txt\n"
        "</parameter>\n"
        "<parameter=offset>\n"
        "42\n"
        "</parameter>\n"
        "<parameter=recursive>\n"
        "true\n"
        "</parameter>\n"
        "</function>\n"
        "</tool_call>\n";

    std::string content;
    int opened = 0, args = 0;
    for (size_t i = 0; i < xml.size(); i += 7) {
        auto d = tp.push(xml.substr(i, 7));
        content += d.content_delta;
        opened += static_cast<int>(d.opened_calls.size());
        args += static_cast<int>(d.arg_deltas.size());
    }
    auto fin = tp.finish();
    content += fin.content_delta;
    opened += static_cast<int>(fin.opened_calls.size());
    args += static_cast<int>(fin.arg_deltas.size());

    if (content != "Sure, checking now.\n" || opened != 1 || args != 1 || tp.completed_calls().size() != 1) {
        std::fprintf(stderr, "FAIL tool_parser structure: content='%s' opened=%d args=%d\n",
                     content.c_str(), opened, args);
        return 1;
    }
    const auto& tc = tp.completed_calls()[0];
    std::string expected_args = R"({"path":"/tmp/foo.txt","offset":42,"recursive":true})";
    if (tc.name != "read_file" || tc.arguments_json != expected_args) {
        std::fprintf(stderr, "FAIL tool_parser call: name='%s' args='%s'\n",
                     tc.name.c_str(), tc.arguments_json.c_str());
        return 1;
    }
    std::printf("PASS [qwen_xml_tool_parser]\n");
    return 0;
}

int test_format_chat_ex() {
    qwen::Tokenizer tok;
    qwen::ChatFormatOptions opts;
    opts.enable_thinking = false;
    opts.add_generation_prompt = true;
    opts.preserve_thinking = false;
    opts.tools_json.push_back(R"({"type":"function","function":{"name":"ping"}})");

    std::vector<qwen::ChatMessage> msgs;
    msgs.push_back({"system", "Be concise."});
    msgs.push_back({"user", "Ping server"});
    qwen::ChatMessage asst;
    asst.role = "assistant";
    asst.tool_calls.push_back({"call_1", "ping", "{}"});
    msgs.push_back(asst);
    msgs.push_back({"tool", "{\"ok\":true}", "", {}, "call_1"});

    std::string out = tok.format_chat_ex(msgs, opts);
    if (out.find("<tools>\n{\"type\":\"function\",\"function\":{\"name\":\"ping\"}}\n</tools>") == std::string::npos ||
        out.find("Be concise.<|im_end|>") == std::string::npos ||
        out.find("<tool_call>\n<function=ping>\n</function>\n</tool_call><|im_end|>") == std::string::npos ||
        out.find("<|im_start|>user\n<tool_response>\n{\"ok\":true}\n</tool_response><|im_end|>") == std::string::npos ||
        out.find("<|im_start|>assistant\n<think>\n\n</think>\n\n") == std::string::npos) {
        std::fprintf(stderr, "FAIL format_chat_ex:\n%s\n", out.c_str());
        return 1;
    }

    // Also test forced \n</think>\n\n boundary parsing in ReasoningStreamParser (reasoning_budget)
    qwen::ReasoningStreamParser rp(/*start_in_thinking=*/true);
    std::string r_tot, c_tot, rd, cd;
    rp.push("Thought token 1", rd, cd); r_tot += rd; c_tot += cd;
    rp.push("\n</think>\n\n", rd, cd); r_tot += rd; c_tot += cd;
    rp.push("Final concise answer.", rd, cd); r_tot += rd; c_tot += cd;
    rp.flush(rd, cd); r_tot += rd; c_tot += cd;
    if (r_tot != "Thought token 1\n" || c_tot != "Final concise answer.") {
        std::fprintf(stderr, "FAIL budget boundary parser: r='%s' c='%s'\n", r_tot.c_str(), c_tot.c_str());
        return 1;
    }
    std::printf("PASS [format_chat_ex_tools]\n");
    return 0;
}

}  // namespace

int main() {
    int f = 0;
    f += test_stop_filter();
    f += test_reasoning_parser();
    f += test_qwen_xml_tool_parser();
    f += test_format_chat_ex();
    return f == 0 ? 0 : 1;
}
