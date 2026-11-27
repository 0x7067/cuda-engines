#include "parsers.hpp"
#include "tokenizer.hpp"

#include <cassert>
#include <iostream>

int main(int argc, char** argv) {
    std::string tok_path = (argc > 1)
        ? argv[1]
        : "/data/development/llama-serving/inkling-2-mini/vllm-ed40e7da625f594fc9c4990f5f66be24873c22d7/tokenizer.json";

    inkling::Tokenizer tok;
    assert(tok.load(tok_path));

    // Test 1: thinking + text + tool call + end_sampling
    std::string stream_text =
        "<|message_model|><|content_thinking|>Let me check weather.<|end_message|>"
        "<|message_model|>get_weather<|content_invoke_tool_json|>"
        "{\"name\":\"get_weather\",\"args\":{\"city\":\"SF\",\"unit\":\"c\"}}<|end_message|>"
        "<|message_model|><|content_text|>Checking SF weather now.<|end_message|>"
        "<|content_model_end_sampling|>";

    auto ids = tok.encode(stream_text, true);
    inkling::InklingStreamParser parser(tok, true, "call_test");

    std::string streamed_reasoning, streamed_content, streamed_tool_name, streamed_tool_args;
    for (int32_t id : ids) {
        auto d = parser.feed_token(id);
        streamed_reasoning += d.reasoning;
        streamed_content += d.content;
        for (const auto& td : d.tool_calls) {
            if (!td.name.empty()) streamed_tool_name = td.name;
            streamed_tool_args += td.arguments;
        }
    }
    auto fin = parser.finish();
    streamed_reasoning += fin.reasoning;
    streamed_content += fin.content;

    assert(streamed_reasoning == "Let me check weather.");
    assert(streamed_content == "Checking SF weather now.");
    assert(streamed_tool_name == "get_weather");
    assert(streamed_tool_args == "{\"city\":\"SF\",\"unit\":\"c\"}");
    assert(parser.tool_calls().size() == 1);
    assert(parser.tool_calls()[0].name == "get_weather");
    assert(parser.tool_calls()[0].arguments_json == "{\"city\":\"SF\",\"unit\":\"c\"}");

    std::cout << "test_parsers PASS\n";
    return 0;
}
