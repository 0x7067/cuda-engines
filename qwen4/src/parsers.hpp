#pragma once
#include "json.hpp"
#include "../../common/qwen_parsers.hpp"

namespace qwen4 {
using engines::partial_tag_suffix_len;
using engines::StopSequenceFilter;
using engines::ReasoningStreamParser;
using engines::ToolSchemaMap;
using engines::extract_tool_schemas;
using engines::ParsedToolCall;
using engines::ToolStreamDelta;
using engines::QwenXmlToolParser;

// Qwen4 control-token-ID assistant response parser (matches parse_assistant_response_ids in encoding_qwen4.py).
// Splits on real control token IDs (TOK_THINK_START/END, TOK_TOOL_CALL_OPEN/CLOSE, TOK_IM_END)
// so plain-text tags inside data cannot spoof protocol boundaries.
struct ParsedAssistantResponse {
    bool has_reasoning = false;
    std::string reasoning_content;
    std::string content;
    std::vector<ParsedToolCall> tool_calls;
};

template <typename DecodeRangeFn>
inline ParsedAssistantResponse parse_assistant_response_ids(
    const std::vector<int32_t>& token_ids,
    int32_t tok_think_open, int32_t tok_think_close,
    int32_t tok_tc_open, int32_t tok_tc_close, int32_t tok_im_end,
    DecodeRangeFn&& decode_range,
    const std::string& id_prefix = "call_q4") {
    ParsedAssistantResponse res;
    size_t end = token_ids.size();
    for (size_t i = 0; i < token_ids.size(); ++i) {
        if (token_ids[i] == tok_im_end) { end = i; break; }
    }

    size_t start = 0;
    if (start < end && token_ids[start] == tok_think_open) {
        size_t close = end;
        for (size_t i = start + 1; i < end; ++i) {
            if (token_ids[i] == tok_think_close) { close = i; break; }
        }
        res.has_reasoning = true;
        res.reasoning_content = decode_range(start + 1, close);
        start = (close < end) ? (close + 1) : end;
    }

    size_t first_tc = end;
    for (size_t i = start; i < end; ++i) {
        if (token_ids[i] == tok_tc_open) { first_tc = i; break; }
    }
    res.content = decode_range(start, first_tc);

    QwenXmlToolParser xml_parser({}, id_prefix);
    size_t pos = first_tc;
    while (pos < end) {
        size_t close = end;
        for (size_t i = pos + 1; i < end; ++i) {
            if (token_ids[i] == tok_tc_close) { close = i; break; }
        }
        std::string body = decode_range(pos + 1, close);
        (void)xml_parser.push("<tool_call>" + body + "</tool_call>");
        pos = end;
        for (size_t i = close + 1; i < end; ++i) {
            if (token_ids[i] == tok_tc_open) { pos = i; break; }
        }
    }
    res.tool_calls = xml_parser.completed_calls();
    return res;
}

}  // namespace qwen4
