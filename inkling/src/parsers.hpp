#pragma once

#include "json.hpp"
#include "tokenizer.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace inkling {

struct ParsedToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;  // JSON string of the "args" object
};

struct StreamDelta {
    std::string content;
    std::string reasoning;
    struct ToolDelta {
        int index = 0;
        std::string id;        // non-empty on first chunk of this tool call
        std::string name;      // non-empty on first chunk of this tool call
        std::string arguments; // incremental fragment of args JSON
    };
    std::vector<ToolDelta> tool_calls;
};

// Extract the verbatim JSON object/value substring for key "args" (or "arguments"/"parameters")
// from a possibly partial Inkling tool payload `{"name":"...","args":{...}}`.
// Returns empty string if the key's value hasn't started yet (partial=true) or "{}" if final and missing.
inline std::string extract_inkling_tool_args(const std::string& raw, bool partial,
                                             std::string* out_name = nullptr) {
    // Lightweight scan that handles escaped strings and nested braces cleanly
    size_t i = 0;
    const size_t n = raw.size();
    auto skip_ws = [&]() {
        while (i < n && (raw[i] == ' ' || raw[i] == '\t' || raw[i] == '\r' || raw[i] == '\n')) ++i;
    };
    auto parse_string_lit = [&](std::string& out) -> bool {
        if (i >= n || raw[i] != '"') return false;
        ++i;
        std::string s;
        while (i < n) {
            char c = raw[i++];
            if (c == '"') {
                out = std::move(s);
                return true;
            }
            if (c == '\\') {
                if (i >= n) return false;
                char e = raw[i++];
                switch (e) {
                    case '"': s.push_back('"'); break;
                    case '\\': s.push_back('\\'); break;
                    case '/': s.push_back('/'); break;
                    case 'b': s.push_back('\b'); break;
                    case 'f': s.push_back('\f'); break;
                    case 'n': s.push_back('\n'); break;
                    case 'r': s.push_back('\r'); break;
                    case 't': s.push_back('\t'); break;
                    default: s.push_back(e); break;
                }
            } else {
                s.push_back(c);
            }
        }
        return false;
    };

    skip_ws();
    if (i >= n || raw[i] != '{') return partial ? "" : "{}";
    ++i;

    std::string args_span;
    bool found_args = false;
    bool has_other_key = false;

    while (i < n) {
        skip_ws();
        if (i >= n) break;
        if (raw[i] == '}') break;
        if (raw[i] == ',') { ++i; continue; }

        std::string key;
        if (!parse_string_lit(key)) break;
        skip_ws();
        if (i >= n || raw[i] != ':') break;
        ++i;
        skip_ws();
        if (i >= n) break;

        if (key == "name") {
            std::string nm;
            if (!parse_string_lit(nm)) break;
            if (out_name && out_name->empty()) *out_name = nm;
            continue;
        }

        if (key == "args" || key == "arguments" || key == "parameters") {
            size_t val_start = i;
            if (raw[i] == '{' || raw[i] == '[') {
                char open_ch = raw[i];
                char close_ch = (open_ch == '{') ? '}' : ']';
                int depth = 0;
                bool in_str = false;
                bool esc = false;
                size_t j = i;
                for (; j < n; ++j) {
                    char c = raw[j];
                    if (in_str) {
                        if (esc) { esc = false; }
                        else if (c == '\\') { esc = true; }
                        else if (c == '"') { in_str = false; }
                    } else {
                        if (c == '"') { in_str = true; }
                        else if (c == open_ch) { ++depth; }
                        else if (c == close_ch) {
                            --depth;
                            if (depth == 0) {
                                ++j;
                                break;
                            }
                        }
                    }
                }
                args_span = raw.substr(val_start, j - val_start);
                found_args = true;
                i = j;
                break;
            } else if (raw[i] == '"') {
                std::string s;
                if (parse_string_lit(s)) {
                    args_span = s;
                    found_args = true;
                }
                break;
            } else {
                // Incomplete / other literal
                break;
            }
        } else {
            has_other_key = true;
            // Skip unknown value
            if (raw[i] == '"') {
                std::string dummy;
                if (!parse_string_lit(dummy)) break;
            } else if (raw[i] == '{' || raw[i] == '[') {
                char open_ch = raw[i];
                char close_ch = (open_ch == '{') ? '}' : ']';
                int depth = 0;
                bool in_str = false;
                bool esc = false;
                for (; i < n; ++i) {
                    char c = raw[i];
                    if (in_str) {
                        if (esc) esc = false;
                        else if (c == '\\') esc = true;
                        else if (c == '"') in_str = false;
                    } else {
                        if (c == '"') in_str = true;
                        else if (c == open_ch) ++depth;
                        else if (c == close_ch) { --depth; if (depth == 0) { ++i; break; } }
                    }
                }
            } else {
                while (i < n && raw[i] != ',' && raw[i] != '}') ++i;
            }
        }
    }

    if (!found_args) {
        if (!partial && has_other_key) {
            size_t b = 0, e = raw.size();
            while (b < e && std::isspace(static_cast<unsigned char>(raw[b]))) ++b;
            while (e > b && std::isspace(static_cast<unsigned char>(raw[e - 1]))) --e;
            if (e > b && raw[b] == '{' && raw[e - 1] == '}') {
                return raw.substr(b, e - b);
            }
        }
        return partial ? "" : "{}";
    }
    return args_span;
}

// Token-driven streaming & batch parser for Inkling-2's typed block protocol:
//   <|message_model|><|content_thinking|>...<|end_message|>
//   <|message_model|><|content_text|>...<|end_message|>
//   <|message_model|>[fn_name]<|content_invoke_tool_json|>{"name":"...","args":{...}}<|end_message|>
//   <|content_model_end_sampling|>
class InklingStreamParser {
public:
    enum class State {
        BETWEEN,        // between blocks (or waiting for <|message_model|>)
        MESSAGE_HEADER, // saw <|message_model|>, buffering optional author/fn name until content_* token
        THINKING,       // inside <|content_thinking|>
        CONTENT,        // inside <|content_text|> (or tool_text/tool_error)
        TOOL_JSON,      // inside <|content_invoke_tool_json|>
    };

    InklingStreamParser(const Tokenizer& tok, bool enable_tool_parsing,
                        const std::string& call_id_prefix,
                        State initial_state = State::BETWEEN)
        : tok_(tok), enable_tools_(enable_tool_parsing),
          call_id_prefix_(call_id_prefix), state_(initial_state) {}

    // Seed initial state from prompt token tail (matches InklingParser.adjust_initial_state_from_prompt)
    void seed_from_prompt(const std::vector<int32_t>& prompt_ids) {
        for (auto it = prompt_ids.rbegin(); it != prompt_ids.rend(); ++it) {
            int32_t id = *it;
            if (id == tok_.content_thinking_id()) { state_ = State::THINKING; return; }
            if (id == tok_.content_text_id()) { state_ = State::CONTENT; return; }
            if (id == tok_.message_model_id()) { state_ = State::MESSAGE_HEADER; return; }
            if (tok_.is_control_token(id)) { state_ = State::BETWEEN; return; }
        }
    }

    bool in_thinking() const { return state_ == State::THINKING; }
    int reasoning_tokens() const { return reasoning_tokens_; }

    StreamDelta feed_token(int32_t token_id) {
        StreamDelta out;

        if (token_id == tok_.content_model_end_sampling_id() ||
            token_id == tok_.endoftext_id()) {
            flush_tool_call(out);
            state_ = State::BETWEEN;
            header_buf_.clear();
            return out;
        }

        if (token_id == tok_.message_model_id()) {
            flush_tool_call(out);
            state_ = State::MESSAGE_HEADER;
            header_buf_.clear();
            return out;
        }

        if (token_id == tok_.content_thinking_id()) {
            flush_tool_call(out);
            state_ = State::THINKING;
            header_buf_.clear();
            return out;
        }

        if (token_id == tok_.content_text_id() ||
            token_id == tok_.content_invoke_tool_text_id() ||
            token_id == tok_.content_tool_error_id()) {
            flush_tool_call(out);
            state_ = State::CONTENT;
            header_buf_.clear();
            return out;
        }

        if (token_id == tok_.content_invoke_tool_json_id()) {
            flush_tool_call(out);
            if (enable_tools_) {
                state_ = State::TOOL_JSON;
                cur_tool_raw_.clear();
                cur_tool_header_name_ = header_buf_;
                cur_tool_name_.clear();
                cur_tool_emitted_header_ = false;
                cur_tool_emitted_args_.clear();
            } else {
                state_ = State::CONTENT;
            }
            header_buf_.clear();
            return out;
        }

        if (token_id == tok_.end_message_id()) {
            if (state_ == State::TOOL_JSON) {
                flush_tool_call(out);
            } else if (state_ == State::MESSAGE_HEADER && !header_buf_.empty()) {
                out.content += header_buf_;
                content_all_ += header_buf_;
            }
            state_ = State::BETWEEN;
            header_buf_.clear();
            return out;
        }

        // Ignore any other framing/control tokens
        if (tok_.is_control_token(token_id)) {
            return out;
        }

        // Decode incremental UTF-8 piece (flushing only complete UTF-8 sequences)
        std::string piece = decode_incremental(token_id);
        if (piece.empty()) return out;

        switch (state_) {
            case State::MESSAGE_HEADER:
                header_buf_ += piece;
                break;
            case State::THINKING:
                ++reasoning_tokens_;
                reasoning_all_ += piece;
                out.reasoning += piece;
                break;
            case State::CONTENT:
            case State::BETWEEN:
                content_all_ += piece;
                out.content += piece;
                break;
            case State::TOOL_JSON:
                cur_tool_raw_ += piece;
                emit_tool_delta(out, /*partial=*/true);
                break;
        }
        return out;
    }

    StreamDelta finish() {
        StreamDelta out;
        if (!utf8_pending_.empty()) {
            // Flush any remaining bytes
            if (state_ == State::THINKING) {
                reasoning_all_ += utf8_pending_;
                out.reasoning += utf8_pending_;
            } else if (state_ == State::CONTENT || state_ == State::BETWEEN) {
                content_all_ += utf8_pending_;
                out.content += utf8_pending_;
            } else if (state_ == State::TOOL_JSON) {
                cur_tool_raw_ += utf8_pending_;
            }
            utf8_pending_.clear();
        }
        flush_tool_call(out);
        return out;
    }

    const std::string& content() const { return content_all_; }
    const std::string& reasoning() const { return reasoning_all_; }
    const std::vector<ParsedToolCall>& tool_calls() const { return tool_calls_; }

private:
    std::string decode_incremental(int32_t token_id) {
        utf8_pending_ += tok_.decode_piece(token_id);
        // Find longest valid UTF-8 prefix
        size_t n = utf8_pending_.size();
        size_t valid = 0;
        while (valid < n) {
            unsigned char b = static_cast<unsigned char>(utf8_pending_[valid]);
            size_t need = 1;
            if ((b & 0x80) == 0) need = 1;
            else if ((b & 0xE0) == 0xC0) need = 2;
            else if ((b & 0xF0) == 0xE0) need = 3;
            else if ((b & 0xF8) == 0xF0) need = 4;
            else {
                // Invalid continuation byte: emit replacement or pass through
                valid += 1;
                continue;
            }
            if (valid + need > n) break;
            valid += need;
        }
        if (valid == 0) return "";
        std::string res = utf8_pending_.substr(0, valid);
        utf8_pending_.erase(0, valid);
        return res;
    }

    void emit_tool_delta(StreamDelta& out, bool partial) {
        std::string parsed_name;
        std::string args = extract_inkling_tool_args(cur_tool_raw_, partial, &parsed_name);
        if (cur_tool_name_.empty()) {
            if (!parsed_name.empty()) cur_tool_name_ = parsed_name;
            else if (!partial && !cur_tool_header_name_.empty()) cur_tool_name_ = cur_tool_header_name_;
        }
        if (cur_tool_name_.empty()) return;

        int idx = static_cast<int>(tool_calls_.size());
        std::string cid = call_id_prefix_ + "_" + std::to_string(idx);

        if (!cur_tool_emitted_header_) {
            StreamDelta::ToolDelta td;
            td.index = idx;
            td.id = cid;
            td.name = cur_tool_name_;
            if (!args.empty()) {
                td.arguments = args;
                cur_tool_emitted_args_ = args;
            }
            out.tool_calls.push_back(std::move(td));
            cur_tool_emitted_header_ = true;
            return;
        }

        if (args.size() > cur_tool_emitted_args_.size() &&
            args.compare(0, cur_tool_emitted_args_.size(), cur_tool_emitted_args_) == 0) {
            StreamDelta::ToolDelta td;
            td.index = idx;
            td.arguments = args.substr(cur_tool_emitted_args_.size());
            cur_tool_emitted_args_ = args;
            out.tool_calls.push_back(std::move(td));
        }
    }

    void flush_tool_call(StreamDelta& out) {
        if (state_ != State::TOOL_JSON) return;
        emit_tool_delta(out, /*partial=*/false);
        std::string parsed_name;
        std::string args = extract_inkling_tool_args(cur_tool_raw_, /*partial=*/false, &parsed_name);
        std::string name = !parsed_name.empty() ? parsed_name :
                           (!cur_tool_name_.empty() ? cur_tool_name_ : cur_tool_header_name_);
        if (!name.empty()) {
            ParsedToolCall tc;
            tc.id = call_id_prefix_ + "_" + std::to_string(tool_calls_.size());
            tc.name = name;
            tc.arguments_json = args.empty() ? "{}" : args;
            tool_calls_.push_back(std::move(tc));
        }
        cur_tool_raw_.clear();
        cur_tool_header_name_.clear();
        cur_tool_name_.clear();
        cur_tool_emitted_header_ = false;
        cur_tool_emitted_args_.clear();
    }

    const Tokenizer& tok_;
    bool enable_tools_ = true;
    std::string call_id_prefix_;
    State state_ = State::BETWEEN;
    std::string utf8_pending_;
    std::string header_buf_;
    std::string content_all_;
    std::string reasoning_all_;
    int reasoning_tokens_ = 0;

    std::string cur_tool_raw_;
    std::string cur_tool_header_name_;
    std::string cur_tool_name_;
    bool cur_tool_emitted_header_ = false;
    std::string cur_tool_emitted_args_;
    std::vector<ParsedToolCall> tool_calls_;
};

}  // namespace inkling
