#pragma once

#include "json.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace qwen {

inline size_t partial_tag_suffix_len(const std::string& buf, std::string_view tag) {
    size_t max_k = std::min(buf.size(), tag.size() > 0 ? tag.size() - 1 : 0);
    for (size_t k = max_k; k > 0; --k) {
        if (buf.compare(buf.size() - k, k, tag.data(), k) == 0) return k;
    }
    return 0;
}

class StopSequenceFilter {
public:
    explicit StopSequenceFilter(std::vector<std::string> stops) : stops_(std::move(stops)) {
        for (const auto& s : stops_) {
            if (s.size() > max_len_) max_len_ = s.size();
        }
    }

    bool active() const { return max_len_ > 0; }

    // Appends `piece` and writes safe (non-stopped) prefix into `out`.
    // Returns true if a stop sequence matched (`out` holds text up to match).
    bool push(std::string_view piece, std::string& out) {
        out.clear();
        if (matched_) return true;
        if (max_len_ == 0) {
            out.assign(piece);
            return false;
        }
        buf_.append(piece);
        size_t earliest = std::string::npos;
        for (const auto& st : stops_) {
            if (st.empty()) continue;
            size_t pos = buf_.find(st);
            if (pos != std::string::npos && (earliest == std::string::npos || pos < earliest)) {
                earliest = pos;
            }
        }
        if (earliest != std::string::npos) {
            out = buf_.substr(0, earliest);
            buf_.clear();
            matched_ = true;
            return true;
        }
        size_t keep = max_len_ - 1;
        if (buf_.size() > keep) {
            size_t emit_len = buf_.size() - keep;
            out = buf_.substr(0, emit_len);
            buf_.erase(0, emit_len);
        }
        return false;
    }

    std::string flush() {
        if (matched_) return {};
        std::string r;
        r.swap(buf_);
        return r;
    }

    bool matched() const { return matched_; }

private:
    std::vector<std::string> stops_;
    size_t max_len_ = 0;
    std::string buf_;
    bool matched_ = false;
};

class ReasoningStreamParser {
public:
    explicit ReasoningStreamParser(bool start_in_thinking)
        : in_thinking_(start_in_thinking), strip_leading_nl_(false) {}

    void push(std::string_view piece, std::string& reasoning_delta, std::string& content_delta) {
        reasoning_delta.clear();
        content_delta.clear();
        buf_.append(piece);

        while (!buf_.empty()) {
            if (strip_leading_nl_) {
                size_t i = 0;
                while (i < buf_.size() && (buf_[i] == '\n' || buf_[i] == '\r')) ++i;
                buf_.erase(0, i);
                if (!buf_.empty()) strip_leading_nl_ = false;
                if (buf_.empty()) break;
            }
            if (in_thinking_) {
                constexpr std::string_view kEnd = "</think>";
                size_t pos = buf_.find(kEnd);
                if (pos != std::string::npos) {
                    reasoning_delta.append(buf_, 0, pos);
                    buf_.erase(0, pos + kEnd.size());
                    in_thinking_ = false;
                    strip_leading_nl_ = true;
                    continue;
                }
                size_t keep = partial_tag_suffix_len(buf_, kEnd);
                size_t emit = buf_.size() - keep;
                if (emit > 0) {
                    reasoning_delta.append(buf_, 0, emit);
                    buf_.erase(0, emit);
                }
                break;
            } else {
                constexpr std::string_view kStart = "<think>";
                size_t pos = buf_.find(kStart);
                if (pos != std::string::npos) {
                    content_delta.append(buf_, 0, pos);
                    buf_.erase(0, pos + kStart.size());
                    in_thinking_ = true;
                    strip_leading_nl_ = true;
                    continue;
                }
                size_t keep = partial_tag_suffix_len(buf_, kStart);
                size_t emit = buf_.size() - keep;
                if (emit > 0) {
                    content_delta.append(buf_, 0, emit);
                    buf_.erase(0, emit);
                }
                break;
            }
        }
    }

    void flush(std::string& reasoning_delta, std::string& content_delta) {
        reasoning_delta.clear();
        content_delta.clear();
        if (strip_leading_nl_) {
            size_t i = 0;
            while (i < buf_.size() && (buf_[i] == '\n' || buf_[i] == '\r')) ++i;
            buf_.erase(0, i);
            strip_leading_nl_ = false;
        }
        if (!buf_.empty()) {
            if (in_thinking_) reasoning_delta.swap(buf_);
            else content_delta.swap(buf_);
        }
    }

    bool in_thinking() const { return in_thinking_; }

private:
    bool in_thinking_ = false;
    bool strip_leading_nl_ = false;
    std::string buf_;
};

// Tool parameter schema registry: tool_name -> (param_name -> JSON schema type)
using ToolSchemaMap = std::unordered_map<std::string, std::unordered_map<std::string, std::string>>;

inline ToolSchemaMap extract_tool_schemas(const JsonValue* tools_arr) {
    ToolSchemaMap out;
    if (!tools_arr || !tools_arr->is_array()) return out;
    for (const auto& t : tools_arr->arr_val) {
        const JsonValue* fn = t.get("function");
        if (!fn) fn = &t;
        const JsonValue* name_v = fn->get("name");
        if (!name_v || !name_v->is_string()) continue;
        std::unordered_map<std::string, std::string> pmap;
        const JsonValue* params = fn->get("parameters");
        const JsonValue* props = params ? params->get("properties") : nullptr;
        if (props && props->is_object()) {
            for (const auto& kv : props->obj_val) {
                const JsonValue* tv = kv.second.get("type");
                if (tv && tv->is_string()) {
                    pmap[kv.first] = tv->as_string();
                } else if (tv && tv->is_array()) {
                    for (const auto& item : tv->arr_val) {
                        if (item.is_string() && item.str_val != "null") {
                            pmap[kv.first] = item.str_val;
                            break;
                        }
                    }
                }
            }
        }
        out[name_v->as_string()] = std::move(pmap);
    }
    return out;
}

struct ParsedToolCall {
    int index = 0;
    std::string id;
    std::string name;
    std::string arguments_json;
};

struct ToolStreamDelta {
    std::string content_delta;
    std::vector<ParsedToolCall> opened_calls;     // name set, arguments == ""
    std::vector<std::pair<int, std::string>> arg_deltas;  // (index, arguments_json)
};

class QwenXmlToolParser {
public:
    QwenXmlToolParser(ToolSchemaMap schemas, std::string call_id_prefix)
        : schemas_(std::move(schemas)), id_prefix_(std::move(call_id_prefix)) {}

    bool has_tool_calls() const { return !completed_calls_.empty(); }
    const std::vector<ParsedToolCall>& completed_calls() const { return completed_calls_; }

    ToolStreamDelta push(std::string_view piece) {
        ToolStreamDelta delta;
        buf_.append(piece);

        while (!buf_.empty()) {
            if (!in_tool_call_) {
                constexpr std::string_view kOpen = "<tool_call>";
                size_t pos = buf_.find(kOpen);
                if (pos != std::string::npos) {
                    if (pos > 0) delta.content_delta.append(buf_, 0, pos);
                    buf_.erase(0, pos + kOpen.size());
                    in_tool_call_ = true;
                    emitted_open_ = false;
                    cur_block_.clear();
                    cur_index_ = next_index_++;
                    continue;
                }
                size_t keep = partial_tag_suffix_len(buf_, kOpen);
                size_t emit = buf_.size() - keep;
                if (emit > 0) {
                    delta.content_delta.append(buf_, 0, emit);
                    buf_.erase(0, emit);
                }
                break;
            } else {
                cur_block_.append(buf_);
                buf_.clear();

                if (!emitted_open_) {
                    size_t fn_pos = cur_block_.find("<function=");
                    if (fn_pos != std::string::npos) {
                        size_t fn_end = cur_block_.find('>', fn_pos + 10);
                        if (fn_end != std::string::npos) {
                            cur_name_ = cur_block_.substr(fn_pos + 10, fn_end - (fn_pos + 10));
                            while (!cur_name_.empty() && std::isspace(static_cast<unsigned char>(cur_name_.back()))) {
                                cur_name_.pop_back();
                            }
                            emitted_open_ = true;
                            ParsedToolCall opened;
                            opened.index = cur_index_;
                            opened.id = id_prefix_ + "_" + std::to_string(cur_index_);
                            opened.name = cur_name_;
                            delta.opened_calls.push_back(std::move(opened));
                        }
                    }
                }

                constexpr std::string_view kClose = "</tool_call>";
                size_t close_pos = cur_block_.find(kClose);
                if (close_pos != std::string::npos) {
                    std::string body = cur_block_.substr(0, close_pos);
                    std::string rest = cur_block_.substr(close_pos + kClose.size());
                    cur_block_.clear();
                    in_tool_call_ = false;

                    ParsedToolCall tc = parse_block(cur_index_, body);
                    if (!emitted_open_) {
                        ParsedToolCall opened = tc;
                        opened.arguments_json.clear();
                        delta.opened_calls.push_back(std::move(opened));
                    }
                    delta.arg_deltas.emplace_back(tc.index, tc.arguments_json);
                    completed_calls_.push_back(std::move(tc));

                    buf_ = std::move(rest);
                    // Trim single leading newline after </tool_call>
                    if (!buf_.empty() && buf_[0] == '\n') buf_.erase(0, 1);
                    continue;
                }
                break;
            }
        }
        return delta;
    }

    ToolStreamDelta finish() {
        ToolStreamDelta delta;
        if (!in_tool_call_) {
            if (!buf_.empty()) {
                delta.content_delta.swap(buf_);
            }
            return delta;
        }
        // Unclosed <tool_call> at EOS: recover arguments if <function=...> present, else emit raw text
        if (cur_block_.find("<function=") != std::string::npos) {
            ParsedToolCall tc = parse_block(cur_index_, cur_block_);
            if (!emitted_open_) {
                ParsedToolCall opened = tc;
                opened.arguments_json.clear();
                delta.opened_calls.push_back(std::move(opened));
            }
            delta.arg_deltas.emplace_back(tc.index, tc.arguments_json);
            completed_calls_.push_back(std::move(tc));
        } else {
            delta.content_delta = "<tool_call>" + cur_block_;
        }
        cur_block_.clear();
        in_tool_call_ = false;
        return delta;
    }

private:
    ToolSchemaMap schemas_;
    std::string id_prefix_;
    bool in_tool_call_ = false;
    bool emitted_open_ = false;
    int next_index_ = 0;
    int cur_index_ = 0;
    std::string cur_name_;
    std::string buf_;
    std::string cur_block_;
    std::vector<ParsedToolCall> completed_calls_;

    static std::string trim_param_val(std::string s) {
        if (!s.empty() && s.front() == '\r') s.erase(0, 1);
        if (!s.empty() && s.front() == '\n') s.erase(0, 1);
        if (!s.empty() && s.back() == '\n') s.pop_back();
        if (!s.empty() && s.back() == '\r') s.pop_back();
        return s;
    }

    JsonValue coerce_param(const std::string& fn_name, const std::string& pname, const std::string& raw) const {
        std::string ptype;
        auto it_fn = schemas_.find(fn_name);
        if (it_fn != schemas_.end()) {
            auto it_p = it_fn->second.find(pname);
            if (it_p != it_fn->second.end()) ptype = it_p->second;
        }
        std::string trimmed = raw;
        while (!trimmed.empty() && std::isspace(static_cast<unsigned char>(trimmed.front()))) trimmed.erase(trimmed.begin());
        while (!trimmed.empty() && std::isspace(static_cast<unsigned char>(trimmed.back()))) trimmed.pop_back();

        if (ptype == "integer") {
            if (!trimmed.empty()) {
                char* endp = nullptr;
                long long v = std::strtoll(trimmed.c_str(), &endp, 10);
                if (endp && *endp == '\0') {
                    JsonValue j;
                    j.type = JsonType::Int;
                    j.int_val = static_cast<int64_t>(v);
                    return j;
                }
            }
        } else if (ptype == "number") {
            if (!trimmed.empty()) {
                char* endp = nullptr;
                double v = std::strtod(trimmed.c_str(), &endp);
                if (endp && *endp == '\0') {
                    JsonValue j;
                    j.type = JsonType::Double;
                    j.double_val = v;
                    return j;
                }
            }
        } else if (ptype == "boolean") {
            if (trimmed == "true" || trimmed == "True") {
                JsonValue j; j.type = JsonType::Bool; j.bool_val = true; return j;
            }
            if (trimmed == "false" || trimmed == "False") {
                JsonValue j; j.type = JsonType::Bool; j.bool_val = false; return j;
            }
        } else if (ptype == "object" || ptype == "array" || ptype == "null") {
            try {
                if (!trimmed.empty()) return parse_json(trimmed);
            } catch (...) {
            }
        } else if (ptype.empty() && !trimmed.empty() &&
                   (trimmed.front() == '{' || trimmed.front() == '[')) {
            try {
                return parse_json(trimmed);
            } catch (...) {
            }
        }
        JsonValue j;
        j.type = JsonType::String;
        j.str_val = raw;
        return j;
    }

    ParsedToolCall parse_block(int idx, const std::string& body) const {
        ParsedToolCall tc;
        tc.index = idx;
        tc.id = id_prefix_ + "_" + std::to_string(idx);
        size_t fn_pos = body.find("<function=");
        if (fn_pos != std::string::npos) {
            size_t fn_end = body.find('>', fn_pos + 10);
            if (fn_end != std::string::npos) {
                tc.name = body.substr(fn_pos + 10, fn_end - (fn_pos + 10));
                while (!tc.name.empty() && std::isspace(static_cast<unsigned char>(tc.name.back()))) {
                    tc.name.pop_back();
                }
                JsonValue args_obj;
                args_obj.type = JsonType::Object;
                size_t pos = fn_end + 1;
                while (true) {
                    size_t p_pos = body.find("<parameter=", pos);
                    if (p_pos == std::string::npos) break;
                    size_t p_end = body.find('>', p_pos + 11);
                    if (p_end == std::string::npos) break;
                    std::string pname = body.substr(p_pos + 11, p_end - (p_pos + 11));
                    while (!pname.empty() && std::isspace(static_cast<unsigned char>(pname.back()))) {
                        pname.pop_back();
                    }
                    size_t val_start = p_end + 1;
                    size_t val_end = body.find("</parameter>", val_start);
                    if (val_end == std::string::npos) {
                        val_end = body.find("</function>", val_start);
                        if (val_end == std::string::npos) val_end = body.size();
                        pos = val_end;
                    } else {
                        pos = val_end + 12;
                    }
                    std::string pval = trim_param_val(body.substr(val_start, val_end - val_start));
                    if (pname == "arguments" && pval.size() >= 2 && pval.front() == '{') {
                        try {
                            JsonValue parsed = parse_json(pval);
                            if (parsed.is_object()) {
                                args_obj = std::move(parsed);
                                continue;
                            }
                        } catch (...) {
                        }
                    }
                    args_obj.obj_val.emplace_back(pname, coerce_param(tc.name, pname, pval));
                }
                tc.arguments_json = json_serialize(args_obj);
                return tc;
            }
        }
        tc.arguments_json = "{}";
        return tc;
    }
};

}  // namespace qwen
