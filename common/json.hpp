#pragma once

#include <cctype>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace engines {

enum class JsonType : uint8_t {
    Null,
    Bool,
    Int,
    Double,
    String,
    Array,
    Object
};

struct JsonField;

struct JsonValue {
    JsonType type = JsonType::Null;
    bool bool_val = false;
    int64_t int_val = 0;
    double double_val = 0.0;
    std::string str_val;
    std::vector<JsonValue> arr_val;
    std::vector<JsonField> obj_val;

    bool is_null() const { return type == JsonType::Null; }
    bool is_bool() const { return type == JsonType::Bool; }
    bool is_int() const { return type == JsonType::Int; }
    bool is_number() const { return type == JsonType::Int || type == JsonType::Double; }
    bool is_string() const { return type == JsonType::String; }
    bool is_array() const { return type == JsonType::Array; }
    bool is_object() const { return type == JsonType::Object; }

    int64_t as_int(int64_t def = 0) const {
        if (type == JsonType::Int) return int_val;
        if (type == JsonType::Double) return static_cast<int64_t>(double_val);
        return def;
    }

    double as_double(double def = 0.0) const {
        if (type == JsonType::Double) return double_val;
        if (type == JsonType::Int) return static_cast<double>(int_val);
        return def;
    }

    bool as_bool(bool def = false) const {
        return type == JsonType::Bool ? bool_val : def;
    }

    const std::string& as_string() const {
        static const std::string empty;
        return type == JsonType::String ? str_val : empty;
    }

    const JsonValue* get(std::string_view key) const;
    const JsonValue& at(std::string_view key) const;
};

struct JsonField {
    std::string first;
    JsonValue second;
};

inline const JsonValue* JsonValue::get(std::string_view key) const {
    if (type != JsonType::Object) return nullptr;
    for (const auto& kv : obj_val) {
        if (kv.first == key) return &kv.second;
    }
    return nullptr;
}

inline const JsonValue& JsonValue::at(std::string_view key) const {
    const JsonValue* v = get(key);
    if (!v) throw std::runtime_error(std::string("Missing JSON key: ") + std::string(key));
    return *v;
}

namespace detail {

inline void append_utf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7F) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FF) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0x10FFFF) {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

class JsonParser {
public:
    explicit JsonParser(std::string_view src) : data_(src.data()), size_(src.size()), pos_(0) {}

    JsonValue parse() {
        skip_ws();
        JsonValue v = parse_value();
        skip_ws();
        return v;
    }

    // A visitor consumes exactly one value at the current cursor. Both
    // direct readers and the DOM builder use the same JSON grammar.
    char token() { skip_ws(); return peek(); }
    void append_string(std::string& out) { skip_ws(); parse_string(out); }

    // Read repeated integer fields without creating a temporary string or
    // JsonValue. Accept integral decimal/exponent forms as well (e.g. 1.0).
    int32_t integer() {
        const bool negative = token() == '-';
        const char* start = data_ + pos_;
        const char* limit = data_ + size_;
        int32_t value;
        const auto [end, error] = std::from_chars(start, limit, value);
        if (error != std::errc{} || (end > start + negative + 1 && start[negative] == '0'))
            throw std::runtime_error("Expected JSON integer");
        if (end != limit && (*end == '.' || *end == 'e' || *end == 'E')) {
            double d;
            const auto [last, status] = std::from_chars(start, limit, d);
            if (status != std::errc{} || !(d >= INT32_MIN && d <= INT32_MAX) || int32_t(d) != d ||
                (*end == '.' && (end + 1 == limit || end[1] < '0' || end[1] > '9')))
                throw std::runtime_error("Invalid JSON integer");
            pos_ = last - data_;
            return static_cast<int32_t>(d);
        }
        pos_ = end - data_;
        return value;
    }

    template<class Field>
    void fields(Field field) {
        if (token() != '{') throw std::runtime_error("Expected JSON object");
        ++pos_;
        if (token() == '}') { ++pos_; return; }
        while (true) {
            std::string key;
            append_string(key);
            skip_ws();
            if (next() != ':') throw std::runtime_error("Expected ':' in JSON object");
            field(std::move(key));
            skip_ws();
            char sep = next();
            if (sep == '}') break;
            if (sep != ',') throw std::runtime_error("Expected ',' or '}' in JSON object");
        }
    }

    template<class Element>
    void items(Element element) {
        if (token() != '[') throw std::runtime_error("Expected JSON array");
        ++pos_;
        if (token() == ']') { ++pos_; return; }
        while (true) {
            element();
            skip_ws();
            char sep = next();
            if (sep == ']') break;
            if (sep != ',') throw std::runtime_error("Expected ',' or ']' in JSON array");
        }
    }

    // Validate ignored metadata without retaining an entire subtree.
    void discard(unsigned depth = 0) {
        if (depth >= 256) throw std::runtime_error("JSON nesting too deep");
        switch (token()) {
            case '{': fields([&](const std::string&) { discard(depth + 1); }); break;
            case '[': items([&] { discard(depth + 1); }); break;
            default: parse_value(); break;
        }
    }

private:
    const char* data_;
    size_t size_;
    size_t pos_;

    void skip_ws() {
        while (pos_ < size_) {
            unsigned char c = static_cast<unsigned char>(data_[pos_]);
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    char peek() const {
        if (pos_ >= size_) throw std::runtime_error("Unexpected end of JSON");
        return data_[pos_];
    }

    char next() {
        if (pos_ >= size_) throw std::runtime_error("Unexpected end of JSON");
        return data_[pos_++];
    }

    uint32_t parse_hex4() {
        if (pos_ + 4 > size_) throw std::runtime_error("Truncated \\u escape in JSON");
        uint32_t val = 0;
        for (int i = 0; i < 4; ++i) {
            char c = data_[pos_++];
            val <<= 4;
            if (c >= '0' && c <= '9') val |= (c - '0');
            else if (c >= 'a' && c <= 'f') val |= (c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') val |= (c - 'A' + 10);
            else throw std::runtime_error("Invalid hex digit in JSON \\u escape");
        }
        return val;
    }

    void parse_string(std::string& s) {
        if (next() != '"') throw std::runtime_error("Expected '\"' in JSON string");
        // Fast scan for simple strings with no escapes
        size_t start = pos_;
        while (pos_ < size_) {
            char c = data_[pos_];
            if (c == '"' || c == '\\') break;
            ++pos_;
        }
        s.append(data_ + start, pos_ - start);
        while (pos_ < size_) {
            char c = next();
            if (c == '"') return;
            if (c == '\\') {
                char e = next();
                switch (e) {
                    case '"': s.push_back('"'); break;
                    case '\\': s.push_back('\\'); break;
                    case '/': s.push_back('/'); break;
                    case 'b': s.push_back('\b'); break;
                    case 'f': s.push_back('\f'); break;
                    case 'n': s.push_back('\n'); break;
                    case 'r': s.push_back('\r'); break;
                    case 't': s.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = parse_hex4();
                        if (cp >= 0xD800 && cp <= 0xDBFF && pos_ + 2 <= size_ &&
                            data_[pos_] == '\\' && data_[pos_ + 1] == 'u') {
                            pos_ += 2;
                            uint32_t low = parse_hex4();
                            if (low >= 0xDC00 && low <= 0xDFFF) {
                                cp = 0x10000 + (((cp - 0xD800) << 10) | (low - 0xDC00));
                            }
                        }
                        append_utf8(s, cp);
                        break;
                    }
                    default: throw std::runtime_error("Invalid escape in JSON string");
                }
            } else {
                s.push_back(c);
            }
        }
        throw std::runtime_error("Unterminated JSON string");
    }

    JsonValue parse_number() {
        size_t start = pos_;
        if (data_[pos_] == '-') ++pos_;
        bool is_float = false;
        while (pos_ < size_ && std::isdigit(static_cast<unsigned char>(data_[pos_]))) ++pos_;
        if (pos_ < size_ && data_[pos_] == '.') {
            is_float = true;
            ++pos_;
            while (pos_ < size_ && std::isdigit(static_cast<unsigned char>(data_[pos_]))) ++pos_;
        }
        if (pos_ < size_ && (data_[pos_] == 'e' || data_[pos_] == 'E')) {
            is_float = true;
            ++pos_;
            if (pos_ < size_ && (data_[pos_] == '+' || data_[pos_] == '-')) ++pos_;
            while (pos_ < size_ && std::isdigit(static_cast<unsigned char>(data_[pos_]))) ++pos_;
        }
        std::string tmp(data_ + start, pos_ - start);
        JsonValue v;
        if (!is_float) {
            v.type = JsonType::Int;
            v.int_val = std::strtoll(tmp.c_str(), nullptr, 10);
        } else {
            v.type = JsonType::Double;
            v.double_val = std::strtod(tmp.c_str(), nullptr);
        }
        return v;
    }

    JsonValue parse_value() {
        skip_ws();
        char c = peek();
        if (c == '"') {
            JsonValue v;
            v.type = JsonType::String;
            parse_string(v.str_val);
            return v;
        }
        if (c == '{') {
            JsonValue v;
            v.type = JsonType::Object;
            fields([&](std::string&& k) {
                v.obj_val.emplace_back(std::move(k), parse_value());
            });
            return v;
        }
        if (c == '[') {
            JsonValue v;
            v.type = JsonType::Array;
            items([&] { v.arr_val.push_back(parse_value()); });
            return v;
        }
        if (c == 't' && pos_ + 4 <= size_ && std::memcmp(data_ + pos_, "true", 4) == 0) {
            pos_ += 4;
            JsonValue v;
            v.type = JsonType::Bool;
            v.bool_val = true;
            return v;
        }
        if (c == 'f' && pos_ + 5 <= size_ && std::memcmp(data_ + pos_, "false", 5) == 0) {
            pos_ += 5;
            JsonValue v;
            v.type = JsonType::Bool;
            v.bool_val = false;
            return v;
        }
        if (c == 'n' && pos_ + 4 <= size_ && std::memcmp(data_ + pos_, "null", 4) == 0) {
            pos_ += 4;
            return JsonValue{};
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            return parse_number();
        }
        throw std::runtime_error(std::string("Unexpected JSON char: ") + c);
    }
};

}  // namespace detail

inline JsonValue parse_json(std::string_view src) {
    return detail::JsonParser(src).parse();
}

inline std::string json_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 8);
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    out.push_back('"');
    return out;
}

inline std::string json_serialize(const JsonValue& v) {
    switch (v.type) {
        case JsonType::Null: return "null";
        case JsonType::Bool: return v.bool_val ? "true" : "false";
        case JsonType::Int: return std::to_string(v.int_val);
        case JsonType::Double: {
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%.15g", v.double_val);
            return std::string(buf);
        }
        case JsonType::String: return json_escape(v.str_val);
        case JsonType::Array: {
            std::string out = "[";
            for (size_t i = 0; i < v.arr_val.size(); ++i) {
                if (i > 0) out.push_back(',');
                out += json_serialize(v.arr_val[i]);
            }
            out.push_back(']');
            return out;
        }
        case JsonType::Object: {
            std::string out = "{";
            for (size_t i = 0; i < v.obj_val.size(); ++i) {
                if (i > 0) out.push_back(',');
                out += json_escape(v.obj_val[i].first);
                out.push_back(':');
                out += json_serialize(v.obj_val[i].second);
            }
            out.push_back('}');
            return out;
        }
    }
    return "null";
}

}  // namespace engines
