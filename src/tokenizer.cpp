#include "tokenizer.hpp"
#include "json.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace inkling {

namespace {

inline uint32_t decode_utf8(const char* s, size_t len, size_t& i) {
    unsigned char b0 = static_cast<unsigned char>(s[i]);
    if (b0 < 0x80) {
        ++i;
        return b0;
    }
    if ((b0 & 0xE0) == 0xC0 && i + 1 < len) {
        unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
        if ((b1 & 0xC0) == 0x80) {
            i += 2;
            return ((b0 & 0x1F) << 6) | (b1 & 0x3F);
        }
    } else if ((b0 & 0xF0) == 0xE0 && i + 2 < len) {
        unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
        unsigned char b2 = static_cast<unsigned char>(s[i + 2]);
        if ((b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80) {
            i += 3;
            return ((b0 & 0x0F) << 12) | ((b1 & 0x3F) << 6) | (b2 & 0x3F);
        }
    } else if ((b0 & 0xF8) == 0xF0 && i + 3 < len) {
        unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
        unsigned char b2 = static_cast<unsigned char>(s[i + 2]);
        unsigned char b3 = static_cast<unsigned char>(s[i + 3]);
        if ((b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80 && (b3 & 0xC0) == 0x80) {
            i += 4;
            return ((b0 & 0x07) << 18) | ((b1 & 0x3F) << 12) |
                   ((b2 & 0x3F) << 6) | (b3 & 0x3F);
        }
    }
    ++i;
    return 0xFFFDu;
}

inline bool is_unicode_space(uint32_t cp) {
    if (cp == 0x20 || (cp >= 0x09 && cp <= 0x0D)) return true;
    if (cp < 0x80) return false;
    return cp == 0x85 || cp == 0xA0 || cp == 0x1680 ||
           (cp >= 0x2000 && cp <= 0x200A) ||
           cp == 0x2028 || cp == 0x2029 || cp == 0x202F ||
           cp == 0x205F || cp == 0x3000;
}

inline bool is_unicode_number(uint32_t cp) {
    if (cp >= '0' && cp <= '9') return true;
    if (cp < 0x80) return false;
    return cp == 0xB2 || cp == 0xB3 || cp == 0xB9 ||
           (cp >= 0xBC && cp <= 0xBE) ||
           (cp >= 0x0660 && cp <= 0x0669) ||
           (cp >= 0x06F0 && cp <= 0x06F9) ||
           (cp >= 0x0966 && cp <= 0x096F) ||
           (cp >= 0xFF10 && cp <= 0xFF19);
}

inline bool is_unicode_mark(uint32_t cp) {
    if (cp < 0x0300) return false;
    return (cp >= 0x0300 && cp <= 0x036F) ||
           (cp >= 0x0483 && cp <= 0x0489) ||
           (cp >= 0x0591 && cp <= 0x05BD) ||
           (cp >= 0x0610 && cp <= 0x061A) ||
           (cp >= 0x064B && cp <= 0x065F) ||
           cp == 0x0670 ||
           (cp >= 0x0900 && cp <= 0x0903) ||
           (cp >= 0x093A && cp <= 0x094F) ||
           (cp >= 0x0951 && cp <= 0x0957) ||
           (cp >= 0x1AB0 && cp <= 0x1AFF) ||
           (cp >= 0x1DC0 && cp <= 0x1DFF) ||
           (cp >= 0x20D0 && cp <= 0x20FF) ||
           (cp >= 0x3099 && cp <= 0x309A) ||
           (cp >= 0xFE00 && cp <= 0xFE0F) ||
           (cp >= 0xFE20 && cp <= 0xFE2F);
}

// Classify letters for o200k regex:
//   UPPER_TITLE: \p{Lu}|\p{Lt}
//   LOWER:       \p{Ll}
//   OTHER_MOD:   \p{Lm}|\p{Lo}
// Note: for o200k, class A = [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}] (non-Ll letters + marks)
//                  class B = [\p{Ll}\p{Lm}\p{Lo}\p{M}]        (non-Lu/Lt letters + marks)
enum class LetterClass : uint8_t {
    None = 0,
    Upper,     // Lu, Lt
    Lower,     // Ll
    OtherMod,  // Lm, Lo
};

inline LetterClass classify_letter(uint32_t cp) {
    if (cp >= 'A' && cp <= 'Z') return LetterClass::Upper;
    if (cp >= 'a' && cp <= 'z') return LetterClass::Lower;
    if (cp < 0x80) return LetterClass::None;
    // Latin-1 Supplement
    if ((cp >= 0xC0 && cp <= 0xD6) || (cp >= 0xD8 && cp <= 0xDE)) return LetterClass::Upper;
    if ((cp >= 0xDF && cp <= 0xF6) || (cp >= 0xF8 && cp <= 0xFF)) return LetterClass::Lower;
    if (cp == 0xAA || cp == 0xBA) return LetterClass::OtherMod;
    if (cp == 0xB5) return LetterClass::Lower;
    // Latin Extended-A (mostly alternating Upper/Lower)
    if (cp >= 0x0100 && cp <= 0x017F) {
        if (cp <= 0x0137) return (cp % 2 == 0) ? LetterClass::Upper : LetterClass::Lower;
        if (cp == 0x0138) return LetterClass::Lower;
        if (cp <= 0x0148) return (cp % 2 == 1) ? LetterClass::Upper : LetterClass::Lower;
        if (cp == 0x0149) return LetterClass::Lower;
        if (cp <= 0x0177) return (cp % 2 == 0) ? LetterClass::Upper : LetterClass::Lower;
        if (cp == 0x0178) return LetterClass::Upper;
        if (cp <= 0x017E) return (cp % 2 == 1) ? LetterClass::Upper : LetterClass::Lower;
        return LetterClass::Lower;
    }
    // Greek & Cyrillic
    if ((cp >= 0x0391 && cp <= 0x03AB) || (cp >= 0x0400 && cp <= 0x042F)) return LetterClass::Upper;
    if ((cp >= 0x03B1 && cp <= 0x03CE) || (cp >= 0x0430 && cp <= 0x045F)) return LetterClass::Lower;
    if ((cp >= 0x0370 && cp <= 0x052F)) return LetterClass::OtherMod;
    // Hebrew, Arabic, Devanagari, CJK, Kana, Hangul
    if ((cp >= 0x0531 && cp <= 0x0556)) return LetterClass::Upper;
    if ((cp >= 0x0560 && cp <= 0x0588)) return LetterClass::Lower;
    if ((cp >= 0x05D0 && cp <= 0x05EA) ||
        (cp >= 0x0620 && cp <= 0x064A) ||
        (cp >= 0x066E && cp <= 0x06D3) ||
        (cp >= 0x0904 && cp <= 0x0939) ||
        (cp >= 0x0E01 && cp <= 0x0E3A) ||
        (cp >= 0x1100 && cp <= 0x11FF) ||
        (cp >= 0x3041 && cp <= 0x3096) ||
        (cp >= 0x30A1 && cp <= 0x30FA) ||
        (cp >= 0x3105 && cp <= 0x312F) ||
        (cp >= 0x3131 && cp <= 0x318E) ||
        (cp >= 0x3400 && cp <= 0x4DBF) ||
        (cp >= 0x4E00 && cp <= 0x9FFF) ||
        (cp >= 0xAC00 && cp <= 0xD7A3) ||
        (cp >= 0xF900 && cp <= 0xFAFF) ||
        (cp >= 0x20000 && cp <= 0x2FA1F)) {
        return LetterClass::OtherMod;
    }
    if (cp >= 0xFF21 && cp <= 0xFF3A) return LetterClass::Upper;
    if (cp >= 0xFF41 && cp <= 0xFF5A) return LetterClass::Lower;
    return LetterClass::None;
}

inline bool is_unicode_letter(uint32_t cp) {
    return classify_letter(cp) != LetterClass::None;
}

inline bool is_o200k_upper_or_other(uint32_t cp) {
    auto c = classify_letter(cp);
    return c == LetterClass::Upper || c == LetterClass::OtherMod || is_unicode_mark(cp);
}

inline bool is_o200k_lower_or_other(uint32_t cp) {
    auto c = classify_letter(cp);
    return c == LetterClass::Lower || c == LetterClass::OtherMod || is_unicode_mark(cp);
}

inline size_t match_contraction(const char* s, size_t len, size_t pos) {
    if (pos + 1 >= len || s[pos] != '\'') return 0;
    char c1 = static_cast<char>(std::tolower(static_cast<unsigned char>(s[pos + 1])));
    if (pos + 2 < len) {
        char c2 = static_cast<char>(std::tolower(static_cast<unsigned char>(s[pos + 2])));
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
            return 3;
        }
    }
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
    return 0;
}

// Canonical compact JSON with sorted object keys (matching _tml_json_dumps)
std::string canonical_json(const qwen::JsonValue& v, bool sort_keys = true) {
    switch (v.type) {
        case qwen::JsonType::Null: return "null";
        case qwen::JsonType::Bool: return v.bool_val ? "true" : "false";
        case qwen::JsonType::Int: return std::to_string(v.int_val);
        case qwen::JsonType::Double: {
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%.17g", v.double_val);
            std::string s(buf);
            if (s.find('.') == std::string::npos && s.find('e') == std::string::npos &&
                s.find('E') == std::string::npos) {
                s += ".0";
            }
            return s;
        }
        case qwen::JsonType::String: return qwen::json_escape(v.str_val);
        case qwen::JsonType::Array: {
            std::string out = "[";
            for (size_t i = 0; i < v.arr_val.size(); ++i) {
                if (i) out.push_back(',');
                out += canonical_json(v.arr_val[i], sort_keys);
            }
            out.push_back(']');
            return out;
        }
        case qwen::JsonType::Object: {
            std::vector<size_t> order(v.obj_val.size());
            for (size_t i = 0; i < order.size(); ++i) order[i] = i;
            if (sort_keys) {
                std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                    return v.obj_val[a].first < v.obj_val[b].first;
                });
            }
            std::string out = "{";
            for (size_t k = 0; k < order.size(); ++k) {
                if (k) out.push_back(',');
                const auto& kv = v.obj_val[order[k]];
                out += qwen::json_escape(kv.first);
                out.push_back(':');
                out += canonical_json(kv.second, sort_keys);
            }
            out.push_back('}');
            return out;
        }
    }
    return "null";
}

inline qwen::JsonValue make_json_string(std::string s) {
    qwen::JsonValue v;
    v.type = qwen::JsonType::String;
    v.str_val = std::move(s);
    return v;
}
inline qwen::JsonValue make_json_array() {
    qwen::JsonValue v;
    v.type = qwen::JsonType::Array;
    return v;
}
inline qwen::JsonValue make_json_object() {
    qwen::JsonValue v;
    v.type = qwen::JsonType::Object;
    return v;
}

std::string format_inkling2_effort_text(double effort) {
    if (effort < 0.0) effort = 0.0;
    if (effort > 0.99) effort = 0.99;
    long millieffort = std::lround(effort * 1000.0);
    double e = std::round((millieffort / 1000.0) * 100.0) / 100.0;
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%g", e);
    return std::string("Thinking effort level: ") + buf;
}

}  // namespace

void Tokenizer::init_byte_tables() {
    bool bs[256] = {};
    for (int c = '!'; c <= '~'; ++c) bs[c] = true;
    for (int c = 0xA1; c <= 0xAC; ++c) bs[c] = true;
    for (int c = 0xAE; c <= 0xFF; ++c) bs[c] = true;

    for (int i = 0; i < 512; ++i) unicode_to_byte_[i] = -1;

    int extra = 0;
    for (int b = 0; b < 256; ++b) {
        uint32_t cp = bs[b] ? static_cast<uint32_t>(b) : static_cast<uint32_t>(256 + extra++);
        byte_to_gpt2_[b].clear();
        qwen::detail::append_utf8(byte_to_gpt2_[b], cp);
        if (cp < 512) unicode_to_byte_[cp] = static_cast<int16_t>(b);
    }
}

void Tokenizer::insert_merge(int32_t a, int32_t b, uint32_t rank, int32_t merged_id) {
    uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) |
                   static_cast<uint32_t>(b);
    uint64_t h = key * 0x9E3779B97F4A7C15ULL;
    size_t idx = static_cast<size_t>(h >> 32) & merge_mask_;
    while (merge_table_[idx].key != 0xFFFFFFFFFFFFFFFFULL && merge_table_[idx].key != key) {
        idx = (idx + 1) & merge_mask_;
    }
    if (merge_table_[idx].key == 0xFFFFFFFFFFFFFFFFULL) {
        merge_table_[idx] = MergeSlot{key, rank, merged_id};
    }
}

bool Tokenizer::lookup_merge(int32_t a, int32_t b, uint32_t& rank, int32_t& merged_id) const {
    uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) |
                   static_cast<uint32_t>(b);
    uint64_t h = key * 0x9E3779B97F4A7C15ULL;
    size_t idx = static_cast<size_t>(h >> 32) & merge_mask_;
    while (true) {
        const auto& slot = merge_table_[idx];
        if (slot.key == key) {
            rank = slot.rank;
            merged_id = slot.merged_id;
            return true;
        }
        if (slot.key == 0xFFFFFFFFFFFFFFFFULL) return false;
        idx = (idx + 1) & merge_mask_;
    }
}

int32_t Tokenizer::find_special(const char* name, int32_t fallback) const {
    auto it = piece_to_id_.find(name);
    return (it != piece_to_id_.end()) ? it->second : fallback;
}

bool Tokenizer::load(const std::string& tokenizer_json_path) {
    std::ifstream ifs(tokenizer_json_path, std::ios::binary | std::ios::ate);
    if (!ifs) return false;
    std::streamsize sz = ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    std::string buf(static_cast<size_t>(sz), '\0');
    if (!ifs.read(buf.data(), sz)) return false;
    return load_from_json_bytes(buf);
}

bool Tokenizer::load_from_json_bytes(std::string_view json_bytes) {
    init_byte_tables();
    qwen::JsonValue root = qwen::parse_json(json_bytes);

    const qwen::JsonValue& model = root.at("model");
    const qwen::JsonValue& vocab = model.at("vocab");
    const qwen::JsonValue& merges = model.at("merges");

    int32_t max_id = 0;
    for (const auto& kv : vocab.obj_val) {
        int32_t id = static_cast<int32_t>(kv.second.as_int());
        if (id > max_id) max_id = id;
    }

    added_tokens_.clear();
    if (const qwen::JsonValue* added = root.get("added_tokens")) {
        for (const auto& item : added->arr_val) {
            AddedToken at;
            at.id = static_cast<int32_t>(item.at("id").as_int());
            at.content = item.at("content").as_string();
            at.special = item.at("special").as_bool(false);
            if (at.id > max_id) max_id = at.id;
            added_tokens_.push_back(std::move(at));
        }
    }

    size_t table_len = static_cast<size_t>(max_id) + 1;
    id_to_piece_.assign(table_len, std::string{});
    id_to_raw_bytes_.assign(table_len, std::string{});
    id_is_special_.assign(table_len, 0);
    piece_to_id_.clear();
    piece_to_id_.reserve(table_len + 1024);

    auto gpt2_to_raw = [&](const std::string& piece) -> std::string {
        std::string raw;
        raw.reserve(piece.size());
        size_t i = 0;
        while (i < piece.size()) {
            uint32_t cp = decode_utf8(piece.data(), piece.size(), i);
            if (cp < 512 && unicode_to_byte_[cp] >= 0) {
                raw.push_back(static_cast<char>(unicode_to_byte_[cp]));
            } else {
                qwen::detail::append_utf8(raw, cp);
            }
        }
        return raw;
    };

    for (const auto& kv : vocab.obj_val) {
        int32_t id = static_cast<int32_t>(kv.second.as_int());
        if (id >= 0 && static_cast<size_t>(id) < table_len) {
            id_to_piece_[id] = kv.first;
            id_to_raw_bytes_[id] = gpt2_to_raw(kv.first);
            piece_to_id_.emplace(kv.first, id);
        }
    }

    for (const auto& at : added_tokens_) {
        if (at.id >= 0 && static_cast<size_t>(at.id) < table_len) {
            id_to_piece_[at.id] = at.content;
            id_to_raw_bytes_[at.id] = at.content;
            id_is_special_[at.id] = at.special ? 1 : 0;
            piece_to_id_[at.content] = at.id;
        }
    }

    std::sort(added_tokens_.begin(), added_tokens_.end(),
              [](const AddedToken& a, const AddedToken& b) {
                  if (a.content.size() != b.content.size())
                      return a.content.size() > b.content.size();
                  return a.id < b.id;
              });

    size_t n_merges = merges.arr_val.size();
    size_t cap = 1024;
    while (cap < n_merges * 2 + 16) cap <<= 1;
    merge_table_.assign(cap, MergeSlot{});
    merge_mask_ = cap - 1;

    for (uint32_t rank = 0; rank < n_merges; ++rank) {
        const auto& pair = merges.arr_val[rank];
        std::string a_str, b_str;
        if (pair.is_array() && pair.arr_val.size() >= 2) {
            a_str = pair.arr_val[0].as_string();
            b_str = pair.arr_val[1].as_string();
        } else if (pair.is_string()) {
            const std::string& s = pair.str_val;
            size_t sp = s.find(' ');
            if (sp == std::string::npos) continue;
            a_str = s.substr(0, sp);
            b_str = s.substr(sp + 1);
        } else {
            continue;
        }
        auto ita = piece_to_id_.find(a_str);
        auto itb = piece_to_id_.find(b_str);
        auto itm = piece_to_id_.find(a_str + b_str);
        if (ita != piece_to_id_.end() && itb != piece_to_id_.end() &&
            itm != piece_to_id_.end()) {
            insert_merge(ita->second, itb->second, rank, itm->second);
        }
    }

    id_endoftext_ = find_special("<|endoftext|>", 199999);
    id_message_user_ = find_special("<|message_user|>", 200000);
    id_message_model_ = find_special("<|message_model|>", 200001);
    id_message_system_ = find_special("<|message_system|>", 200002);
    id_message_tool_ = find_special("<|message_tool|>", 200003);
    id_content_text_ = find_special("<|content_text|>", 200004);
    id_content_image_ = find_special("<|content_image|>", 200005);
    id_content_model_end_sampling_ = find_special("<|content_model_end_sampling|>", 200006);
    id_content_thinking_ = find_special("<|content_thinking|>", 200008);
    id_end_message_ = find_special("<|end_message|>", 200010);
    id_content_tool_error_ = find_special("<|content_tool_error|>", 200022);
    id_content_xml_ = find_special("<|content_xml|>", find_special("<|unused_200024|>", 200024));
    id_content_invoke_tool_json_ = find_special("<|content_invoke_tool_json|>", 200049);
    id_image_placeholder_ = find_special("<|unused_200054|>", 200054);
    id_content_invoke_tool_text_ = find_special("<|content_invoke_tool_text|>", 200057);

    return true;
}

void Tokenizer::bpe_encode_chunk(std::string_view chunk, std::vector<int32_t>& out) const {
    if (chunk.empty()) return;

    std::string gpt2;
    gpt2.reserve(chunk.size() * 2);
    for (unsigned char b : chunk) gpt2 += byte_to_gpt2_[b];
    if (auto it = piece_to_id_.find(gpt2); it != piece_to_id_.end()) {
        out.push_back(it->second);
        return;
    }

    struct Node {
        int32_t id;
        int32_t prev;
        int32_t next;
        bool alive;
    };
    size_t n = chunk.size();
    std::vector<Node> nodes(n);
    for (size_t i = 0; i < n; ++i) {
        unsigned char b = static_cast<unsigned char>(chunk[i]);
        auto it = piece_to_id_.find(byte_to_gpt2_[b]);
        nodes[i].id = (it != piece_to_id_.end()) ? it->second : 0;
        nodes[i].prev = static_cast<int32_t>(i) - 1;
        nodes[i].next = (i + 1 < n) ? static_cast<int32_t>(i) + 1 : -1;
        nodes[i].alive = true;
    }

    if (n >= 2) {
        while (true) {
            uint32_t best_rank = 0xFFFFFFFFu;
            int32_t best_pos = -1;
            int32_t best_merged = -1;
            int32_t cur = 0;
            while (cur >= 0 && !nodes[cur].alive) cur = nodes[cur].next;
            while (cur >= 0) {
                int32_t nxt = nodes[cur].next;
                if (nxt < 0) break;
                uint32_t r = 0;
                int32_t mid = -1;
                if (lookup_merge(nodes[cur].id, nodes[nxt].id, r, mid)) {
                    if (r < best_rank) {
                        best_rank = r;
                        best_pos = cur;
                        best_merged = mid;
                    }
                }
                cur = nxt;
            }
            if (best_pos < 0) break;

            int32_t target_a = nodes[best_pos].id;
            int32_t target_b = nodes[nodes[best_pos].next].id;
            int32_t p = best_pos;
            while (p >= 0) {
                int32_t q = nodes[p].next;
                if (q < 0) break;
                if (nodes[p].id == target_a && nodes[q].id == target_b) {
                    nodes[p].id = best_merged;
                    int32_t after = nodes[q].next;
                    nodes[p].next = after;
                    if (after >= 0) nodes[after].prev = p;
                    nodes[q].alive = false;
                    p = after;
                } else {
                    p = q;
                }
            }
        }
    }

    for (size_t i = 0; i < n; ++i) {
        if (nodes[i].alive) out.push_back(nodes[i].id);
    }
}

// Exact Inkling-2 / o200k regex pretokenizer:
//   1: [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
//   2: [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
//   3: \p{N}{1,3}
//   4:  ?[^\s\p{L}\p{N}]+[\r\n/]*
//   5: \s*[\r\n]+
//   6: \s+(?!\S)
//   7: \s+
void Tokenizer::pretokenize_and_encode(std::string_view text, std::vector<int32_t>& out) const {
    const char* s = text.data();
    const size_t len = text.size();
    size_t pos = 0;

    auto try_word_branch = [&](size_t start_pos, bool require_lower_tail) -> size_t {
        size_t cur = start_pos;
        if (cur >= len) return 0;
        size_t after0 = cur;
        uint32_t cp0 = decode_utf8(s, len, after0);

        // Optional leading [^\r\n\p{L}\p{N}]
        bool consumed_prefix = false;
        if (cp0 != '\r' && cp0 != '\n' && !is_unicode_letter(cp0) && !is_unicode_number(cp0)) {
            consumed_prefix = true;
            cur = after0;
        }

        // Helper: scan [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]* then [\p{Ll}\p{Lm}\p{Lo}\p{M}]+
        // Note that Lm/Lo/M are in BOTH sets, so greedy backtracking means:
        //   Branch 1: at least one lower_or_other after zero-or-more upper_or_other.
        //   Branch 2: at least one upper_or_other followed by zero-or-more lower_or_other.
        if (cur >= len) return 0;

        if (require_lower_tail) {
            // Branch 1: A* B+
            // Scan maximal prefix of A; while scanning also track last position where a B could start.
            size_t p = cur;
            size_t last_b_end = 0;
            // First advance through any A (Upper, OtherMod, Mark)
            size_t a_end = p;
            while (a_end < len) {
                size_t nxt = a_end;
                uint32_t cp = decode_utf8(s, len, nxt);
                if (!is_o200k_upper_or_other(cp)) break;
                a_end = nxt;
            }
            // Now advance through B (Lower, OtherMod, Mark) from a_end
            size_t b_end = a_end;
            while (b_end < len) {
                size_t nxt = b_end;
                uint32_t cp = decode_utf8(s, len, nxt);
                if (!is_o200k_lower_or_other(cp)) break;
                b_end = nxt;
            }
            if (b_end > a_end) {
                last_b_end = b_end;
            } else if (a_end > p) {
                // Backtrack one char from a_end if the last char of A is also in B (OtherMod/Mark)
                // Walk from p to find if any trailing char of [p, a_end) is in B
                size_t scan = p;
                size_t prev_end = p;
                bool last_in_b = false;
                while (scan < a_end) {
                    size_t nxt = scan;
                    uint32_t cp = decode_utf8(s, len, nxt);
                    last_in_b = is_o200k_lower_or_other(cp);
                    prev_end = nxt;
                    scan = nxt;
                }
                if (last_in_b) last_b_end = prev_end;
            }
            if (last_b_end == 0) {
                if (consumed_prefix) return 0;
                return 0;
            }
            size_t clen = match_contraction(s, len, last_b_end);
            return last_b_end + clen;
        } else {
            // Branch 2: A+ B*
            size_t a_end = cur;
            while (a_end < len) {
                size_t nxt = a_end;
                uint32_t cp = decode_utf8(s, len, nxt);
                if (!is_o200k_upper_or_other(cp)) break;
                a_end = nxt;
            }
            if (a_end == cur) return 0;
            size_t b_end = a_end;
            while (b_end < len) {
                size_t nxt = b_end;
                uint32_t cp = decode_utf8(s, len, nxt);
                if (!is_o200k_lower_or_other(cp)) break;
                b_end = nxt;
            }
            size_t clen = match_contraction(s, len, b_end);
            return b_end + clen;
        }
    };

    while (pos < len) {
        // Branch 1
        if (size_t end1 = try_word_branch(pos, /*require_lower_tail=*/true); end1 > pos) {
            bpe_encode_chunk(text.substr(pos, end1 - pos), out);
            pos = end1;
            continue;
        }
        // Branch 2
        if (size_t end2 = try_word_branch(pos, /*require_lower_tail=*/false); end2 > pos) {
            bpe_encode_chunk(text.substr(pos, end2 - pos), out);
            pos = end2;
            continue;
        }

        size_t after0 = pos;
        uint32_t cp0 = decode_utf8(s, len, after0);

        // Branch 3: \p{N}{1,3}
        if (is_unicode_number(cp0)) {
            size_t end = after0;
            int cnt = 1;
            while (cnt < 3 && end < len) {
                size_t nxt = end;
                uint32_t cp = decode_utf8(s, len, nxt);
                if (!is_unicode_number(cp)) break;
                end = nxt;
                ++cnt;
            }
            bpe_encode_chunk(text.substr(pos, end - pos), out);
            pos = end;
            continue;
        }

        // Branch 4:  ?[^\s\p{L}\p{N}]+[\r\n/]*
        {
            size_t cur = pos;
            if (cp0 == ' ' && after0 < len) {
                size_t tmp = after0;
                uint32_t cp1 = decode_utf8(s, len, tmp);
                if (!is_unicode_space(cp1) && !is_unicode_letter(cp1) && !is_unicode_number(cp1)) {
                    cur = tmp;
                }
            } else if (cp0 != ' ' && !is_unicode_space(cp0) &&
                       !is_unicode_letter(cp0) && !is_unicode_number(cp0)) {
                cur = after0;
            }
            if (cur > pos) {
                while (cur < len) {
                    size_t nxt = cur;
                    uint32_t cp = decode_utf8(s, len, nxt);
                    if (is_unicode_space(cp) || is_unicode_letter(cp) || is_unicode_number(cp)) break;
                    cur = nxt;
                }
                while (cur < len && (s[cur] == '\r' || s[cur] == '\n' || s[cur] == '/')) {
                    ++cur;
                }
                bpe_encode_chunk(text.substr(pos, cur - pos), out);
                pos = cur;
                continue;
            }
        }

        // Branches 5, 6, 7: \s*[\r\n]+ | \s+(?!\S) | \s+
        if (is_unicode_space(cp0)) {
            size_t ws_end = after0;
            size_t last_rn_end = (cp0 == '\r' || cp0 == '\n') ? after0 : 0;
            size_t prev_ws_start = pos;
            while (ws_end < len) {
                size_t nxt = ws_end;
                uint32_t cp = decode_utf8(s, len, nxt);
                if (!is_unicode_space(cp)) break;
                prev_ws_start = ws_end;
                ws_end = nxt;
                if (cp == '\r' || cp == '\n') last_rn_end = ws_end;
            }
            if (last_rn_end > 0) {
                bpe_encode_chunk(text.substr(pos, last_rn_end - pos), out);
                pos = last_rn_end;
            } else if (ws_end < len && prev_ws_start > pos) {
                // \s+(?!\S): leave last space attached to following non-space
                bpe_encode_chunk(text.substr(pos, prev_ws_start - pos), out);
                pos = prev_ws_start;
            } else {
                bpe_encode_chunk(text.substr(pos, ws_end - pos), out);
                pos = ws_end;
            }
            continue;
        }

        // Fallback single codepoint
        bpe_encode_chunk(text.substr(pos, after0 - pos), out);
        pos = after0;
    }
}

std::vector<int32_t> Tokenizer::encode(std::string_view text, bool parse_special) const {
    std::vector<int32_t> out;
    if (text.empty()) return out;
    out.reserve(text.size() / 3 + 8);

    if (!parse_special || added_tokens_.empty()) {
        pretokenize_and_encode(text, out);
        return out;
    }

    size_t seg_start = 0;
    size_t pos = 0;
    const size_t n = text.size();
    while (pos < n) {
        if (text[pos] == '<') {
            int32_t matched_id = -1;
            size_t matched_len = 0;
            for (const auto& at : added_tokens_) {
                if (at.content.size() <= n - pos &&
                    text.compare(pos, at.content.size(), at.content) == 0) {
                    matched_id = at.id;
                    matched_len = at.content.size();
                    break;
                }
            }
            if (matched_id >= 0) {
                if (pos > seg_start) {
                    pretokenize_and_encode(text.substr(seg_start, pos - seg_start), out);
                }
                out.push_back(matched_id);
                pos += matched_len;
                seg_start = pos;
                continue;
            }
        }
        ++pos;
    }
    if (seg_start < n) {
        pretokenize_and_encode(text.substr(seg_start, n - seg_start), out);
    }
    return out;
}

std::string Tokenizer::decode_piece(int32_t id) const {
    if (id < 0 || static_cast<size_t>(id) >= id_to_raw_bytes_.size()) return "";
    return id_to_raw_bytes_[id];
}

std::string Tokenizer::decode(const std::vector<int32_t>& ids, bool skip_special) const {
    std::string out;
    out.reserve(ids.size() * 4);
    for (int32_t id : ids) {
        if (id < 0 || static_cast<size_t>(id) >= id_to_raw_bytes_.size()) continue;
        if (skip_special && id_is_special_[id]) continue;
        out += id_to_raw_bytes_[id];
    }
    return out;
}

bool Tokenizer::parse_reasoning_effort(const qwen::JsonValue& val, double& out) {
    if (val.is_null()) return false;
    if (val.is_number()) {
        double v = val.as_double();
        if (v < 0.0) v = 0.0;
        if (v > 0.99) v = 0.99;
        out = v;
        return true;
    }
    if (val.is_string()) {
        std::string s = val.str_val;
        // trim
        while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.erase(s.begin());
        while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.pop_back();
        if (s == "none") { out = 0.0; return true; }
        if (s == "minimal") { out = 0.1; return true; }
        if (s == "low") { out = 0.2; return true; }
        if (s == "medium") { out = 0.7; return true; }
        if (s == "high") { out = 0.9; return true; }
        if (s == "xhigh" || s == "max") { out = 0.99; return true; }
        try {
            double v = std::stod(s);
            if (v < 0.0) v = 0.0;
            if (v > 0.99) v = 0.99;
            out = v;
            return true;
        } catch (...) {
            return false;
        }
    }
    return false;
}

std::vector<int32_t> Tokenizer::render_chat_messages(
    const std::vector<ChatMessage>& messages_in,
    const qwen::JsonValue* tools,
    const RenderOptions& opts) const {

    std::vector<ChatMessage> messages = messages_in;
    bool has_cont_prefix = false;
    std::string cont_prefix;
    if (opts.continue_final_message && !messages.empty()) {
        const auto& last = messages.back();
        if (last.role == "assistant" && last.tool_calls.empty() && last.reasoning_content.empty()) {
            has_cont_prefix = true;
            cont_prefix = last.content;
            messages.pop_back();
        }
    }

    std::vector<int32_t> ids;
    ids.reserve(512);

    auto append_text = [&](std::string_view s) {
        if (!s.empty()) pretokenize_and_encode(s, ids);
    };
    auto role_token_id = [&](const std::string& role) -> int32_t {
        if (role == "user") return id_message_user_;
        if (role == "assistant") return id_message_model_;
        if (role == "system" || role == "developer") return id_message_system_;
        if (role == "tool") return id_message_tool_;
        return id_message_user_;
    };
    auto append_block = [&](const std::string& role, int32_t content_tok,
                            std::string_view text, const std::string& author = "") {
        ids.push_back(role_token_id(role));
        if (!author.empty()) append_text(author);
        ids.push_back(content_tok);
        append_text(text);
        ids.push_back(id_end_message_);
    };

    // Tools declaration
    bool tools_active = false;
    std::string named_tool;
    if (opts.tool_choice.rfind("function:", 0) == 0) {
        named_tool = opts.tool_choice.substr(9);
    }
    if (tools && tools->is_array() && !tools->arr_val.empty() && opts.tool_choice != "none") {
        qwen::JsonValue specs = make_json_array();
        for (const auto& t : tools->arr_val) {
            if (!t.is_object()) continue;
            const qwen::JsonValue* fn = t.get("function");
            const qwen::JsonValue& fobj = (fn && fn->is_object()) ? *fn : t;
            const qwen::JsonValue* name_v = fobj.get("name");
            if (!name_v || !name_v->is_string()) continue;
            if (!named_tool.empty() && name_v->str_val != named_tool) continue;
            qwen::JsonValue spec = make_json_object();
            const qwen::JsonValue* desc_v = fobj.get("description");
            spec.obj_val.emplace_back("description",
                (desc_v && desc_v->is_string()) ? *desc_v : make_json_string(""));
            spec.obj_val.emplace_back("name", *name_v);
            const qwen::JsonValue* params_v = fobj.get("parameters");
            spec.obj_val.emplace_back("parameters",
                (params_v && params_v->is_object()) ? *params_v : make_json_object());
            const qwen::JsonValue* type_v = t.get("type");
            spec.obj_val.emplace_back("type",
                (type_v && type_v->is_string()) ? *type_v : make_json_string("function"));
            specs.arr_val.push_back(std::move(spec));
        }
        if (!specs.arr_val.empty()) {
            tools_active = true;
            append_block("system", id_content_xml_, canonical_json(specs, true), "tool_declare");
        }
    }

    // Tool-choice instruction (matches render_inkling2_messages)
    std::string effort_text = format_inkling2_effort_text(opts.reasoning_effort);
    std::string instruction;
    if (tools_active) {
        if (!named_tool.empty()) {
            instruction = "Call the function named " + qwen::json_escape(named_tool) +
                          (opts.parallel_tool_calls ? "" : " exactly once") +
                          " in your next response.";
        } else if (opts.tool_choice == "required") {
            instruction = std::string("Call ") +
                          (opts.parallel_tool_calls ? "at least one" : "exactly one") +
                          " of the provided functions in your next response.";
        } else if (opts.tool_choice == "auto" && !opts.parallel_tool_calls) {
            instruction = "If you call a function, call at most one function in your next response.";
        }
    }
    if (!instruction.empty()) {
        if (!messages.empty() && (messages[0].role == "system" || messages[0].role == "developer")) {
            if (!messages[0].content.empty()) messages[0].content += "\n\n" + instruction;
            else messages[0].content = instruction;
        } else {
            effort_text += "\n\n" + instruction;
        }
    }

    bool effort_emitted = false;
    std::unordered_map<std::string, std::string> tool_call_id_to_name;

    for (const auto& m : messages) {
        if (!effort_emitted && m.role != "system" && m.role != "developer") {
            append_block("system", id_content_text_, effort_text);
            effort_emitted = true;
        }

        if (m.role == "tool") {
            std::string author = m.name;
            if (author.empty() && !m.tool_call_id.empty()) {
                auto it = tool_call_id_to_name.find(m.tool_call_id);
                if (it != tool_call_id_to_name.end()) author = it->second;
            }
            append_block("tool", id_content_text_, m.content, author);
            continue;
        }

        if (m.role == "assistant") {
            bool emitted_any = false;
            if (!m.reasoning_content.empty()) {
                append_block("assistant", id_content_thinking_, m.reasoning_content);
                emitted_any = true;
            }
            if (!m.content.empty() || (m.tool_calls.empty() && m.reasoning_content.empty())) {
                append_block("assistant", id_content_text_, m.content, m.name);
                emitted_any = true;
            }
            for (const auto& tc : m.tool_calls) {
                if (!tc.id.empty()) tool_call_id_to_name[tc.id] = tc.name;
                std::string args_canon = "{}";
                if (!tc.arguments_json.empty()) {
                    try {
                        qwen::JsonValue parsed = qwen::parse_json(tc.arguments_json);
                        args_canon = canonical_json(parsed, true);
                    } catch (...) {
                        args_canon = tc.arguments_json;
                    }
                }
                std::string payload = "{\"name\":" + qwen::json_escape(tc.name) +
                                      ",\"args\":" + args_canon + "}";
                append_block("assistant", id_content_invoke_tool_json_, payload, tc.name);
                emitted_any = true;
            }
            if (emitted_any) {
                ids.push_back(id_content_model_end_sampling_);
            }
            continue;
        }

        // system / developer / user
        if (!m.parts.empty()) {
            int32_t rtok = role_token_id(m.role);
            for (const auto& pt : m.parts) {
                if (pt.is_image) {
                    ids.push_back(rtok);
                    ids.push_back(id_content_image_);
                    for (int k = 0; k < pt.image_tokens; ++k) {
                        ids.push_back(id_image_placeholder_);
                    }
                    ids.push_back(id_end_message_);
                } else {
                    append_block(m.role, id_content_text_, pt.text, m.name);
                }
            }
        } else {
            append_block(m.role, id_content_text_, m.content, m.name);
        }
    }

    if (!effort_emitted) {
        append_block("system", id_content_text_, effort_text);
    }

    if (has_cont_prefix) {
        ids.push_back(id_message_model_);
        ids.push_back(id_content_text_);
        append_text(cont_prefix);
    }

    // Note: Inkling-2 does NOT append <|message_model|> at prompt end!
    // The model opens its own turn with <|message_model|>.
    return ids;
}

}  // namespace inkling
