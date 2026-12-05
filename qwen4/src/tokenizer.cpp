#include "tokenizer.hpp"
#include "json.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <fstream>

namespace qwen4 {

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

inline uint32_t peek_utf8(const char* s, size_t len, size_t i, size_t& next_i) {
    next_i = i;
    return decode_utf8(s, len, next_i);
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
           (cp >= 0x09E6 && cp <= 0x09EF) ||
           (cp >= 0x0A66 && cp <= 0x0A6F) ||
           (cp >= 0x0AE6 && cp <= 0x0AEF) ||
           (cp >= 0x0B66 && cp <= 0x0B6F) ||
           (cp >= 0x0BE6 && cp <= 0x0BF2) ||
           (cp >= 0x0C66 && cp <= 0x0C6F) ||
           (cp >= 0x0CE6 && cp <= 0x0CEF) ||
           (cp >= 0x0D66 && cp <= 0x0D6F) ||
           (cp >= 0x0E50 && cp <= 0x0E59) ||
           (cp >= 0x0ED0 && cp <= 0x0ED9) ||
           (cp >= 0x0F20 && cp <= 0x0F33) ||
           cp == 0x2070 || (cp >= 0x2074 && cp <= 0x2079) ||
           (cp >= 0x2080 && cp <= 0x2089) ||
           (cp >= 0x2150 && cp <= 0x218B) ||
           (cp >= 0x2460 && cp <= 0x249B) ||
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

inline bool is_unicode_letter(uint32_t cp) {
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
    if (cp < 0x80) return false;
    if (cp == 0xAA || cp == 0xB5 || cp == 0xBA) return true;
    if ((cp >= 0xC0 && cp <= 0xD6) || (cp >= 0xD8 && cp <= 0xF6) ||
        (cp >= 0xF8 && cp <= 0x02C1) || (cp >= 0x02C6 && cp <= 0x02D1) ||
        (cp >= 0x02E0 && cp <= 0x02E4) || cp == 0x02EC || cp == 0x02EE) {
        return true;
    }
    if ((cp >= 0x0370 && cp <= 0x0374) || cp == 0x0376 || cp == 0x0377 ||
        (cp >= 0x037A && cp <= 0x037D) || cp == 0x037F || cp == 0x0386 ||
        (cp >= 0x0388 && cp <= 0x038A) || cp == 0x038C ||
        (cp >= 0x038E && cp <= 0x03A1) || (cp >= 0x03A3 && cp <= 0x052F)) {
        return true;  // Greek, Coptic, Cyrillic
    }
    if ((cp >= 0x0531 && cp <= 0x0556) || (cp >= 0x0560 && cp <= 0x0588) ||
        (cp >= 0x05D0 && cp <= 0x05EA) || (cp >= 0x0620 && cp <= 0x064A) ||
        (cp >= 0x066E && cp <= 0x066F) || (cp >= 0x0671 && cp <= 0x06D3) ||
        cp == 0x06D5 || (cp >= 0x06EE && cp <= 0x06EF) || (cp >= 0x06FA && cp <= 0x06FC)) {
        return true;
    }
    if ((cp >= 0x0904 && cp <= 0x0939) || (cp >= 0x0958 && cp <= 0x0961) ||
        (cp >= 0x0E01 && cp <= 0x0E30) || (cp >= 0x0E32 && cp <= 0x0E33) ||
        (cp >= 0x0E40 && cp <= 0x0E46) || (cp >= 0x10A0 && cp <= 0x13FF) ||
        (cp >= 0x1D00 && cp <= 0x1FFF)) {
        return true;
    }
    if ((cp >= 0x3041 && cp <= 0x3096) || (cp >= 0x309D && cp <= 0x309F) ||
        (cp >= 0x30A1 && cp <= 0x30FA) || (cp >= 0x30FC && cp <= 0x30FF) ||
        (cp >= 0x3105 && cp <= 0x312F) || (cp >= 0x3131 && cp <= 0x318E) ||
        (cp >= 0x3400 && cp <= 0x4DBF) || (cp >= 0x4E00 && cp <= 0x9FFF) ||
        (cp >= 0xAC00 && cp <= 0xD7A3) || (cp >= 0xF900 && cp <= 0xFAFF)) {
        return true;  // Hiragana, Katakana, Hangul, CJK
    }
    if ((cp >= 0xFF21 && cp <= 0xFF3A) || (cp >= 0xFF41 && cp <= 0xFF5A) ||
        (cp >= 0xFF66 && cp <= 0xFFBE) || (cp >= 0xFFC2 && cp <= 0xFFDC) ||
        (cp >= 0x20000 && cp <= 0x323AF)) {
        return true;
    }
    return false;
}

inline uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

// Case-insensitive match for ASCII contractions:
// (?i:'s|'t|'re|'ve|'m|'ll|'d)
inline size_t match_contraction(const char* s, size_t len, size_t pos) {
    if (pos + 1 >= len || s[pos] != '\'') return 0;
    char c1 = static_cast<char>(std::tolower(static_cast<unsigned char>(s[pos + 1])));
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
    if (pos + 2 < len) {
        char c2 = static_cast<char>(std::tolower(static_cast<unsigned char>(s[pos + 2])));
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') ||
            (c1 == 'l' && c2 == 'l')) {
            return 3;
        }
    }
    return 0;
}

}  // namespace

void Tokenizer::init_byte_tables() {
    std::fill(std::begin(unicode_to_byte_), std::end(unicode_to_byte_), int16_t(-1));
    bool in_bs[256] = {};
    for (int c = '!'; c <= '~'; ++c) in_bs[c] = true;
    for (int c = 0xA1; c <= 0xAC; ++c) in_bs[c] = true;
    for (int c = 0xAE; c <= 0xFF; ++c) in_bs[c] = true;

    int extra = 0;
    for (int b = 0; b < 256; ++b) {
        uint32_t cp = in_bs[b] ? static_cast<uint32_t>(b) : static_cast<uint32_t>(256 + extra++);
        byte_to_gpt2_[b].clear();
        detail::append_utf8(byte_to_gpt2_[b], cp);
        if (cp < 512) {
            unicode_to_byte_[cp] = static_cast<int16_t>(b);
        }
    }
}

void Tokenizer::insert_merge(int32_t a, int32_t b, uint32_t rank, int32_t merged_id) {
    uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) |
                   static_cast<uint32_t>(b);
    uint64_t idx = splitmix64(key) & merge_mask_;
    while (merge_table_[idx].rank != 0xFFFFFFFFu && merge_table_[idx].key != key) {
        idx = (idx + 1) & merge_mask_;
    }
    merge_table_[idx] = MergeSlot{key, rank, merged_id};
}

bool Tokenizer::lookup_merge(int32_t a, int32_t b, uint32_t& rank, int32_t& merged_id) const {
    uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) |
                   static_cast<uint32_t>(b);
    uint64_t idx = splitmix64(key) & merge_mask_;
    while (true) {
        const auto& slot = merge_table_[idx];
        if (slot.rank == 0xFFFFFFFFu) return false;
        if (slot.key == key) {
            rank = slot.rank;
            merged_id = slot.merged_id;
            return true;
        }
        idx = (idx + 1) & merge_mask_;
    }
}

bool Tokenizer::load_from_json_file(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return false;
    std::streamsize sz = ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    std::string buf(static_cast<size_t>(sz), '\0');
    if (!ifs.read(buf.data(), sz)) return false;
    return load_from_json_bytes(buf);
}

bool Tokenizer::load_from_json_bytes(std::string_view json_bytes) {
    init_byte_tables();
    JsonValue root = parse_json(json_bytes);

    const JsonValue& model = root.at("model");
    const JsonValue& vocab = model.at("vocab");
    const JsonValue& merges = model.at("merges");

    int32_t max_id = 0;
    for (const auto& kv : vocab.obj_val) {
        int32_t id = static_cast<int32_t>(kv.second.as_int());
        if (id > max_id) max_id = id;
    }

    added_tokens_.clear();
    if (const JsonValue* added = root.get("added_tokens")) {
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
                detail::append_utf8(raw, cp);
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

    // Sort added tokens longest-first for greedy literal matching
    std::sort(added_tokens_.begin(), added_tokens_.end(),
              [](const AddedToken& a, const AddedToken& b) {
                  if (a.content.size() != b.content.size())
                      return a.content.size() > b.content.size();
                  return a.id < b.id;
              });

    // Build open-addressed merge hash table (power of 2 >= 2 * num_merges)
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

    return true;
}

void Tokenizer::bpe_encode_chunk(std::string_view chunk, std::vector<int32_t>& out) const {
    if (chunk.empty()) return;

    // Fast path: check if entire mapped chunk is already a single vocab token
    std::string gpt2;
    gpt2.reserve(chunk.size() * 2);
    for (unsigned char b : chunk) {
        gpt2 += byte_to_gpt2_[b];
    }
    if (auto it = piece_to_id_.find(gpt2); it != piece_to_id_.end()) {
        out.push_back(it->second);
        return;
    }

    // Initialize byte-level token IDs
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

            // Merge ALL non-overlapping occurrences of the lowest-rank pair?
            // Note: standard HuggingFace BPE merges the single earliest lowest-rank pair
            // (or all pairs of same rank left-to-right, which is equivalent when pairs
            // have unique ranks, EXCEPT self-pairs like ('a','a') -> check left-to-right).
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

void Tokenizer::pretokenize_and_encode(std::string_view text, std::vector<int32_t>& out) const {
    const char* s = text.data();
    const size_t len = text.size();
    size_t pos = 0;

    while (pos < len) {
        // Branch 1: (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if (size_t clen = match_contraction(s, len, pos); clen > 0) {
            bpe_encode_chunk(text.substr(pos, clen), out);
            pos += clen;
            continue;
        }

        size_t after0 = pos;
        uint32_t cp0 = decode_utf8(s, len, after0);

        // Branch 2: [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if (is_unicode_letter(cp0) || is_unicode_mark(cp0)) {
            size_t end = after0;
            while (end < len) {
                size_t nxt = end;
                uint32_t cp = decode_utf8(s, len, nxt);
                if (!is_unicode_letter(cp) && !is_unicode_mark(cp)) break;
                end = nxt;
            }
            bpe_encode_chunk(text.substr(pos, end - pos), out);
            pos = end;
            continue;
        }
        if (cp0 != '\r' && cp0 != '\n' && !is_unicode_number(cp0) && after0 < len) {
            size_t after1 = after0;
            uint32_t cp1 = decode_utf8(s, len, after1);
            if (is_unicode_letter(cp1) || is_unicode_mark(cp1)) {
                size_t end = after1;
                while (end < len) {
                    size_t nxt = end;
                    uint32_t cp = decode_utf8(s, len, nxt);
                    if (!is_unicode_letter(cp) && !is_unicode_mark(cp)) break;
                    end = nxt;
                }
                bpe_encode_chunk(text.substr(pos, end - pos), out);
                pos = end;
                continue;
            }
        }

        // Branch 3: \p{N} (single digit/number per token)
        if (is_unicode_number(cp0)) {
            bpe_encode_chunk(text.substr(pos, after0 - pos), out);
            pos = after0;
            continue;
        }

        // Branch 4:  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        {
            size_t cur = pos;
            uint32_t first_cp = cp0;
            size_t after_first = after0;
            bool has_opt_space = (first_cp == ' ');
            if (has_opt_space && after_first < len) {
                size_t tmp = after_first;
                uint32_t cp1 = decode_utf8(s, len, tmp);
                if (!is_unicode_space(cp1) && !is_unicode_letter(cp1) &&
                    !is_unicode_mark(cp1) && !is_unicode_number(cp1)) {
                    cur = tmp;
                } else {
                    cur = pos;
                }
            } else if (!has_opt_space && !is_unicode_space(first_cp) &&
                       !is_unicode_letter(first_cp) && !is_unicode_mark(first_cp) &&
                       !is_unicode_number(first_cp)) {
                cur = after0;
            }
            if (cur > pos) {
                while (cur < len) {
                    size_t nxt = cur;
                    uint32_t cp = decode_utf8(s, len, nxt);
                    if (is_unicode_space(cp) || is_unicode_letter(cp) ||
                        is_unicode_mark(cp) || is_unicode_number(cp)) {
                        break;
                    }
                    cur = nxt;
                }
                while (cur < len && (s[cur] == '\r' || s[cur] == '\n')) {
                    ++cur;
                }
                bpe_encode_chunk(text.substr(pos, cur - pos), out);
                pos = cur;
                continue;
            }
        }

        // Branches 5, 6, 7: whitespace runs:
        // 5: \s*[\r\n]+
        // 6: \s+(?!\S)
        // 7: \s+
        if (is_unicode_space(cp0)) {
            size_t ws_end = after0;
            size_t last_rn_end = (cp0 == '\r' || cp0 == '\n') ? after0 : 0;
            size_t prev_ws_start = pos;
            size_t last_ws_start = pos;
            while (ws_end < len) {
                size_t nxt = ws_end;
                uint32_t cp = decode_utf8(s, len, nxt);
                if (!is_unicode_space(cp)) break;
                prev_ws_start = last_ws_start;
                last_ws_start = ws_end;
                ws_end = nxt;
                if (cp == '\r' || cp == '\n') last_rn_end = ws_end;
            }
            if (last_rn_end > 0) {
                bpe_encode_chunk(text.substr(pos, last_rn_end - pos), out);
                pos = last_rn_end;
            } else if (ws_end == len) {
                // Entire remaining string is spaces -> Branch 6 matches all
                bpe_encode_chunk(text.substr(pos, ws_end - pos), out);
                pos = ws_end;
            } else if (last_ws_start > pos) {
                // >= 2 whitespace chars before \S -> Branch 6 leaves the last whitespace char
                (void)prev_ws_start;
                bpe_encode_chunk(text.substr(pos, last_ws_start - pos), out);
                pos = last_ws_start;
            } else {
                // Single whitespace char before \S -> Branch 7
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

    size_t pos = 0;
    size_t plain_start = 0;
    while (pos < text.size()) {
        const AddedToken* matched = nullptr;
        for (const auto& at : added_tokens_) {
            if (pos + at.content.size() <= text.size() &&
                text[pos] == at.content[0] &&
                std::memcmp(text.data() + pos, at.content.data(), at.content.size()) == 0) {
                matched = &at;
                break;
            }
        }
        if (matched) {
            if (pos > plain_start) {
                pretokenize_and_encode(text.substr(plain_start, pos - plain_start), out);
            }
            out.push_back(matched->id);
            pos += matched->content.size();
            plain_start = pos;
        } else {
            ++pos;
        }
    }
    if (plain_start < text.size()) {
        pretokenize_and_encode(text.substr(plain_start), out);
    }
    return out;
}

std::string Tokenizer::decode_token_bytes(int32_t id, bool skip_special_tokens) const {
    if (id < 0 || static_cast<size_t>(id) >= id_to_raw_bytes_.size()) return {};
    if (skip_special_tokens && id_is_special_[id]) return {};
    return id_to_raw_bytes_[id];
}

std::string Tokenizer::decode(const std::vector<int32_t>& ids, bool skip_special_tokens) const {
    std::string out;
    out.reserve(ids.size() * 4);
    for (int32_t id : ids) {
        out += decode_token_bytes(id, skip_special_tokens);
    }
    return out;
}

namespace {

std::string trim_ws(std::string_view s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return std::string(s.substr(b, e - b));
}

bool starts_with_sv(std::string_view s, std::string_view p) {
    return s.size() >= p.size() && s.compare(0, p.size(), p) == 0;
}

bool ends_with_sv(std::string_view s, std::string_view p) {
    return s.size() >= p.size() && s.compare(s.size() - p.size(), p.size(), p) == 0;
}

}  // namespace

std::string Tokenizer::normalize_reasoning_effort(const ChatFormatOptions& opts) {
    std::string eff = opts.reasoning_effort;
    if (eff == "none" || eff == "disabled") eff = "off";
    else if (eff == "minimal") eff = "low";
    else if (eff == "medium") eff = "high";
    else if (eff == "max") eff = "xhigh";

    if (opts.has_enable_thinking) {
        if (!opts.enable_thinking) return "off";
        if (eff.empty() || eff == "off") return "high";
        return eff;
    }
    if (eff.empty()) return "high";
    if (eff == "xhigh" || eff == "high" || eff == "low" || eff == "off") return eff;
    return "high";
}

std::vector<EncodeSegment> Tokenizer::encode_chat_segments(
    const std::vector<ChatMessage>& messages, const ChatFormatOptions& opts) const {
    std::vector<EncodeSegment> segs;
    auto push_sp = [&](std::string text) {
        if (!text.empty()) segs.push_back({std::move(text), true});
    };
    auto push_dt = [&](std::string text) {
        if (!text.empty()) segs.push_back({std::move(text), false});
    };

    std::string effort = normalize_reasoning_effort(opts);
    auto role_of = [](const ChatMessage& m) -> std::string {
        return (m.role == "developer") ? std::string("system") : m.role;
    };

    // Build normalized message list (preserve_thinking: strip historical reasoning before last user turn if false)
    std::vector<ChatMessage> msgs;
    msgs.reserve(messages.size() + 2);
    // Leading system turn with reasoning effort instruction (matches encoding_qwen4.py)
    msgs.emplace_back("system", "Reasoning effort is set to " + effort + ".");
    for (const auto& m : messages) {
        ChatMessage copy = m;
        copy.role = role_of(m);
        msgs.push_back(std::move(copy));
    }

    if (!opts.preserve_thinking) {
        size_t last_user = 0;
        for (size_t i = 0; i < msgs.size(); ++i) {
            if (msgs[i].role == "user") last_user = i;
        }
        for (size_t i = 0; i < last_user; ++i) {
            if (msgs[i].role == "assistant") msgs[i].reasoning_content.clear();
        }
    }

    // Reorder consecutive tool results to match preceding assistant's tool_calls[].id
    {
        std::unordered_map<std::string, size_t> id_pos;
        size_t i = 0;
        while (i < msgs.size()) {
            if (msgs[i].role == "assistant") {
                id_pos.clear();
                for (size_t p = 0; p < msgs[i].tool_calls.size(); ++p) {
                    if (!msgs[i].tool_calls[p].id.empty() && !id_pos.count(msgs[i].tool_calls[p].id)) {
                        id_pos[msgs[i].tool_calls[p].id] = p;
                    }
                }
                ++i;
                continue;
            }
            if (msgs[i].role != "tool") { ++i; continue; }
            size_t run_start = i;
            bool all_resolved = !id_pos.empty();
            while (i < msgs.size() && msgs[i].role == "tool") {
                if (msgs[i].tool_call_id.empty() || !id_pos.count(msgs[i].tool_call_id)) all_resolved = false;
                ++i;
            }
            if (all_resolved && i - run_start > 1) {
                std::stable_sort(msgs.begin() + run_start, msgs.begin() + i,
                    [&](const ChatMessage& a, const ChatMessage& b) {
                        return id_pos[a.tool_call_id] < id_pos[b.tool_call_id];
                    });
            }
        }
    }

    // Tools go into the first system message (index 0, which is guaranteed to be "system").
    const size_t tools_target = 0;
    const bool has_tools = !opts.tools_json.empty();

    for (size_t i = 0; i < msgs.size(); ++i) {
        const auto& m = msgs[i];
        if (m.role == "system") {
            push_sp("<|im_start|>system\n");
            push_dt(m.content);
            if (has_tools && i == tools_target) {
                if (!m.content.empty()) push_sp("\n\n");
                push_sp("# Tools\n\n"
                        "You may call one or more functions to assist with the user query.\n\n"
                        "You are provided with function signatures within <tools></tools> XML tags:\n"
                        "<tools>\n");
                for (const auto& tj : opts.tools_json) {
                    push_dt(tj);
                    push_sp("\n");
                }
                push_sp("</tools>\n\nIf you choose to call a function, use exactly this format:\n");
                push_sp("<tool_call>\n");
                push_dt("<function={function-name}>\n"
                        "<parameter={parameter-name}>\n"
                        "{parameter-value}\n"
                        "</parameter>\n"
                        "</function>\n");
                push_sp("</tool_call>");
            }
            push_sp("<|im_end|>\n");
        } else if (m.role == "user") {
            push_sp("<|im_start|>user\n");
            push_dt(m.content);
            push_sp("<|im_end|>\n");
        } else if (m.role == "tool") {
            push_sp("<|im_start|>tool\n");
            push_dt(m.content);
            push_sp("\n<|im_end|>\n");
        } else if (m.role == "assistant") {
            push_sp("<|im_start|>assistant\n");
            // Tight think block (matches encoding_qwen4.py)
            push_sp("<think>");
            push_dt(trim_ws(m.reasoning_content));
            push_sp("</think>");
            std::string trimmed_content = trim_ws(m.content);
            if (!trimmed_content.empty()) push_dt(trimmed_content);
            for (const auto& tc : m.tool_calls) {
                push_sp("<tool_call>\n");
                std::string body = "<function=" + tc.name + ">\n";
                if (!tc.arguments_json.empty()) {
                    try {
                        JsonValue args = parse_json(tc.arguments_json);
                        if (args.is_object()) {
                            for (const auto& kv : args.obj_val) {
                                body += "<parameter=" + kv.first + ">\n";
                                if (kv.second.is_string()) body += kv.second.str_val;
                                else body += json_serialize(kv.second);
                                body += "\n</parameter>\n";
                            }
                        } else {
                            body += "<parameter=>\n" + tc.arguments_json + "\n</parameter>\n";
                        }
                    } catch (...) {
                        body += "<parameter=>\n" + tc.arguments_json + "\n</parameter>\n";
                    }
                }
                body += "</function>\n";
                push_dt(std::move(body));
                push_sp("</tool_call>");
            }
            push_sp("<|im_end|>");
            push_sp("\n");
        }
    }

    if (opts.add_generation_prompt) {
        push_sp("<|im_start|>assistant\n");
        push_sp("<think>");
        if (effort == "off") {
            push_sp("</think>");
        }
    }
    return segs;
}

std::vector<int32_t> Tokenizer::encode_chat_tokens(
    const std::vector<ChatMessage>& messages, const ChatFormatOptions& opts) const {
    auto segs = encode_chat_segments(messages, opts);
    std::vector<int32_t> out;
    for (const auto& seg : segs) {
        auto ids = encode(seg.text, /*parse_special=*/seg.allow_special);
        out.insert(out.end(), ids.begin(), ids.end());
    }
    return out;
}

std::string Tokenizer::format_chat(const std::vector<ChatMessage>& messages,
                                   bool enable_thinking,
                                   bool add_generation_prompt) const {
    ChatFormatOptions opts;
    opts.has_enable_thinking = true;
    opts.enable_thinking = enable_thinking;
    opts.add_generation_prompt = add_generation_prompt;
    opts.preserve_thinking = enable_thinking;
    return format_chat_ex(messages, opts);
}

std::string Tokenizer::format_chat_ex(const std::vector<ChatMessage>& messages,
                                      const ChatFormatOptions& opts) const {
    auto segs = encode_chat_segments(messages, opts);
    std::string out;
    for (const auto& s : segs) out += s.text;
    return out;
}

std::vector<uint8_t> Tokenizer::serialize_binary() const {
    // Compact format:
    // [u32 magic 'QTOK'][u32 vocab_len][u32 num_added][u32 merge_cap]
    // For each vocab entry 0..vocab_len-1: [u16 piece_len][u16 raw_len][u8 special][piece][raw]
    // For each added token: [i32 id][u8 special][u16 len][content]
    // Merge table: raw merge_table_ bytes
    std::vector<uint8_t> buf;
    auto push_u32 = [&](uint32_t v) {
        uint8_t b[4];
        std::memcpy(b, &v, 4);
        buf.insert(buf.end(), b, b + 4);
    };
    auto push_i32 = [&](int32_t v) { push_u32(static_cast<uint32_t>(v)); };
    auto push_u16 = [&](uint16_t v) {
        uint8_t b[2];
        std::memcpy(b, &v, 2);
        buf.insert(buf.end(), b, b + 2);
    };

    push_u32(0x4B4F5451u);  // 'QTOK'
    push_u32(static_cast<uint32_t>(id_to_piece_.size()));
    push_u32(static_cast<uint32_t>(added_tokens_.size()));
    push_u32(static_cast<uint32_t>(merge_table_.size()));

    for (size_t i = 0; i < id_to_piece_.size(); ++i) {
        const auto& p = id_to_piece_[i];
        const auto& r = id_to_raw_bytes_[i];
        push_u16(static_cast<uint16_t>(p.size()));
        push_u16(static_cast<uint16_t>(r.size()));
        buf.push_back(id_is_special_[i]);
        buf.insert(buf.end(), p.begin(), p.end());
        buf.insert(buf.end(), r.begin(), r.end());
    }
    for (const auto& at : added_tokens_) {
        push_i32(at.id);
        buf.push_back(at.special ? 1 : 0);
        push_u16(static_cast<uint16_t>(at.content.size()));
        buf.insert(buf.end(), at.content.begin(), at.content.end());
    }
    const uint8_t* mt = reinterpret_cast<const uint8_t*>(merge_table_.data());
    buf.insert(buf.end(), mt, mt + merge_table_.size() * sizeof(MergeSlot));
    return buf;
}

bool Tokenizer::load_from_binary(const uint8_t* data, size_t size) {
    init_byte_tables();
    if (size < 16) return false;
    size_t off = 0;
    auto read_u32 = [&]() -> uint32_t {
        uint32_t v;
        std::memcpy(&v, data + off, 4);
        off += 4;
        return v;
    };
    auto read_u16 = [&]() -> uint16_t {
        uint16_t v;
        std::memcpy(&v, data + off, 2);
        off += 2;
        return v;
    };
    if (read_u32() != 0x4B4F5451u) return false;
    uint32_t vocab_len = read_u32();
    uint32_t num_added = read_u32();
    uint32_t merge_cap = read_u32();

    id_to_piece_.resize(vocab_len);
    id_to_raw_bytes_.resize(vocab_len);
    id_is_special_.resize(vocab_len);
    piece_to_id_.clear();
    piece_to_id_.reserve(vocab_len + 1024);

    for (uint32_t i = 0; i < vocab_len; ++i) {
        if (off + 5 > size) return false;
        uint16_t plen = read_u16();
        uint16_t rlen = read_u16();
        uint8_t sp = data[off++];
        if (off + plen + rlen > size) return false;
        id_to_piece_[i].assign(reinterpret_cast<const char*>(data + off), plen);
        off += plen;
        id_to_raw_bytes_[i].assign(reinterpret_cast<const char*>(data + off), rlen);
        off += rlen;
        id_is_special_[i] = sp;
        if (!id_to_piece_[i].empty()) {
            piece_to_id_.emplace(id_to_piece_[i], static_cast<int32_t>(i));
        }
    }

    added_tokens_.resize(num_added);
    for (uint32_t i = 0; i < num_added; ++i) {
        if (off + 7 > size) return false;
        int32_t id = static_cast<int32_t>(read_u32());
        uint8_t sp = data[off++];
        uint16_t len = read_u16();
        if (off + len > size) return false;
        added_tokens_[i].id = id;
        added_tokens_[i].special = (sp != 0);
        added_tokens_[i].content.assign(reinterpret_cast<const char*>(data + off), len);
        off += len;
    }

    size_t mt_bytes = static_cast<size_t>(merge_cap) * sizeof(MergeSlot);
    if (off + mt_bytes > size) return false;
    merge_table_.resize(merge_cap);
    std::memcpy(merge_table_.data(), data + off, mt_bytes);
    merge_mask_ = static_cast<uint64_t>(merge_cap) - 1;
    return true;
}

std::string StreamUtf8Decoder::push_token(const Tokenizer& tok, int32_t id, bool skip_special) {
    pending_ += tok.decode_token_bytes(id, skip_special);
    if (pending_.empty()) return {};

    // Find the longest valid UTF-8 prefix; keep incomplete trailing sequence in pending_
    size_t valid_end = 0;
    while (valid_end < pending_.size()) {
        unsigned char b = static_cast<unsigned char>(pending_[valid_end]);
        size_t need = 1;
        if (b < 0x80) need = 1;
        else if ((b & 0xE0) == 0xC0) need = 2;
        else if ((b & 0xF0) == 0xE0) need = 3;
        else if ((b & 0xF8) == 0xF0) need = 4;
        else {
            // Invalid leading byte, emit replacement or pass byte through
            valid_end += 1;
            continue;
        }
        if (valid_end + need > pending_.size()) break;
        valid_end += need;
    }
    std::string out = pending_.substr(0, valid_end);
    pending_.erase(0, valid_end);
    return out;
}

std::string StreamUtf8Decoder::flush() {
    std::string out;
    out.swap(pending_);
    return out;
}

}  // namespace qwen4
