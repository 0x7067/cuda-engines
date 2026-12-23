#pragma once

#include "bpe.hpp"
#include "json.hpp"

namespace engines::bpe {

// Keep the source order and one slot per rule, even for ignored entries.
// A single joined string supports both Hugging Face merge encodings.
struct MergeText {
    std::string joined;
    size_t split = std::string::npos;
};

template<class Added>
struct TokenizerJson {
    std::vector<std::pair<std::string, int32_t>> vocab;
    std::vector<MergeText> merges;
    std::vector<Added> added;
    int32_t max_id = 0;

    explicit TokenizerJson(std::string_view input) {
        engines::detail::JsonParser reader(input);
        bool model = false, have_vocab = false, have_merges = false, have_added = false;
        // A hint only. Avoid repeated relocation of the two largest arrays.
        const size_t hint = std::min(input.size() / 48, size_t{1} << 19);
        auto read_id = [&] {
            const int32_t id = reader.integer();
            max_id = std::max(max_id, id);
            return id;
        };
        auto read_vocab = [&] {
            vocab.reserve(std::min(hint, size_t{1} << 18));
            reader.fields([&](std::string&& piece) {
                vocab.emplace_back(std::move(piece), read_id());
            });
        };
        auto read_merges = [&] {
            merges.reserve(hint);
            reader.items([&] {
                auto& pair = merges.emplace_back();
                const char type = reader.token();
                if (type == '"') {
                    reader.append_string(pair.joined);
                    pair.split = pair.joined.find(' ');
                    if (pair.split != std::string::npos) pair.joined.erase(pair.split, 1);
                } else if (type == '[') {
                    size_t index = 0;
                    reader.items([&] {
                        // as_string() treats non-string array members as empty.
                        if (index == 1) pair.split = pair.joined.size();
                        if (index < 2 && reader.token() == '"') reader.append_string(pair.joined);
                        else reader.discard();
                        ++index;
                    });
                } else {
                    reader.discard();
                }
            });
        };
        auto read_added = [&] {
            auto& token = added.emplace_back();
            bool id = false, content = false, special = false;
            reader.fields([&](const std::string& name) {
                if (name == "id" && !id) {
                    token.id = read_id();
                    id = true;
                } else if (name == "content" && !content) {
                    reader.append_string(token.content);
                    content = true;
                } else if (name == "special" && !special) {
                    const char c = reader.token();
                    if (c != 't' && c != 'f')
                        throw std::runtime_error("Invalid added token special flag");
                    token.special = reader.parse().as_bool();
                    special = true;
                } else {
                    reader.discard();
                }
            });
            if (!id || token.id < 0 || !content || !special)
                throw std::runtime_error("Invalid added token");
        };

        // Like JsonValue::get, use the first occurrence of each field.
        // The order of model, vocab, merges and added_tokens is immaterial.
        reader.fields([&](const std::string& key) {
            if (key == "model" && !model) {
                model = true;
                reader.fields([&](const std::string& name) {
                    if (name == "vocab" && !have_vocab) {
                        have_vocab = true;
                        read_vocab();
                    } else if (name == "merges" && !have_merges) {
                        have_merges = true;
                        read_merges();
                    } else {
                        reader.discard();
                    }
                });
            } else if (key == "added_tokens" && !have_added) {
                have_added = true;
                reader.items(read_added);
            } else {
                reader.discard();
            }
        });
        if (!model) throw std::runtime_error("Missing JSON key: model");
        if (!have_vocab) throw std::runtime_error("Missing JSON key: vocab");
        if (!have_merges) throw std::runtime_error("Missing JSON key: merges");
        // Every native output head fits 18 bits. Allow larger dense vocabularies
        // but don't let one stray ID force gigabytes of allocation.
        if (max_id >= (1 << 18) && size_t(max_id) / 2 >= vocab.size() + added.size())
            throw std::runtime_error("Excessively sparse tokenizer IDs");
        if (merges.size() > UINT32_MAX) throw std::runtime_error("Too many BPE merges");
    }
};

// Keep each engine's byte decoder and merge collision policy. In particular,
// Inkling retains the first duplicate merge, while Qwen keeps the last one.
template<class Added, class Slot, class Mask, class Decode, class Insert>
void load_json(std::string_view input, std::vector<std::string>& pieces,
               std::vector<std::string>& raw, std::vector<uint8_t>& special,
               Vocabulary& vocabulary, std::vector<Added>& added, std::vector<Slot>& table,
               Mask& mask, const int16_t (&unicode_to_byte)[512], Decode decode, Insert insert) {
    TokenizerJson<Added> source(input);
    added = std::move(source.added);
    const size_t size = size_t(source.max_id) + 1;
    pieces.assign(size, {});
    raw.assign(size, {});
    special.assign(size, 0);
    vocabulary.clear();
    vocabulary.reserve(2 * source.vocab.size() + added.size());
    for (auto& [piece, id] : source.vocab) {
        if (id < 0) continue;
        auto& bytes = raw[id];
        bytes.clear();
        bytes.reserve(piece.size());
        size_t pos = 0;
        while (pos < piece.size()) {
            const auto cp = decode(piece.data(), piece.size(), pos);
            if (cp < 512 && unicode_to_byte[cp] >= 0)
                bytes.push_back(static_cast<char>(unicode_to_byte[cp]));
            else
                engines::detail::append_utf8(bytes, cp);
        }
        vocabulary.emplace(piece, id);
        pieces[id] = std::move(piece);
    }
    for (const auto& token : added) {
        pieces[token.id] = token.content;
        raw[token.id] = token.content;
        special[token.id] = token.special;
        vocabulary[token.content] = token.id;
    }
    std::sort(added.begin(), added.end(), [](const auto& a, const auto& b) {
        if (a.content.size() != b.content.size()) return a.content.size() > b.content.size();
        return a.id < b.id;
    });

    size_t cap = 1024;
    while (cap < source.merges.size() * 2 + 16) cap <<= 1;
    table.assign(cap, Slot{});
    mask = cap - 1;
    std::string left, right;
    for (size_t rank = 0; rank < source.merges.size(); ++rank) {
        const auto& [joined, split] = source.merges[rank];
        if (split == std::string::npos) continue;
        left.assign(joined, 0, split);
        right.assign(joined, split);
        const auto a = vocabulary.find(left);
        const auto b = vocabulary.find(right);
        const auto m = vocabulary.find(joined);
        if (a != vocabulary.end() && b != vocabulary.end() && m != vocabulary.end())
            insert(a->second, b->second, static_cast<uint32_t>(rank), m->second);
    }
}

}  // namespace engines::bpe
