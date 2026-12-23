#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace engines::bpe {

using Vocabulary = std::unordered_map<std::string, int32_t>;

// Derived from the final vocabulary, including any added-token overrides.
// These tables are rebuilt on load and never enter the serialized tokenizer.
inline void init_byte_ids(int32_t (&ids)[256], const std::string (&pieces)[256],
                          const Vocabulary& vocabulary) {
    for (size_t b = 0; b < 256; ++b) {
        const auto it = vocabulary.find(pieces[b]);
        ids[b] = it == vocabulary.end() ? 0 : it->second;
    }
}

template<class Tokens>
std::string added_leads(const Tokens& tokens) {
    std::string leads;
    for (const auto& token : tokens) {
        if (!token.content.empty() && leads.find(token.content.front()) == std::string::npos)
            leads += token.content.front();
    }
    return leads;
}

// A signed ID cannot be used as a span marker. This path handles
// unusual vocabularies without imposing a metadata cost on every symbol.
template<class Lookup>
size_t merge_signed(int32_t* ids, size_t n, Lookup lookup) {
    while (n > 1) {
        uint32_t best = UINT32_MAX;
        for (size_t i = 1; i < n; ++i) {
            uint32_t rank;
            int32_t id;
            if (lookup(ids[i-1], ids[i], rank, id)) best = std::min(best, rank);
        }
        if (best == UINT32_MAX) break;
        size_t count = 0;
        for (size_t i = 0; i < n;) {
            uint32_t rank;
            int32_t id;
            if (i+1 < n && lookup(ids[i], ids[i+1], rank, id) && rank == best) {
                ids[count++] = id;
                i += 2;
            } else {
                ids[count++] = ids[i++];
            }
        }
        n = count;
    }
    return n;
}

// Live token IDs are nonnegative. After merging a span, its first and last
// consumed slots hold the negative span width. From either adjacent live
// symbol we can skip the entire gap in O(1), without a per-symbol node array.
// Retain the general implementation for signed IDs or wider positions.
template<class Lookup>
size_t merge_spans(int32_t* ids, int32_t n, Lookup lookup, size_t reserve) {
    auto next = [&](int32_t i) {
        return i + 1 < n && ids[i+1] < 0 ? i - ids[i+1] : i + 1;
    };
    auto prev = [&](int32_t i) {
        return i && ids[i-1] < 0 ? i + ids[i-1] : i - 1;
    };
    constexpr std::greater<uint64_t> greater;
    std::vector<uint64_t> heap; // (rank, original position), lexicographic
    bool fallback = false;
    auto queue = [&](int32_t pos, int32_t right) {
        uint32_t rank;
        int32_t merged;
        if (right == n || !lookup(ids[pos], ids[right], rank, merged)) return false;
        if (merged < 0) { fallback = true; return false; }
        if (!heap.capacity()) heap.reserve(reserve);
        heap.push_back((uint64_t(rank) << 32) | uint32_t(pos));
        return true;
    };
    for (int32_t i = 0; i < n; ++i) {
        if (ids[i] < 0) return merge_signed(ids, n, lookup);
        queue(i, i+1);
    }
    if (heap.empty() && !fallback) return n;
    std::make_heap(heap.begin(), heap.end(), greater);

    std::vector<int32_t> changed;
    while (!heap.empty() && !fallback) {
        const uint32_t rank = heap.front() >> 32;
        changed.clear();
        int32_t a = -1, b = -1, merged = 0;
        do {
            std::pop_heap(heap.begin(), heap.end(), greater);
            const int32_t pos = int32_t(uint32_t(heap.back()));
            heap.pop_back();
            if (ids[pos] < 0 || (!changed.empty() && changed.back() == pos)) continue;
            const int32_t right = next(pos);
            if (right == n) continue;
            // Revalidate stale entries against the live pair, caching the rule
            // for the rest of this rank's matching occurrences.
            if (a != ids[pos] || b != ids[right]) {
                uint32_t current;
                int32_t id;
                if (!lookup(ids[pos], ids[right], current, id) || current != rank) continue;
                a = ids[pos];
                b = ids[right];
                merged = id;
            }
            const int32_t end = next(right);
            ids[pos] = merged;
            ids[right] = -1;
            ids[pos+1] = ids[end-1] = pos - end;
            changed.push_back(pos);
        } while (!heap.empty() && (heap.front() >> 32) == rank);

        // New edges wait for the entire rank, including lower-rank edges.
        int32_t last = -1;
        for (int32_t pos : changed) {
            const int32_t left = prev(pos);
            if (left >= 0 && left != last && queue(left, pos))
                std::push_heap(heap.begin(), heap.end(), greater);
            if (queue(pos, next(pos))) std::push_heap(heap.begin(), heap.end(), greater);
            last = pos;
        }
    }
    uint32_t count = 0;
    for (int32_t i = 0; i < n; i = next(i)) ids[count++] = ids[i];
    // A signed merge result was seen while building the next round. It
    // has not been applied, so restarting on the live sequence is exact.
    return fallback ? merge_signed(ids, count, lookup) : count;
}

constexpr size_t span_threshold = 65;

// For ordinary words a compact scan fits in a few cache lines. It also
// handles repeated runs efficiently while each round removes >= 1/8 of
// the symbols. Switch to the heap for long chunks with sparse merges.
template<bool Indexed, class Lookup>
size_t merge_rounds(int32_t* ids, size_t count, Lookup lookup) {
    while (count > 1) {
        uint32_t best = UINT32_MAX;
        size_t first = 0, viable = 0;
        int32_t merged = 0;
        for (size_t i = 0; i + 1 < count; ++i) {
            uint32_t rank;
            int32_t id;
            if (!lookup(ids[i], ids[i + 1], rank, id)) continue;
            if constexpr (Indexed) ++viable;
            if (rank < best) {
                first = i;
                best = rank;
                merged = id;
            }
        }
        if (best == UINT32_MAX) break;
        const int32_t a = ids[first], b = ids[first + 1];
        size_t write = first;
        for (size_t read = first; read < count;) {
            if (ids[read] == a && read + 1 < count && ids[read + 1] == b) {
                ids[write++] = merged;
                read += 2;
            } else {
                ids[write++] = ids[read++];
            }
        }
        if constexpr (Indexed) {
            if (write >= span_threshold && count - write < count / 8 && write <= INT32_MAX) {
                // Each merge removes one viable pair and adds at most two.
                return merge_spans(ids, int32_t(write), lookup, std::min(write, viable + (count - write)));
            }
        }
        count = write;
    }
    return count;
}

template<class Lookup>
size_t merge(int32_t* ids, size_t count, Lookup lookup) {
    if (count >= span_threshold) return merge_rounds<true>(ids, count, lookup);
    return merge_rounds<false>(ids, count, lookup);
}

template<class Lookup>
void encode_chunk(std::string_view chunk, std::vector<int32_t>& out,
                  const int32_t (&byte_ids)[256], const std::string (&pieces)[256],
                  const Vocabulary& vocabulary, Lookup lookup) {
    if (chunk.empty()) return;
    if (chunk.size() == 1) {
        out.push_back(byte_ids[static_cast<unsigned char>(chunk[0])]);
        return;
    }
    // A whole piece in the vocabulary takes precedence over all merges.
    // Release long mapped pieces before allocating the merge heap.
    {
        std::string mapped;
        mapped.reserve(chunk.size());
        for (unsigned char b : chunk) {
            if (b >= '!' && b <= '~') mapped += static_cast<char>(b);
            else mapped += pieces[b];
        }
        if (auto it = vocabulary.find(mapped); it != vocabulary.end()) {
            out.push_back(it->second);
            return;
        }
    }
    // Use the caller's output tail for scratch, avoiding a per-word allocation.
    const size_t start = out.size();
    out.resize(start + chunk.size());
    int32_t* ids = out.data() + start;
    for (size_t i = 0; i < chunk.size(); ++i)
        ids[i] = byte_ids[static_cast<unsigned char>(chunk[i])];
    out.resize(start + merge(ids, chunk.size(), lookup));
}

}  // namespace engines::bpe
