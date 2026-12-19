#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <vector>

inline bool glimmer_mask_enabled() {
    static const bool enabled = std::getenv("GLIMMER_MASK") != nullptr;
    return enabled;
}

// Invariant: prefix[p] is a live cell of this sequence at position p.
// Even a duplicate or a gap cannot pass the size check unless the prefix
// accounts for every live cell. Fall back to the full tree in other cases.
struct glimmer_cell_order {
    std::vector<int32_t> prefix;

    void erase(size_t pos) {
        if (pos < prefix.size()) {
            prefix.resize(pos);
        }
    }

    void insert(size_t pos, int32_t cell) {
        if (pos == prefix.size()) {
            prefix.push_back(cell);
        } else {
            erase(pos);
        }
    }

    bool write(size_t live, int32_t min_pos, int32_t * out, size_t n) const {
        if (prefix.size() != live) return false;
        const size_t begin = std::min(live, size_t(std::max(min_pos, 0)));
        if (live - begin > n) return false;
        const auto tail = std::copy(prefix.begin() + begin, prefix.end(), out);
        std::fill(tail, out + n, -1);
        return true;
    }
};

// get_seq_cells sorts each single-sequence slice by (position, cell)
// and appends -1 padding. A causal query sees one interval of that list.
template<typename T, typename Position>
inline void glimmer_causal_mask(const int32_t * rows, int64_t n, int32_t query, int32_t window,
                                Position position, T * dst, T keep, T drop) {
    const auto hi = std::partition_point(rows, rows + n, [&](int32_t cell) {
        return cell >= 0 && position(cell) <= query;
    });
    const auto lo = window ? std::partition_point(rows, hi, [&](int32_t cell) {
        return position(cell) <= query - window;
    }) : rows;
    std::fill(dst, dst + (lo - rows), drop);
    std::fill(dst + (lo - rows), dst + (hi - rows), keep);
    std::fill(dst + (hi - rows), dst + n, drop);
}
