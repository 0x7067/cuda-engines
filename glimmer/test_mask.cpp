#include "mask.h"

#include <array>
#include <cassert>
#include <numeric>
#include <random>
#include <set>

// Physical cells need not be monotone, even when positions are.
static void compare(const std::vector<int32_t> & pos, const std::vector<int32_t> & rows,
                    int32_t query, int32_t window) {
    constexpr uint16_t keep = 0, drop = 0xfc00;
    std::vector<uint16_t> got(rows.size(), 123);
    glimmer_causal_mask(rows.data(), rows.size(), query, window,
            [&](int32_t cell) { return pos.at(cell); }, got.data(), keep, drop);
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto j = rows[i];
        const bool visible = j >= 0 && pos[j] <= query && (!window || query - pos[j] < window);
        assert(got[i] == (visible ? keep : drop));
    }
}

int main() {
    std::mt19937 rng(971);
    for (const int count : {0, 1, 3, 7, 255, 256, 257, 2048, 2049, 260000}) {
        std::vector<int32_t> positions(count), rows(count);
        std::iota(rows.begin(), rows.end(), 0);
        std::shuffle(rows.begin(), rows.end(), rng);
        // Repeated positions with gaps, then padded negative rows.
        for (int i = 0; i < count; ++i) positions[rows[i]] = 5*(i/3);
        rows.resize(count + 21, -1);
        for (const int window : {0, 1, 2, 2048}) {
            for (const int query : {0, 1, 2047, 2048, count/2, count, 1000000}) {
                compare(positions, rows, query, window);
            }
        }
    }

    glimmer_cell_order order;
    std::set<std::pair<int32_t, int32_t>> live;
    std::array<int32_t, 900> got;
    for (int i = 0; i < 20000; ++i) {
        if (live.size() >= 650 || i % 409 == 0) {
            live.clear();
            order.prefix.clear();
        }
        if (!live.empty() && rng() % 4 == 0) {
            const auto it = rng() % 11 ? std::prev(live.end()) : live.begin();
            order.erase(it->first);
            live.erase(it);
        } else {
            const int32_t p = rng() % 31 ? live.size() : rng() % 510;
            order.insert(p, i);
            live.emplace(p, i);
        }
        for (const int pm : {-1, 0, 7, 16, 300, 1200}) {
            if (!order.write(live.size(), pm, got.data(), got.size())) continue;
            size_t k = 0;
            for (const auto & [p, cell] : live) if (p >= pm) assert(got[k++] == cell);
            for (; k < got.size(); ++k) assert(got[k] == -1);
        }
        assert(order.prefix.size() <= live.size());
        for (size_t p = 0; p < order.prefix.size(); ++p) {
            assert(live.contains({int(p), order.prefix[p]}));
        }
    }
}
