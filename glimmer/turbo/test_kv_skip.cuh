// Exercise the actual sequence membership encoder, including shared cells.
#include "llama-kv-cells.h"

static bool member(Layout layout, int i, int n) {
    switch (layout) {
        case Layout::dense:   return true;
        case Layout::striped: return i/4096%4 == 0;
        case Layout::suffix:  return i >= n - 577;
        case Layout::mixed:   return i%256 == 63 || i%256 == 129;
        case Layout::empty:   return false;
        case Layout::split:   return i%(5*64) == 63;
    }
    std::abort();
}

static void positions(int * plain, int * compact, int n, Layout layout) {
    llama_kv_cells cells;
    cells.resize(n);
    for (int i = 0; i < n; ++i) {
        cells.pos_set(i, i);
        cells.seq_add(i, 1);
        if (member(layout, i, n)) cells.seq_add(i, 0);
    }
    cells.get_seq_pos(0, plain, n);
    cells.get_seq_pos(0, compact, n, true);

    // Independently derive the expected target by a forward search over
    // ordinary positions. Partial final blocks must remain untagged.
    int target = 0;
    for (int i = 0; i < n; ++i) {
        const int expected = member(layout, i, n) ? i : -1;
        assert(plain[i] == expected);
        if (i%64 == 0 && i + 64 <= n) {
            target = std::max(i, target);
            while (target < n && plain[target] == -1) ++target;
            if (target >= i + 64) {
                assert(compact[i] == ~(target/64));
                continue;
            }
        }
        assert(compact[i] == expected);
    }
}

static void check_tails() {
    for (int n : {0, 1, 63, 64, 65, 127, 128, 129, 130, 257, 513}) {
        for (auto layout : {Layout::dense, Layout::mixed, Layout::empty}) {
            std::vector<int> plain(n + 1, 42), compact(n + 1, 42);
            positions(plain.data(), compact.data(), n, layout);
            assert(plain.back() == 42 && compact.back() == 42);
        }
    }
}
