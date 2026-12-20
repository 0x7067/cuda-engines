// Use the header produced by prefix.patch. The scheduler only checkpoints
// prompts of at least 2,176 tokens and releases both cuts on cancellation/resize.
#include "resident_input.hpp"
#include <cassert>

int main() {
    constexpr int window = 2048;
    resident::Prefix cache;
    std::vector<int> ids(65537, 28);
    assert(cache.start(ids, window) == 0);
    assert(cache.start(ids, window) == 65536);
    ids.back() = 42;
    assert(cache.start(ids, window) == 65536);
    ids[65535] = 49;
    assert(cache.start(ids, window) == 63488);
    ids[63487] = 72;
    assert(cache.start(ids, window) == 0);
    ids.resize(65665, 29);
    assert(cache.start(ids, window) == 63488);
    assert(cache.start(ids, window) == 65664);
    ids.resize(65537);
    assert(cache.start(ids, window) == 0);
    cache = {};
    assert(cache.start(ids, window) == 0);

    // Every skipped block must be non-final, contain 128 rows in both
    // requests, and have the same DFlash write decision on both schedules.
    for (int n : {2176, 2177, 4096, 8193, 65537, 65663, 65664, 65665, 1048048}) {
        for (int delta : {-128, -1, 0, 1, 128, 256}) {
            if (n + delta < window+128) continue;
            ids.resize(n, 19);
            cache = {};
            cache.start(ids, window);
            ids.resize(n + delta, 19);
            const int hit = cache.start(ids, window);
            assert(hit % 128 == 0 && hit < std::min(n, n + delta));
            assert(delta != 0 || n - hit <= 128);
            for (int end = 128; end <= hit; end += 128)
                assert((end > n - window) == (end > n + delta - window));
        }
    }
}
