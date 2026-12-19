#include "greedy.h"

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <random>
#include <vector>

int main() {
#if defined(__x86_64__) && defined(__GNUC__)
    if (!__builtin_cpu_supports("avx2")) {
        puts("Skipping AVX2 greedy checks on this CPU");
        return 0;
    }
    assert(glimmer_unique_max(nullptr, 32) == -1);
    std::mt19937 rng(42);
    for (int n : {32, 64, 128, 4096, 202048}) {
        std::vector<float> data(n+1);
        float * p = data.data()+1; // loads need not be aligned
        assert(glimmer_unique_max(p, n-1) == -1);
        for (int rep = 0; rep < 80; ++rep) {
            std::generate_n(p, n, [&] { return float(int(rng())); });
            const int i = rng() % n;
            switch (rep % 10) {
                case 1: p[i] = INFINITY; break;
                case 2: p[i] = -INFINITY; break;
                case 3: p[i] = NAN; break;
                case 4: p[0] = p[n-1] = 1e20f; break;
                case 5: std::fill_n(p, n, -0.f); p[i] = 0.f; break;
                case 6: p[i] = 1e20f; break;
                case 7: p[0] = p[1] = 1e20f; p[n-1] = 2e20f; break;
                case 8: for (int j = 0; j < n; ++j) p[j] = float(j); break;
                case 9: std::fill_n(p, n, -1.f); p[n/2] = 0.f; break;
            }
            const bool finite = std::all_of(p, p+n, [](float x) { return std::isfinite(x); });
            const auto * best = std::max_element(p, p+n);
            const int expected = finite && std::count(p, p+n, *best) == 1 ? int(best-p) : -1;
            assert(glimmer_unique_max(p, n) == expected);
        }
    }
#endif
}
