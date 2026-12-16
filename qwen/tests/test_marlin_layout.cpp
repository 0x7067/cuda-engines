// Compare the production packers with addresses evaluated by Lean.
#include "weights.hpp"

#include <array>
#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <vector>

int main() try {
    constexpr int N = 32, K = 256, count = N * K, groups = K / 128;
    std::array<int, count> slot4, slot8;
    std::array<int, N * groups> scale;
    auto address = [](int limit) {
        int i;
        if (!(std::cin >> i) || i < 0 || i >= limit)
            throw std::runtime_error("missing or invalid Lean address");
        return i;
    };
    for (int r = 0; r < N; ++r) {
        for (int k = 0; k < K; ++k) {
            slot4[r*K+k] = address(count);
            slot8[r*K+k] = address(count);
        }
        for (int g = 0; g < groups; ++g)
            scale[r*groups+g] = address(N * groups);
    }
    if (!(std::cin >> std::ws).eof()) throw std::runtime_error("extra Lean addresses");

    // Together the four nibbles distinguish all source positions. Vary
    // bytes as well to test both signs in the W8 offset-binary conversion.
    for (int shift : {0, 4, 8, 12}) {
        std::vector<uint8_t> w4(count/2, 0), w8(count);
        for (int i = 0; i < count; ++i) {
            w4[i/2] |= ((i >> shift) & 15) << (4 * (i % 2));
            w8[i] = (i >> shift) ^ (shift * 37);
        }
        auto a = qwen::repack_w4_to_marlin(w4.data(), N, K);
        auto b = qwen::repack_w8_to_marlin(w8.data(), N, K);
        if (a.size() != w4.size() || b.size() != w8.size())
            throw std::runtime_error("wrong packed extent");
        for (int i = 0; i < count; ++i) {
            int p = slot4[i];
            if (((a[p/2] >> (4 * (p%2))) & 15) != ((i >> shift) & 15) ||
                b[slot8[i]] != (w8[i] ^ 0x80)) {
                std::fprintf(stderr, "Wrong Marlin coordinate n=%d k=%d shift=%d\n", i/K, i%K, shift);
                return 1;
            }
        }
    }
    std::vector<uint8_t> src(scale.size()*2);
    for (size_t i = 0; i < src.size(); ++i) src[i] = i;
    auto dst = qwen::repack_scales_to_marlin(src.data(), N, K);
    if (src.size() != dst.size()) throw std::runtime_error("wrong scale extent");
    for (size_t i = 0; i < src.size(); ++i)
        if (src[i] != dst[scale[i/2]*2 + i%2]) throw std::runtime_error("wrong scale address");
    std::puts("Marlin matches Lean for 8192 W4 codes, 8192 W8 codes and 64 scales");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
}
