#include "weights.hpp"

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <thread>

namespace qwen {

// ============================================================================
// CPU Marlin Weight & Scale Repackers (multithreaded over 16-row n_tiles)
// ============================================================================
namespace {

template <typename Fn>
void parallel_n_tiles(int n_tiles, Fn&& fn) {
    unsigned hw = std::thread::hardware_concurrency();
    int nth = hw ? static_cast<int>(std::min<unsigned>(hw, static_cast<unsigned>(n_tiles))) : 8;
    if (nth <= 1 || n_tiles < 16) {
        fn(0, n_tiles);
        return;
    }
    std::vector<std::thread> threads;
    threads.reserve(nth);
    for (int t = 0; t < nth; ++t) {
        int b = (n_tiles * t) / nth;
        int e = (n_tiles * (t + 1)) / nth;
        threads.emplace_back([&, b, e]() { fn(b, e); });
    }
    for (auto& th : threads) th.join();
}

inline uint32_t pack_w4_32k_lane(const uint32_t* src_row_k0, int t) {
    uint32_t w0 = src_row_k0[0];
    uint32_t w1 = src_row_k0[1];
    uint32_t w2 = src_row_k0[2];
    uint32_t w3 = src_row_k0[3];
    uint32_t s = static_cast<uint32_t>(t * 8);
    uint32_t s4 = s + 4;
    return ((w0 >> s) & 0xFu) |
           (((w1 >> s) & 0xFu) << 4) |
           (((w2 >> s) & 0xFu) << 8) |
           (((w3 >> s) & 0xFu) << 12) |
           (((w0 >> s4) & 0xFu) << 16) |
           (((w1 >> s4) & 0xFu) << 20) |
           (((w2 >> s4) & 0xFu) << 24) |
           (((w3 >> s4) & 0xFu) << 28);
}

inline uint32_t pack_w8_16k_lane(const uint8_t* src_row_k0, int t) {
    uint32_t b0 = src_row_k0[2 * t] ^ 0x80u;
    uint32_t b1 = src_row_k0[2 * t + 1] ^ 0x80u;
    uint32_t b2 = src_row_k0[2 * t + 8] ^ 0x80u;
    uint32_t b3 = src_row_k0[2 * t + 9] ^ 0x80u;
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

}  // namespace

std::vector<uint8_t> repack_w4_to_marlin(const uint8_t* src_bytes, int N, int K) {
    if (N % 16 != 0 || K % 128 != 0) throw std::runtime_error("Invalid W4 Marlin shape");
    std::vector<uint8_t> out(static_cast<size_t>(N) * (K / 2));
    const uint32_t* src_w = reinterpret_cast<const uint32_t*>(src_bytes);
    uint32_t* dst_w = reinterpret_cast<uint32_t*>(out.data());
    const int n_tiles = N / 16;
    const int k_stages = K / 64;
    const int k_words = K / 8;

    parallel_n_tiles(n_tiles, [&](int tb, int te) {
        for (int nt = tb; nt < te; ++nt) {
            int n_base = nt * 16;
            for (int ks = 0; ks < k_stages; ++ks) {
                int w0_off = (ks * 64) >> 3;
                int w1_off = (ks * 64 + 32) >> 3;
                size_t tile_idx = (static_cast<size_t>(nt) * k_stages + ks) * 32;
                for (int lane = 0; lane < 32; ++lane) {
                    int gid = lane >> 2;
                    int t = lane & 3;
                    int n0 = n_base + gid;
                    int n1 = n0 + 8;
                    const uint32_t* r0 = src_w + static_cast<size_t>(n0) * k_words;
                    const uint32_t* r1 = src_w + static_cast<size_t>(n1) * k_words;
                    size_t dst_idx = (tile_idx + lane) * 4;
                    dst_w[dst_idx + 0] = pack_w4_32k_lane(r0 + w0_off, t);
                    dst_w[dst_idx + 1] = pack_w4_32k_lane(r0 + w1_off, t);
                    dst_w[dst_idx + 2] = pack_w4_32k_lane(r1 + w0_off, t);
                    dst_w[dst_idx + 3] = pack_w4_32k_lane(r1 + w1_off, t);
                }
            }
        }
    });
    return out;
}

std::vector<uint8_t> repack_w8_to_marlin(const uint8_t* src_bytes, int N, int K) {
    if (N % 16 != 0 || K % 128 != 0) throw std::runtime_error("Invalid W8 Marlin shape");
    std::vector<uint8_t> out(static_cast<size_t>(N) * K);
    uint32_t* dst_w = reinterpret_cast<uint32_t*>(out.data());
    const int n_tiles = N / 16;
    const int k_stages = K / 64;

    parallel_n_tiles(n_tiles, [&](int tb, int te) {
        for (int nt = tb; nt < te; ++nt) {
            int n_base = nt * 16;
            for (int ks = 0; ks < k_stages; ++ks) {
                int k0 = ks * 64;
                size_t stage_u4 = (static_cast<size_t>(nt) * k_stages + ks) * 64;
                for (int lane = 0; lane < 32; ++lane) {
                    int gid = lane >> 2;
                    int t = lane & 3;
                    const uint8_t* r0 = src_bytes + static_cast<size_t>(n_base + gid) * K + k0;
                    const uint8_t* r1 = src_bytes + static_cast<size_t>(n_base + gid + 8) * K + k0;
                    size_t d0 = (stage_u4 + lane) * 4;
                    size_t d1 = (stage_u4 + 32 + lane) * 4;
                    dst_w[d0 + 0] = pack_w8_16k_lane(r0 + 0, t);
                    dst_w[d0 + 1] = pack_w8_16k_lane(r0 + 16, t);
                    dst_w[d0 + 2] = pack_w8_16k_lane(r0 + 32, t);
                    dst_w[d0 + 3] = pack_w8_16k_lane(r0 + 48, t);
                    dst_w[d1 + 0] = pack_w8_16k_lane(r1 + 0, t);
                    dst_w[d1 + 1] = pack_w8_16k_lane(r1 + 16, t);
                    dst_w[d1 + 2] = pack_w8_16k_lane(r1 + 32, t);
                    dst_w[d1 + 3] = pack_w8_16k_lane(r1 + 48, t);
                }
            }
        }
    });
    return out;
}

std::vector<uint8_t> repack_scales_to_marlin(const uint8_t* src_bytes, int N, int K) {
    if (N % 16 != 0 || K % 128 != 0) throw std::runtime_error("Invalid scale Marlin shape");
    const int n_tiles = N / 16;
    const int n_groups = K / 128;
    std::vector<uint8_t> out(static_cast<size_t>(N) * n_groups * 2);
    const uint16_t* src_s = reinterpret_cast<const uint16_t*>(src_bytes);
    uint16_t* dst_s = reinterpret_cast<uint16_t*>(out.data());
    for (int nt = 0; nt < n_tiles; ++nt) {
        for (int g = 0; g < n_groups; ++g) {
            for (int r = 0; r < 16; ++r) {
                dst_s[(static_cast<size_t>(nt) * n_groups + g) * 16 + r] =
                    src_s[(static_cast<size_t>(nt) * 16 + r) * n_groups + g];
            }
        }
    }
    return out;
}

}  // namespace qwen
