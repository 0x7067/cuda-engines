#pragma once

#include <cuda_bf16.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <system_error>
#include <thread>
#include <type_traits>
#include <vector>

namespace cuda_engines::vision {

using BF = __nv_bfloat16;

// One team per process, including when several HTTP requests arrive together.
// Other callers keep working on their own image without waiting for the team.
inline std::atomic_flag helpers_busy = ATOMIC_FLAG_INIT;

// Each tile row occupies a disjoint contiguous slice. If a consumer is
// supplied, run it in row order on the caller while helpers pack later rows.
template<class Pack, class Consume = std::nullptr_t>
void pack_rows(int rows, size_t pixels, Pack pack, Consume consume = nullptr) {
    constexpr bool ordered = !std::is_same_v<Consume, std::nullptr_t>;
    auto serial = [&] {
        for (int r = 0; r < rows; ++r) {
            pack(r);
            if constexpr (ordered) consume(r);
        }
    };
    static const unsigned cpus = std::thread::hardware_concurrency();
    constexpr int max_helpers = 3;
    const int count = pixels < 192 * 1024 || cpus < 2 ? 0 :
        std::min({max_helpers, rows - 1, int(cpus) - 1, int(pixels / (128 * 1024))});
    if (count <= 0 || helpers_busy.test_and_set(std::memory_order_acquire)) return serial();
    struct Lease {
        ~Lease() { helpers_busy.clear(std::memory_order_release); }
    } lease;

    std::vector<std::atomic<int>> ready(ordered ? rows : 0);
    std::atomic<int> next{ordered ? 1 : 0};
    auto work = [&] {
        for (;;) {
            const int r = next.fetch_add(1, std::memory_order_relaxed);
            if (r >= rows) return;
            pack(r);
            if constexpr (ordered) {
                ready[r].store(1, std::memory_order_release);
                ready[r].notify_one();
            }
        }
    };
    // The helpers join before their captures or the lease go out of scope.
    std::jthread helpers[max_helpers];
    int launched = 0;
    try {
        for (; launched < count; ++launched) helpers[launched] = std::jthread(work);
    } catch (const std::system_error&) {
        // A partially launched team still drains the same queue.
        if (!launched) return serial();
    }
    if constexpr (ordered) {
        pack(0);
        consume(0);
        for (int r = 1; r < rows; ++r) {
            ready[r].wait(0, std::memory_order_acquire);
            consume(r);
        }
    } else {
        work();
    }
}

// Keep the double-precision center coordinate and cast before clamping.
// Rounding it earlier can flip a bilinear sample at a half-pixel tie.
struct Tap { int lo, hi; float t; };
inline Tap tap(int out, int src_size, int dst_size) {
    float s = std::clamp(float((out + 0.5) * src_size / dst_size - 0.5),
                         0.f, float(src_size - 1));
    int i = int(s);
    return {i, std::min(i + 1, src_size - 1), s - i};
}

inline uint64_t pack_qwen(const uint8_t* rgb, int w, int h, int nr, int nc, BF* patches) {
    constexpr int dim = 3 * 2 * 16 * 16;
    // The original resize rounds each channel to a byte before normalization.
    static const auto lut = [] {
        std::array<BF, 256> a;
        for (int i = 0; i != 256; ++i) a[i] = __float2bfloat16(float(i) / 127.5f - 1);
        return a;
    }();
    const int height = nr * 32, width = nc * 32;
    const bool identity = w == width && h == height;
    std::vector<Tap> xt;
    if (!identity) {
        xt.reserve(width);
        for (int x = 0; x < width; ++x) {
            auto t = tap(x, w, width);
            xt.push_back({3 * t.lo, 3 * t.hi, t.t});
        }
    }
    auto pack = [&](int br) {
        for (int y = br * 32; y < (br + 1) * 32; ++y) {
            const auto sy = identity ? Tap{y, y, 0} : tap(y, h, height);
            auto row0 = rgb + size_t(sy.lo) * w * 3;
            auto row1 = rgb + size_t(sy.hi) * w * 3;
            for (int x = 0; x < width; x += 16) {
                const int patch = (br * nc + x / 32) * 4 + (y / 16 % 2) * 2 + x / 16 % 2;
                BF* dst = patches + size_t(patch) * dim + (y % 16) * 16;
                if (identity) {
                    for (int j = 0; j < 16; ++j) {
                        for (int c = 0; c < 3; ++c) {
                            const BF z = lut[row0[(x + j) * 3 + c]];
                            dst[j + c * 512] = dst[j + c * 512 + 256] = z;
                        }
                    }
                } else {
                    for (int j = 0; j < 16; ++j) {
                        const auto sx = xt[x + j];
                        for (int c = 0; c < 3; ++c) {
                            float a = std::lerp(float(row0[sx.lo + c]), float(row0[sx.hi + c]), sx.t);
                            float b = std::lerp(float(row1[sx.lo + c]), float(row1[sx.hi + c]), sx.t);
                            const int p = int(std::round(std::lerp(a, b, sy.t)));
                            const BF z = lut[p];
                            dst[j + c * 512] = dst[j + c * 512 + 256] = z;
                        }
                    }
                }
            }
        }
    };
    // The prefix cache hashes the grid followed by every BF16 byte, in order.
    uint64_t hash = 14695981039346656037ULL;
    auto mix = [&](const void* buffer, size_t size) {
        auto p = static_cast<const uint8_t*>(buffer);
        for (size_t i = 0; i < size; ++i)
            hash = (hash ^ p[i]) * 1099511628211ULL;
    };
    mix(&nr, sizeof(nr));
    mix(&nc, sizeof(nc));
    const size_t stride = size_t(nc) * 4 * dim;
    pack_rows(nr, size_t(width) * height, pack, [&](int r) {
        mix(patches + r * stride, stride * sizeof(BF));
    });
    return hash;
}

inline void pack_inkling(const uint8_t* raw, int comp, int w, int h, int nr, int nc, BF* patches) {
    // Inkling multiplies by the reciprocal and has a distinct padding value.
    constexpr float scale = 2.0f / 255.0f;
    static const auto lut = [] {
        std::array<BF, 256> a;
        for (int i = 0; i < 256; ++i) a[i] = __float2bfloat16_rn(i * scale - 1.0f);
        return a;
    }();
    const BF pad = __float2bfloat16_rn(-1.0f * scale - 1.0f);
    auto pack = [&](int br) {
        for (int bc = 0; bc < nc; ++bc) {
            for (int part = 0; part < 4; ++part) {
                int x = bc * 40 + part % 2 * 20;
                size_t index = (size_t(br) * nc + bc) * 4 + part;
                BF* dst = patches + index * (20 * 20 * 3);
                for (int j = 0; j < 20; ++j, dst += 60) {
                    int y = br * 40 + part / 2 * 20 + j;
                    int valid = y < h ? std::clamp(w - x, 0, 20) : 0;
                    if (valid) {
                        auto src = raw + (size_t(y) * w + x) * comp;
                        if (comp == 3) {
                            for (int i = 0; i < 3 * valid; ++i) dst[i] = lut[src[i]];
                        } else if (comp == 1) {
                            for (int i = 0; i < valid; ++i)
                                dst[3 * i] = dst[3 * i + 1] = dst[3 * i + 2] = lut[src[i]];
                        } else {
                            // Gray+alpha and RGBA composite over the same 8x8 checkerboard.
                            for (int i = 0; i < valid; ++i, src += comp) {
                                const int a = src[comp - 1];
                                const int bg = ((y / 8 + (x + i) / 8) & 1) ? 153 : 204;
                                for (int c = 0; c < 3; ++c) {
                                    int v = src[comp == 4 ? c : 0];
                                    dst[3 * i + c] = lut[(v * a + bg * (255 - a) + 127) / 255];
                                }
                            }
                        }
                    }
                    std::fill(dst + valid * 3, dst + 60, pad);
                }
            }
        }
    };
    pack_rows(nr, size_t(w) * h, pack);
}

} // namespace cuda_engines::vision
