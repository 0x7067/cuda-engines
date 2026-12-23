// Compile once per engine with -DENGINE=<namespace> and its vision.o.
// No model file, GPU work, or external image libraries are required.
#include "vision.hpp"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <thread>

namespace {
using Bytes = std::vector<uint8_t>;
using BF = __nv_bfloat16;

void check(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}

// 9x9 gray+alpha and RGBA PNGs. The constant color is 17 or (17,158,251).
// Opacity cycles through 0,127,255 across each row and crosses both checker edges.
const Bytes gray_alpha = {
    137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0,
    0, 9, 0, 0, 0, 9, 8, 4, 0, 0, 0, 74, 152, 206, 155, 0, 0, 0,
    20, 73, 68, 65, 84, 120, 156, 99, 16, 100, 16, 172, 23, 252, 143, 76, 50, 12,
    82, 33, 0, 250, 219, 45, 172, 31, 165, 8, 230, 0, 0, 0, 0, 73, 69, 78,
    68, 174, 66, 96, 130,
};
const Bytes rgba = {
    137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0,
    0, 9, 0, 0, 0, 9, 8, 6, 0, 0, 0, 224, 145, 6, 16, 0, 0, 0,
    26, 73, 68, 65, 84, 120, 156, 99, 16, 156, 247, 155, 1, 136, 235, 129, 248, 63,
    46, 54, 195, 168, 34, 162, 20, 1, 0, 55, 198, 175, 21, 24, 37, 227, 230, 0,
    0, 0, 0, 73, 69, 78, 68, 174, 66, 96, 130,
};

struct Input {
    int w, h, channels;
    Bytes data;
    int pixel(int x, int y, int c, bool composite = false) const {
        if (channels == 1 || channels == 3) {
            const auto* src = data.data() + data.size() - w * h * channels;
            return src[(y * w + x) * channels + (channels == 1 ? 0 : c)];
        }
        constexpr int color[]{17, 158, 251}, alpha[]{0, 127, 255};
        int v = channels == 2 ? 17 : color[c];
        if (!composite) return v;
        int a = alpha[x % 3], bg = ((x / 8 + y / 8) % 2 == 0) ? 204 : 153;
        return (v * a + bg * (255 - a) + 127) / 255;
    }
};

Input pnm(int w, int h, int channels = 3) {
    std::string header = (channels == 3 ? "P6\n" : "P5\n") + std::to_string(w) + " " + std::to_string(h) + "\n255\n";
    Bytes data(header.begin(), header.end());
    for (int i = 0; i < w * h * channels; ++i) data.push_back(uint8_t(31 * i + i / 257));
    return {w, h, channels, std::move(data)};
}

// Original scalar resize, with normalization after rounding and a single
// uninterrupted hash pass over both copies of every channel.
template<class Image>
void qwen_reference(const Input& src, int rows, int cols, const Image& out) {
    check(out.rows == rows && out.cols == cols, "Qwen grid");
    int height = rows * 32, width = cols * 32;
    std::vector<BF> ref(size_t(width) * height * 6);
    for (int y = 0; y < height; ++y) {
        float sy = std::clamp(float((y + 0.5) * src.h / height - 0.5), 0.f, float(src.h - 1));
        int y0 = int(sy), y1 = std::min(y0 + 1, src.h - 1);
        for (int x = 0; x < width; ++x) {
            float sx = std::clamp(float((x + 0.5) * src.w / width - 0.5), 0.f, float(src.w - 1));
            int x0 = int(sx), x1 = std::min(x0 + 1, src.w - 1);
            int p = (y / 32 * cols + x / 32) * 4 + (y / 16 % 2) * 2 + x / 16 % 2;
            for (int c = 0; c < 3; ++c) {
                auto sample = [&](int yy, int xx) { return float(src.pixel(xx, yy, c)); };
                float a = std::lerp(sample(y0, x0), sample(y0, x1), sx - x0);
                float b = std::lerp(sample(y1, x0), sample(y1, x1), sx - x0);
                float pixel = std::round(std::lerp(a, b, sy - y0));
                size_t i = size_t(p) * 1536 + c * 512 + y % 16 * 16 + x % 16;
                ref[i] = ref[i + 256] = __float2bfloat16(pixel / 127.5f - 1);
            }
        }
    }
    check(out.patches.size() == ref.size() && !std::memcmp(out.patches.data(), ref.data(), ref.size() * 2),
          "Qwen patch bytes");
    uint64_t hash = 14695981039346656037ULL;
    auto mix = [&](const void* ptr, size_t n) {
        auto p = static_cast<const uint8_t*>(ptr);
        for (size_t i = 0; i < n; ++i) hash = (hash ^ p[i]) * 1099511628211ULL;
    };
    mix(&rows, sizeof(rows));
    mix(&cols, sizeof(cols));
    mix(ref.data(), ref.size() * 2);
    check(out.content_hash == hash, "Qwen content hash");
}

template<class Image>
void inkling_reference(const Input& src, const Image& out) {
    const int rows = (src.h + 39) / 40, cols = (src.w + 39) / 40;
    const int patches = rows * cols * 4;
    check(out.rows == rows && out.cols == cols && out.patches_bf16.size() == size_t(patches) * 1200,
          "Inkling grid");
    check(out.rope_cos.size() == size_t(patches + 1) * 64 && out.rope_sin.size() == out.rope_cos.size(),
          "Inkling position table sizes");
    float inv[16];
    for (int k = 0; k < 16; ++k) inv[k] = 1.0f / std::pow(10000.f, 2.f * k / 32.f);
    for (int p = 0; p < patches; ++p) {
        int r = p / 4 / cols * 2 + p / 2 % 2;
        int c = p / 4 % cols * 2 + p % 2;
        for (int i = 0; i < 1200; ++i) {
            int x = c * 20 + i / 3 % 20, y = r * 20 + i / 60;
            int v = x < src.w && y < src.h ? src.pixel(x, y, i % 3, true) : -1;
            BF ref = __float2bfloat16_rn(v * (2.0f / 255.0f) - 1.0f);
            check(!std::memcmp(&ref, &out.patches_bf16[p * 1200 + i], 2), "Inkling patch bytes");
        }
        for (int i = 0; i < 64; ++i) {
            float t = float((i < 32 ? c : r) + 1) * inv[i % 32 / 2];
            size_t j = size_t(p + 1) * 64 + i;
            check(out.rope_cos[j] == std::cos(t) && out.rope_sin[j] == std::sin(t), "Inkling axial RoPE");
        }
    }
}

template<class Image>
void test() {
    constexpr bool qwen = requires(Image img) { img.patches; };
    auto decode = [](const uint8_t* data, size_t n, Image& out, std::string& err, int budget) {
        if constexpr (qwen) return decode_and_preprocess_image_bytes(data, n, out, err, budget);
        else return decode_and_preprocess_image_bytes(data, n, out, err);
    };
    auto compare = [&](const Input& src, int rows, int cols, int budget = 1048576) {
        Image out;
        std::string err;
        check(decode(src.data.data(), src.data.size(), out, err, budget), "valid image rejected");
        if constexpr (qwen) qwen_reference(src, rows, cols, out);
        else inkling_reference(src, out);
    };
    compare(pnm(1, 1), 8, 8);
    compare(pnm(17, 17, 1), 8, 8);
    compare({9, 9, 2, gray_alpha}, 8, 8);
    compare({9, 9, 4, rgba}, 8, 8);
    compare(pnm(1, 200), 64, 1, 65536);
    compare(pnm(256, 256), 8, 8);
    compare(pnm(1080, 1920), 42, 24);
    const Input shared = pnm(641, 639);
    std::atomic<bool> ok{true};
    {
        std::jthread workers[3];
        for (auto& worker : workers) worker = std::jthread([&] {
            try { compare(shared, 20, 20); }
            catch (...) { ok = false; }
        });
    }
    check(ok, "concurrent preprocess mismatch");
    auto reject = [&](const uint8_t* data, size_t n, int budget = 1048576) {
        Image out;
        out.rows = 71;
        std::string err;
        check(!decode(data, n, out, err, budget) && !err.empty() && out.rows == 71, "malformed image");
    };
    reject(nullptr, 0);
    reject(rgba.data(), 42);
    reject(shared.data.data(), shared.data.size() - 1);
    reject(shared.data.data(), size_t(INT_MAX) + 1);
    if constexpr (qwen) {
        reject(shared.data.data(), shared.data.size(), 65535);
        const auto wide = pnm(201, 1);
        reject(wide.data.data(), wide.data.size());
    }
}
} // namespace

int main() try {
    test<ENGINE::PreprocessedImage>();
    std::puts("PASS vision preprocessing matches scalar reference");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL vision preprocessing: %s\n", e.what());
    return 1;
}
