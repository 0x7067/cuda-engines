#include "vision.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>

int main(int argc, char** argv) {
    const char* path = argc > 1 ? argv[1] : nullptr;
    {
        qwen4::PreprocessedImage from_url, screenshot;
        std::string err;
        // One black pixel, encoded as P6.
        if (!qwen4::decode_and_preprocess_image_url(
                "data:image/x-portable-pixmap;base64,UDYKMSAxCjI1NQoAAAA=", from_url, err) ||
            from_url.num_tokens() != 64)
            return 1;
        if (qwen4::decode_and_preprocess_image_url("file:///local/image", from_url, err)) return 1;
        std::string source = "P6\n1080 1920\n255\n";
        source.resize(source.size() + 1080 * 1920 * 3, 0);
        if (!qwen4::decode_and_preprocess_image_bytes(reinterpret_cast<const uint8_t*>(source.data()),
                                                     source.size(), screenshot, err))
            return 1;
        if (screenshot.rows != 42 || screenshot.cols != 24) return 1;
        std::printf("PASS image data URL and 1080x1920 smart resize (%d image tokens)\n",
                    screenshot.num_tokens());
    }
    // P6 RGB gradient. The two temporal samples in every 16x16 patch must agree.
    std::string header = "P6\n256 256\n255\n";
    std::vector<uint8_t> ppm(header.begin(), header.end());
    for (int y = 0; y < 256; ++y)
        for (int x = 0; x < 256; ++x) {
            ppm.push_back(x);
            ppm.push_back(y);
            ppm.push_back(((x / 16 + y / 16) % 2) * 255);
        }
    qwen4::PreprocessedImage img;
    std::string err;
    if (!qwen4::decode_and_preprocess_image_bytes(ppm.data(), ppm.size(), img, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    if (img.rows != 8 || img.cols != 8 || img.num_tokens() != 64) return 1;
    for (int p = 0; p < 256; ++p) {
        int top = (p / 32 * 2 + p % 4 / 2) * 16, left = (p / 4 % 8 * 2 + p % 2) * 16;
        for (int i = 0; i < 1536; ++i) {
            int x = left + i % 16, y = top + i % 256 / 16;
            int val = i / 512 == 0 ? x : i / 512 == 1 ? y : ((x / 16 + y / 16) % 2) * 255;
            if (img.patches[p * 1536 + i] != __float2bfloat16(val / 127.5f - 1)) return 1;
        }
    }
    // Non-square grids exercise distinct row/column coordinates and decode delta.
    using V = qwen4::VisionConfig;
    std::vector<int32_t> prompt = {9, V::START, V::PAD, V::PAD, V::PAD, V::PAD, V::PAD, V::PAD, V::END, 10};
    std::vector<qwen4::PreprocessedImage> inputs(1);
    inputs[0].rows = 2;
    inputs[0].cols = 3;
    inputs[0].content_hash = img.content_hash;
    qwen4::ImageTokenLayout first, repeat, different;
    std::unordered_map<uint64_t, int32_t> ids;
    first.layout(prompt.data(), prompt.size(), 0, 2, &inputs, ids);
    const int3 expected[] = {{0, 0, 0}, {1, 1, 1}, {2, 2, 2}, {2, 2, 3}, {2, 2, 4}, {2, 3, 2},
                             {2, 3, 3}, {2, 3, 4}, {5, 5, 5}, {6, 6, 6}, {7, 7, 7}, {8, 8, 8}};
    if (first.next_position != 7 || first.positions.size() != 12) return 1;
    for (int i = 0; i < 12; ++i) {
        int3 p = first.positions[i], e = expected[i];
        if (p.x != e.x || p.y != e.y || p.z != e.z) return 1;
    }
    prompt.push_back(11);
    repeat.layout(prompt.data(), prompt.size(), 0, 0, &inputs, ids);
    if (!std::equal(first.keys.begin(), first.keys.end(), repeat.keys.begin())) return 1;
    inputs[0].content_hash ^= 1ULL << 63;
    different.layout(prompt.data(), prompt.size(), 0, 0, &inputs, ids);
    auto mismatch = std::mismatch(first.keys.begin(), first.keys.end(), different.keys.begin());
    if (mismatch.first != first.keys.begin() + 2 || first.keys[2] >= 0) return 1;
    std::puts("PASS image grid positions, decode delta and 64-bit image prefix keys");
    if (!path) {
        return 0;
    }

    qwen4::VisionEncoder encoder;
    if (!encoder.load_vbin(path)) {
        std::fprintf(stderr, "Failed to load %s\n", path);
        return 1;
    }
    std::vector<__nv_bfloat16> result(64 * 2048);
    __nv_bfloat16* out;
    if (cudaMalloc(&out, result.size() * 2) != cudaSuccess) return 1;
    cudaMemset(out, 0xff, result.size() * 2);
    auto start = std::chrono::steady_clock::now();
    bool ok = encoder.encode_image(img, out, nullptr);
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    if (!ok || cudaMemcpy(result.data(), out, result.size() * 2, cudaMemcpyDeviceToHost) != cudaSuccess)
        return 1;
    std::vector<__nv_bfloat16> streamed(result.size());
    if (!encoder.load_vbin(path, true) ||
        cudaMemset(out, 0xff, result.size() * 2) != cudaSuccess ||
        !encoder.encode_image(img, out, nullptr) ||
        cudaMemcpy(streamed.data(), out, streamed.size() * 2, cudaMemcpyDeviceToHost) != cudaSuccess ||
        std::memcmp(result.data(), streamed.data(), result.size() * 2)) return 1;
    std::puts("PASS streamed BF16 vision matches resident encoder bit for bit");
    cudaFree(out);
    float lo = INFINITY, hi = -INFINITY;
    double sum = 0, squares = 0;
    for (float v : result) {
        if (!std::isfinite(v)) return 1;
        lo = std::min(lo, v);
        hi = std::max(hi, v);
        sum += v;
        squares += v * v;
    }
    double mean = sum / result.size(), stddev = std::sqrt(squares / result.size() - mean * mean);
    std::printf("shape=[64,2048] min=%g max=%g mean=%g std=%g encode=%.1f ms\n", lo, hi, mean, stddev, ms);
    if (argc > 2) {
        std::vector<__nv_bfloat16> ref(result.size());
        std::ifstream f(argv[2], std::ios::binary);
        if (!f.read(reinterpret_cast<char*>(ref.data()), ref.size() * 2) || f.peek() != EOF) return 1;
        double min_cos = 1, sq_error = 0;
        for (int row = 0; row < 64; ++row) {
            double xx = 0, yy = 0, xy = 0;
            for (int d = 0; d < 2048; ++d) {
                double x = float(result[row * 2048 + d]), y = float(ref[row * 2048 + d]);
                xx += x * x;
                yy += y * y;
                xy += x * y;
                sq_error += (x - y) * (x - y);
            }
            if (!(xy > 0)) return 1;
            min_cos = std::min(min_cos, xy / std::sqrt(xx * yy));
        }
        std::printf("reference min row cosine=%.7f RMSE=%.7f\n", min_cos, std::sqrt(sq_error / result.size()));
        if (min_cos < 0.995) return 1;
    }
    return stddev > 0 ? 0 : 1;
}
