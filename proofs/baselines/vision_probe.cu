// Compile the same caller against both engine revisions. One warm encode,
// five synchronized encodes and one raw BF16 embedding for offline checks.
#include "vision.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace v = ENGINE;

static void require(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}

int main(int argc, char** argv) try {
    require(argc == 3, "Usage: probe MODEL.vbin OUTPUT.bf16");
    require(!std::filesystem::exists(argv[2]), "Refusing to overwrite an embedding");
    constexpr int width = v::VisionConfig::TEXT_HIDDEN;
    constexpr int side = width == 2304 ? 640 : 256, patch = width == 2304 ? 20 : 16;
    auto header = "P6\n" + std::to_string(side) + " " + std::to_string(side) + "\n255\n";
    std::vector<uint8_t> ppm(header.begin(), header.end());
    for (int y = 0; y < side; ++y)
        for (int x = 0; x < side; ++x) {
            ppm.push_back(x % 256);
            ppm.push_back(y % 256);
            ppm.push_back(((x / patch + y / patch) % 2) * 255);
        }
    v::PreprocessedImage image;
    std::string error;
    require(v::decode_and_preprocess_image_bytes(ppm.data(), ppm.size(), image, error) &&
            image.rows == side / (2*patch) && image.cols == image.rows, "Bad gradient");
    v::VisionEncoder encoder;
    require(encoder.load_vbin(argv[1]), "Cannot load vision weights");
    const size_t count = size_t(image.num_tokens()) * width, bytes = count * 2;
    __nv_bfloat16* output = nullptr;
    require(cudaMalloc(&output, bytes) == cudaSuccess, "No room for output");
    std::vector<__nv_bfloat16> first(count), current(count);
    using Clock = std::chrono::steady_clock;
    std::array<long long, 5> times;
    for (int i = -1; i < 5; ++i) {
        require(cudaMemset(output, 0xff, bytes) == cudaSuccess &&
                cudaDeviceSynchronize() == cudaSuccess, "Could not prepare output");
        auto start = Clock::now();
        require(encoder.encode_image(image, output, nullptr) &&
                cudaDeviceSynchronize() == cudaSuccess, "Encoder failed");
        auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
        require(ns > 0 && cudaMemcpy(current.data(), output, bytes, cudaMemcpyDeviceToHost)
                == cudaSuccess, "Readback failed");
        if (i < 0) {
            for (float x : current) require(std::isfinite(x), "Nonfinite embedding");
            first = current;
        } else {
            require(!std::memcmp(first.data(), current.data(), bytes), "Unstable embedding");
            times[i] = ns;
        }
    }
    cudaFree(output);
    std::ofstream file(argv[2], std::ios::binary);
    file.write(reinterpret_cast<const char*>(first.data()), bytes);
    file.close();
    require(bool(file), "Embedding write failed");
    std::printf("%d x %d repeat EXACT ns", image.num_tokens(), width);
    for (auto t : times) std::printf(" %lld", t);
    std::puts("");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
}
