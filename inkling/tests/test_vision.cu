// Compare a complete 32x32 patch grid, including CLS and spatial merging,
// with the upstream vision tower on the same unresized RGB pixels.
#include "vision.hpp"
#include "../../common/test_vision_reference.hpp"

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "Usage: test_vision MODEL.vbin reference.bf16\n");
        return 2;
    }
    std::string header = "P6\n640 640\n255\n";
    std::vector<uint8_t> ppm(header.begin(), header.end());
    for (int y = 0; y < 640; ++y) {
        for (int x = 0; x < 640; ++x) {
            ppm.push_back(x % 256);
            ppm.push_back(y % 256);
            ppm.push_back(((x / 20 + y / 20) % 2) * 255);
        }
    }
    inkling::PreprocessedImage image;
    std::string error;
    if (!inkling::decode_and_preprocess_image_bytes(ppm.data(), ppm.size(), image, error) ||
        image.rows != 16 || image.cols != 16 || image.num_patches() != 1024) {
        std::fprintf(stderr, "Bad RGB gradient: %s\n", error.c_str());
        return 1;
    }
    inkling::VisionEncoder encoder;
    if (!encoder.load_vbin(argv[1])) return 1;
    constexpr int width = inkling::VisionConfig::TEXT_HIDDEN;
    std::vector<__nv_bfloat16> result(image.num_tokens() * width);
    auto bytes = result.size() * sizeof(result[0]);
    __nv_bfloat16* output;
    if (cudaMalloc(&output, bytes) != cudaSuccess) return 1;
    bool ok = cudaMemset(output, 0xff, bytes) == cudaSuccess &&
              encoder.encode_image(image, output, nullptr) &&
              cudaMemcpy(result.data(), output, bytes, cudaMemcpyDeviceToHost) == cudaSuccess;
    cudaFree(output);
    return ok && check_vision_reference<width>(result, argv[2]) ? 0 : 1;
}
