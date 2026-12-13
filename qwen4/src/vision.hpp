#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace qwen4 {

struct VisionConfig {
    static constexpr int HIDDEN = 1152, INTER = 4304, NUM_LAYERS = 27;
    static constexpr int NUM_HEADS = 16, HEAD_DIM = 72;
    static constexpr int PATCH_SIZE = 16, PATCH_DIM = 3 * 2 * 16 * 16;
    static constexpr int MERGER_IN = 4608, TEXT_HIDDEN = 2048;
    static constexpr int START = 248053, END = 248054, PAD = 248056;
    static constexpr int DEFAULT_MAX_PIXELS = 1048576;
};

struct PreprocessedImage {
    int rows = 0, cols = 0; // Grid after the 2x2 spatial merger.
    int num_tokens() const { return rows * cols; }
    int num_patches() const { return num_tokens() * 4; }
    uint64_t content_hash = 0;
    std::vector<__nv_bfloat16> patches;
};

bool decode_and_preprocess_image_bytes(const uint8_t* data, size_t len, PreprocessedImage& out,
                                       std::string& err, int max_pixels = VisionConfig::DEFAULT_MAX_PIXELS);
bool decode_and_preprocess_image_url(const std::string& url, PreprocessedImage& out, std::string& err,
                                     int max_pixels = VisionConfig::DEFAULT_MAX_PIXELS);

// Host-side get_rope_index layout. Synthetic image keys are only used for
// prefix matching; token lookup and sampling continue to use vocabulary IDs.
struct ImageTokenLayout {
    std::vector<int32_t> keys;
    std::vector<int> starts;
    std::vector<int3> positions;
    int next_position = 0;
    void layout(const int32_t* tokens, int length, int first_position, int decode_capacity,
                const std::vector<PreprocessedImage>* images, std::unordered_map<uint64_t, int32_t>& cache_ids);
};

class VisionEncoder {
public:
    VisionEncoder() = default;
    ~VisionEncoder();
    VisionEncoder(const VisionEncoder&) = delete;
    VisionEncoder& operator=(const VisionEncoder&) = delete;
    static bool pack_from_hf(const std::string& hf_dir, const std::string& out_vbin);
    bool load_vbin(const std::string& path, bool host = false);
    bool loaded() const { return pool_ != nullptr; }
    bool encode_image(const PreprocessedImage& img, __nv_bfloat16* out, cudaStream_t stream) const;

private:
    bool host_ = false;
    __nv_bfloat16* pool_ = nullptr;
    std::unordered_map<std::string, const __nv_bfloat16*> weights_;
};
} // namespace qwen4
