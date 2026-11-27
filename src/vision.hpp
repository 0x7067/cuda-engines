#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace inkling {

struct VisionConfig {
    static constexpr int HIDDEN = 1024;
    static constexpr int INTER = 4096;
    static constexpr int NUM_LAYERS = 23;
    static constexpr int NUM_HEADS = 16;
    static constexpr int HEAD_DIM = 64;
    static constexpr int PATCH_SIZE = 20;
    static constexpr int MERGE_SIZE = 2;
    static constexpr int TILE_SIZE = PATCH_SIZE * MERGE_SIZE;  // 40
    static constexpr int PATCH_DIM = 3 * PATCH_SIZE * PATCH_SIZE;  // 1200
    static constexpr int POSEMB_GRID = 32;
    static constexpr int POSEMB_LEN = POSEMB_GRID * POSEMB_GRID;   // 1024
    static constexpr int MERGER_IN = MERGE_SIZE * MERGE_SIZE * HIDDEN;  // 4096
    static constexpr int MERGER_HIDDEN = 4096;
    static constexpr int TEXT_HIDDEN = 2304;
    static constexpr float LN_EPS = 1e-5f;
    static constexpr float ROPE_THETA = 10000.0f;
    static constexpr int32_t IMAGE_TOKEN_ID = 200054;
};

struct VisionLayerWeights {
    const __nv_bfloat16* ln_1_w = nullptr;      // [1024]
    const __nv_bfloat16* ln_1_b = nullptr;      // [1024]
    const __nv_bfloat16* q_w = nullptr;         // [1024, 1024]
    const __nv_bfloat16* q_b = nullptr;         // [1024]
    const __nv_bfloat16* k_w = nullptr;         // [1024, 1024]
    const __nv_bfloat16* k_b = nullptr;         // [1024]
    const __nv_bfloat16* v_w = nullptr;         // [1024, 1024]
    const __nv_bfloat16* v_b = nullptr;         // [1024]
    const __nv_bfloat16* o_w = nullptr;         // [1024, 1024]
    const __nv_bfloat16* o_b = nullptr;         // [1024]
    const __nv_bfloat16* ls_1 = nullptr;        // [1024]
    const __nv_bfloat16* ln_2_w = nullptr;      // [1024]
    const __nv_bfloat16* ln_2_b = nullptr;      // [1024]
    const __nv_bfloat16* fc1_w = nullptr;       // [4096, 1024]
    const __nv_bfloat16* fc1_b = nullptr;       // [4096]
    const __nv_bfloat16* fc2_w = nullptr;       // [1024, 4096]
    const __nv_bfloat16* fc2_b = nullptr;       // [1024]
    const __nv_bfloat16* ls_2 = nullptr;        // [1024]
};

struct PreprocessedImage {
    int rows = 0;       // in 40x40 LM image tokens
    int cols = 0;       // in 40x40 LM image tokens
    int num_tokens() const { return rows * cols; }
    int num_patches() const { return rows * cols * 4; }
    // [num_patches, 1200] in spatial-merge-block order, normalized to [-1, 1]
    std::vector<__nv_bfloat16> patches_bf16;
    // [num_patches, 4] bilinear tap indices & weights into [1024, 1024] pos_emb
    std::vector<int32_t> interp_indices;
    std::vector<float> interp_weights;
    // [num_patches + 1, 64] axial 2D RoPE cos/sin (row 0 = CLS at (0,0))
    std::vector<float> rope_cos;
    std::vector<float> rope_sin;
};

// Decode PNG/JPEG/BMP/GIF/TGA from raw bytes (or data:image/...;base64,... URL)
// and preprocess into Inkling2 ViT patches.
bool decode_and_preprocess_image_bytes(const uint8_t* data, size_t len,
                                       PreprocessedImage& out, std::string& err);
bool decode_and_preprocess_image_url(const std::string& url,
                                     PreprocessedImage& out, std::string& err);

class VisionEncoder {
public:
    VisionEncoder() = default;
    ~VisionEncoder();

    VisionEncoder(const VisionEncoder&) = delete;
    VisionEncoder& operator=(const VisionEncoder&) = delete;

    // Pack the 422 BF16 vision tensors from HF safetensors directory into a compact .vbin file.
    static bool pack_from_hf(const std::string& hf_dir, const std::string& out_vbin);

    // Load .vbin weights onto GPU.
    bool load_vbin(const std::string& vbin_path);
    bool loaded() const { return d_pool_ != nullptr; }

    // Encode a single preprocessed image into [img.num_tokens(), 2304] BF16 on GPU.
    // d_out_embeds must have capacity >= img.num_tokens() * 2304 * sizeof(__nv_bfloat16).
    bool encode_image(const PreprocessedImage& img,
                      __nv_bfloat16* d_out_embeds,
                      cudaStream_t stream);

private:
    void free_all();

    void* d_pool_ = nullptr;
    size_t pool_bytes_ = 0;

    const __nv_bfloat16* patch_embed_w_ = nullptr;    // [1024, 1200]
    const __nv_bfloat16* pos_embed_w_ = nullptr;      // [1024, 1024]
    const __nv_bfloat16* class_embed_ = nullptr;      // [1024]
    const __nv_bfloat16* cls_pos_embed_ = nullptr;    // [1024]
    const __nv_bfloat16* ln_pre_w_ = nullptr;         // [1024]
    const __nv_bfloat16* ln_pre_b_ = nullptr;         // [1024]
    VisionLayerWeights layers_[VisionConfig::NUM_LAYERS];
    const __nv_bfloat16* proj_in_w_ = nullptr;        // [4096, 4096]
    const __nv_bfloat16* proj_out_w_ = nullptr;       // [2304, 4096]
};

}  // namespace inkling
