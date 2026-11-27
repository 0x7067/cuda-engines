#pragma once

#include "safetensors.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace qwen {

// Fixed architecture constants for Qwen3.8-27B-pi-merged-W4A16-AutoRound
struct ModelConfig {
    static constexpr int VOCAB_SIZE      = 248320;
    static constexpr int HIDDEN_SIZE     = 5120;
    static constexpr int INTERM_SIZE     = 17408;
    static constexpr int NUM_LAYERS      = 64;
    static constexpr int FULL_INTERVAL   = 4;       // layers 3,7,...,63 are full_attention
    static constexpr int NUM_LINEAR      = 48;
    static constexpr int NUM_FULL        = 16;

    // Linear attention (Gated DeltaNet)
    static constexpr int LIN_K_HEADS     = 16;
    static constexpr int LIN_V_HEADS     = 48;
    static constexpr int LIN_HEAD_DIM    = 128;
    static constexpr int LIN_KEY_DIM     = 2048;    // 16 * 128
    static constexpr int LIN_VAL_DIM     = 6144;    // 48 * 128
    static constexpr int LIN_QKV_DIM     = 10240;   // 2048 + 2048 + 6144
    static constexpr int LIN_CONV_K      = 4;

    // Full attention (Gated GQA + Partial NeoX RoPE)
    static constexpr int ATTN_Q_HEADS    = 24;
    static constexpr int ATTN_KV_HEADS   = 4;
    static constexpr int ATTN_HEAD_DIM   = 256;
    static constexpr int ATTN_Q_DIM      = 6144;    // 24 * 256
    static constexpr int ATTN_Q_GATE_DIM = 12288;   // 24 * 512 (interleaved [q_h, gate_h])
    static constexpr int ATTN_KV_DIM     = 1024;    // 4 * 256
    static constexpr int ROPE_DIM        = 64;      // 0.25 * 256
    static constexpr float ROPE_THETA    = 10000000.0f;
    static constexpr float RMS_EPS       = 1e-6f;

    // Quantization group size
    static constexpr int GROUP_SIZE      = 128;

    // MTP drafter
    static constexpr int MTP_DRAFT_VOCAB = 40960;

    static constexpr bool is_full_attn(int layer_idx) {
        return (layer_idx % FULL_INTERVAL) == (FULL_INTERVAL - 1);
    }
    static constexpr int full_attn_idx(int layer_idx) {
        return layer_idx / FULL_INTERVAL;
    }
    static constexpr int linear_attn_idx(int layer_idx) {
        return layer_idx - (layer_idx / FULL_INTERVAL) - (is_full_attn(layer_idx) ? 1 : 0);
    }
};

struct QuantLinear {
    const uint32_t* packed = nullptr;  // [N, K/8] (W4) or [N, K/4] (W8)
    const uint16_t* scale = nullptr;   // [N, K/128] FP16 bits (or BF16 bits for embed_tokens)
    int N = 0;
    int K = 0;
};

struct LinearAttnWeights {
    const uint16_t* conv1d_w = nullptr;     // BF16 [10240, 4]
    const float* A_log = nullptr;           // FP32 [48]
    const float* dt_bias = nullptr;         // FP32 [48]
    const uint16_t* norm_w = nullptr;       // BF16 [128] (NO +1!)
    const uint16_t* in_proj_a = nullptr;    // BF16 [48, 5120]
    const uint16_t* in_proj_b = nullptr;    // BF16 [48, 5120]
    QuantLinear in_proj_qkv;                // W4 [10240, 5120]
    QuantLinear in_proj_z;                  // W4 [6144, 5120]
    QuantLinear in_proj_qkvz;               // Optional fused [16384, 5120]
    QuantLinear out_proj;                   // W4 [5120, 6144]
};

struct FullAttnWeights {
    const uint16_t* q_norm_w = nullptr;     // BF16 [256] (+1)
    const uint16_t* k_norm_w = nullptr;     // BF16 [256] (+1)
    QuantLinear q_proj;                     // W4 [12288, 5120]
    QuantLinear k_proj;                     // W4 [1024, 5120]
    QuantLinear v_proj;                     // W4 [1024, 5120]
    QuantLinear qkv_proj;                   // Optional fused [14336, 5120]
    QuantLinear o_proj;                     // W4 [5120, 6144]
};

struct LayerWeights {
    bool is_full = false;
    const uint16_t* input_norm = nullptr;   // BF16 [5120] (+1)
    const uint16_t* post_norm = nullptr;    // BF16 [5120] (+1)
    LinearAttnWeights lin;
    FullAttnWeights full;
    QuantLinear gate_proj;                  // W4 [17408, 5120]
    QuantLinear up_proj;                    // W4 [17408, 5120]
    QuantLinear gate_up_proj;               // Optional fused [34816, 5120]
    QuantLinear down_proj;                  // W4 [5120, 17408]
};

struct MtpWeights {
    bool loaded = false;
    bool has_fused = false;
    const uint16_t* pre_fc_norm_emb = nullptr;  // BF16 [5120] (+1)
    const uint16_t* pre_fc_norm_hid = nullptr;  // BF16 [5120] (+1)
    QuantLinear fc;                             // W8 [5120, 10240]
    const uint16_t* input_norm = nullptr;       // BF16 [5120] (+1)
    const uint16_t* post_norm = nullptr;        // BF16 [5120] (+1)
    const uint16_t* q_norm_w = nullptr;         // BF16 [256] (+1)
    const uint16_t* k_norm_w = nullptr;         // BF16 [256] (+1)
    QuantLinear q_proj;                         // W8 [12288, 5120]
    QuantLinear k_proj;                         // W8 [1024, 5120]
    QuantLinear v_proj;                         // W8 [1024, 5120]
    QuantLinear qkv_proj;                       // Optional fused [14336, 5120]
    QuantLinear o_proj;                         // W8 [5120, 6144]
    QuantLinear gate_proj;                      // W8 [17408, 5120]
    QuantLinear up_proj;                        // W8 [17408, 5120]
    QuantLinear gate_up_proj;                   // Optional fused [34816, 5120]
    QuantLinear down_proj;                      // W8 [5120, 17408]
    const uint16_t* norm_w = nullptr;           // BF16 [5120] (+1)
    QuantLinear draft_lm_head;                  // W8 [40960, 5120]
    const int64_t* draft_vocab_ids = nullptr;   // [40960] device pointer
};

class ModelWeights {
public:
    ~ModelWeights();

    bool load_from_safetensors(const std::string& model_dir, bool embed_uva, bool load_mtp);
    bool load_from_qbin(const std::string& qbin_path, bool embed_uva, bool load_mtp,
                        std::vector<uint8_t>& out_tokenizer_blob);
    bool pack_to_qbin(const std::string& model_dir, const std::string& out_qbin_path,
                      const std::vector<uint8_t>& tokenizer_blob,
                      const std::string& draft_vocab_path = "");

    void free_all();

    QuantLinear embed_tokens;       // W8 [248320, 5120] with BF16 scales (device or UVA)
    const uint16_t* final_norm = nullptr;  // BF16 [5120] (+1)
    QuantLinear lm_head;            // W8 [248320, 5120] with F16 scales
    std::vector<LayerWeights> layers;
    MtpWeights mtp;

    bool embed_is_uva = false;
    bool has_fused_qkv = false;     // true when loaded from .qbin
    bool is_marlin = false;         // true when loaded from v2 Marlin-packed .qbin
    size_t vram_bytes = 0;
    size_t host_uva_bytes = 0;

private:
    std::vector<void*> device_allocs_;
    std::vector<void*> host_pinned_allocs_;

    void* alloc_device(size_t bytes);
    void* alloc_uva_pinned(size_t bytes, void** out_dev_ptr);
};

// CPU Marlin repacking helpers for W4 [N, K/8], W8 [N, K/4], and FP16 scales [N, K/128]
// Requires N % 64 == 0 and K % 128 == 0.
std::vector<uint8_t> repack_w4_to_marlin(const uint8_t* src_bytes, int N, int K);
std::vector<uint8_t> repack_w8_to_marlin(const uint8_t* src_bytes, int N, int K);
std::vector<uint8_t> repack_scales_to_marlin(const uint8_t* src_bytes, int N, int K);

}  // namespace qwen
