#pragma once

#include "config.hpp"
#include "safetensors.hpp"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace qwen4 {

struct QuantLinear {
    const uint32_t* packed = nullptr;  // [N, K/8] (W4) or [N, K/4] (W8)
    const uint16_t* scale = nullptr;   // [N, K/128] FP16 bits (or BF16 for embed_tokens)
    int N = 0;
    int K = 0;
};

struct HyperConnWeights {
    const uint16_t* hc_norm = nullptr;       // BF16 [HC_HIDDEN_SIZE] (+1)
    QuantLinear down;                        // W8 [HC_LOWRANK, HC_HIDDEN_SIZE]
    QuantLinear up;                          // W8 [HC_HIDDEN_SIZE, HC_LOWRANK]
    const uint16_t* block_inject = nullptr;  // BF16 [HC_COUNT, HC_HIDDEN_SIZE] (null for final mixer)
};

struct PleWeights {
    bool present = false;
    bool table_is_w4 = true;                 // true = W4 (9.8 GiB), false = W8 (19.4 GiB)
    int64_t total_rows = 0;
    const int64_t* layer_multipliers = nullptr;  // [3] device
    const int64_t* head_vocab_sizes = nullptr;   // [16] device
    const int64_t* head_offsets = nullptr;       // [16] device
    const uint32_t* table_packed = nullptr;      // Host UVA [total_rows, 16 (W4) or 32 (W8)]
    const uint16_t* table_scale = nullptr;       // Host UVA [total_rows] FP16
    QuantLinear key_proj;                    // W8 [HC_HIDDEN_SIZE, PLE_EMBED_DIM]
    QuantLinear value_proj;                  // W8 [HIDDEN_SIZE, PLE_EMBED_DIM]
    const uint16_t* norm_key = nullptr;      // BF16 [HC_HIDDEN_SIZE] (+1)
    const uint16_t* norm_query = nullptr;    // BF16 [HC_HIDDEN_SIZE] (+1)
    const uint16_t* norm_conv = nullptr;     // BF16 [HC_HIDDEN_SIZE] (+1)
    const uint16_t* conv1d_w = nullptr;      // BF16 [HC_HIDDEN_SIZE, 4]
};

struct LinearAttnWeights {
    const uint16_t* conv1d_w = nullptr;      // BF16 [8192, 4]
    const float* A_log = nullptr;            // FP32 [32]
    const float* dt_bias = nullptr;          // FP32 [32]
    const uint16_t* norm_w = nullptr;        // BF16 [128] (bare weight, NO +1!)
    const uint16_t* in_proj_a = nullptr;     // BF16 [32, 2048]
    const uint16_t* in_proj_b = nullptr;     // BF16 [32, 2048]
    QuantLinear in_proj_qkv;                 // W4 [8192, 2048]
    QuantLinear in_proj_z;                   // W4 [4096, 2048]
    QuantLinear out_proj;                    // W4 [2048, 4096]
};

struct QsaIndexerWeights {
    QuantLinear index_qk_proj;               // W8 [640, 2048]
    const uint16_t* q_layernorm = nullptr;   // BF16 [128] (+1)
    const uint16_t* k_layernorm = nullptr;   // BF16 [128] (+1)
};

struct FullAttnWeights {
    const uint16_t* q_norm_w = nullptr;      // BF16 [256] (+1)
    const uint16_t* k_norm_w = nullptr;      // BF16 [256] (+1)
    QuantLinear q_proj;                      // W4 [8192, 2048]
    QuantLinear k_proj;                      // W4 [512, 2048]
    QuantLinear v_proj;                      // W4 [512, 2048]
    QuantLinear o_proj;                      // W4 [2048, 4096]
    QsaIndexerWeights indexer;
};

struct MoeWeights {
    int num_experts = ModelConfig::NUM_EXPERTS;
    const uint16_t* gate_w = nullptr;        // BF16 [num_experts, 2048]
    const uint32_t* experts_gate_up_packed = nullptr;  // W4 [num_experts, 1024, 256]
    const uint16_t* experts_gate_up_scale = nullptr;   // F16 [num_experts, 1024, 16]
    const uint32_t* experts_down_packed = nullptr;     // W4 [num_experts, 2048, 64]
    const uint16_t* experts_down_scale = nullptr;      // F16 [num_experts, 2048, 4]
    QuantLinear shared_gate_proj;            // W4 [512, 2048]
    QuantLinear shared_up_proj;              // W4 [512, 2048]
    QuantLinear shared_down_proj;            // W4 [2048, 512]
    const uint16_t* shared_expert_gate = nullptr;  // BF16 [1, 2048]
};

struct LayerWeights {
    // A Swift overlay replaces the dense W4 projections in the serving pool.
    bool attention_w8 = false;
    bool shared_w8 = false;  // shared_gate_proj holds concatenated gate and up

    bool is_full = false;
    PleWeights ple;
    HyperConnWeights attn_hc;
    HyperConnWeights mlp_hc;
    LinearAttnWeights lin;
    FullAttnWeights full;
    MoeWeights moe;
};

struct MtpWeights {
    bool loaded = false;
    const uint16_t* pre_fc_norm_emb = nullptr;  // BF16 [2048] (+1)
    const uint16_t* pre_fc_norm_hid = nullptr;  // BF16 [8192] (+1)
    const uint16_t* fc_emb = nullptr;           // BF16 [2048, 2048]
    const uint16_t* fc_hid = nullptr;           // BF16 [2048, 2048]
    LayerWeights layer;                         // 1 full_attention + MoE + HC layer
    HyperConnWeights hc_mixer;                  // Final 4->1 stream mixer
};

struct HostTable;

class ModelWeights {
public:
    ModelWeights() = default;
    ModelWeights(const ModelWeights&) = delete;
    ModelWeights& operator=(const ModelWeights&) = delete;
    ~ModelWeights();

    // Pack official BF16 Qwen/Qwen4-35B-A3B safetensors -> .qbin v1
    static bool pack_to_qbin(
        const std::string& model_dir,
        const std::string& out_qbin_path,
        bool ple_w4 = true);

    // Load .qbin v1 into GPU VRAM + host-pinned UVA (embed_tokens + PLE table)
    // table_path: memory-backed file that keeps the host-resident table for the next process.
    bool load_from_qbin(const std::string& qbin_path, bool load_mtp = true,
                        const std::string& swift_dense_path = {}, const std::string& table_path = {});

    // Borrow the immutable base, which must outlive this view. Only differing
    // Swift W8 projections have their own device allocations.
    bool load_swift_peer(const ModelWeights& base, const std::string& path);

    // Initialize deterministic synthetic weights for end-to-end --self-test (< 256 MiB VRAM)
    bool init_synthetic(
        int num_layers = 4,
        int num_experts = 16,
        int vocab_size = 4096,
        int ple_rows_per_head = 64,
        bool load_mtp = true);

    void free_all();

    int num_layers = ModelConfig::NUM_LAYERS;
    int num_experts = ModelConfig::NUM_EXPERTS;
    int vocab_size = ModelConfig::VOCAB_SIZE;
    int ple_layer_idx = ModelConfig::PLE_LAYER_IDX;

    QuantLinear embed_tokens;                // W8 [vocab_size, 2048] (Host UVA, BF16 scales)
    std::vector<LayerWeights> layers;
    HyperConnWeights hc_mixer;               // Final 4->1 stream mixer
    QuantLinear lm_head;                     // W8 [vocab_size, 2048] (GPU, FP16 scales)
    MtpWeights mtp;

    size_t vram_bytes = 0;
    size_t host_uva_bytes = 0;

private:
    std::vector<void*> device_allocs_;
    std::vector<void*> host_pinned_allocs_;
    std::vector<std::pair<void*, size_t>> host_mmap_allocs_;
    std::vector<void*> host_registered_;  // segments of host_mmap_allocs_

    bool load_qbin(const std::string& qbin_path, bool load_mtp, const std::string& swift_dense_path,
                   HostTable* table);
    void* alloc_device(size_t bytes);
    void* alloc_uva_pinned(size_t bytes, void** out_dev_ptr);
    void* upload_device(const void* src, size_t bytes);
    void* upload_uva_pinned(const void* src, size_t bytes);
};

}  // namespace qwen4
