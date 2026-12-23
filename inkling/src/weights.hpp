#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <string>
#include <vector>

namespace inkling {

// Inkling-2-Mini-Unbound architecture constants (24 physical layers, 48 looped visits)
struct InklingConfig {
    static constexpr int VOCAB_SIZE = 201024;
    static constexpr int UNPADDED_VOCAB_SIZE = 200058;
    static constexpr int HIDDEN = 2304;
    static constexpr int NUM_LAYERS = 24;
    static constexpr int NUM_HEADS = 24;
    static constexpr int NUM_KV_HEADS = 8;
    static constexpr int GQA_GROUP = NUM_HEADS / NUM_KV_HEADS;  // 3
    static constexpr int HEAD_DIM = 128;
    static constexpr int Q_DIM = NUM_HEADS * HEAD_DIM;          // 3072
    static constexpr int KV_DIM = NUM_KV_HEADS * HEAD_DIM;      // 1024
    static constexpr int D_REL = 16;
    static constexpr int R_DIM = NUM_HEADS * D_REL;             // 384
    static constexpr int REL_EXTENT = 1024;
    static constexpr int SLIDING_WINDOW = 1024;
    static constexpr int SCONV_W = 4;

    // Stacked query-side projection: [wq(3072), wr(384), gate(3072), sink(24)] = 6552 (multiple of 8)
    static constexpr int Q_SIDE_DIM = Q_DIM + R_DIM + Q_DIM + NUM_HEADS;  // 6552
    // Stacked full qkvr projection: [q_side(6552), wk(1024), wv(1024)] = 8600 (multiple of 8)
    static constexpr int QKVR_DIM = Q_SIDE_DIM + 2 * KV_DIM;              // 8600

    static constexpr int ATTN_RES_BLOCK = 6;
    static constexpr int MAX_LOOP_BLOCKS = 4;   // completed blocks max (prelude=1 + core=2 + coda=1)

    static constexpr int NUM_EXPERTS = 128;
    static constexpr int TOPK = 8;
    static constexpr int INTER_SIZE = 1152;
    static constexpr int GATE_UP_DIM = 2 * INTER_SIZE;          // 2304

    static constexpr int CORE_START = 6;
    static constexpr int CORE_END = 18;
    static constexpr int NUM_CORE_LAYERS = CORE_END - CORE_START;  // 12
    static constexpr int NUM_PASSES = 3;
    static constexpr int NUM_VISITS = NUM_LAYERS + (NUM_PASSES - 1) * NUM_CORE_LAYERS;  // 48
    static constexpr int GATE_RANK = 64;

    static constexpr float RMS_NORM_EPS = 1e-6f;
    static constexpr float QK_CLIP = 22.627416997969522f;
    static constexpr float REL_CLIP = 8.0f;
    static constexpr float CLIP_EPS = 1e-6f;
    static constexpr int LOG_SCALING_N_FLOOR = 8192;
    static constexpr float LOG_SCALING_ALPHA = 0.1f;
    static constexpr float FINAL_LOGIT_SOFTCAP = 30.0f;
    static constexpr float MLP_GATE_CAP = 4.0f;
    static constexpr float MLP_UP_CAP = 25.0f;
    static constexpr float ROUTE_SCALE = 8.0f;

    // DSpark draft constants
    static constexpr int DRAFT_LAYERS = 3;
    static constexpr int DRAFT_INTER = 9216;
    static constexpr int DRAFT_BLOCK_SIZE = 8;      // 1 anchor + 7 masks
    static constexpr int NUM_SPEC_TOKENS = 7;
    static constexpr int MARKOV_RANK = 256;
    static constexpr int NUM_DFLARE_TAPS = 4;
    static constexpr float DRAFT_ROPE_THETA = 1000000.0f;

    static constexpr bool is_local_layer(int layer_id) {
        return layer_id != 5 && layer_id != 11 && layer_id != 17 && layer_id != 23;
    }
    static constexpr bool is_mxfp8_layer(int layer_id) {
        return layer_id >= 20;
    }
    static constexpr bool is_core_layer(int layer_id) {
        return layer_id >= CORE_START && layer_id < CORE_END;
    }
    static constexpr bool is_draft_local_layer(int draft_layer_id) {
        return draft_layer_id == 0 || draft_layer_id == 2;
    }
};

struct LayerWeights {
    bool is_local = true;
    bool is_mxfp8 = false;
    bool is_core = false;

    // Attention projections (BF16, row-major [out, in])
    // qkvr_weight: [8600, 2304] = [wq(3072), wr(384), gate(3072), sink(24), wk(1024), wv(1024)]
    __nv_bfloat16* qkvr_weight = nullptr;
    __nv_bfloat16* wo_ud = nullptr;           // [2304, 3072]
    __nv_bfloat16* q_scale = nullptr;         // [24, 128]
    __nv_bfloat16* r_scale = nullptr;         // [24, 16]
    __nv_bfloat16* rel_logits_proj = nullptr; // [16, 1024]

    // Short conv weights (BF16)
    // Local layers: k_sconv_static [1024, 4], v_sconv_static [1024, 4]
    // Global layers: k_sconv_static [4, 1024], k_sconv_proj [32, 2304], same for v
    __nv_bfloat16* k_sconv_w = nullptr;
    __nv_bfloat16* v_sconv_w = nullptr;
    __nv_bfloat16* k_sconv_proj = nullptr;    // nullptr on local layers
    __nv_bfloat16* v_sconv_proj = nullptr;    // nullptr on local layers

    __nv_bfloat16* attn_sconv_w = nullptr;    // [2304, 4]
    __nv_bfloat16* mlp_sconv_w = nullptr;     // [2304, 4]

    // Norms (BF16)
    // Local: attn_norm [1, 2304]; Global: attn_norm [3, 2304] = [q, k, v]
    __nv_bfloat16* attn_norm = nullptr;
    __nv_bfloat16* mlp_norm = nullptr;        // [2304]

    // Router (BF16 weight [128, 2304], F32 bias [128])
    __nv_bfloat16* gate_weight = nullptr;
    float* gate_bias = nullptr;

    // MoE experts:
    // NVFP4 (layers 0..19):
    //   w13_weight: U8 [128, 2304, 1152], w13_scale: U8 (E4M3) [128, 2304, 144], w13_global_scale: F32 [128]
    //   w2_weight:  U8 [128, 2304, 576],  w2_scale:  U8 (E4M3) [128, 2304, 72],  w2_global_scale:  F32 [128]
    // MXFP8 (layers 20..23):
    //   w13_weight: U8 (E4M3) [128, 2304, 2304], w13_scale: U8 (E8M0) [128, 2304, 72], w13_global_scale: nullptr
    //   w2_weight:  U8 (E4M3) [128, 2304, 1152], w2_scale:  U8 (E8M0) [128, 2304, 36], w2_global_scale:  nullptr
    uint8_t* w13_weight = nullptr;
    uint8_t* w13_scale = nullptr;
    float* w13_global_scale = nullptr;
    uint8_t* w2_weight = nullptr;
    uint8_t* w2_scale = nullptr;
    float* w2_global_scale = nullptr;

    // Loop core message controllers (layers 6..17 only; nullptr elsewhere)
    // Stream order: 0=attn, 1=k, 2=v, 3=mlp
    __nv_bfloat16* ctrl_down = nullptr;        // [4, 64, 4608]
    __nv_bfloat16* ctrl_gain_forget = nullptr; // [4, 4608, 64] ([gain(2304); forget(2304)])
};

// Per-row symmetric INT8 matrix (W_fp32[r, c] ~= W_i8[r, c] * scale[r])
struct Int8Linear {
    int8_t* weight = nullptr;  // [rows, cols]
    float* scale = nullptr;    // [rows]
    int rows = 0;
    int cols = 0;
};

struct DraftLayerWeights {
    __nv_bfloat16* input_layernorm = nullptr;          // [2304]
    __nv_bfloat16* post_attention_layernorm = nullptr; // [2304]
    __nv_bfloat16* dflare_norm = nullptr;              // [2304]
    __nv_bfloat16* q_norm = nullptr;                   // [128]
    __nv_bfloat16* k_norm = nullptr;                   // [128]
    __nv_bfloat16* k_norm_ctx = nullptr;               // [128]

    // Per-row INT8 linear weights for fast draft & small VRAM (~270 MiB total)
    Int8Linear qkv_proj;      // [5120, 2304] = [q(3072), k(1024), v(1024)]
    Int8Linear kv_proj_ctx;   // [2048, 2304] = [k_ctx(1024), v_ctx(1024)]
    Int8Linear o_proj;        // [2304, 3072]
    Int8Linear gate_up_proj;  // [18432, 2304] = [gate(9216), up(9216)]
    Int8Linear down_proj;     // [2304, 9216]
};

struct DraftWeights {
    bool present = false;
    DraftLayerWeights layers[InklingConfig::DRAFT_LAYERS];
    __nv_bfloat16* norm = nullptr;            // [2304]
    __nv_bfloat16* mask_embed = nullptr;      // [2304]
    float* fuse_alpha = nullptr;              // [4, 4] pre-softmaxed FP32

    // Markov head
    __nv_bfloat16* markov_dflare_norm = nullptr; // [2304]
    __nv_bfloat16* rnn_proj_step_tiles = nullptr; // [64, 768, 8] from D.rnns [768, 512]
    __nv_bfloat16* rnn_proj_ctx = nullptr;       // [768, 4608] (hidden + f_rnn cols)
    float* rnn_proj_bias = nullptr;              // [768]
    // Pre-folded in FP64 at pack time: fold_weight = lm_head @ hidden_out.weight ([201024, 256] INT8)
    Int8Linear fold_weight;
    float* fold_bias = nullptr;                  // [201024] FP32
    // UVA pinned host RAM: markov_w1 [201024, 256] BF16 (98 MiB host, 0 VRAM)
    __nv_bfloat16* markov_w1_uva = nullptr;
};

struct InklingWeights {
    // UVA pinned host RAM: embed.weight [201024, 2304] BF16 (883 MiB host, 0 VRAM)
    __nv_bfloat16* embed_uva = nullptr;

    // GPU tensors
    __nv_bfloat16* embed_norm = nullptr;  // [2304]
    __nv_bfloat16* final_norm = nullptr;  // [2304]
    Int8Linear lm_head;                   // [201024, 2304] per-row INT8 (442 MiB VRAM)

    // Pre-scaled (* HIDDEN^-0.5) FP32 AttnRes pseudo-queries
    // attn_queries[i] is for layer i+1 (0 <= i < 23); 1 row for local, 3 rows for global
    float* attn_queries[InklingConfig::NUM_LAYERS - 1] = {};
    float* mlp_queries[InklingConfig::NUM_LAYERS] = {};
    float* output_query = nullptr;        // [2304]
    // Pre-scaled (* HIDDEN^-0.5) FP32 cross-pass queries: [12, 4, 2304] (streams: attn, k, v, mlp)
    float* message_queries = nullptr;

    LayerWeights layers[InklingConfig::NUM_LAYERS];
    DraftWeights draft;

    // Raw backing allocations
    void* gpu_arena = nullptr;
    size_t gpu_arena_bytes = 0;
    void* host_uva_arena = nullptr;
    size_t host_uva_bytes = 0;

    ~InklingWeights();

    // Pack HuggingFace checkpoint directory into a fast single-arena .ibin file (CPU-only!)
    static bool pack_from_hf(const std::string& hf_dir, const std::string& out_ibin_path);

    // Load target tensors and, when requested and present, the DSpark draft.
    bool load_ibin(const std::string& ibin_path, bool load_draft);

    // Merge a PEFT LoRA adapter (directory or adapter_model.safetensors) into BF16 attention weights in-place on GPU
    bool apply_lora(const std::string& lora_path, float scale_override = 0.0f);
};

}  // namespace inkling
