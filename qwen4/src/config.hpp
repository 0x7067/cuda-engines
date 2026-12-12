#pragma once

#include <cstdint>

namespace qwen4 {

enum class KvCacheMode : uint8_t {
    BF16 = 0,
    INT8 = 1,
    WHT4 = 2,
    K8V4 = 3,
    K8V5 = 4,
};

// Fixed architecture constants for Qwen/Qwen4-35B-A3B (Qwen4MoeForConditionalGeneration)
struct ModelConfig {
    static constexpr int VOCAB_SIZE          = 248320;
    static constexpr int HIDDEN_SIZE         = 2048;
    static constexpr int NUM_LAYERS          = 40;
    static constexpr int FULL_INTERVAL       = 4;     // layers 3,7,...,39 are full_attention (QSA)
    static constexpr int NUM_LINEAR          = 30;
    static constexpr int NUM_FULL            = 10;
    static constexpr int MAX_POS_EMBED       = 1048576;
    static constexpr int EOS_TOKEN_ID        = 248044;
    static constexpr int BOS_TOKEN_ID        = 248044;
    static constexpr int IMAGE_TOKEN_ID      = 248056;
    static constexpr int VIDEO_TOKEN_ID      = 248057;
    static constexpr int VISION_START_ID     = 248053;
    static constexpr int VISION_END_ID       = 248054;
    static constexpr float RMS_EPS           = 1e-6f;
    static constexpr int GROUP_SIZE          = 128;

    // Hyper-Connections / Gated Residual
    static constexpr int HC_COUNT            = 4;
    static constexpr int HC_HIDDEN_SIZE      = HC_COUNT * HIDDEN_SIZE;  // 8192
    static constexpr int HC_LOWRANK          = 256;

    // PLE / N-gram Embeddings (layer_idx == 1, 1-indexed ple_layer_ids=[2])
    static constexpr int PLE_LAYER_IDX       = 1;     // 0-indexed
    static constexpr int PLE_EMBED_DIM       = 2048;
    static constexpr int NGRAM_SIZE          = 3;     // bigrams + trigrams
    static constexpr int NGRAM_CONTEXT_LEN   = NGRAM_SIZE - 1;          // 2
    static constexpr int HEADS_PER_NGRAM     = 8;
    static constexpr int NGRAM_HEADS         = (NGRAM_SIZE - 1) * HEADS_PER_NGRAM; // 16
    static constexpr int NGRAM_HEAD_DIM      = PLE_EMBED_DIM / NGRAM_HEADS;        // 128
    static constexpr int NGRAM_VOCAB_BASE    = 10000000;
    static constexpr int NGRAM_DIVISOR       = 512;
    static constexpr int PLE_CONV_K          = 4;
    static constexpr int PLE_CONV_DILATION   = NGRAM_SIZE;              // 3
    static constexpr int PLE_CONV_STATE_LEN  = (PLE_CONV_K - 1) * PLE_CONV_DILATION; // 9

    // Linear attention (Gated DeltaNet) — output gate is SIGMOID (not SiLU!)
    static constexpr int LIN_K_HEADS         = 16;
    static constexpr int LIN_V_HEADS         = 32;
    static constexpr int LIN_HEAD_DIM        = 128;
    static constexpr int LIN_KEY_DIM         = LIN_K_HEADS * LIN_HEAD_DIM;  // 2048
    static constexpr int LIN_VAL_DIM         = LIN_V_HEADS * LIN_HEAD_DIM;  // 4096
    static constexpr int LIN_QKV_DIM         = LIN_KEY_DIM * 2 + LIN_VAL_DIM; // 8192
    static constexpr int LIN_CONV_K          = 4;

    // Full attention (Qwen Sparse Attention = Gated GQA + Sparse Indexer + Interleaved 3D M-RoPE)
    static constexpr int ATTN_Q_HEADS        = 16;
    static constexpr int ATTN_KV_HEADS       = 2;
    static constexpr int ATTN_GQA_GROUP      = ATTN_Q_HEADS / ATTN_KV_HEADS; // 8
    static constexpr int ATTN_HEAD_DIM       = 256;
    static constexpr int ATTN_Q_DIM          = ATTN_Q_HEADS * ATTN_HEAD_DIM;     // 4096
    static constexpr int ATTN_Q_GATE_DIM     = ATTN_Q_HEADS * ATTN_HEAD_DIM * 2; // 8192
    static constexpr int ATTN_KV_DIM         = ATTN_KV_HEADS * ATTN_HEAD_DIM;    // 512
    static constexpr int ROPE_DIM            = 64;    // 0.25 * 256
    static constexpr float ROPE_THETA        = 10000000.0f;
    static constexpr int MROPE_SEC_T         = 11;
    static constexpr int MROPE_SEC_H         = 11;
    static constexpr int MROPE_SEC_W         = 10;

    // QSA Sparse Indexer
    static constexpr int IDX_Q_HEADS         = 4;
    static constexpr int IDX_KV_HEADS        = 1;
    static constexpr int IDX_HEAD_DIM        = 128;
    static constexpr int IDX_QK_DIM          = (IDX_Q_HEADS + IDX_KV_HEADS) * IDX_HEAD_DIM; // 640
    static constexpr int IDX_COMPRESS_RATIO  = 4;
    static constexpr int IDX_BUDGET_TOKENS   = 2048;
    static constexpr int IDX_BUDGET_BLOCKS   = IDX_BUDGET_TOKENS / IDX_COMPRESS_RATIO; // 512
    static constexpr int IDX_MAX_SELECTED    = IDX_BUDGET_TOKENS + (IDX_COMPRESS_RATIO - 1); // 2051

    // Sparse MoE
    static constexpr int NUM_EXPERTS         = 256;
    static constexpr int TOP_K               = 8;
    static constexpr int MOE_INTERM_SIZE     = 512;
    static constexpr int SHARED_INTERM_SIZE  = 512;

    // Paged KV block size
    static constexpr int KV_BLOCK_SIZE       = 16;

    // Vision encoder (27-layer ViT)
    static constexpr int VIS_DEPTH           = 27;
    static constexpr int VIS_HIDDEN_SIZE     = 1152;
    static constexpr int VIS_INTERM_SIZE     = 4304;
    static constexpr int VIS_NUM_HEADS       = 16;
    static constexpr int VIS_HEAD_DIM        = 72;
    static constexpr int VIS_PATCH_SIZE      = 16;
    static constexpr int VIS_TEMPORAL_PATCH  = 2;
    static constexpr int VIS_SPATIAL_MERGE   = 2;
    static constexpr int VIS_NUM_POS_EMBED   = 2304;
    static constexpr int VIS_OUT_HIDDEN      = 2048;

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

}  // namespace qwen4
