#pragma once

#include "config.hpp"
#include "weights.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace qwen4 {

struct DFlash2Config {
    int num_layers = 5;
    int hidden_size = 2048;
    int intermediate_size = 6144;
    int num_heads = 16;
    int num_kv_heads = 2;
    int head_dim = 128;
    int block_size = 8;
    int sliding_window = 2048;
    int ring_cap = 2112;  // sliding_window + 64
    int conv_group_size = 16;
    int selector_rank = 256;
    int selector_top_k = 16;
    int mask_token_id = 248077;
    int vocab_size = 248320;
    float rope_theta = 10000000.0f;
    float rms_eps = 1e-6f;
    bool is_causal = true;
    std::vector<int> target_layer_ids = {19, 23, 27, 31, 35};
};

struct DFlash2LayerWeights {
    const __nv_bfloat16* input_layernorm = nullptr;          // [2048]
    const __nv_bfloat16* post_attention_layernorm = nullptr; // [2048]
    QuantLinear q_proj;                                      // W4 [2048, 2048]
    QuantLinear k_proj;                                      // W4 [256, 2048]
    QuantLinear v_proj;                                      // W4 [256, 2048]
    QuantLinear o_proj;                                      // W4 [2048, 2048]
    const __nv_bfloat16* q_norm = nullptr;                   // [128]
    const __nv_bfloat16* k_norm = nullptr;                   // [128]
    QuantLinear gate_proj;                                   // W4 [6144, 2048]
    QuantLinear up_proj;                                     // W4 [6144, 2048]
    QuantLinear down_proj;                                   // W4 [2048, 6144]
    const __nv_bfloat16* attn_conv_base = nullptr;           // [4, 2048] (stored as [2, 2, 2048])
    QuantLinear attn_conv_proj;                              // W4 [512, 2048]
    const __nv_bfloat16* mlp_conv_base = nullptr;            // [4, 2048] (stored as [2, 2, 2048])
    QuantLinear mlp_conv_proj;                               // W4 [512, 2048]
};

class DFlash2Drafter {
public:
    DFlash2Drafter() = default;
    ~DFlash2Drafter();

    DFlash2Drafter(const DFlash2Drafter&) = delete;
    DFlash2Drafter& operator=(const DFlash2Drafter&) = delete;

    // Load BF16 drafter weights directly from HF dir (config.json + model.safetensors)
    bool load(const std::string& dir, int max_commit_chunk = 512, bool shortlist = false);
    // Share the immutable device arena only. Each worker owns its KV,
    // scratch, pinned transfer buffers and captured graphs.
    bool init_worker(const DFlash2Drafter& source);
    bool loaded() const { return loaded_; }
    const DFlash2Config& config() const { return cfg_; }
    int num_taps() const { return static_cast<int>(cfg_.target_layer_ids.size()); }
    int max_drafts() const { return cfg_.block_size - 1; }

    // Return tap slot index k in [0..num_taps-1] if Qwen4 layer_idx == target_layer_ids[k] + 1, else -1
    int tap_slot_for_layer(int layer_idx) const {
        for (int k = 0; k < static_cast<int>(cfg_.target_layer_ids.size()); ++k) {
            if (cfg_.target_layer_ids[k] + 1 == layer_idx) return k;
        }
        return -1;
    }

    // Clear KV rings (for new sequence)
    void reset(cudaStream_t s);

    // Commit n target tap rows [n, num_taps * 2048] BF16 at positions pos_start .. pos_start + n - 1
    void commit_taps(const __nv_bfloat16* d_taps, int n, int pos_start, cudaStream_t s);

    // Draft num_draft (1..block_size-1) tokens starting after anchor_tok at position pos.
    // Feed the verifier directly on stream s. Read the returned pinned IDs
    // only after synchronizing that stream and before enqueuing another draft.
    const int32_t* enqueue_draft(int32_t anchor_tok, int pos, const ModelWeights& target_w,
                                 __nv_bfloat16* d_shared_logits, int num_draft,
                                 cudaStream_t s, int32_t* d_verify_ids);

    // Ring snapshot/restore for prefix cache
    size_t ring_bytes() const {
        return static_cast<size_t>(cfg_.num_layers) * 2 * cfg_.ring_cap * cfg_.num_kv_heads * cfg_.head_dim * sizeof(__nv_bfloat16);
    }
    void snapshot_rings(void* dst_dev_or_host, cudaMemcpyKind kind, cudaStream_t s) const;
    void restore_rings(const void* src_dev_or_host, cudaMemcpyKind kind, cudaStream_t s);

private:
    bool loaded_ = false;
    bool shortlist_ = false;
    DFlash2Config cfg_;
    int max_commit_chunk_ = 512;

    bool init_state();
    int proposal_vocab() const { return shortlist_ ? std::min(98304, cfg_.vocab_size) : cfg_.vocab_size; }

    // Device projections are W4. Norms and selector codebooks are BF16.
    std::shared_ptr<void> d_weight_arena_;

    std::shared_ptr<void> selector_host_;

    // Device pointers into the two shared allocations
    QuantLinear fc_weight_;                               // W4 [2048, 10240]
    const __nv_bfloat16* hidden_norm_ = nullptr;          // [2048]
    const __nv_bfloat16* norm_ = nullptr;                 // [2048]
    const __nv_bfloat16* sel_hidden_proj_ = nullptr;      // [256, 2048]
    const __nv_bfloat16* sel_pred_cb_ = nullptr;          // [248320, 256]
    const __nv_bfloat16* sel_succ_cb_ = nullptr;          // [proposal_vocab(), 256]
    std::vector<DFlash2LayerWeights> layers_;

    // Single contiguous KV ring buffer: [num_layers, 2 (K/V), ring_cap, num_kv_heads * head_dim] BF16
    __nv_bfloat16* d_kv_rings_ = nullptr;

    // Scratch buffers
    void* d_scratch_ = nullptr;
    __nv_bfloat16* d_ctx_ = nullptr;        // [max_commit_chunk, 2048]
    __nv_bfloat16* d_ctx_norm_ = nullptr;   // [max_commit_chunk, 2048]
    __nv_bfloat16* d_k_buf_ = nullptr;      // [max_commit_chunk, 256]
    __nv_bfloat16* d_v_buf_ = nullptr;      // [max_commit_chunk, 256]

    __nv_bfloat16* d_x_ = nullptr;          // [8, 2048]
    __nv_bfloat16* d_xn_ = nullptr;         // [8, 2048]
    __nv_bfloat16* d_dyn_ = nullptr;        // [8, 512]
    __nv_bfloat16* d_bh_ = nullptr;         // [8, 2048]
    __nv_bfloat16* d_q_ = nullptr;          // [8, 2048]
    __nv_bfloat16* d_ao_ = nullptr;         // [8, 2048]
    __nv_bfloat16* d_tmp_ = nullptr;        // [8, 2048]
    __nv_bfloat16* d_gate_ = nullptr;       // [8, 6144]
    __nv_bfloat16* d_up_ = nullptr;         // [8, 6144]
    __nv_bfloat16* d_selh_ = nullptr;       // [7, 256]

    int32_t* d_tok_ = nullptr;              // [8]
    int32_t* d_topk_tmp_ids_ = nullptr;     // [7, 64, 16]
    float* d_topk_tmp_vals_ = nullptr;      // [7, 64, 16]
    int32_t* d_topk_ids_ = nullptr;         // [7, 16]
    float* d_topk_vals_ = nullptr;          // [7, 16]
    int32_t* d_out_ids_ = nullptr;          // [7]

    int32_t* d_pos_ = nullptr;              // [1] device pos for CUDA Graph
    int32_t* h_draft_ids_ = nullptr;        // pinned [7]
    cudaGraph_t draft_graph_[8] = {};
    cudaGraphExec_t draft_graph_exec_[8] = {};
    const __nv_bfloat16* graph_logits_ptr_[8] = {};
};

}  // namespace qwen4
