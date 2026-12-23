#pragma once

#include "weights.hpp"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <string>
#include <vector>

namespace qwen {

struct DFlash2Config {
    int num_layers = 5;
    int hidden_size = 5120;
    int intermediate_size = 17408;
    int num_heads = 32;
    int num_kv_heads = 8;
    int head_dim = 128;
    int block_size = 8;
    int sliding_window = 2048;
    int ring_cap = 2112;
    int conv_group_size = 16;
    static constexpr int selector_rank = 256;
    int selector_top_k = 16;
    int mask_token_id = 248070;
    int vocab_size = 248320;
    float rope_theta = 10000000.0f;
    float rms_eps = 1e-6f;
    bool is_causal = false;
    std::vector<int> target_layer_ids = {5, 19, 33, 47, 61};
};

struct DFlash2LayerWeights {
    const __nv_bfloat16* input_layernorm = nullptr;
    const __nv_bfloat16* post_attention_layernorm = nullptr;
    const __nv_bfloat16* q_norm = nullptr;
    const __nv_bfloat16* k_norm = nullptr;
    const __nv_bfloat16* attn_conv_base = nullptr;
    const __nv_bfloat16* mlp_conv_base = nullptr;
    QuantLinear qkv_proj, o_proj, gate_up_proj, down_proj;
    QuantLinear attn_conv_proj, mlp_conv_proj;
};

class DFlash2Drafter {
public:
    DFlash2Drafter() = default;
    ~DFlash2Drafter();
    DFlash2Drafter(const DFlash2Drafter&) = delete;
    DFlash2Drafter& operator=(const DFlash2Drafter&) = delete;
    static bool pack(const std::string& dir, const std::string& path);
    bool load(const std::string& path, int max_commit_chunk = 1024);
    bool loaded() const { return loaded_; }
    const DFlash2Config& config() const { return cfg_; }
    int num_taps() const { return static_cast<int>(cfg_.target_layer_ids.size()); }
    int max_drafts() const { return cfg_.block_size - 1; }
    int tap_slot_for_layer(int layer_idx) const {
        for (int slot = 0; slot < num_taps(); ++slot)
            if (cfg_.target_layer_ids[slot] + 1 == layer_idx) return slot;
        return -1;
    }
    size_t weight_bytes() const { return weight_arena_bytes_; }
    void reset(cudaStream_t stream);
    void commit_taps(const __nv_bfloat16* taps, int count, int pos, cudaStream_t stream);
    // On the model stream, replace mask IDs with draft IDs directly in
    // the verifier's input. The caller supplies a full eight-token block.
    struct VerifyBuffers {
        __nv_bfloat16* logits;
        int32_t* tokens;
        int32_t* position;
        bool operator==(const VerifyBuffers&) const = default;
    };
    void draft_into(int32_t anchor, int pos, const ModelWeights& target, VerifyBuffers buffers,
                    int count, cudaStream_t stream, float temperature, const float* uniforms);
    void reject(const float* target_probs, const int32_t* drafts, int count, const float* uniforms,
                int32_t* accepted, float* residual, cudaStream_t stream);
    void penalize_verify(__nv_bfloat16* logits, const int32_t* tokens, int rows,
                         const int32_t* seen, int seen_count, float repetition,
                         float presence, cudaStream_t stream);
    size_t ring_bytes() const {
        return static_cast<size_t>(cfg_.num_layers) * 2 * cfg_.ring_cap *
               cfg_.num_kv_heads * cfg_.head_dim * sizeof(__nv_bfloat16);
    }
    void snapshot_rings(void* dst, cudaMemcpyKind kind, cudaStream_t stream) const;
    void restore_rings(const void* src, cudaMemcpyKind kind, cudaStream_t stream);

private:
    friend class QwenEngine;
    void unload() noexcept;

    bool loaded_ = false;
    DFlash2Config cfg_;
    int max_commit_chunk_ = 1024;
    void* d_weight_arena_ = nullptr;
    size_t weight_arena_bytes_ = 0;
    QuantLinear fc_weight_;
    const __nv_bfloat16* hidden_norm_ = nullptr;
    const __nv_bfloat16* norm_ = nullptr;
    const __nv_bfloat16* sel_hidden_proj_ = nullptr;
    const __nv_bfloat16* sel_pred_cb_ = nullptr;
    const __nv_bfloat16* sel_succ_cb_ = nullptr;
    std::vector<DFlash2LayerWeights> layers_;
    __nv_bfloat16* d_kv_rings_ = nullptr;
    void* d_scratch_ = nullptr;
    __nv_bfloat16 *d_proj_, *d_ctx_norm_;
    __nv_bfloat16 *d_x_, *d_xn_, *d_dyn_, *d_bh_, *d_q_, *d_ao_, *d_tmp_;
    __nv_bfloat16 *d_gate_, *d_selh_, *d_gate_up_;
    int32_t *d_topk_tmp_ids_, *d_topk_ids_;
    float *d_topk_tmp_vals_, *d_topk_vals_;
    float *d_draw_, *d_candidate_probs_;
    cudaGraph_t draft_graph_[8] = {};
    cudaGraphExec_t draft_graph_exec_[8] = {};
    VerifyBuffers graph_buffers_[8] = {};
};

}

