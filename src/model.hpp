#pragma once

#include "tokenizer.hpp"
#include "weights.hpp"

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace qwen {

struct GenParams {
    int max_tokens = 256;
    float temperature = 0.0f;
    float top_p = 1.0f;
    int top_k = -1;
    uint64_t seed = 42;
    int mtp_steps = 0;         // 0 = disabled, 4 = MTP-4 speculative decoding
    bool stop_on_eos = true;
};

struct GenStats {
    int prompt_tokens = 0;
    int gen_tokens = 0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    double first_token_ms = 0.0;
    int draft_proposed = 0;
    int draft_accepted = 0;
};

class QwenEngine {
public:
    ~QwenEngine();

    bool init_from_safetensors(const std::string& model_dir, int max_ctx,
                               bool embed_uva, bool load_mtp);
    bool init_from_qbin(const std::string& qbin_path, int max_ctx,
                        bool embed_uva, bool load_mtp);

    void reset_state();

    // Forward `tokens` starting at `cur_pos_`, advancing `cur_pos_` by tokens.size().
    // If `compute_logits` is true, computes logits for the LAST token (or all tokens if all_logits=true).
    void forward_tokens(const int32_t* h_tokens, int T, bool compute_last_logits,
                        bool all_logits = false);

    GenStats generate(const std::vector<int32_t>& prompt_tokens,
                      const GenParams& params,
                      std::vector<int32_t>& out_tokens,
                      const std::function<bool(int32_t tok, const std::string& text_chunk)>& on_piece = nullptr);

    // Logprobs of top-k tokens from last forward pass's last token (or row `row_idx`)
    std::vector<std::pair<int32_t, float>> top_logprobs(int k, int row_idx = 0);

    const Tokenizer& tokenizer() const { return tok_; }
    const ModelWeights& weights() const { return w_; }
    int max_ctx() const { return max_ctx_; }
    int cur_pos() const { return cur_pos_; }
    size_t runtime_vram_bytes() const { return runtime_vram_bytes_; }

private:
    Tokenizer tok_;
    ModelWeights w_;
    int max_ctx_ = 32768;
    int cur_pos_ = 0;
    int mtp_pos_ = 0;
    size_t runtime_vram_bytes_ = 0;

    cudaStream_t stream_ = nullptr;
    bool graph_t1_captured_ = false;
    cudaGraphExec_t graph_t1_ = nullptr;
    bool graph_t5_captured_ = false;
    cudaGraphExec_t graph_t5_ = nullptr;

    // KV Cache (16 full-attn layers, BF16 [max_ctx, 4, 256]) + 1 MTP layer KV Cache
    std::vector<__nv_bfloat16*> k_cache_;
    std::vector<__nv_bfloat16*> v_cache_;
    __nv_bfloat16* mtp_k_cache_ = nullptr;
    __nv_bfloat16* mtp_v_cache_ = nullptr;

    // GDN States (48 linear layers): conv_state [10240, 3] BF16, ssm_state [48, 128, 128] FP32
    std::vector<__nv_bfloat16*> conv_state_;
    std::vector<float*> ssm_state_;

    // Speculative rollback buffers (allocated lazily if MTP enabled)
    __nv_bfloat16* conv_backup_ = nullptr;  // [48, 10240, 3]
    float* ssm_backup_ = nullptr;           // [48, 48, 128, 128]
    __nv_bfloat16* conv_hist_ = nullptr;    // [48, 5, 10240, 3] (or per-verify replay)
    float* ssm_hist_ = nullptr;             // [48, 5, 48, 128, 128] -> 5 * 144 MiB = 720 MiB

    // Activation scratch buffers (sized for max_batch_ = 512 during prefill)
    static constexpr int MAX_CHUNK = 512;
    int32_t* d_tok_ids_ = nullptr;      // [MAX_CHUNK]
    int32_t* d_pos_ = nullptr;          // [1]
    __nv_bfloat16* d_x_ = nullptr;      // [MAX_CHUNK, 5120] (residual)
    __nv_bfloat16* d_norm_ = nullptr;   // [MAX_CHUNK, 5120]
    __nv_bfloat16* d_last_hid_ = nullptr; // [MAX_CHUNK, 5120] saved post-norm hidden states

    // Linear attn scratch
    __nv_bfloat16* d_lin_qkvz_ = nullptr; // [MAX_CHUNK, 16384]
    __nv_bfloat16* d_lin_qkv_ = nullptr;  // [MAX_CHUNK, 10240]
    __nv_bfloat16* d_lin_z_ = nullptr;    // [MAX_CHUNK, 6144]
    __nv_bfloat16* d_lin_a_ = nullptr;    // [MAX_CHUNK, 48]
    __nv_bfloat16* d_lin_b_ = nullptr;    // [MAX_CHUNK, 48]
    __nv_bfloat16* d_lin_core_ = nullptr; // [MAX_CHUNK, 6144]
    __nv_bfloat16* d_attn_out_ = nullptr; // [MAX_CHUNK, 6144]
    __nv_bfloat16* d_proj_out_ = nullptr; // [MAX_CHUNK, 5120]

    // Full attn scratch
    __nv_bfloat16* d_full_qkv_ = nullptr;  // [MAX_CHUNK, 14336]
    __nv_bfloat16* d_q_gate_ = nullptr;    // [MAX_CHUNK, 12288]
    __nv_bfloat16* d_k_in_ = nullptr;      // [MAX_CHUNK, 1024]
    __nv_bfloat16* d_v_in_ = nullptr;      // [MAX_CHUNK, 1024]
    __nv_bfloat16* d_q_rot_ = nullptr;     // [MAX_CHUNK, 6144]
    __nv_bfloat16* d_gate_rot_ = nullptr;  // [MAX_CHUNK, 6144]
    float* d_gqa_split_ = nullptr;         // [8, 24, 16, 258]

    // MLP scratch
    __nv_bfloat16* d_mlp_gate_up_ = nullptr; // [MAX_CHUNK, 34816]
    __nv_bfloat16* d_mlp_gate_ = nullptr;    // [MAX_CHUNK, 17408]
    __nv_bfloat16* d_mlp_up_ = nullptr;      // [MAX_CHUNK, 17408]
    __nv_bfloat16* d_mlp_act_ = nullptr;     // [MAX_CHUNK, 17408]

    // Logits + argmax scratch (supports up to M=6 rows for verify)
    __nv_bfloat16* d_logits_ = nullptr;      // [6, VOCAB_SIZE]
    float* d_logits_f32_ = nullptr;          // [VOCAB_SIZE]
    int32_t* d_argmax_out_ = nullptr;        // [6]
    float* d_argmax_vals_ = nullptr;         // [6 * 256]
    int32_t* d_argmax_idxs_ = nullptr;       // [6 * 256]

    // MTP scratch
    __nv_bfloat16* d_mtp_emb_ = nullptr;     // [MAX_CHUNK, 5120]
    __nv_bfloat16* d_mtp_cat_ = nullptr;     // [MAX_CHUNK, 10240]
    __nv_bfloat16* d_mtp_hid_ = nullptr;     // [MAX_CHUNK, 5120]
    __nv_bfloat16* d_mtp_out_ = nullptr;     // [MAX_CHUNK, 5120]
    __nv_bfloat16* d_mtp_logits_ = nullptr;  // [40960]

    std::vector<void*> engine_allocs_;
    void* alloc_dev(size_t bytes);
    bool alloc_runtime_buffers(bool need_mtp_buffers);
    void free_runtime_buffers();

    // Internal forward helpers (T <= MAX_CHUNK, or T==1/5 with d_pos_ for CUDA graph)
    void run_target_layers(int T, int pos_start, bool use_d_pos, bool record_hist);
    void run_target_t1_graph();
    void run_target_t5_graph();
    void run_mtp_forward_and_draft(const int32_t* h_toks, const __nv_bfloat16* d_prev_hids,
                                   int T, int pos_start, int32_t& out_draft_tok);
    int32_t sample_from_logits_row(int row_idx, float temp, float top_p, int top_k,
                                   uint64_t& rng_state);
};

}  // namespace qwen
