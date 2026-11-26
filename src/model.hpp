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

enum class KvCacheType : uint8_t {
    BF16 = 0,
    INT8 = 1,
};

struct GenParams {
    int max_tokens = 256;
    float temperature = 0.0f;
    float top_p = 1.0f;
    int top_k = -1;
    float min_p = 0.0f;
    float repetition_penalty = 1.0f;
    float presence_penalty = 0.0f;
    uint64_t seed = 42;
    int mtp_steps = 0;         // 0 = disabled, 4 = MTP-4 speculative decoding
    bool stop_on_eos = true;
    std::vector<std::string> stop_sequences;
    bool enable_prefix_cache = true;
};

struct GenStats {
    int prompt_tokens = 0;
    int cached_tokens = 0;
    int gen_tokens = 0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    double first_token_ms = 0.0;
    int draft_proposed = 0;
    int draft_accepted = 0;
    bool stopped_by_stop_seq = false;
};

class QwenEngine {
public:
    ~QwenEngine();

    bool init_from_safetensors(const std::string& model_dir, int max_ctx,
                               bool embed_uva, bool load_mtp,
                               KvCacheType kv_type = KvCacheType::BF16,
                               int prefix_cache_slots = 12);
    bool init_from_qbin(const std::string& qbin_path, int max_ctx,
                        bool embed_uva, bool load_mtp,
                        KvCacheType kv_type = KvCacheType::BF16,
                        int prefix_cache_slots = 12);

    void reset_state();
    void clear_prefix_cache();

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
    KvCacheType kv_type() const { return kv_type_; }
    size_t runtime_vram_bytes() const { return runtime_vram_bytes_; }
    int prefix_cache_count() const { return static_cast<int>(prefix_checkpoints_.size()); }

private:
    static constexpr int KV_BLOCK_SIZE = 16;

    struct KvBlock {
        uint64_t epoch = 1;
        int64_t last_used_tick = 0;
        bool in_active = false;
        bool sealed = false;
    };

    struct PrefixCheckpoint {
        std::vector<int32_t> tokens;
        std::vector<int32_t> block_ids;
        std::vector<uint64_t> block_epochs;
        int64_t lru_tick = 0;
        bool has_mtp_kv = false;
        bool pinned_keep = false;
        __nv_bfloat16* conv_host = nullptr;     // [48, 10240, 3] pinned host
        float* ssm_host = nullptr;              // [48, 48, 128, 128] pinned host
        __nv_bfloat16* last_hid_host = nullptr; // [5120] pinned host
    };

    Tokenizer tok_;
    ModelWeights w_;
    int max_ctx_ = 32768;
    int num_kv_blocks_ = 2048;
    int cur_pos_ = 0;
    int mtp_pos_ = 0;
    int mtp_kv_valid_len_ = 0;
    KvCacheType kv_type_ = KvCacheType::BF16;
    int prefix_cache_slots_ = 12;
    int64_t lru_clock_ = 0;
    size_t runtime_vram_bytes_ = 0;
    std::vector<KvBlock> kv_blocks_;
    std::vector<int32_t> active_blocks_;
    std::vector<int32_t> active_tokens_;
    int32_t* d_block_table_ = nullptr;
    std::vector<PrefixCheckpoint> prefix_checkpoints_;

    cudaStream_t stream_ = nullptr;
    bool graph_t1_captured_ = false;
    cudaGraphExec_t graph_t1_ = nullptr;
    bool graph_t5_greedy_captured_ = false;
    cudaGraphExec_t graph_t5_greedy_ = nullptr;
    bool graph_t5_sample_captured_ = false;
    cudaGraphExec_t graph_t5_sample_ = nullptr;
    bool graph_mtp_t1_captured_ = false;
    cudaGraphExec_t graph_mtp_t1_ = nullptr;
    bool graph_mtp_draft3_greedy_captured_ = false;
    cudaGraphExec_t graph_mtp_draft3_greedy_ = nullptr;

    // Paged KV Cache (16 full-attn layers + 1 MTP layer): BF16 or INT8+FP16 scale
    std::vector<__nv_bfloat16*> k_cache_;
    std::vector<__nv_bfloat16*> v_cache_;
    __nv_bfloat16* mtp_k_cache_ = nullptr;
    __nv_bfloat16* mtp_v_cache_ = nullptr;

    std::vector<int8_t*> k_cache_i8_;
    std::vector<int8_t*> v_cache_i8_;
    std::vector<uint16_t*> k_scale_;
    std::vector<uint16_t*> v_scale_;
    int8_t* mtp_k_cache_i8_ = nullptr;
    int8_t* mtp_v_cache_i8_ = nullptr;
    uint16_t* mtp_k_scale_ = nullptr;
    uint16_t* mtp_v_scale_ = nullptr;

    // GDN States (48 linear layers): conv_state [10240, 3] BF16, ssm_state [48, 128, 128] FP32
    std::vector<__nv_bfloat16*> conv_state_;
    std::vector<float*> ssm_state_;

    // Speculative rollback history (4 slots: 0..3; keep_steps==5 needs no rollback copy)
    __nv_bfloat16* conv_hist_ = nullptr;    // [48, 4, 10240, 3]
    float* ssm_hist_ = nullptr;             // [48, 4, 48, 128, 128]

    // Activation scratch buffers (sized for max_batch_ = 512 during prefill)
    static constexpr int MAX_CHUNK = 512;
    int32_t* d_tok_ids_ = nullptr;      // [MAX_CHUNK]
    int32_t* d_pos_ = nullptr;          // [1]
    __nv_bfloat16* d_x_ = nullptr;      // [MAX_CHUNK, 5120] (residual)
    __nv_bfloat16* d_norm_ = nullptr;   // [MAX_CHUNK, 5120]
    __nv_bfloat16* d_last_hid_ = nullptr;     // [MAX_CHUNK, 5120] saved post-norm hidden states
    __nv_bfloat16* d_cur_last_hid_ = nullptr; // [5120] hidden state at cur_pos_ - 1

    // Linear attn scratch
    __nv_bfloat16* d_lin_qkvz_ = nullptr; // [MAX_CHUNK, 16384]
    __nv_bfloat16* d_lin_qkv_ = nullptr;  // [MAX_CHUNK, 10240] (only allocated when !has_fused_qkv)
    __nv_bfloat16* d_lin_z_ = nullptr;    // [MAX_CHUNK, 6144]  (only allocated when !has_fused_qkv)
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
    float* d_gqa_split_ = nullptr;         // [8, 24, 32, 258]

    // MLP scratch
    __nv_bfloat16* d_mlp_gate_up_ = nullptr; // [MAX_CHUNK, 34816] (also GDN chunk workspace)
    __nv_bfloat16* d_mlp_gate_ = nullptr;    // [MAX_CHUNK, 17408]
    __nv_bfloat16* d_mlp_up_ = nullptr;      // [MAX_CHUNK, 17408]
    __nv_bfloat16* d_mlp_act_ = nullptr;     // [MAX_CHUNK, 17408]

    // Logits + argmax + GPU sampling scratch (supports up to M=6 rows)
    __nv_bfloat16* d_logits_ = nullptr;      // [6, VOCAB_SIZE]
    float* d_logits_f32_ = nullptr;          // [VOCAB_SIZE]
    int32_t* d_argmax_out_ = nullptr;        // [6]
    float* d_argmax_vals_ = nullptr;         // [6 * 256]
    int32_t* d_argmax_idxs_ = nullptr;       // [6 * 256]
    float* d_probs_f32_ = nullptr;           // [5 * VOCAB_SIZE]
    float* d_mtp_probs_f32_ = nullptr;       // [4 * MTP_DRAFT_VOCAB]
    float* d_residual_row_ = nullptr;        // [VOCAB_SIZE]
    float* d_sample_scratch_ = nullptr;      // [5 * 16384]
    int32_t* d_sample_tok_ = nullptr;        // [1]
    float* d_sample_prob_ = nullptr;         // [1]
    float* d_ver_p_ = nullptr;               // [4]
    int32_t* d_seen_toks_ = nullptr;         // [MAX_SEEN_CAP]
    static constexpr int MAX_SEEN_CAP = 32768;
    std::vector<uint8_t> seen_mask_;         // [VOCAB_SIZE]
    std::vector<int32_t> unique_seen_toks_;
    int32_t mtp_last_synced_tok_ = -1;

    // MTP scratch & graph fixed inputs
    __nv_bfloat16* d_mtp_emb_ = nullptr;     // [MAX_CHUNK, 5120]
    __nv_bfloat16* d_mtp_cat_ = nullptr;     // [MAX_CHUNK, 10240]
    __nv_bfloat16* d_mtp_hid_ = nullptr;     // [MAX_CHUNK, 5120]
    __nv_bfloat16* d_mtp_out_ = nullptr;     // [MAX_CHUNK, 5120]
    __nv_bfloat16* d_mtp_logits_ = nullptr;  // [40960]
    int32_t* d_mtp_tok_in_ = nullptr;        // [1]
    int32_t* d_mtp_pos_in_ = nullptr;        // [1]
    __nv_bfloat16* d_mtp_hid_in_ = nullptr;  // [5120]
    float* d_draft_u_ = nullptr;             // [4]
    float* d_draft_probs_ = nullptr;         // [4]

    std::vector<void*> engine_allocs_;
    void* alloc_dev(size_t bytes);
    bool alloc_runtime_buffers(bool need_mtp_buffers);
    void free_runtime_buffers();

    // Paged KV block pool & multi-session prefix checkpoint management
    void clear_active_block_flags();
    int32_t alloc_kv_block();
    void copy_kv_page_dev(int32_t src_blk, int32_t dst_blk);
    void sync_block_table_range(int first_lb, int end_lb);
    void ensure_blocks_writable(int pos_start, int count, bool include_mtp_prev);
    void save_prefix_checkpoint(const std::vector<int32_t>& tokens_prefix, bool has_mtp_kv,
                                bool pinned_keep = false);
    void restore_prefix_checkpoint(const PrefixCheckpoint& ckpt);
    void prune_invalid_checkpoints();
    void mark_seen_token(int32_t tok);
    void upload_new_seen_tokens(int& uploaded_count);
    void sync_seen_tokens_from_prefix(const std::vector<int32_t>& prefix);

    // Internal forward helpers (T <= MAX_CHUNK, or T==1/5 with d_pos_ for CUDA graph)
    void run_target_layers(int T, int pos_start, bool use_d_pos, bool record_hist);
    void run_target_t1_graph();
    void run_target_t5_greedy_graph();
    void run_target_t5_sample_graph();
    void emit_mtp_t1_ops();
    void run_mtp_t1_graph();
    void run_mtp_draft3_greedy_graph();
    void run_mtp_forward_and_draft(const int32_t* h_toks, const __nv_bfloat16* d_prev_hids,
                                   int T, int pos_start, const GenParams* samp,
                                   uint64_t* rng_state, int draft_slot,
                                   int32_t& out_draft_tok, float& out_draft_prob);
    void sample_target_probs_row(int row_idx, const GenParams& params, uint64_t& rng_state,
                                 const float* override_probs, const float* fallback_probs,
                                 int32_t& out_tok, float& out_prob);
};

}  // namespace qwen
