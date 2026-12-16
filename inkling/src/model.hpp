#pragma once

#include "tokenizer.hpp"
#include "vision.hpp"
#include "weights.hpp"

#include <cuda_fp16.h>
#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

namespace inkling {

struct GenerateParams {
    int max_tokens = 32768;
    int reasoning_budget = 4096;   // Inkling-2-Mini-Unbound v3 card: 4096 thinking tokens; <=0 disables
    float temperature = 0.6f;      // v3 card recommendation
    float top_p = 1.0f;
    int top_k = 0;
    float min_p = 0.02f;           // 200K softcapped vocab tail protection (caller can override)
    float repetition_penalty = 1.0f;
    uint64_t seed = 0;             // 0 = random
    bool use_dspark = true;
    std::vector<int32_t> stop_token_ids;
};

struct GenerateResult {
    std::vector<int32_t> token_ids;
    int prompt_tokens = 0;
    int cached_tokens = 0;
    int completion_tokens = 0;
    int dspark_draft_tokens = 0;
    int dspark_accepted_tokens = 0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    std::string finish_reason = "stop";
};

struct EngineStats {
    std::atomic<uint64_t> requests_total{0};
    std::atomic<uint64_t> requests_active{0};
    std::atomic<uint64_t> prompt_tokens_total{0};
    std::atomic<uint64_t> cached_tokens_total{0};
    std::atomic<uint64_t> generated_tokens_total{0};
    std::atomic<uint64_t> dspark_draft_total{0};
    std::atomic<uint64_t> dspark_accepted_total{0};
    std::atomic<uint64_t> prefill_us_total{0};
    std::atomic<uint64_t> decode_us_total{0};
    std::atomic<int64_t> kv_pages_total{0};
    std::atomic<int64_t> kv_pages_used{0};
};

class InklingModel {
public:
    InklingModel();
    ~InklingModel();

    bool init(const std::string& ibin_path,
              const std::string& tokenizer_json_path,
              int max_model_len = 262144,
              bool enable_dspark = true,
              int default_reasoning_budget = 4096,
              size_t host_kv_budget_mb = 12288,
              const std::string& lora_path = "",
              float lora_scale = 0.0f);

    // Run single-request generation (thread-safe serialized on GPU)
    // Callback returns false to abort generation early (e.g., client disconnect)
    GenerateResult generate(const std::vector<int32_t>& prompt_ids,
                            const GenerateParams& params,
                            const std::function<bool(int32_t)>& on_token = nullptr,
                            const std::vector<PreprocessedImage>* images = nullptr);

    bool has_vision() const { return vision_.loaded(); }

    // Run kernel/phase benchmark (T=1, T=8, draft_propose, pp=512, pp=2048)
    void run_profile_bench();

    const Tokenizer& tokenizer() const { return tokenizer_; }
    const EngineStats& stats() const { return stats_; }
    int max_model_len() const { return max_model_len_; }
    int default_reasoning_budget() const { return default_reasoning_budget_; }
    bool dspark_enabled() const { return dspark_enabled_; }

private:
    friend struct TargetTrace;  // Full-vocabulary regression test, no serving API.
    static constexpr int PAGE_SIZE = 16;
    static constexpr int SWA_CAP = 1536;  // >= 1024 + MAX_PREFILL_CHUNK (512)
    static constexpr int MAX_PREFILL_CHUNK = 512;

    // 48 logical layer visits: 8 global visits (layers 5, 11x3, 17x3, 23), 40 local visits
    struct VisitInfo {
        int layer_id = 0;
        int pass_idx = 0;
        bool is_local = true;
        int local_slot = -1;   // 0..39 for local visits
        int global_slot = -1;  // 0..7 for global visits
    };

    struct SequenceState {
        std::vector<int32_t> tokens;
        std::vector<uint64_t> image_hashes;
        std::vector<int32_t> global_pages;
        // Rolling conv states & local SWA KV ring buffers live directly on GPU for active sequence
    };

    struct SavedSession {
        std::vector<int32_t> tokens;
        std::vector<uint64_t> image_hashes;
        int num_pages = 0;
        std::vector<uint8_t> global_kv_data;  // 8 * 2 * num_pages * PAGE_SIZE * 8 * 64 bytes (WHT-KV4)
        std::vector<uint8_t> global_kv_scale; // 8 * 2 * num_pages * PAGE_SIZE * 8 * 2 bytes (FP16 scales)
        std::vector<uint8_t> draft_gkv;       // 2 * num_pages * PAGE_SIZE * 8 * 128 bytes (FP8, if dspark)
        std::vector<uint8_t> local_kv;        // 40 * 2 * active_swa * 8 * 128 * 2 bytes (BF16)
        std::vector<uint8_t> draft_lkv;       // 4 * active_dswa * 8 * 128 * 2 bytes (BF16, if dspark)
        std::vector<uint8_t> hidden_conv;
        std::vector<uint8_t> kv_conv;
        std::vector<uint8_t> last_dflare;     // 4 * 2304 * 2 bytes
        uint64_t lru_tick = 0;
        size_t total_bytes() const {
            return global_kv_data.size() + global_kv_scale.size() + draft_gkv.size() +
                   local_kv.size() + draft_lkv.size() + hidden_conv.size() +
                   kv_conv.size() + last_dflare.size();
        }
    };

    void copy_d2h_staged(void* dst_host, const void* src_dev, size_t bytes);
    void copy_h2d_staged(void* dst_dev, const void* src_host, size_t bytes);
    void save_current_session_to_host();
    bool restore_best_session_from_host(const std::vector<int32_t>& prompt_ids,
                                        const std::vector<uint64_t>& cur_image_hashes,
                                        int& out_common);

    bool allocate_kv_and_workspace();
    void free_all();

    void reset_sequence();
    bool ensure_pages_for_len(int needed_len);
    void stage_inputs(const int32_t* tokens, int count, int position);

    // Core target forward pass for tokens[0..T-1] starting at `start_pos`
    // Computes logits_f32 [T, VOCAB_SIZE] (softcapped) on GPU and captures 4 DFlare taps [4, T, H]
    // When `record_verify_hist` is true (T <= 8), records conv histories for zero-cost rollback!
    struct ImgSpan {
        int chunk_offset;   // token index within current chunk [0..T-1]
        int img_offset;     // token index within d_img_embeds
        int count;
    };

    void forward_target(const int32_t* h_tokens, int T, int start_pos,
                        bool compute_all_logits, bool record_verify_hist = false,
                        const __nv_bfloat16* d_img_embeds = nullptr,
                        const std::vector<ImgSpan>* img_spans = nullptr,
                        bool use_graph = true);
    void forward_target_body(int T, int start_pos, const int32_t* d_start_pos,
                             bool compute_all_logits, bool record_verify_hist,
                             const __nv_bfloat16* d_img_embeds = nullptr,
                             const std::vector<ImgSpan>* img_spans = nullptr);

    // Store DFlare context K/V for positions [start_pos, start_pos + T) into draft caches
    void draft_store_context(int T, int start_pos);

    // Propose 7 speculative tokens using DSpark 3-layer draft + folded Markov head (CUDA-graph accelerated!)
    void draft_propose(int32_t anchor_token, int anchor_pos, int32_t out_spec[7]);
    void draft_propose_body();

    // Fused single-CUDA-graph DSpark propose + 8-token target verify with ZERO mid-step host sync.
    // Writes proposed spec[0..6] asynchronously into h_spec_pinned_[0..6] and target logits into ws_logits_[0..7].
    void draft_propose_and_verify(int32_t anchor_token, int anchor_pos);

    // Zero-cost exact conv-state commit after speculative verification (`commit_count` in 1..8)
    void commit_conv_verify(int commit_count);

    // Sample one token on CPU from FP32 logits [unpadded_vocab]
    int32_t sample_token(const float* logits, const GenerateParams& params,
                         const std::vector<int32_t>& history, uint64_t& rng_state);

    InklingWeights weights_;
    VisionEncoder vision_;
    Tokenizer tokenizer_;
    EngineStats stats_;
    std::mutex gpu_mu_;

    cudaStream_t stream_ = nullptr;
    int max_model_len_ = 262144;
    int default_reasoning_budget_ = 4096;
    bool dspark_enabled_ = true;

    VisitInfo visits_[InklingConfig::NUM_VISITS];
    int num_local_visits_ = 0;   // 40
    int num_global_visits_ = 0;  // 8

    // Global paged KV cache (Rademacher WHT-KV4: 64 B nibbles + 2 B FP16 scale per 128-dim vector = 8.25 KiB/tok)
    // Laid out per global_slot for contiguous access:
    //   global_k_data_[g]:  [num_pages, PAGE_SIZE, 8, 64] uint8_t
    //   global_k_scale_[g]: [num_pages, PAGE_SIZE, 8] __half
    int total_pages_ = 0;
    uint8_t* global_kv_data_pool_ = nullptr;
    __half* global_kv_scale_pool_ = nullptr;
    uint8_t* global_k_data_[8] = {};
    uint8_t* global_v_data_[8] = {};
    __half* global_k_scale_[8] = {};
    __half* global_v_scale_[8] = {};

    // Local SWA-1024 ring KV cache (exact BF16): [40_local_visits, 2(K/V), SWA_CAP, 8, 128] (~240 MiB)
    __nv_bfloat16* local_kv_pool_ = nullptr;
    __nv_bfloat16* local_k_bf16_[40] = {};
    __nv_bfloat16* local_v_bf16_[40] = {};

    // Conv states for all 48 visits:
    //   hidden conv states (attn_sconv, mlp_sconv): [48, 2, 3, 2304] BF16 (~1.3 MiB)
    //   kv conv states (k_sconv, v_sconv):          [48, 2, 3, 1024] BF16 (~0.6 MiB)
    //   verify histories for zero-cost rollback:    [48, 2, 11, 2304] + [48, 2, 11, 1024] (~7.1 MiB)
    __nv_bfloat16* hidden_conv_states_ = nullptr;
    __nv_bfloat16* kv_conv_states_ = nullptr;
    __nv_bfloat16* hidden_conv_hist_ = nullptr;
    __nv_bfloat16* kv_conv_hist_ = nullptr;

    // DSpark draft KV caches:
    //   draft layers 0, 2 (local): ring buffer [2, 2(K/V), SWA_CAP, 8, 128] BF16 (~12 MiB)
    //   draft layer 1 (global): paged [num_pages, 2(K/V), PAGE_SIZE, 8, 128] FP8 E4M3 (2.00 KiB/tok)
    __nv_bfloat16* draft_local_kv_pool_ = nullptr;
    __nv_bfloat16* draft_local_k_[2] = {};
    __nv_bfloat16* draft_local_v_[2] = {};
    uint8_t* draft_global_k_fp8_ = nullptr;
    uint8_t* draft_global_v_fp8_ = nullptr;

    // Device page table & dynamic step metadata for CUDA Graph replay
    int32_t* d_page_table_ = nullptr;
    int32_t* d_token_ids_ = nullptr;
    int32_t* d_step_pos_ = nullptr;
    int32_t* d_argmax_ = nullptr;
    float* d_spec_probs_ = nullptr;              // [7]
    cudaGraphExec_t graph_t1_exec_ = nullptr;
    cudaGraphExec_t graph_t8_exec_ = nullptr;
    cudaGraphExec_t graph_draft_exec_ = nullptr;
    cudaGraphExec_t graph_dspark_step_exec_ = nullptr;

    // Activation scratch workspace (sized for MAX_PREFILL_CHUNK tokens)
    void* scratch_arena_ = nullptr;
    __nv_bfloat16* ws_stack_ = nullptr;          // [5, MAX_T, 2304]
    __nv_bfloat16* ws_prelude_partial_ = nullptr;// [MAX_T, 2304]
    __nv_bfloat16* ws_bank_ = nullptr;           // [2, MAX_T, 2304]
    float* ws_prelude_dest_ = nullptr;           // [MAX_T, 2304]
    float* ws_inputs_f32_ = nullptr;             // [3, MAX_T, 2304]
    float* ws_messages_f32_ = nullptr;           // [4, MAX_T, 2304]
    float* ws_mlp_dest_f32_ = nullptr;           // [MAX_T, 2304]
    __nv_bfloat16* ws_inputs_bf16_ = nullptr;    // [3, MAX_T, 2304]
    __nv_bfloat16* ws_pair_bf16_ = nullptr;      // [3, MAX_T, 4608]
    __nv_bfloat16* ws_ctrl_hid_ = nullptr;       // [3, MAX_T, 64]
    float* ws_ctrl_gf_ = nullptr;                // [3, MAX_T, 4608]
    __nv_bfloat16* ws_qkvr_ = nullptr;           // [MAX_T, 8600]
    __nv_bfloat16* ws_k_sep_ = nullptr;          // [MAX_T, 1024]
    __nv_bfloat16* ws_v_sep_ = nullptr;          // [MAX_T, 1024]
    __nv_bfloat16* ws_k_dyn_ = nullptr;          // [MAX_T, 32]
    __nv_bfloat16* ws_v_dyn_ = nullptr;          // [MAX_T, 32]
    __nv_bfloat16* ws_q_clip_ = nullptr;         // [MAX_T, 3072]
    __nv_bfloat16* ws_r_clip_ = nullptr;         // [MAX_T, 384]
    __nv_bfloat16* ws_rel_bias_ = nullptr;       // [MAX_T, 24, 1024]
    __nv_bfloat16* ws_attn_out_ = nullptr;       // [MAX_T, 3072]
    __nv_bfloat16* ws_wo_out_ = nullptr;         // [MAX_T, 2304]
    __nv_bfloat16* ws_attn_sconv_ = nullptr;     // [MAX_T, 2304]
    __nv_bfloat16* ws_mlp_in_ = nullptr;         // [MAX_T, 2304]
    float* ws_router_logits_ = nullptr;          // [MAX_T, 128]
    int32_t* ws_topk_ids_ = nullptr;             // [MAX_T, 8]
    float* ws_topk_weights_ = nullptr;           // [MAX_T, 8]
    int32_t* ws_exp_offsets_ = nullptr;          // [129]
    int32_t* ws_exp_sorted_ts_ = nullptr;        // [MAX_T * 8]
    __nv_bfloat16* ws_moe_inter_ = nullptr;      // [MAX_T * 8, 1152]
    __nv_bfloat16* ws_moe_w2_slots_ = nullptr;   // [MAX_T * 8, 2304]
    __nv_bfloat16* ws_moe_out_ = nullptr;        // [MAX_T, 2304]
    float* ws_split_out_ = nullptr;              // [8 * 24, 32, 128]
    float* ws_split_lse_ = nullptr;              // [8 * 24, 32]
    __nv_bfloat16* ws_dflare_taps_[4] = {};      // 4 x [MAX_T, 2304]
    __nv_bfloat16* ws_dflare_ctx_ = nullptr;     // [MAX_T, 2304]
    __nv_bfloat16* ws_draft_kv_ctx_ = nullptr;   // [MAX_T, 2048]
    __nv_bfloat16* ws_draft_res_ = nullptr;      // [8, 2304]
    __nv_bfloat16* ws_draft_x_ = nullptr;        // [8, 2304]
    __nv_bfloat16* ws_draft_qkv_ = nullptr;      // [8, 5120]
    __nv_bfloat16* ws_draft_ao_ = nullptr;       // [8, 3072]
    __nv_bfloat16* ws_draft_gu_ = nullptr;       // [8, 18432]
    __nv_bfloat16* ws_draft_act_ = nullptr;      // [8, 9216]
    __nv_bfloat16* ws_markov_in_ = nullptr;      // [7, 4608]
    float* ws_markov_ctx_ = nullptr;             // [7, 768]
    __nv_bfloat16* ws_markov_state_[2] = {};     // 2 x [256]
    __nv_bfloat16* ws_markov_latent_ = nullptr;  // [256]
    float* ws_draft_base_logits_ = nullptr;      // [7, VOCAB_SIZE]
    float* ws_logits_ = nullptr;                 // [8, VOCAB_SIZE]

    // Pinned host staging for logits, tokens, and pipelined session save/restore (64 MiB ring)
    static constexpr int STAGE_SLOTS = 4;
    static constexpr size_t STAGE_CHUNK_BYTES = 16ull * 1024 * 1024;
    float* h_logits_ = nullptr;                  // [8, VOCAB_SIZE]
    struct Input {
        int32_t tokens[MAX_PREFILL_CHUNK];
        int32_t position;
    };
    Input* inputs_ = nullptr;                  // [STAGE_SLOTS]
    cudaEvent_t copied_[STAGE_SLOTS] = {};
    int input_slot_ = 0;
    int32_t* h_argmax_pinned_ = nullptr;         // [8]
    int32_t* h_spec_pinned_ = nullptr;           // [7]
    float* h_spec_probs_pinned_ = nullptr;       // [7]
    uint8_t* h_stage_pinned_ = nullptr;          // [STAGE_SLOTS * STAGE_CHUNK_BYTES]
    cudaEvent_t stage_events_[STAGE_SLOTS] = {};

    SequenceState seq_;
    std::vector<SavedSession> saved_sessions_;
    size_t host_kv_budget_bytes_ = 12ull * 1024 * 1024 * 1024;
    size_t host_kv_used_bytes_ = 0;
    uint64_t host_lru_clock_ = 0;
};

}  // namespace inkling
