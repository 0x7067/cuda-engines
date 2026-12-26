#pragma once

#include "kernels.cuh"
#include "tokenizer.hpp"
#include "weights.hpp"
#include "dflash2.hpp"
#include "vision.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <deque>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace qwen {

enum class KvCacheType : uint8_t {
    BF16 = 0,
    INT8 = 1,
    WHT4 = 2,
};

inline const char* kv_cache_type_name(KvCacheType t) {
    switch (t) {
        case KvCacheType::INT8: return "int8";
        case KvCacheType::WHT4: return "wht4";
        default: return "bf16";
    }
}

struct TokenLogprob {
    int32_t token = 0;
    float logprob = 0.0f;
    std::vector<std::pair<int32_t, float>> top;
};

struct GenParams {
    static bool valid_temperature(float value);
    void validate_sampling() const;

    int max_tokens = 256;
    float temperature = 0.0f;
    float top_p = 1.0f;
    int top_k = -1;
    float min_p = 0.0f;
    float repetition_penalty = 1.0f;
    float presence_penalty = 0.0f;
    uint64_t seed = 42;
    int mtp_steps = 0;         // 0 = disabled, 1..7 = MTP speculative decoding
    bool spec_suffix = false;  // Lossless hybrid suffix/n-gram speculation
    int reasoning_budget = -1; // -1 = unlimited, >= 0 = close </think> after N thinking tokens
    bool start_in_thinking = false;
    bool return_logprobs = false;
    int top_logprobs = 0;
    bool stop_on_eos = true;
    std::vector<std::string> stop_sequences;
    bool enable_prefix_cache = true;
    const std::vector<PreprocessedImage>* images = nullptr; // Borrowed through synchronous generate.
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
    int draft_proposed_per_pos[8] = {};
    int draft_accepted_per_pos[8] = {};
    int spec_suffix_steps = 0;
    int spec_suffix_proposed = 0;
    int spec_suffix_accepted = 0;
    bool reasoning_budget_triggered = false;
    bool stopped_by_stop_seq = false;
    std::vector<TokenLogprob> logprobs;
};

struct EngineMetricsSnapshot {
    uint64_t kv_blocks_used = 0;
    uint64_t kv_blocks_total = 0;
    uint64_t host_kv_blocks_used = 0;
    uint64_t host_kv_blocks_total = 0;
    uint64_t host_kv_spills_total = 0;
    uint64_t host_kv_restores_total = 0;
    uint64_t prefix_queries_total = 0;
    uint64_t prefix_hits_total = 0;
    uint64_t gen_tokens_live = 0;
    uint64_t draft_proposed_total = 0;
    uint64_t draft_accepted_total = 0;
    uint64_t draft_proposed_pos[8] = {};
    uint64_t draft_accepted_pos[8] = {};
    uint64_t spec_suffix_steps_total = 0;
    uint64_t spec_suffix_accepted_total = 0;
    uint64_t reasoning_budget_hits_total = 0;
};

class QwenEngine {
public:
    enum class Batching { Automatic, Single };
    explicit QwenEngine(Batching batching = Batching::Automatic) : batching_(batching) {}
    ~QwenEngine();

    // Initialize between requests. Reloading discards cached state and
    // detaches DFlash. Reattach it after successful initialization.
    bool init_from_safetensors(const std::string& model_dir, int max_ctx,
                               bool embed_uva, bool load_mtp,
                               KvCacheType kv_type = KvCacheType::BF16,
                               int prefix_cache_slots = 16,
                               double host_kv_gb = 0.0);
    bool init_from_qbin(const std::string& qbin_path, int max_ctx,
                        bool embed_uva, bool load_mtp,
                        KvCacheType kv_type = KvCacheType::BF16,
                        int prefix_cache_slots = 16,
                        double host_kv_gb = 0.0);

    // Attach between requests after target initialization. Success discards
    // any live or cached prefix because it lacks the drafter's KV history.
    bool load_dflash2(const std::string& path);
    bool has_dflash2() const { return dflash2_.loaded(); }
    bool load_vision(const std::string& path) { return vision_.load_vbin(path); }
    bool has_vision() const { return vision_.loaded(); }
    void reset_state();
    void clear_prefix_cache();

    // Forward `tokens` starting at `cur_pos_`, advancing `cur_pos_` by tokens.size().
    // With compute_last_logits compute the final row, or every row for
    // all_logits=true (at most eight tokens, the verifier capacity).
    void forward_tokens(const int32_t* h_tokens, int T, bool compute_last_logits,
                        bool all_logits = false, const std::vector<PreprocessedImage>* images = nullptr);

    GenStats generate(const std::vector<int32_t>& prompt_tokens,
                      const GenParams& params,
                      std::vector<int32_t>& out_tokens,
                      const std::function<bool(int32_t tok, const std::string& text_chunk)>& on_piece = nullptr);

    // Thread-safe continuous-batching entrypoint for concurrent HTTP requests.
    // Runs solo requests on the zero-overhead MTP-5+suffix CUDA-graph fast path,
    // and seamlessly transitions to M=2..4 batched decode when concurrent requests arrive.
    // Returning false from on_admit cancels a queued request before prefill.
    GenStats generate_concurrent(const std::vector<int32_t>& prompt_tokens,
                                 const GenParams& params,
                                 std::vector<int32_t>& out_tokens,
                                 const std::function<bool(int32_t tok, const std::string& text_chunk)>& on_piece = nullptr,
                                 const std::function<bool()>& on_admit = nullptr);

    // Full vocabulary after a forward with compute_last_logits=true, all_logits=false.
    std::vector<float> last_logits() const { return read_logits_row(0); }

    // Logprobs of top-k tokens from last forward pass's last token (or row `row_idx`)
    std::vector<std::pair<int32_t, float>> top_logprobs(int k, int row_idx = 0);

    const Tokenizer& tokenizer() const { return tok_; }
    const ModelWeights& weights() const { return w_; }
    int max_ctx() const { return max_ctx_; }
    int cur_pos() const { return cur_pos_; }
    int max_batch_slots() const { return num_batch_slots_; }
    KvCacheType kv_type() const { return kv_type_; }
    size_t runtime_vram_bytes() const { return runtime_vram_bytes_; }
    int prefix_cache_count() const { return m_prefix_count_.load(std::memory_order_relaxed); }
    EngineMetricsSnapshot metrics_snapshot() const;

private:
    friend struct VerifierTest;
    friend struct CacheLifetimeTest;
    static constexpr int KV_BLOCK_SIZE = 16;
    static constexpr int MAX_CHUNK = 1024;
    static constexpr int MAX_SPEC_K = 7;
    static constexpr int MAX_T_VER = 8;
    static constexpr int MAX_SPILL_BATCH = 32;
    static constexpr int MAX_BATCH_SLOTS = 4;
    static constexpr int MAX_BATCH_SPEC_K = 5;
    static constexpr int MAX_BATCH_SPEC_ROWS = 16; // B=2->K=5(M=12), B=3->K=4(M=15), B=4->K=3(M=16)
    static constexpr int batch_spec_k_for_b(int B) {
        return (B == 2) ? 5 : ((B == 3) ? 4 : 3);
    }

    static constexpr float rand_uniform01(uint64_t& state) {
        uint64_t x = state ? state : 0x9E3779B97F4A7C15ULL;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        state = x;
        const uint64_t bits = (x * 0x2545F4914F6CDD1DULL) >> 11;
        // The GPU consumes binary32. Even a double below one can round
        // to one and reject a draft with the same target probability.
        const float u = static_cast<float>(static_cast<double>(bits) * 0x1p-53);
        return u < 1.0f ? u : 0x1.fffffep-1f;
    }

    // Reserve a complete request even if none of its pages remain shared.
    // The last output stays pending. At least two more outputs must be
    // requested for a speculative launch, which touches up to pos + K + 2
    // (exclusive). A handoff may already hold pages for a longer solo draft.
    static constexpr int batch_pages(int ctx, int prompt, int limit, bool mtp, int held) {
        if (prompt <= 0 || limit <= 0) return held;
        const int extra = mtp && limit >= 3 ? MAX_BATCH_SPEC_K : 0;
        const int64_t end = static_cast<int64_t>(prompt) + limit - 1 + extra;
        const int pages = static_cast<int>(((end < ctx ? end : ctx) + KV_BLOCK_SIZE - 1) / KV_BLOCK_SIZE);
        return held > pages ? held : pages;
    }

    // With at most eight 16-token pages each nonempty split gets one
    // page, including in the 16- and 32-split serial graphs. For a
    // smaller serial grid or a ninth page we need the serial hint.
    static constexpr bool batch_full_splits(int ctx, int max_pos, int rows) {
        return ctx < 64 || max_pos > 8 * KV_BLOCK_SIZE - rows;
    }

    // Each emitted prediction consumes exactly its input row. The last
    // prediction stays pending, even when it matches a draft but the
    // request stops or switches to forced tokens at that point.
    template<class Emit>
    static int consume_verified_batch(std::vector<int32_t>& tokens, int32_t& pending,
                                      const int32_t* drafts, int matched, int32_t bonus,
                                      Emit emit) {
        for (int i = 0; ; ++i) {
            tokens.push_back(pending);
            pending = i == matched ? bonus : drafts[i];
            if (!emit(pending) || i == matched) return i + 1;
        }
    }

    struct KvBlock {
        uint64_t epoch = 1;
        int64_t last_used_tick = 0;
        int ref_count = 0;
        bool sealed = false;
        bool is_active() const { return ref_count > 0; }
    };

    struct KvPoolNode {
        int32_t victim = -1;  // Preferred inactive page, or -1 if all are owned.
        int32_t used = 0;     // Active or sealed pages in this subtree.
    };

    struct BatchSlotArena {
        __nv_bfloat16* conv_buf = nullptr;       // [48, 10240, 3] BF16
        float* ssm_buf = nullptr;                // [48, 48, 128, 128] FP32
        int32_t* d_block_table = nullptr;        // [num_kv_blocks_]
        __nv_bfloat16* d_last_hid = nullptr;     // [5120] BF16 (last accepted hidden state)
        __nv_bfloat16* d_conv_raw_in = nullptr;  // [48, 8, 10240] BF16
        float* d_gdn_decay = nullptr;            // [48, 8, 48] FP32
        float* d_gdn_knorm = nullptr;            // [48, 8, 16, 128] FP32
        float* d_gdn_delta = nullptr;            // [48, 8, 48, 128] FP32
        std::vector<__nv_bfloat16*> conv_state;
        std::vector<float*> ssm_state;
    };

    struct ConcurrentReq {
        const std::vector<int32_t>* prompt_tokens = nullptr;
        GenParams params;
        std::vector<int32_t>* out_tokens = nullptr;
        std::function<bool(int32_t, const std::string&)> on_piece;
        std::function<bool()> on_admit;
        GenStats stats;
        std::exception_ptr error;
        bool done = false;
        std::mutex mu;
        std::condition_variable cv;
    };

    struct SoloHandoff {
        bool active = false;
        int32_t next_tok = 0;
        uint64_t rng = 0;
        bool in_thinking = false;
        int think_tokens = 0;
        int last_ckpt_pos = 0;
        StreamUtf8Decoder utf8_dec;
        std::string accum_text;
        GenStats stats;
        std::chrono::steady_clock::time_point t_prefill;
    };

    struct HostKvSlot {
        uint64_t epoch = 1;
        int64_t last_used_tick = 0;
        bool occupied = false;
    };

    struct PrefixCheckpoint {
        uint64_t id = 0;
        std::vector<int32_t> tokens;
        std::vector<int32_t> block_ids;    // >= 0: VRAM block ID; < 0: -1 - host_slot_id
        std::vector<uint64_t> block_epochs;
        int64_t lru_tick = 0;
        int rope_delta = 0;
        // One pinned allocation shared by the activation and optional draft views.
        std::unique_ptr<uint8_t, decltype(&cudaFreeHost)> storage{nullptr, &cudaFreeHost};
        std::span<uint8_t> dflash_rings;
        bool has_mtp_kv = false;
        bool pinned_keep = false;
        __nv_bfloat16* conv_host = nullptr;     // [48, 10240, 3] pinned host
        float* ssm_host = nullptr;              // [48, 48, 128, 128] pinned host
        __nv_bfloat16* last_hid_host = nullptr; // [5120] pinned host
    };

    const Batching batching_;
    bool runtime_ready_ = false;
    Tokenizer tok_;
    ModelWeights w_;
    DFlash2Drafter dflash2_;
    __nv_bfloat16* d_df_taps_ = nullptr;
    int max_ctx_ = 32768;
    int num_kv_blocks_ = 2048;
    int cur_pos_ = 0;
    int mtp_pos_ = 0;
    int mtp_kv_valid_len_ = 0;
    KvCacheType kv_type_ = KvCacheType::BF16;
    int prefix_cache_slots_ = 16;
    double host_kv_gb_ = 0.0;
    int64_t lru_clock_ = 0;
    uint64_t next_ckpt_id_ = 1;
    size_t runtime_vram_bytes_ = 0;
    std::vector<KvBlock> kv_blocks_;
    std::vector<KvPoolNode> kv_pool_index_;
    std::vector<int32_t> active_blocks_;
    std::vector<int32_t> active_tokens_;
    int32_t* d_block_table_ = nullptr;
    std::vector<PrefixCheckpoint> prefix_checkpoints_;
    bool checkpoints_need_pruning_ = false;
    std::vector<int32_t> think_close_toks_;

    // Host-RAM KV spill pool
    size_t host_kv_page_bytes_ = 0;
    size_t host_kv_slab_pages_ = 512;
    size_t host_kv_max_slots_ = 0;
    std::vector<uint8_t*> host_kv_slabs_;
    std::vector<HostKvSlot> host_slots_;
    uint8_t* host_spill_stage_ = nullptr;
    KvLayerDevPtrs* d_kv_layer_ptrs_ = nullptr;
    int32_t* d_spill_page_ids_ = nullptr;
    int kv_layers_count_ = 0;

    // Live metrics (readable lock-free from /metrics)
    mutable std::atomic<uint64_t> m_kv_used_{0};
    std::atomic<uint64_t> m_kv_total_{0};
    std::atomic<uint64_t> m_host_kv_used_{0};
    std::atomic<uint64_t> m_host_kv_total_{0};
    std::atomic<uint64_t> m_host_spills_{0};
    std::atomic<uint64_t> m_host_restores_{0};
    std::atomic<int> m_prefix_count_{0};
    void publish_prefix_count() {
        m_prefix_count_.store(static_cast<int>(prefix_checkpoints_.size()), std::memory_order_relaxed);
    }
    std::atomic<uint64_t> m_prefix_queries_{0};
    std::atomic<uint64_t> m_prefix_hits_{0};
    std::atomic<uint64_t> m_gen_tokens_live_{0};
    std::atomic<uint64_t> m_draft_proposed_{0};
    std::atomic<uint64_t> m_draft_accepted_{0};
    std::atomic<uint64_t> m_draft_prop_pos_[8]{};
    std::atomic<uint64_t> m_draft_acc_pos_[8]{};
    std::atomic<uint64_t> m_suffix_steps_{0};
    std::atomic<uint64_t> m_suffix_accepted_{0};
    std::atomic<uint64_t> m_reasoning_budget_hits_{0};

    cudaStream_t stream_ = nullptr;
    cudaStream_t ckpt_stream_ = nullptr;
    cudaEvent_t ckpt_ready_ev_ = nullptr;
    cudaEvent_t ckpt_done_ev_ = nullptr;
    bool ckpt_inflight_ = false;
    cudaGraphExec_t graph_t1_ = nullptr;
    cudaGraphExec_t graph_ver_greedy_[MAX_T_VER + 1] = {};
    cudaGraphExec_t graph_ver_sample_[MAX_T_VER + 1] = {};
    cudaGraphExec_t graph_ver_reject_mtp_[MAX_T_VER + 1] = {};
    cudaGraphExec_t graph_ver_reject_dflash_[MAX_T_VER + 1] = {};
    cudaGraphExec_t graph_ver_reject_suf_[MAX_T_VER + 1] = {};
    cudaGraphExec_t graph_mtp_t1_ = nullptr;
    cudaGraphExec_t graph_mtp_draft_greedy_[MAX_SPEC_K + 1] = {};
    cudaGraphExec_t graph_mtp_draft_sample_[MAX_SPEC_K + 1] = {};
    cudaGraphExec_t graph_mtp_sync_greedy_[MAX_T_VER + 1] = {};
    cudaGraphExec_t graph_mtp_sync_sample_[MAX_T_VER + 1] = {};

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

    // GDN States (48 linear layers): contiguous arenas + per-layer views
    __nv_bfloat16* conv_state_buf_ = nullptr; // [48, 10240, 3] BF16
    float* ssm_state_buf_ = nullptr;          // [48, 48, 128, 128] FP32
    std::vector<__nv_bfloat16*> conv_state_;
    std::vector<float*> ssm_state_;

    // Compact speculative verify / commit buffers (replaces conv_hist_ + 576 MiB ssm_hist_)
    __nv_bfloat16* d_conv_raw_in_ = nullptr;  // [48, 8, 10240] BF16
    float* d_gdn_decay_ = nullptr;            // [48, 8, 48] FP32
    float* d_gdn_knorm_ = nullptr;            // [48, 8, 16, 128] FP32
    float* d_gdn_delta_ = nullptr;            // [48, 8, 48, 128] FP32

    // Activation scratch buffers (sized for MAX_CHUNK = 1024 during prefill)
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
    __nv_bfloat16* d_q_gate_ = nullptr;    // [MAX_CHUNK, 12288] (only when unfused)
    __nv_bfloat16* d_k_in_ = nullptr;      // [MAX_CHUNK, 1024]  (only when unfused)
    __nv_bfloat16* d_v_in_ = nullptr;      // [MAX_CHUNK, 1024]  (only when unfused)
    __nv_bfloat16* d_q_rot_ = nullptr;     // [MAX_CHUNK, 6144]
    __nv_bfloat16* d_gate_rot_ = nullptr;  // [MAX_CHUNK, 6144]
    float* d_gqa_split_ = nullptr;         // [8, 24, 32, 258]

    // MLP scratch
    __nv_bfloat16* d_mlp_gate_up_ = nullptr; // [MAX_CHUNK, 34816] (also GDN chunk / KV spill workspace)
    __nv_bfloat16* d_mlp_gate_ = nullptr;    // [MAX_CHUNK, 17408] (only when unfused)
    __nv_bfloat16* d_mlp_up_ = nullptr;      // [MAX_CHUNK, 17408] (only when unfused)
    __nv_bfloat16* d_mlp_act_ = nullptr;     // [MAX_CHUNK, 17408]

    // Logits + argmax + GPU sampling scratch (supports up to M=8 verify rows)
    __nv_bfloat16* d_logits_ = nullptr;      // [MAX_T_VER, VOCAB_SIZE]
    float* d_logits_f32_ = nullptr;          // [VOCAB_SIZE]
    int32_t* d_argmax_out_ = nullptr;        // [MAX_T_VER]
    float* d_argmax_vals_ = nullptr;         // [MAX_T_VER * 256]
    int32_t* d_argmax_idxs_ = nullptr;       // [MAX_T_VER * 256]
    float* d_probs_f32_ = nullptr;           // [MAX_T_VER * VOCAB_SIZE]
    float* d_mtp_probs_f32_ = nullptr;       // [MAX_SPEC_K * MTP_DRAFT_VOCAB]
    float* d_residual_row_ = nullptr;        // [VOCAB_SIZE]
    float* d_sample_scratch_ = nullptr;      // [MAX_T_VER * 16384]
    GpuSampleParams* d_sample_params_ = nullptr; // shared by solo sampled graphs
    int32_t* d_sample_tok_ = nullptr;        // [1]
    float* d_sample_prob_ = nullptr;         // [1]
    float* d_ver_p_ = nullptr;               // [MAX_SPEC_K]
    float* d_spec_u_ = nullptr;              // [MAX_SPEC_K + 1] (K accept uniforms + 1 bonus uniform)
    int32_t* d_spec_accepted_ = nullptr;     // [1]
    int32_t* d_seen_toks_ = nullptr;         // [VOCAB_SIZE], deduplicated

    // One contiguous device snapshot for the asynchronous activation download.
    static constexpr size_t CKPT_CONV = ModelConfig::NUM_LINEAR * 10240ULL * 3 * sizeof(__nv_bfloat16);
    static constexpr size_t CKPT_SSM = ModelConfig::NUM_LINEAR * 48ULL * 128 * 128 * sizeof(float);
    static constexpr size_t CKPT_HID = ModelConfig::HIDDEN_SIZE * sizeof(__nv_bfloat16);
    static constexpr size_t CKPT_BYTES = CKPT_CONV + CKPT_SSM + CKPT_HID;
    uint8_t* d_ckpt_staging_ = nullptr;

    // O(1) 5-gram suffix index covering full max_ctx_ (172K)
    static constexpr uint32_t SUFFIX_HT_SIZE = 1u << 18;
    std::vector<int32_t> suffix_ht_;
    std::vector<int32_t> suffix_prev_;
    int suffix_indexed_len_ = 0;
    std::vector<uint8_t> seen_mask_;         // [VOCAB_SIZE]
    std::vector<int32_t> unique_seen_toks_;
    int32_t mtp_last_synced_tok_ = -1;

    // MTP scratch & graph fixed inputs
    __nv_bfloat16* d_mtp_emb_ = nullptr;     // [MAX_CHUNK, 5120]
    __nv_bfloat16* d_mtp_cat_ = nullptr;     // [MAX_CHUNK, 10240]
    __nv_bfloat16* d_mtp_hid_ = nullptr;     // [MAX_CHUNK, 5120]
    __nv_bfloat16* d_mtp_out_ = nullptr;     // [MAX_CHUNK, 5120]
    __nv_bfloat16* d_mtp_logits_ = nullptr;  // [allocated slots, 40960]
    int32_t* d_mtp_tok_in_ = nullptr;        // [1]
    int32_t* d_mtp_sync_toks_ = nullptr;     // [MAX_T_VER]
    int32_t* d_mtp_pos_in_ = nullptr;        // [1]
    __nv_bfloat16* d_mtp_hid_in_ = nullptr;  // [5120]
    float* d_draft_u_ = nullptr;             // [MAX_T_VER]
    float* d_draft_probs_ = nullptr;         // [MAX_SPEC_K]
    float* d_one_f32_ = nullptr;             // [1] = 1.0f

    std::vector<void*> engine_allocs_;
    void* alloc_dev(size_t bytes);
    void prepare_target_load();
    bool alloc_runtime_buffers(bool need_mtp_buffers);
    void free_graphs();
    void free_runtime_buffers();
    void wait_ckpt_inflight();
    void publish_checkpoint(PrefixCheckpoint&& ck, int reuse, int slot, size_t ring_bytes);
    void reset_suffix_index();
    void update_suffix_index();

    // Paged KV block pool, Host-RAM spill, & multi-session prefix checkpoint management
    void rebuild_kv_pool_index();
    bool prefer_kv_rebuild(size_t changes) const;
    void update_kv_pool_node(int node);
    void refresh_kv_block(int32_t block);
    void release_kv_block(int32_t block, bool defer_refresh = false);
    void init_host_kv_pool();
    void free_host_kv_pool();
    uint8_t* host_slot_ptr(int32_t slot);
    int32_t alloc_host_kv_slot();
    bool spill_coldest_vram_blocks_to_host(int max_pages);
    PrefixCheckpoint* find_prefix_ckpt(uint64_t id);
    PrefixCheckpoint* acquire_prefix_blocks(uint64_t ckpt_id, std::vector<int32_t>& blocks);
    int32_t alloc_kv_block(int32_t replacing = -1);
    void copy_kv_page_dev(int32_t src_blk, int32_t dst_blk);
    void sync_block_table_range(int first_lb, int end_lb);
    void ensure_blocks_writable(int pos_start, int count, bool include_mtp_prev);
    void save_prefix_checkpoint(const std::vector<int32_t>& tokens_prefix, bool has_mtp_kv,
                                bool pinned_keep = false);
    void restore_prefix_checkpoint(uint64_t ckpt_id);
    void prune_invalid_checkpoints();
    void mark_seen_token(int32_t tok);
    void upload_new_seen_tokens(int& uploaded_count);
    void sync_seen_tokens_from_prefix(const std::vector<int32_t>& prefix);

    // Internal forward helpers (T <= MAX_CHUNK, or T==1..8 with d_pos_ for CUDA graph)
    VisionEncoder vision_;
    std::unordered_map<uint64_t, int32_t> image_cache_ids_;
    struct ImagePrefill;
    int32_t* d_rope_delta_ = nullptr;
    int live_rope_delta_ = 0;
    void run_target_layers(int T, int pos_start, bool use_d_pos, bool save_compact,
                           const int3* positions = nullptr);
    void run_target_t1_graph();
    void run_target_ver_graph(int T_ver, bool greedy);
    void run_ver_reject_sample_graph(int T_ver, bool is_suffix);
    void emit_mtp_forward_ops(int T, const int32_t* d_toks, const __nv_bfloat16* d_prev_hids,
                              const int32_t* d_pos_arr, int host_pos_start, const ImagePrefill* vision_input = nullptr);
    void emit_mtp_t1_ops();
    void run_mtp_draft_greedy_graph(int K);
    void run_mtp_draft_sample_graph(int K);
    void run_mtp_sync_graph(int keep_steps, bool sampled);
    void run_mtp_forward_and_draft(const int32_t* h_toks, const __nv_bfloat16* d_prev_hids,
                                   int T, int pos_start, const GenParams* samp,
                                   uint64_t* rng_state, int draft_slot,
                                   int32_t& out_draft_tok, float& out_draft_prob);
    void sample_target_probs_row(int row_idx, const GenParams& params, uint64_t& rng_state,
                                 const float* override_probs, const float* fallback_probs,
                                 int32_t& out_tok, float& out_prob);
    std::vector<float> read_logits_row(int row_idx) const;
    TokenLogprob compute_row_token_logprob(int row_idx, int32_t chosen_tok, int top_k);

    // Continuous batching (2..4 slots) state & helpers
    int num_batch_slots_ = 1;
    std::vector<BatchSlotArena> batch_slots_;
    int32_t* d_pos_batch_ = nullptr; // [MAX_BATCH_SLOTS]
    int32_t* d_mtp_batch_toks_ = nullptr;    // [MAX_BATCH_SLOTS]
    int32_t* d_mtp_batch_pos_ = nullptr;     // [MAX_BATCH_SLOTS]
    __nv_bfloat16* d_mtp_batch_hids_ = nullptr; // [MAX_BATCH_SLOTS, 5120]
    float* d_mtp_batch_probs_ = nullptr;     // [MAX_BATCH_SLOTS * MAX_BATCH_SPEC_K * MTP_DRAFT_VOCAB]
    float* d_mtp_batch_dprobs_ = nullptr;    // [MAX_BATCH_SLOTS * MAX_BATCH_SPEC_K]
    int32_t* d_batch_accepted_ = nullptr;    // [MAX_BATCH_SLOTS]
    int32_t* d_batch_bonus_tok_ = nullptr;   // [MAX_BATCH_SLOTS]
    float* d_batch_draft_u_ = nullptr;       // [MAX_BATCH_SLOTS * MAX_BATCH_SPEC_K]
    float* d_batch_spec_u_ = nullptr;        // [MAX_BATCH_SLOTS * (MAX_BATCH_SPEC_K + 1)]
    cudaGraphExec_t graph_batch_exec_[1 << MAX_BATCH_SLOTS] = {};
    cudaGraphExec_t graph_batch_spec_exec_[2][1 << MAX_BATCH_SLOTS] = {};
    cudaGraphExec_t graph_batch_spec_greedy_[2][1 << MAX_BATCH_SLOTS] = {};
    std::mutex sched_mu_;
    std::condition_variable sched_cv_;
    std::deque<ConcurrentReq*> pending_reqs_;
    std::atomic<int> pending_count_{0};
    bool sched_stop_ = false;
    bool sched_started_ = false;
    std::thread sched_thread_;

    void start_scheduler_if_needed();
    void stop_scheduler();
    void scheduler_loop();
    static bool solo_only(const GenParams& gp) { return gp.images || gp.return_logprobs; }
    int queued_pages(const ConcurrentReq& req) const;
    bool head_fits_locked(int available) const;
    void ensure_blocks_writable_slot(int slot, std::vector<int32_t>& blocks, int pos_start, int count);
    void release_slot_blocks(std::vector<int32_t>& blocks);
    void sync_slot_block_table(int slot, const std::vector<int32_t>& blocks, int first_lb, int end_lb);
    bool restore_prefix_to_slot(int slot, uint64_t ckpt_id, std::vector<int32_t>& out_blocks,
                                std::vector<int32_t>& out_tokens, int& out_pos);
    void save_prefix_from_slot(int slot, const std::vector<int32_t>& tokens,
                               const std::vector<int32_t>& blocks, bool pinned_keep, bool has_mtp_kv);
    void run_target_layers_slot(int slot, int T, int pos_start);
    void run_target_layers_batch(const int* slot_ids, const int* positions, int B, bool use_d_pos = false);
    void run_target_batch_graph(const int* slot_ids, const int* positions, int B);
    void run_target_layers_batch_spec(const int* slot_ids, int B, int T_ver, int kv_hint);
    void run_target_batch_spec_graph(const int* slot_ids, const int* positions, int B, bool long_ctx);
    void run_batch_spec_greedy_full_graph(const int* slot_ids, const int* positions, int B, bool long_ctx);
    void emit_mtp_forward_ops_slot(int slot, int T, const int32_t* d_toks, const __nv_bfloat16* d_prev_hids,
                                   int host_pos_start);
    void emit_mtp_batch_ops(const int* slot_ids, const int* positions, int B,
                            bool use_d_pos = false, int kv_hint = 0);
    GenStats generate_internal(const std::vector<int32_t>& prompt_tokens,
                               const GenParams& params,
                               std::vector<int32_t>& out_tokens,
                               const std::function<bool(int32_t tok, const std::string& text_chunk)>& on_piece,
                               SoloHandoff* handoff,
                               const std::function<bool()>& on_admit = {});
};

}  // namespace qwen
