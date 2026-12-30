#pragma once

#include "config.hpp"
#include "dflash2.hpp"
#include "generation.hpp"
#include "vision.hpp"
#include "weights.hpp"

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <memory>
#include <mutex>
#include <new>
#include <vector>

namespace qwen4 {

struct GpuSampleCandBuf;
struct GpuSampleParams;

struct SamplingParams {
    float temperature = 0.0f;
    float top_p = 0.95f;
    int top_k = 20;
    float min_p = 0.0f;
    float repetition_penalty = 1.0f;
    float presence_penalty = 0.0f;
    uint64_t seed = 42;
    int32_t ban_token = -1;
};

// Qwen4 and Swift chat defaults. Greedy callers still use SamplingParams{}.
inline constexpr SamplingParams chat_sampling_defaults(bool thinking) {
    return {.temperature = thinking ? 1.0f : 0.7f,
            .top_p = thinking ? 0.95f : 0.80f,
            .top_k = 20,
            .min_p = 0.0f,
            .repetition_penalty = 1.0f,
            .presence_penalty = thinking ? 0.0f : 1.5f};
}

int32_t sample_logits_cpu(std::vector<float>& logits, const SamplingParams& p,
                          const std::vector<int32_t>& history, uint64_t& rng_state);

// Shared physical KV cache block pool for multi-worker paged attention.
// Allows N concurrent workers to dynamically share one VRAM KV allocation
// instead of statically dedicating N * max_seq_len KV buffers.
struct PagedKvPool {
    int total_tokens = 0;
    int total_blocks = 0;
    int total_idx_blocks = 0;
    int total_full = 0;
    KvCacheMode kv_mode = KvCacheMode::INT8;

    void* k_cache = nullptr;
    void* v_cache = nullptr;
    uint16_t* k_scale = nullptr;
    uint16_t* v_scale = nullptr;
    __nv_bfloat16* idx_compressed_k = nullptr;  // [total_full, total_idx_blocks, 128]
    size_t kv_layer_bytes_k = 0;
    size_t kv_layer_bytes_v = 0;
    size_t kv_layer_scale_elems = 0;

    std::mutex mu;
    std::vector<int32_t> free_blocks;

    bool init(int total_tokens_req, int total_full_layers, KvCacheMode mode);
    void free_all();
    bool allocate_blocks(int count, std::vector<int32_t>& out);
    void release_blocks(std::vector<int32_t>& blocks);
    ~PagedKvPool() { free_all(); }
};

struct Qwen4State {
    int max_seq = 0;
    int kv_capacity = 0;  // Physical token slots per KV layer, shared or private.
    int max_blocks = 0;  // ceil(max_seq / 4) for QSA compressed keys
    int idx_capacity_blocks = 0;  // Physical compressed indexer blocks per layer, shared or private.
    int cur_pos = 0;
    int num_linear = 0;
    int num_full = 0;
    bool has_mtp = false;
    bool owns_kv = true;
    KvCacheMode kv_mode = KvCacheMode::INT8;

    // GDN states (per linear layer)
    __nv_bfloat16* gdn_conv_state = nullptr;   // [num_linear, 8192, 3]
    float* gdn_ssm_state = nullptr;            // [num_linear, 32, 128, 128] FP32

    // PLE states (layer 1 only)
    int32_t* ple_ctx_ids = nullptr;            // [2] device (prev 2 tokens, init EOS)
    __nv_bfloat16* ple_conv_state = nullptr;   // [8192, 9]

    // QSA KV caches (per full layer + optional 1 MTP layer at index num_full)
    void* k_cache = nullptr;
    void* v_cache = nullptr;
    uint16_t* k_scale = nullptr;               // [total_full, max_seq, 2] FP16 (INT8/WHT4)
    uint16_t* v_scale = nullptr;

    // QSA Indexer caches (per full layer + optional 1 MTP layer)
    __nv_bfloat16* idx_compressed_k = nullptr; // [total_full, max_blocks, 128]
    __nv_bfloat16* idx_tail_k = nullptr;       // [total_full, 4, 128]
    int3* idx_tail_pos = nullptr;              // [total_full, 4]

    // Last 4-stream HC hidden state [HC_HIDDEN_SIZE] (for MTP input!)
    __nv_bfloat16* last_hc_hidden = nullptr;

    bool allocate(int n_linear, int n_full, int max_seq_len, KvCacheMode mode,
                  bool with_mtp, PagedKvPool* kv_pool = nullptr);
    size_t snapshot_bytes(int pos) const;
    void reset(cudaStream_t s = 0);
    void free_all();
    ~Qwen4State() { free_all(); }

    size_t kv_layer_bytes_k = 0;
    size_t kv_layer_bytes_v = 0;
    size_t kv_layer_scale_elems = 0;
};

// Committed target prefix (GDN, PLE, QSA KV/indexer and optional DFlash rings).
struct Qwen4StateSnapshot {
    // Each resize in capture is followed by a complete device overwrite.
    // Default-initialize the bytes instead of zeroing the whole host cache
    // entry. Explicit values and vector copies still construct normally.
    template<class T>
    struct OverwriteAllocator : std::allocator<T> {
        using std::allocator<T>::allocator;
        void construct(T* p) noexcept { ::new (static_cast<void*>(p)) T; }
    };
    using Bytes = std::vector<uint8_t, OverwriteAllocator<uint8_t>>;

    int cur_pos = 0;
    int rope_delta = 0;
    int num_linear = 0;
    int total_full = 0;
    KvCacheMode kv_mode = KvCacheMode::INT8;
    int32_t ple_ctx_host[2] = {ModelConfig::EOS_TOKEN_ID, ModelConfig::EOS_TOKEN_ID};

    Bytes gdn_conv;
    Bytes gdn_ssm;
    Bytes ple_conv;
    Bytes k_cache;
    Bytes v_cache;
    Bytes k_scale;
    Bytes v_scale;
    Bytes idx_compressed_k;
    Bytes idx_tail_k;
    Bytes idx_tail_pos;
    Bytes last_hc_hidden;
    Bytes draft_rings;

    size_t total_bytes() const {
        return gdn_conv.size() + gdn_ssm.size() + ple_conv.size() +
               k_cache.size() + v_cache.size() + k_scale.size() + v_scale.size() +
               idx_compressed_k.size() + idx_tail_k.size() + idx_tail_pos.size() +
               last_hc_hidden.size() + draft_rings.size();
    }
};

class Qwen4Model {
public:
    ~Qwen4Model();

    bool init(const ModelWeights& weights, int max_seq_len, int max_chunk = 64,
              KvCacheMode kv_mode = KvCacheMode::INT8, bool radix_qsa = false,
              bool tensor_prefill = false, PagedKvPool* kv_pool = nullptr,
              bool fast_verify = false);
    void free_all();

    void reset_state();
    void remember_prompt(const std::vector<int32_t>& ids, int32_t greedy);
    bool has_prompt(const std::vector<int32_t>& ids) const { return !ids.empty() && ids == prompt_.ids; }
    bool replay_prompt(const std::vector<int32_t>& ids, int32_t& greedy);
    void remember_chunk(const std::vector<int32_t>& ids);
    size_t matching_chunk(const std::vector<int32_t>& ids) const;
    bool replay_chunk(const std::vector<int32_t>& ids);
    bool has_chunk() const { return !chunk_.ids.empty(); }
    bool uses_paged_kv() const { return kv_pool_ != nullptr; }
    size_t snapshot_bytes(int pos) const {
        return state_.snapshot_bytes(pos) + (dflash2_ ? dflash2_->ring_bytes() : 0);
    }
    bool capture_state_snapshot(Qwen4StateSnapshot& out) const;
    bool restore_state_snapshot(const Qwen4StateSnapshot& snap);

    // Run forward pass on `tokens` [T], updating KV/GDN/PLE states, returning greedy next token ID
    // (and writing last-token logits to `out_logits_host` if non-null).
    int32_t forward_tokens(const int32_t* tokens, int T, std::vector<float>* out_logits_host = nullptr);

    // Intermediate text chunks need no vocabulary projection, argmax, or
    // host synchronization. Keep the input alive until the final forward.
    bool prefill_prefix(const int32_t* tokens, int count) {
        return enqueue_prefill(tokens, count, nullptr, nullptr, nullptr, nullptr, rope_delta_);
    }

    // Fast GPU Top-K sampling helpers (exact match to sample_logits_cpu without 500 KB D2H copy).
    void reset_sampling_seen();
    void mark_sampling_seen(int32_t token_id);
    int32_t sample_last_logits_gpu(const SamplingParams& sp,
                                   const std::vector<int32_t>& gen_history,
                                   uint64_t& rng_state);
    int32_t forward_token_and_sample(int32_t token, const SamplingParams& sp,
                                     const std::vector<int32_t>& gen_history,
                                     uint64_t& rng_state);

    static constexpr int MAX_BATCH_DECODE = 8;

    // Lockstep batched multi-request decode (1 <= B <= MAX_BATCH_DECODE).
    // Use the serial reduction order while sharing launches and weights.
    // Each slot owns its state, stream, sampling history and RNG.
    // On failure discard every participating state before another request.
    static bool forward_batch_decode(
        Qwen4Model* const* slots,
        const int32_t* tokens,
        int B,
        int32_t* out_next_tokens,
        const SamplingParams* const* sp = nullptr,
        const std::vector<int32_t>* const* gen_history = nullptr,
        uint64_t* const* rng_states = nullptr);

    struct BatchVerifyRequest {
        Qwen4Model* model = nullptr;
        int32_t cur_token = 0;
        int num_draft = 0;
        const SamplingParams* sp = nullptr;
        const std::vector<int32_t>* gen_history = nullptr;
        uint64_t* rng = nullptr;
        DraftSchedule* schedule = nullptr;
        std::vector<int32_t> emitted;
        bool ok = false;
    };

    // Lockstep batched multi-request DFlash-2 verification (1 <= B <= MAX_BATCH_DECODE).
    // Overlaps per-slot drafting, packs all B*(1+K_b) target rows into one batched
    // target pass (sharing weight reads across all workers), and commits accepted prefixes.
    static bool forward_batch_verify(BatchVerifyRequest* reqs, int B);

    // Multimodal prefill: encodes `images` with `vision`, splices image embeddings at TOK_IMAGE_PAD
    // positions, and uses 3D M-RoPE coordinates `pos_3d` (if non-null) for QSA + Indexer.
    int32_t forward_multimodal(const int32_t* tokens, int T,
                               const int3* pos_3d,
                               const std::vector<PreprocessedImage>* images,
                               const std::vector<int>* image_starts,
                               const VisionEncoder* vision,
                               int decode_rope_delta,
                               std::vector<float>* out_logits_host = nullptr);

    // Start at the committed target position and advance consecutively.
    // Each chain owns its MTP KV and hidden state. RoPE positions stay absolute.
    int32_t mtp_step(int32_t next_token_id, int mtp_pos, std::vector<float>* out_logits_host = nullptr);

    // Run 1 speculative greedy decode step with up to `num_draft` (1..7) MTP draft tokens.
    // Input: `cur_token` (the already-sampled token to feed at `state_.cur_pos`).
    // Returns all accepted tokens produced in this step (length 1 .. num_draft+1), where the last
    // element is the new `cur_token` for the next step. Default verification
    // matches serial decode. --fast-verify can change logits and tokens.
    std::vector<int32_t> decode_step_mtp_greedy(int32_t cur_token, int num_draft);

    // Attach after target init and before first use. Both must be
    // initialized. The target does not own the drafter.
    bool attach_dflash2(DFlash2Drafter* df);
    DFlash2Drafter* dflash2() const { return dflash2_; }

    // Run 1 speculative greedy decode step using DFlash 2 (num_draft in 1..7).
    // With a schedule, draft its full depth and let it pick how many of the
    // first num_draft proposals to verify. Without one, verify all num_draft.
    // Use default verification for serial decode parity.
    std::vector<int32_t> decode_step_dflash2_greedy(int32_t cur_token, int num_draft = 4,
                                                    DraftSchedule* schedule = nullptr);
    std::vector<int32_t> decode_step_dflash2_sampled(int32_t cur_token, int num_draft,
                                                      const SamplingParams& sp,
                                                      const std::vector<int32_t>& gen_history,
                                                      uint64_t& rng, DraftSchedule* schedule = nullptr);

    // Verify an external draft sequence (e.g. lossless suffix/n-gram speculation, 1..7 drafts).
    // Use default verification for sequential greedy and sampled parity.
    std::vector<int32_t> verify_draft_tokens_greedy(int32_t cur_token, const std::vector<int32_t>& drafts);
    std::vector<int32_t> verify_draft_tokens_sampled(int32_t cur_token, const std::vector<int32_t>& drafts,
                                                     const SamplingParams& sp,
                                                     const std::vector<int32_t>& gen_history,
                                                     uint64_t& rng);

    // Lightweight 5-gram suffix matcher for lossless zero-draft-cost speculative decoding.
    struct SuffixMatcher {
        static constexpr uint32_t HT_SIZE = 1u << 16;
        std::vector<int32_t> tokens;
        std::vector<int32_t> prev;
        std::vector<int32_t> ht;
        size_t indexed = 0;

        void reset(const std::vector<int32_t>& prompt_ids) {
            tokens = prompt_ids;
            prev.assign(tokens.size(), -1);
            ht.assign(HT_SIZE, -1);
            indexed = 0;
            update_index();
        }
        void push(int32_t tok) {
            tokens.push_back(tok);
            prev.push_back(-1);
        }
        static inline uint32_t hash4(int32_t a, int32_t b, int32_t c, int32_t d) {
            uint64_t h = static_cast<uint32_t>(a);
            h = (h * 0x9E3779B97F4A7C15ULL) ^ static_cast<uint32_t>(b);
            h = (h * 0x9E3779B97F4A7C15ULL) ^ static_cast<uint32_t>(c);
            h = (h * 0x9E3779B97F4A7C15ULL) ^ static_cast<uint32_t>(d);
            h ^= h >> 32;
            return static_cast<uint32_t>(h) & (HT_SIZE - 1);
        }
        void update_index() {
            const size_t n = tokens.size();
            if (indexed < 3) indexed = 3;
            while (indexed < n) {
                uint32_t b = hash4(tokens[indexed - 3], tokens[indexed - 2],
                                   tokens[indexed - 1], tokens[indexed]);
                prev[indexed] = ht[b];
                ht[b] = static_cast<int32_t>(indexed);
                ++indexed;
            }
        }
        bool propose(int32_t /*cur_tok*/, int max_drafts, int max_avail_ctx, std::vector<int32_t>& out, int min_match = 4) {
            out.clear();
            const int len = static_cast<int>(tokens.size());
            if (len < 12 || max_drafts < 4 || max_avail_ctx < 4) return false;
            update_index();
            const int32_t* t = tokens.data();
            const int last = len - 1;
            const int32_t c0 = t[last], c1 = t[last - 1], c2 = t[last - 2], c3 = t[last - 3];
            const uint32_t b = hash4(c3, c2, c1, c0);
            int best_p = -1;
            int best_mlen = min_match - 1;
            int hops = 0;
            for (int p = ht[b]; p >= 3 && hops < 16; p = prev[p], ++hops) {
                if (p > last - 4) continue;
                if (t[p] == c0 && t[p - 1] == c1 && t[p - 2] == c2 && t[p - 3] == c3) {
                    int mlen = 4;
                    while (mlen < 32 && p - mlen >= 0 && last - mlen >= 0 &&
                           t[p - mlen] == t[last - mlen]) ++mlen;
                    int avail = last - p;
                    if (avail >= 4 && mlen > best_mlen) {
                        best_mlen = mlen;
                        best_p = p;
                        if (mlen >= 16) break;
                    }
                }
            }
            if (best_p < 0) return false;
            int k_suf = std::min(std::min(max_drafts, last - best_p), max_avail_ctx);
            // Never speculate across EOS / special control tokens (>= 248044) so verify never consumes past EOS.
            for (int i = 0; i < k_suf; ++i) {
                if (t[best_p + 1 + i] >= ModelConfig::EOS_TOKEN_ID) {
                    k_suf = i;
                    break;
                }
            }
            if (k_suf < 4) return false;
            out.assign(t + best_p + 1, t + best_p + 1 + k_suf);
            return true;
        }
    };

    // Run detailed CUDA-event per-component profiling for T=1, T=4 (verify+MTP), and T=64 (prefill).
    void profile_breakdown(int long_ctx_pos = 3000);

    int prefill_chunk_size() const { return max_chunk_; }
    const Qwen4State& state() const { return state_; }
    Qwen4State& state() { return state_; }

private:
    friend struct VerifierTest;
    static constexpr int MAX_MTP_VERIFY = 8;  // 1 base + up to 7 draft tokens

    const ModelWeights* w_ = nullptr;
    DFlash2Drafter* dflash2_ = nullptr;
    bool radix_qsa_ = false;
    // Production defaults. VerifierTest can isolate either rounding change.
    bool chunkwise_gdn_ = true;
    bool tensor_prefill_ = true;
    bool fast_verify_ = false;
    PagedKvPool* kv_pool_ = nullptr;
    int32_t* d_block_table_ = nullptr;
    std::vector<int32_t> h_block_table_;
    bool ensure_paged_blocks(int required_tokens);
    Qwen4State state_;
    int max_chunk_ = 64;
    int rope_delta_ = 0;  // 3D M-RoPE decode offset after multimodal prefill
    cudaStream_t stream_ = nullptr;
    int32_t ple_ctx_host_[2] = {ModelConfig::EOS_TOKEN_ID, ModelConfig::EOS_TOKEN_ID};

    // Reusable activation scratch buffers (sized for max_chunk_)
    int32_t* d_tok_ids_ = nullptr;
    int32_t* d_cur_pos_ = nullptr;
    int3* d_pos_3d_ = nullptr;
    int32_t* d_rope_delta_ = nullptr;
    struct DecodeGraph {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
    };
    // Each combination captures once. Positions and sampling parameters
    // still come from device memory on every replay.
    DecodeGraph decode_graphs_[2][2];  // [sampled][all keys fit]
    DecodeGraph verify_graphs_[2][MAX_MTP_VERIFY + 1];  // [all keys fit][rows]
    // Batch graphs can outlive another worker's allocations. A new init
    // or DFlash attachment changes the pointers encoded by a capture.
    uint64_t capture_id_ = 0;
    struct BatchGraphEntry {
        int B = 0;
        uint64_t ids[MAX_BATCH_DECODE] = {};
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        bool matches(Qwen4Model* const* slots, int width) const {
            if (width != B) return false;
            for (int i = 0; i < B; ++i)
                if (ids[i] != slots[i]->capture_id_) return false;
            return true;
        }
    };
    std::vector<BatchGraphEntry> batch_graphs_;
    struct BatchVerifyGraphEntry {
        int B = 0;
        uint8_t dense_mask = 0;
        uint32_t seen = 0;
        uint64_t ids[MAX_BATCH_DECODE] = {};
        uint8_t rows[MAX_BATCH_DECODE] = {};
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        bool matches(const BatchVerifyRequest* reqs, const int* T_arr, int width, uint8_t dmask) const {
            if (width != B || dmask != dense_mask) return false;
            for (int i = 0; i < B; ++i)
                if (ids[i] != reqs[i].model->capture_id_ || rows[i] != static_cast<uint8_t>(T_arr[i]))
                    return false;
            return true;
        }
    };
    std::vector<BatchVerifyGraphEntry> batch_verify_graphs_;
    int32_t* d_argmax_batch_ = nullptr;
    int32_t* d_argmax_ = nullptr;
    __nv_bfloat16* d_embed_ = nullptr;         // [max_chunk, 2048]
    __nv_bfloat16* d_H_ = nullptr;             // [max_chunk, 8192]
    __nv_bfloat16* d_H_norm_ = nullptr;        // [max_chunk, 8192]
    __nv_bfloat16* d_hc_mid_ = nullptr;        // [max_chunk, 256]
    __nv_bfloat16* d_hc_up_ = nullptr;         // [max_chunk, 8192]
    __nv_bfloat16* d_x_in_ = nullptr;          // [max_chunk, 2048]
    __nv_bfloat16* d_blk_out_ = nullptr;       // [max_chunk, 2048]
    float* d_inject_w_ = nullptr;              // [max_chunk, 4]

    // PLE scratch
    int64_t* d_ple_rows_ = nullptr;            // [max_chunk, 16]
    __nv_bfloat16* d_ple_emb_ = nullptr;       // [max_chunk, 2048]
    __nv_bfloat16* d_ple_k_ = nullptr;         // [max_chunk, 8192]
    __nv_bfloat16* d_ple_v_ = nullptr;         // [max_chunk, 2048]
    __nv_bfloat16* d_ple_g_ = nullptr;         // [max_chunk, 8192]
    __nv_bfloat16* d_ple_gn_ = nullptr;        // [max_chunk, 8192]

    // GDN scratch
    __nv_bfloat16* d_gdn_qkv_ = nullptr;       // [max_chunk, 8192]
    __nv_bfloat16* d_gdn_z_ = nullptr;         // [max_chunk, 4096]
    __nv_bfloat16* d_gdn_a_ = nullptr;         // [max_chunk, 32]
    __nv_bfloat16* d_gdn_b_ = nullptr;         // [max_chunk, 32]
    __nv_bfloat16* d_gdn_core_ = nullptr;      // [max_chunk, 4096]
    __nv_bfloat16* d_gdn_norm_ = nullptr;      // [max_chunk, 4096]

    // QSA scratch
    __nv_bfloat16* d_q_gate_ = nullptr;        // [max_chunk, 8192]
    __nv_bfloat16* d_k_in_ = nullptr;          // [max_chunk, 512]
    __nv_bfloat16* d_v_in_ = nullptr;          // [max_chunk, 512]
    __nv_bfloat16* d_q_ = nullptr;             // [max_chunk, 4096]
    __nv_bfloat16* d_gate_ = nullptr;          // [max_chunk, 4096]
    __nv_bfloat16* d_attn_out_ = nullptr;      // [max_chunk, 4096]
    __nv_bfloat16* d_idx_qk_ = nullptr;        // [max_chunk, 640]
    __nv_bfloat16* d_idx_q_ = nullptr;         // [max_chunk, 512]
    size_t workspace_floats_ = 0;
    void select_qsa(const __nv_bfloat16* keys, const int32_t* device_pos, int pos, int rows,
                    bool dense_qsa = false);
    int32_t* d_idx_sel_ = nullptr;             // [max_chunk, IDX_MAX_SELECTED]
    int32_t* d_idx_nsel_ = nullptr;            // [max_chunk]
    float* d_qsa_split_ = nullptr;             // [MAX_MTP_VERIFY, 16, 32, 260] split-K GQA scratch

    // MoE scratch
    float* d_router_logits_ = nullptr;       // [max_chunk, NUM_EXPERTS]
    int32_t* d_router_done_ = nullptr;         // [1] atomic counter for fused T==1 router
    int32_t* d_moe_ids_ = nullptr;             // [max_chunk, 8]
    float* d_moe_wts_ = nullptr;               // [max_chunk, 8]
    __nv_bfloat16* d_moe_interm_ = nullptr;    // [max_chunk, 8, 512]
    int32_t* d_moe_exp_offsets_ = nullptr;     // [NUM_EXPERTS + 1]
    int32_t* d_moe_sorted_tk_ = nullptr;       // [max_chunk * TOP_K]
    float* d_moe_accum_ = nullptr;             // shared scratch, see init
    __nv_bfloat16* d_sh_gu_ = nullptr;         // [max_chunk, 1024]
    __nv_bfloat16* d_sh_act_ = nullptr;        // [max_chunk, 512]
    __nv_bfloat16* d_sh_out_ = nullptr;        // [max_chunk, 2048]
    float* d_sh_gate_scalar_ = nullptr;        // [max_chunk]

    // Logits & MTP scratch
    __nv_bfloat16* d_logits_ = nullptr;        // [MAX_MTP_VERIFY, vocab_size]
    int mtp_base_ = -1;
    int mtp_next_ = -1;
    __nv_bfloat16* d_mtp_hidden_ = nullptr;  // [HC_HIDDEN_SIZE] proposal chain only
    __nv_bfloat16* d_df_taps_ = nullptr;       // [max_chunk, num_taps, HIDDEN_SIZE]

    // GPU sampling scratch
    uint8_t* d_verify_seen_ = nullptr;         // private speculative prefix mask
    uint8_t* d_seen_mask_ = nullptr;           // [vocab_size]
    int32_t* d_sample_hist_ = nullptr;         // [4096]
    int32_t* d_sample_meta_ = nullptr;         // [4]
    GpuSampleParams* d_sample_params_ = nullptr;
    GpuSampleCandBuf* d_sample_buf_ = nullptr;
    GpuSampleCandBuf* h_sample_buf_ = nullptr; // pinned host memory

    // Speculative verification rollback buffers (compact GDN + PLE + QSA indexer)
    __nv_bfloat16* d_gdn_conv_raw_ = nullptr;  // [num_linear, MAX_MTP_VERIFY, 8192]
    float* d_gdn_c_decay_ = nullptr;           // [num_linear, MAX_MTP_VERIFY, 32]
    float* d_gdn_c_knorm_ = nullptr;           // [num_linear, MAX_MTP_VERIFY, 16, 128]
    float* d_gdn_c_delta_ = nullptr;           // [num_linear, MAX_MTP_VERIFY, 32, 128]
    __nv_bfloat16* d_ple_conv_bak_ = nullptr;  // [8192, 9]
    __nv_bfloat16* d_ple_conv_raw_ = nullptr;  // [MAX_MTP_VERIFY, 8192]
    __nv_bfloat16* d_idx_qk_raw_ = nullptr;    // [num_full, MAX_MTP_VERIFY, 640]

    std::vector<void*> scratch_allocs_;
    struct ResidentState {
        uint8_t* data = nullptr;  // owned by scratch_allocs_
        std::vector<int32_t> ids;
        int32_t ple_ctx[2] = {};
    };
    // A completed prompt can include a partial chunk. Keep the last aligned
    // boundary separately so a follow-up uses the same arithmetic as cold prefill.
    ResidentState prompt_, chunk_;
    bool copy_prompt_state(ResidentState& slot, bool restore);
    int32_t prompt_greedy_ = 0;

    void* alloc_scratch(size_t bytes);
    bool launch_decode_m1(bool sampled);
    void enqueue_decode_m1_body(bool dense_qsa);
    bool enqueue_prefill(const int32_t* tokens, int count, const int3* pos_3d,
                         const std::vector<PreprocessedImage>* images,
                         const std::vector<int>* image_starts, const VisionEncoder* vision,
                         int decode_rope_delta);
    int32_t finish_sample_from_host_buf(const SamplingParams& p, int k,
                                        const std::vector<int32_t>& gen_history,
                                        uint64_t& rng_state, int row = 0);

    std::vector<int32_t> verify_draft_tokens_impl(int32_t cur_token, const std::vector<int32_t>& drafts,
                                                  const SamplingParams* sp,
                                                  const std::vector<int32_t>* gen_history,
                                                  uint64_t& rng, int dflash_depth = 0,
                                                  DraftSchedule* schedule = nullptr);

    void decode_experts(const LayerWeights& lw, int rows);
    void run_layer(const LayerWeights& lw, int layer_idx, int lin_idx, int full_idx,
                   int T, int pos_start, bool capture_verify = false, const int3* d_pos_3d = nullptr,
                   const int32_t* d_pos_start = nullptr, bool collect_taps = true,
                   bool dense_qsa = false);
};

}  // namespace qwen4
