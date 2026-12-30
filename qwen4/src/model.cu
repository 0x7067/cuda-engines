#include <chrono>
#include "model.hpp"
#include "kernels.cuh"
#include "../../common/causal_conv.cuh"

#include <algorithm>
#include <array>
#include <atomic>
#include <type_traits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>

namespace qwen4 {

// GPU compaction may deliver candidates in any order or overflow and
// fall back to all V scores. Both cases must use the same tie order,
// filtering, and RNG consumption. The ordinary path uses stack scratch.
static inline int sample_top_k(const SamplingParams& p, int V) {
    return (p.temperature <= 1e-5f)
        ? 1
        : ((p.top_k > 0 && p.top_k < V) ? p.top_k : std::min(V, 256));
}

static inline int sample_top_k_fetch(const SamplingParams& p, int V) {
    int k = sample_top_k(p, V);
    if (p.ban_token >= 0 && k < V) ++k;
    return k;
}

static int32_t finish_candidates(const SamplingParams& p, uint64_t& rng_state, int n, int k,
                                 const float* logits, const int32_t* ids, int* order, float* probs) {
    auto id = [&](int i) { return ids ? ids[i] : i; };
    auto value = [&](int i) {
        return (std::isnan(logits[i]) || (p.ban_token >= 0 && id(i) == p.ban_token)) ? -INFINITY : logits[i];
    };
    auto better = [&](int a, int b) {
        float va = value(a), vb = value(b);
        return va != vb ? va > vb : id(a) < id(b);
    };

    if (p.temperature <= 1e-5f) {
        int best = 0;
        for (int i = 1; i < n; ++i) if (better(i, best)) best = i;
        return value(best) == -INFINITY ? 0 : id(best);
    }

    if (k > n) k = n;

    std::iota(order, order + n, 0);
    if (k < n) std::nth_element(order, order + k, order + n, better);
    std::sort(order, order + k, better);
    float inv_t = 1.0f / p.temperature;
    float highest = value(order[0]);
    float max_l = highest * inv_t;
    float sum_p = 0.0f;
    for (int i = 0; i < k; ++i) {
        float v = value(order[i]);
        // Split mass between tied infinities without evaluating inf - inf.
        probs[i] = std::isfinite(max_l) ? std::exp(v * inv_t - max_l)
                                       : (v == highest ? 1.0f : 0.0f);
        sum_p += probs[i];
    }
    float inv_sum = (sum_p > 0.0f) ? (1.0f / sum_p) : 1.0f;
    for (int i = 0; i < k; ++i) probs[i] *= inv_sum;

    // Min-p cutoff (relative to top token probability)
    int keep = k;
    if (p.min_p > 0.0f && p.min_p < 1.0f && keep > 1) {
        float thresh = p.min_p * probs[0];
        int mp_keep = 1;
        while (mp_keep < keep && probs[mp_keep] >= thresh) ++mp_keep;
        keep = mp_keep;
    }

    // Top-p nucleus cutoff
    if (p.top_p > 0.0f && p.top_p < 1.0f) {
        float cum = 0.0f;
        for (int i = 0; i < keep; ++i) {
            cum += probs[i];
            if (cum >= p.top_p) { keep = i + 1; break; }
        }
    }
    float keep_sum = 0.0f;
    for (int i = 0; i < keep; ++i) keep_sum += probs[i];

    // xorshift64*
    if (rng_state == 0) rng_state = 0x9E3779B97F4A7C15ULL;
    rng_state ^= rng_state >> 12;
    rng_state ^= rng_state << 25;
    rng_state ^= rng_state >> 27;
    double u = static_cast<double>((rng_state * 0x2545F4914F6CDD1DULL) >> 11) * (1.0 / 9007199254740992.0);
    if (highest == -INFINITY) return 0;
    float target = static_cast<float>(u) * keep_sum;

    float acc = 0.0f;
    for (int i = 0; i < keep; ++i) {
        acc += probs[i];
        if (acc >= target) return id(order[i]);
    }
    return id(order[keep - 1]);
}

int32_t sample_logits_cpu(std::vector<float>& logits, const SamplingParams& p,
                          const std::vector<int32_t>& history, uint64_t& rng_state) {
    int V = static_cast<int>(logits.size());
    if (V <= 0) return 0;

    if (!history.empty() &&
        ((p.repetition_penalty != 1.0f && p.repetition_penalty > 0.0f) || p.presence_penalty != 0.0f)) {
        std::vector<int32_t> uniq = history;
        std::sort(uniq.begin(), uniq.end());
        uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
        for (int32_t tid : uniq) {
            if (tid >= 0 && tid < V) {
                float& v = logits[tid];
                if (p.repetition_penalty != 1.0f && p.repetition_penalty > 0.0f) {
                    v = (v > 0.0f) ? (v / p.repetition_penalty) : (v * p.repetition_penalty);
                }
                if (p.presence_penalty != 0.0f) {
                    v -= p.presence_penalty;
                }
            }
        }
    }

    int k = (p.top_k > 0 && p.top_k < V) ? p.top_k : std::min(V, 256);
    const bool greedy = p.temperature <= 1e-5f;
    std::vector<int> order(greedy ? 0 : V);
    std::vector<float> probs(greedy ? 0 : k);
    return finish_candidates(p, rng_state, V, k, logits.data(), nullptr, order.data(), probs.data());
}

bool PagedKvPool::init(int total_tokens_req, int total_full_layers, KvCacheMode mode) {
    free_all();
    if (total_tokens_req <= 0 || total_full_layers <= 0) return false;
    total_blocks = (total_tokens_req + ModelConfig::KV_BLOCK_SIZE - 1) / ModelConfig::KV_BLOCK_SIZE;
    total_tokens = total_blocks * ModelConfig::KV_BLOCK_SIZE;
    total_idx_blocks = total_tokens / ModelConfig::IDX_COMPRESS_RATIO;
    total_full = total_full_layers;
    kv_mode = mode;

    size_t head_slots = static_cast<size_t>(total_tokens) * ModelConfig::ATTN_KV_HEADS;
    if (kv_mode == KvCacheMode::BF16) {
        kv_layer_bytes_k = head_slots * ModelConfig::ATTN_HEAD_DIM * sizeof(__nv_bfloat16);
        kv_layer_bytes_v = kv_layer_bytes_k;
    } else if (kv_mode == KvCacheMode::INT8) {
        kv_layer_bytes_k = head_slots * ModelConfig::ATTN_HEAD_DIM * sizeof(int8_t);
        kv_layer_bytes_v = kv_layer_bytes_k;
        kv_layer_scale_elems = head_slots;
    } else {
        const int key_bits = kv_mode == KvCacheMode::WHT4 ? 4 : 8;
        const int value_bits = kv_mode == KvCacheMode::K8V5 ? 5 : 4;
        kv_layer_bytes_k = head_slots * ModelConfig::ATTN_HEAD_DIM * key_bits / 8;
        kv_layer_bytes_v = head_slots * ModelConfig::ATTN_HEAD_DIM * value_bits / 8;
        kv_layer_scale_elems = head_slots;
    }
    bool ok = cudaMalloc(&k_cache, static_cast<size_t>(total_full) * kv_layer_bytes_k) == cudaSuccess &&
              cudaMalloc(&v_cache, static_cast<size_t>(total_full) * kv_layer_bytes_v) == cudaSuccess &&
              cudaMalloc(&idx_compressed_k, static_cast<size_t>(total_full) * total_idx_blocks * ModelConfig::IDX_HEAD_DIM * sizeof(__nv_bfloat16)) == cudaSuccess;
    if (ok && kv_layer_scale_elems > 0) {
        ok = cudaMalloc(&k_scale, static_cast<size_t>(total_full) * kv_layer_scale_elems * sizeof(uint16_t)) == cudaSuccess &&
             cudaMalloc(&v_scale, static_cast<size_t>(total_full) * kv_layer_scale_elems * sizeof(uint16_t)) == cudaSuccess;
    }
    if (!ok) {
        free_all();
        return false;
    }
    free_blocks.resize(total_blocks);
    for (int i = 0; i < total_blocks; ++i) free_blocks[i] = total_blocks - 1 - i;
    return true;
}

void PagedKvPool::free_all() {
    auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    cf(k_cache);
    cf(v_cache);
    cf(k_scale);
    cf(v_scale);
    cf(idx_compressed_k);
    free_blocks.clear();
    total_tokens = 0;
    total_blocks = 0;
    total_idx_blocks = 0;
    total_full = 0;
    kv_layer_bytes_k = 0;
    kv_layer_bytes_v = 0;
    kv_layer_scale_elems = 0;
}

bool PagedKvPool::allocate_blocks(int count, std::vector<int32_t>& out) {
    if (count <= 0) return true;
    std::lock_guard<std::mutex> lk(mu);
    if (static_cast<int>(free_blocks.size()) < count) return false;
    out.reserve(out.size() + count);
    for (int i = 0; i < count; ++i) {
        out.push_back(free_blocks.back());
        free_blocks.pop_back();
    }
    return true;
}

void PagedKvPool::release_blocks(std::vector<int32_t>& blocks) {
    if (blocks.empty()) return;
    // allocate_blocks pops from the back. Preserve ascending runs on reuse
    // so snapshot DMA can transfer contiguous pages together. Regroup a
    // fragmented worker's own pages before taking the shared pool lock.
    if (!std::is_sorted(blocks.begin(), blocks.end())) std::sort(blocks.begin(), blocks.end());
    std::lock_guard<std::mutex> lk(mu);
    free_blocks.insert(free_blocks.end(), blocks.rbegin(), blocks.rend());
    blocks.clear();
}

bool Qwen4State::allocate(int n_linear, int n_full, int max_seq_len, KvCacheMode mode,
                          bool with_mtp, PagedKvPool* kv_pool) {
    free_all();
    num_linear = n_linear;
    num_full = n_full;
    max_seq = max_seq_len;
    kv_capacity = kv_pool ? kv_pool->total_tokens : max_seq;
    max_blocks = (max_seq + ModelConfig::IDX_COMPRESS_RATIO - 1) / ModelConfig::IDX_COMPRESS_RATIO;
    idx_capacity_blocks = kv_pool ? kv_pool->total_idx_blocks : max_blocks;
    kv_mode = mode;
    has_mtp = with_mtp;
    owns_kv = (kv_pool == nullptr);
    cur_pos = 0;

    int total_full = num_full + (has_mtp ? 1 : 0);

    bool ok = true;
    auto allocate_array = [&](auto** dst, size_t bytes) {
        if (ok && cudaMalloc(dst, bytes) != cudaSuccess) {
            fprintf(stderr, "Cannot allocate %zu bytes for Qwen4 state at context %d\n", bytes, max_seq_len);
            ok = false;
        }
    };
    if (num_linear > 0) {
        allocate_array(&gdn_conv_state, static_cast<size_t>(num_linear) * ModelConfig::LIN_QKV_DIM * 3 * sizeof(__nv_bfloat16));
        allocate_array(&gdn_ssm_state, static_cast<size_t>(num_linear) * ModelConfig::LIN_V_HEADS * 128 * 128 * sizeof(float));
    }
    allocate_array(&ple_ctx_ids, 2 * sizeof(int32_t));
    allocate_array(&ple_conv_state, static_cast<size_t>(ModelConfig::HC_HIDDEN_SIZE) * ModelConfig::PLE_CONV_STATE_LEN * sizeof(__nv_bfloat16));

    if (total_full > 0) {
        if (kv_pool != nullptr) {
            if (kv_pool->total_full < total_full || kv_pool->kv_mode != kv_mode) {
                fprintf(stderr, "PagedKvPool mismatch (layers=%d/%d, mode=%d/%d)\n",
                        kv_pool->total_full, total_full, static_cast<int>(kv_pool->kv_mode), static_cast<int>(kv_mode));
                ok = false;
            } else {
                kv_layer_bytes_k = kv_pool->kv_layer_bytes_k;
                kv_layer_bytes_v = kv_pool->kv_layer_bytes_v;
                kv_layer_scale_elems = kv_pool->kv_layer_scale_elems;
                k_cache = kv_pool->k_cache;
                v_cache = kv_pool->v_cache;
                k_scale = kv_pool->k_scale;
                v_scale = kv_pool->v_scale;
                idx_compressed_k = kv_pool->idx_compressed_k;
            }
        } else {
            size_t head_slots = static_cast<size_t>(max_seq) * ModelConfig::ATTN_KV_HEADS;
            if (kv_mode == KvCacheMode::BF16) {
                kv_layer_bytes_k = head_slots * ModelConfig::ATTN_HEAD_DIM * sizeof(__nv_bfloat16);
                kv_layer_bytes_v = kv_layer_bytes_k;
            } else if (kv_mode == KvCacheMode::INT8) {
                kv_layer_bytes_k = head_slots * ModelConfig::ATTN_HEAD_DIM * sizeof(int8_t);
                kv_layer_bytes_v = kv_layer_bytes_k;
                kv_layer_scale_elems = head_slots;
            } else {
                const int key_bits = kv_mode == KvCacheMode::WHT4 ? 4 : 8;
                const int value_bits = kv_mode == KvCacheMode::K8V5 ? 5 : 4;
                kv_layer_bytes_k = head_slots * ModelConfig::ATTN_HEAD_DIM * key_bits / 8;
                kv_layer_bytes_v = head_slots * ModelConfig::ATTN_HEAD_DIM * value_bits / 8;
                kv_layer_scale_elems = head_slots;
            }
            allocate_array(&k_cache, static_cast<size_t>(total_full) * kv_layer_bytes_k);
            allocate_array(&v_cache, static_cast<size_t>(total_full) * kv_layer_bytes_v);
            if (kv_layer_scale_elems > 0) {
                allocate_array(&k_scale, static_cast<size_t>(total_full) * kv_layer_scale_elems * sizeof(uint16_t));
                allocate_array(&v_scale, static_cast<size_t>(total_full) * kv_layer_scale_elems * sizeof(uint16_t));
            }
            allocate_array(&idx_compressed_k, static_cast<size_t>(total_full) * max_blocks * ModelConfig::IDX_HEAD_DIM * sizeof(__nv_bfloat16));
        }

        allocate_array(&idx_tail_k, static_cast<size_t>(total_full) * ModelConfig::IDX_COMPRESS_RATIO * ModelConfig::IDX_HEAD_DIM * sizeof(__nv_bfloat16));
        allocate_array(&idx_tail_pos, static_cast<size_t>(total_full) * ModelConfig::IDX_COMPRESS_RATIO * sizeof(int3));
    }

    allocate_array(&last_hc_hidden, static_cast<size_t>(ModelConfig::HC_HIDDEN_SIZE) * sizeof(__nv_bfloat16));
    if (!ok) {
        free_all();
        return false;
    }
    reset(0);
    return true;
}

void Qwen4State::reset(cudaStream_t s) {
    cur_pos = 0;
    if (gdn_conv_state) {
        cudaMemsetAsync(gdn_conv_state, 0, static_cast<size_t>(num_linear) * ModelConfig::LIN_QKV_DIM * 3 * sizeof(__nv_bfloat16), s);
    }
    if (gdn_ssm_state) {
        cudaMemsetAsync(gdn_ssm_state, 0, static_cast<size_t>(num_linear) * ModelConfig::LIN_V_HEADS * 128 * 128 * sizeof(float), s);
    }
    if (ple_ctx_ids) {
        int32_t eos2[2] = {ModelConfig::EOS_TOKEN_ID, ModelConfig::EOS_TOKEN_ID};
        cudaMemcpyAsync(ple_ctx_ids, eos2, sizeof(eos2), cudaMemcpyHostToDevice, s);
    }
    if (ple_conv_state) {
        cudaMemsetAsync(ple_conv_state, 0, static_cast<size_t>(ModelConfig::HC_HIDDEN_SIZE) * ModelConfig::PLE_CONV_STATE_LEN * sizeof(__nv_bfloat16), s);
    }
    int total_full = num_full + (has_mtp ? 1 : 0);
    if (idx_tail_k && total_full > 0) {
        cudaMemsetAsync(idx_tail_k, 0, static_cast<size_t>(total_full) * ModelConfig::IDX_COMPRESS_RATIO * ModelConfig::IDX_HEAD_DIM * sizeof(__nv_bfloat16), s);
        cudaMemsetAsync(idx_tail_pos, 0, static_cast<size_t>(total_full) * ModelConfig::IDX_COMPRESS_RATIO * sizeof(int3), s);
    }
    cudaStreamSynchronize(s);
}

void Qwen4State::free_all() {
    auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    cf(gdn_conv_state);
    cf(gdn_ssm_state);
    cf(ple_ctx_ids);
    cf(ple_conv_state);
    if (owns_kv) {
        cf(k_cache);
        cf(v_cache);
        cf(k_scale);
        cf(v_scale);
        cf(idx_compressed_k);
    } else {
        k_cache = nullptr;
        v_cache = nullptr;
        k_scale = nullptr;
        v_scale = nullptr;
        idx_compressed_k = nullptr;
    }
    owns_kv = true;
    kv_layer_bytes_k = kv_layer_bytes_v = kv_layer_scale_elems = 0;
    idx_capacity_blocks = 0;
    cf(idx_tail_k);
    cf(idx_tail_pos);
    cf(last_hc_hidden);
    cur_pos = 0;
}

Qwen4Model::~Qwen4Model() { free_all(); }

static uint64_t new_capture_id() {
    static std::atomic<uint64_t> next{1};
    return next.fetch_add(1, std::memory_order_relaxed);
}

void* Qwen4Model::alloc_scratch(size_t bytes) {
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) {
        fprintf(stderr, "Qwen4Model scratch cudaMalloc(%zu) failed\n", bytes);
        return nullptr;
    }
    scratch_allocs_.push_back(p);
    return p;
}

void Qwen4Model::free_all() {
    auto clear_graphs = [](auto& cache) {
        for (auto& mode : cache) for (auto& entry : mode) {
            if (entry.exec) cudaGraphExecDestroy(entry.exec);
            if (entry.graph) cudaGraphDestroy(entry.graph);
            entry = {};
        }
    };
    clear_graphs(decode_graphs_);
    clear_graphs(verify_graphs_);
    for (auto& bg : batch_graphs_) {
        if (bg.exec) cudaGraphExecDestroy(bg.exec);
        if (bg.graph) cudaGraphDestroy(bg.graph);
    }
    batch_graphs_.clear();
    for (auto& bvg : batch_verify_graphs_) {
        if (bvg.exec) cudaGraphExecDestroy(bvg.exec);
        if (bvg.graph) cudaGraphDestroy(bvg.graph);
    }
    batch_verify_graphs_.clear();
    capture_id_ = 0;
    if (kv_pool_) {
        if (stream_) cudaStreamSynchronize(stream_);
        kv_pool_->release_blocks(h_block_table_);
        kv_pool_ = nullptr;
    }
    d_block_table_ = nullptr;
    state_.free_all();
    for (void* p : scratch_allocs_) cudaFree(p);
    scratch_allocs_.clear();
    dflash2_ = nullptr;
    d_df_taps_ = nullptr;
    d_mtp_hidden_ = nullptr;
    mtp_base_ = -1;
    prompt_ = {};
    chunk_ = {};
    if (h_sample_buf_) { cudaFreeHost(h_sample_buf_); h_sample_buf_ = nullptr; }
    if (stream_) { cudaStreamDestroy(stream_); stream_ = nullptr; }
    w_ = nullptr;
}

bool Qwen4Model::ensure_paged_blocks(int required_tokens) {
    if (required_tokens < 0 || required_tokens > state_.max_seq) return false;
    if (!kv_pool_) return true;
    int need_blocks = (required_tokens + ModelConfig::KV_BLOCK_SIZE - 1) / ModelConfig::KV_BLOCK_SIZE;
    int have_blocks = static_cast<int>(h_block_table_.size());
    if (need_blocks <= have_blocks) return true;
    if (!kv_pool_->allocate_blocks(need_blocks - have_blocks, h_block_table_)) {
        fprintf(stderr, "PagedKvPool exhausted (need %d blocks, have %d)\n", need_blocks, have_blocks);
        return false;
    }
    if (cudaMemcpyAsync(d_block_table_ + have_blocks, h_block_table_.data() + have_blocks,
                        static_cast<size_t>(need_blocks - have_blocks) * sizeof(int32_t),
                        cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
        // Never expose a newly extended host table without its device mapping.
        cudaStreamSynchronize(stream_);
        std::vector<int32_t> extra(h_block_table_.begin() + have_blocks, h_block_table_.end());
        h_block_table_.resize(have_blocks);
        kv_pool_->release_blocks(extra);
        return false;
    }
    return true;
}

bool Qwen4Model::init(const ModelWeights& weights, int max_seq_len, int max_chunk, KvCacheMode kv_mode,
                      bool radix_qsa, bool /*legacy_tensor_prefill*/, PagedKvPool* kv_pool, bool fast_verify) {
    free_all();
    // Since ce87479, both paths are automatic even without --tensor-prefill.
    chunkwise_gdn_ = true;
    tensor_prefill_ = true;
    radix_qsa_ = radix_qsa;
    fast_verify_ = fast_verify;
    kv_pool_ = kv_pool;
    w_ = &weights;
    max_chunk_ = max_chunk;
    if (cudaStreamCreate(&stream_) != cudaSuccess) return false;

    int n_lin = 0, n_full = 0;
    for (int l = 0; l < w_->num_layers; ++l) {
        if (w_->layers[l].is_full) ++n_full;
        else ++n_lin;
    }
    if (!state_.allocate(n_lin, n_full, max_seq_len, kv_mode, w_->mtp.loaded, kv_pool_)) return false;
    if (kv_pool_) {
        int max_kv_blocks = (max_seq_len + ModelConfig::KV_BLOCK_SIZE - 1) / ModelConfig::KV_BLOCK_SIZE;
        // Keep the host source of async page-table uploads stable across
        // consecutive prefill calls and avoid growing it by one page per decode.
        try {
            h_block_table_.reserve(std::min(max_kv_blocks, kv_pool_->total_blocks));
        } catch (const std::bad_alloc&) {
            return false;
        }
        d_block_table_ = reinterpret_cast<int32_t*>(alloc_scratch(static_cast<size_t>(max_kv_blocks) * sizeof(int32_t)));
        if (!d_block_table_) return false;
    }

    size_t C = static_cast<size_t>(max_chunk_);
    d_tok_ids_    = reinterpret_cast<int32_t*>(alloc_scratch(C * sizeof(int32_t)));
    d_cur_pos_    = reinterpret_cast<int32_t*>(alloc_scratch(sizeof(int32_t)));
    d_pos_3d_     = reinterpret_cast<int3*>(alloc_scratch(C * sizeof(int3)));
    d_rope_delta_ = reinterpret_cast<int32_t*>(alloc_scratch(sizeof(int32_t)));
    d_argmax_     = reinterpret_cast<int32_t*>(alloc_scratch(sizeof(int32_t)));
    d_argmax_batch_ = reinterpret_cast<int32_t*>(alloc_scratch(MAX_MTP_VERIFY * sizeof(int32_t)));
    d_H_          = reinterpret_cast<__nv_bfloat16*>(alloc_scratch(C * ModelConfig::HC_HIDDEN_SIZE * 2));
    d_H_norm_     = reinterpret_cast<__nv_bfloat16*>(alloc_scratch(C * ModelConfig::HC_HIDDEN_SIZE * 2));
    d_hc_mid_     = reinterpret_cast<__nv_bfloat16*>(alloc_scratch(C * ModelConfig::HC_LOWRANK * 2));
    d_x_in_       = reinterpret_cast<__nv_bfloat16*>(alloc_scratch(C * ModelConfig::HIDDEN_SIZE * 2));
    d_blk_out_    = reinterpret_cast<__nv_bfloat16*>(alloc_scratch(C * ModelConfig::HIDDEN_SIZE * 2));
    d_inject_w_   = reinterpret_cast<float*>(alloc_scratch(C * ModelConfig::HC_COUNT * 4));

    d_ple_rows_   = reinterpret_cast<int64_t*>(alloc_scratch(C * ModelConfig::NGRAM_HEADS * 8));
    // These stages execute sequentially on this worker's stream. Only
    // temporary activations alias here. Recurrent state, cached KV, selected
    // indices, graph rollback data and the other worker have separate storage.
    using M = ModelConfig;
    constexpr size_t moe_width = M::TOP_K * M::HIDDEN_SIZE;
    static_assert(M::PLE_EMBED_DIM + M::HIDDEN_SIZE + 3 * M::HC_HIDDEN_SIZE <= 2 * moe_width);
    static_assert(M::LIN_QKV_DIM + 3 * M::LIN_VAL_DIM <= 2 * moe_width);
    workspace_floats_ = std::max(C * moe_width, size_t(MAX_MTP_VERIFY) * state_.max_blocks);
    d_moe_accum_ = static_cast<float*>(alloc_scratch(workspace_floats_ * sizeof(float)));
    if (!d_moe_accum_) return false;
    auto* workspace = reinterpret_cast<__nv_bfloat16*>(d_moe_accum_);
    static_assert(M::HC_HIDDEN_SIZE <= 2 * moe_width);
    d_embed_ = workspace;  // expanded into H before PLE
    d_hc_up_ = workspace;  // consumed by each HC mixer before starting the next block
    d_ple_emb_ = workspace;
    d_ple_v_   = d_ple_emb_ + C * M::PLE_EMBED_DIM;
    d_ple_k_   = d_ple_v_ + C * M::HIDDEN_SIZE;
    d_ple_g_   = d_ple_k_ + C * M::HC_HIDDEN_SIZE;
    d_ple_gn_  = d_ple_g_ + C * M::HC_HIDDEN_SIZE;

    d_gdn_qkv_  = workspace;
    d_gdn_z_    = d_gdn_qkv_ + C * M::LIN_QKV_DIM;
    d_gdn_core_ = d_gdn_z_ + C * M::LIN_VAL_DIM;
    d_gdn_norm_ = d_gdn_core_ + C * M::LIN_VAL_DIM;
    d_gdn_a_ = reinterpret_cast<__nv_bfloat16*>(alloc_scratch(C * M::LIN_V_HEADS * 2));
    d_gdn_b_ = reinterpret_cast<__nv_bfloat16*>(alloc_scratch(C * M::LIN_V_HEADS * 2));

    // QKV and raw indexer inputs are consumed before score selection.
    // Attention output replaces the score workspace after selection.
    static_assert(M::ATTN_Q_GATE_DIM + 2 * M::ATTN_KV_DIM + M::IDX_QK_DIM <= 2 * moe_width);
    static_assert(M::ATTN_Q_DIM <= 2 * moe_width);
    d_q_gate_ = workspace;
    d_k_in_ = d_q_gate_ + C * M::ATTN_Q_GATE_DIM;
    d_v_in_ = d_k_in_ + C * M::ATTN_KV_DIM;
    d_idx_qk_ = d_v_in_ + C * M::ATTN_KV_DIM;
    d_attn_out_ = workspace;
    d_q_          = reinterpret_cast<__nv_bfloat16*>(alloc_scratch(C * ModelConfig::ATTN_Q_DIM * 2));
    d_gate_       = reinterpret_cast<__nv_bfloat16*>(alloc_scratch(C * ModelConfig::ATTN_Q_DIM * 2));
    d_idx_q_      = reinterpret_cast<__nv_bfloat16*>(alloc_scratch(C * ModelConfig::IDX_Q_HEADS * ModelConfig::IDX_HEAD_DIM * 2));
    d_idx_sel_    = reinterpret_cast<int32_t*>(alloc_scratch(C * ModelConfig::IDX_MAX_SELECTED * 4));
    d_idx_nsel_   = reinterpret_cast<int32_t*>(alloc_scratch(C * 4));
    d_qsa_split_  = reinterpret_cast<float*>(alloc_scratch(static_cast<size_t>(MAX_MTP_VERIFY) * ModelConfig::ATTN_Q_HEADS * 40 * 260 * sizeof(float)));

    d_router_logits_ = reinterpret_cast<float*>(alloc_scratch(C * ModelConfig::NUM_EXPERTS * sizeof(float)));
    d_router_done_   = reinterpret_cast<int32_t*>(alloc_scratch(sizeof(int32_t)));
    cudaMemsetAsync(d_router_done_, 0, sizeof(int32_t), stream_);
    d_moe_ids_    = reinterpret_cast<int32_t*>(alloc_scratch(C * ModelConfig::TOP_K * 4));
    d_moe_wts_    = reinterpret_cast<float*>(alloc_scratch(C * ModelConfig::TOP_K * 4));
    d_moe_interm_ = reinterpret_cast<__nv_bfloat16*>(alloc_scratch(C * ModelConfig::TOP_K * ModelConfig::MOE_INTERM_SIZE * 2));
    d_moe_exp_offsets_ = reinterpret_cast<int32_t*>(alloc_scratch((ModelConfig::NUM_EXPERTS + 1) * sizeof(int32_t)));
    d_moe_sorted_tk_ = reinterpret_cast<int32_t*>(alloc_scratch(C * ModelConfig::TOP_K * sizeof(int32_t)));
    // The shared expert runs after routed accumulation. Fused decode uses
    // d_moe_interm_ and the shared activation, without the accumulator.
    static_assert(3 * M::SHARED_INTERM_SIZE + M::HIDDEN_SIZE <= 2 * moe_width);
    d_sh_gu_ = workspace;
    d_sh_act_ = d_sh_gu_ + C * 2 * M::SHARED_INTERM_SIZE;
    d_sh_out_ = d_sh_act_ + C * M::SHARED_INTERM_SIZE;
    d_sh_gate_scalar_ = reinterpret_cast<float*>(alloc_scratch(C * sizeof(float)));

    d_logits_     = reinterpret_cast<__nv_bfloat16*>(alloc_scratch(static_cast<size_t>(MAX_MTP_VERIFY) * w_->vocab_size * 2));
    d_verify_seen_ = static_cast<uint8_t*>(alloc_scratch(w_->vocab_size));
    d_seen_mask_  = reinterpret_cast<uint8_t*>(alloc_scratch(static_cast<size_t>(w_->vocab_size)));
    d_sample_hist_ = reinterpret_cast<int32_t*>(alloc_scratch(4096 * sizeof(int32_t)));
    d_sample_meta_ = reinterpret_cast<int32_t*>(alloc_scratch(4 * sizeof(int32_t)));
    d_sample_params_ = reinterpret_cast<GpuSampleParams*>(alloc_scratch(sizeof(GpuSampleParams)));
    d_sample_buf_ = reinterpret_cast<GpuSampleCandBuf*>(alloc_scratch(MAX_MTP_VERIFY * sizeof(GpuSampleCandBuf)));
    if (cudaHostAlloc(&h_sample_buf_, MAX_MTP_VERIFY * sizeof(GpuSampleCandBuf), cudaHostAllocDefault) != cudaSuccess) return false;
    cudaMemsetAsync(d_seen_mask_, 0, static_cast<size_t>(w_->vocab_size), stream_);

    if (w_->mtp.loaded) {
        d_mtp_hidden_ = static_cast<__nv_bfloat16*>(
            alloc_scratch(ModelConfig::HC_HIDDEN_SIZE * sizeof(__nv_bfloat16)));
        if (!d_mtp_hidden_) return false;
    }

    // Speculative verification rollback buffers
    if (n_lin > 0) {
        d_gdn_conv_raw_ = reinterpret_cast<__nv_bfloat16*>(alloc_scratch(static_cast<size_t>(n_lin) * MAX_MTP_VERIFY * ModelConfig::LIN_QKV_DIM * 2));
        d_gdn_c_decay_  = reinterpret_cast<float*>(alloc_scratch(static_cast<size_t>(n_lin) * MAX_MTP_VERIFY * ModelConfig::LIN_V_HEADS * 4));
        d_gdn_c_knorm_  = reinterpret_cast<float*>(alloc_scratch(static_cast<size_t>(n_lin) * MAX_MTP_VERIFY * ModelConfig::LIN_K_HEADS * 128 * 4));
        d_gdn_c_delta_  = reinterpret_cast<float*>(alloc_scratch(static_cast<size_t>(n_lin) * MAX_MTP_VERIFY * ModelConfig::LIN_V_HEADS * 128 * 4));
    }
    d_ple_conv_bak_ = reinterpret_cast<__nv_bfloat16*>(alloc_scratch(static_cast<size_t>(ModelConfig::HC_HIDDEN_SIZE) * ModelConfig::PLE_CONV_STATE_LEN * 2));
    d_ple_conv_raw_ = reinterpret_cast<__nv_bfloat16*>(alloc_scratch(static_cast<size_t>(MAX_MTP_VERIFY) * ModelConfig::HC_HIDDEN_SIZE * 2));
    if (n_full > 0) {
        d_idx_qk_raw_ = reinterpret_cast<__nv_bfloat16*>(alloc_scratch(static_cast<size_t>(n_full) * MAX_MTP_VERIFY * ModelConfig::IDX_QK_DIM * 2));
    }
    ple_ctx_host_[0] = ModelConfig::EOS_TOKEN_ID;
    ple_ctx_host_[1] = ModelConfig::EOS_TOKEN_ID;
    int32_t zero_delta = 0;
    cudaMemcpyAsync(d_rope_delta_, &zero_delta, sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    if (cudaGetLastError() != cudaSuccess) return false;
    capture_id_ = new_capture_id();
    return true;
}

bool Qwen4Model::attach_dflash2(DFlash2Drafter* df) {
    // Batch admission treats a nonzero ID as a successfully initialized
    // target. Attaching taps can refresh this ID but cannot create it.
    if (!capture_id_) return false;
    // Only an attached drafter consumes target-layer taps. Allocate them
    // before any graph captures the address, using its actual layer count.
    if (!df || !df->loaded() || df->num_taps() <= 0 || dflash2_) return false;
    for (const auto& mode : decode_graphs_) for (const auto& entry : mode)
        if (entry.graph) return false;
    if (state_.cur_pos || prompt_.data || chunk_.data) return false;
    for (const auto& mode : verify_graphs_) for (const auto& entry : mode)
        if (entry.graph) return false;
    size_t elements = size_t(max_chunk_) * df->num_taps() * ModelConfig::HIDDEN_SIZE;
    d_df_taps_ = static_cast<__nv_bfloat16*>(alloc_scratch(elements * sizeof(__nv_bfloat16)));
    if (!d_df_taps_) return false;
    dflash2_ = df;
    capture_id_ = new_capture_id();
    return true;
}

void Qwen4Model::select_qsa(const __nv_bfloat16* keys, const int32_t* device_pos,
                            int pos, int rows, bool dense_qsa) {
    // Within this graph's position range the complete block count is
    // bounded by the budget. The selector emits [0..pos] without scores.
    int blocks = dense_qsa ? std::min(state_.max_blocks, ModelConfig::IDX_BUDGET_BLOCKS)
                           : state_.max_blocks;
    launch_qsa_indexer_score_topk(d_idx_q_, keys, device_pos, pos, rows,
        ModelConfig::IDX_BUDGET_BLOCKS, d_moe_accum_, d_idx_sel_, d_idx_nsel_,
        blocks, stream_, radix_qsa_, workspace_floats_, d_block_table_);
}

void Qwen4Model::reset_state() {
    mtp_base_ = -1;
    prompt_.ids.clear();
    chunk_.ids.clear();
    // reset synchronizes any queued prefix work before pages can be reused.
    state_.reset(stream_);
    if (kv_pool_) kv_pool_->release_blocks(h_block_table_);
    if (dflash2_ && dflash2_->loaded()) dflash2_->reset(stream_);
    rope_delta_ = 0;
    int32_t zero_delta = 0;
    cudaMemcpyAsync(d_rope_delta_, &zero_delta, sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    ple_ctx_host_[0] = ModelConfig::EOS_TOKEN_ID;
    ple_ctx_host_[1] = ModelConfig::EOS_TOKEN_ID;
}

// Within one worker, decode only appends to prompt KV and completed index
// blocks. Save the mutable state and first-token logits before any sampling.
// Reset and host snapshot restore invalidate the resident prefix.
bool Qwen4Model::copy_prompt_state(ResidentState& slot, bool restore) {
    using C = ModelConfig;
    const size_t linear = state_.num_linear;
    const size_t tails = static_cast<size_t>(state_.num_full) * C::IDX_COMPRESS_RATIO;
    const size_t hc = C::HC_HIDDEN_SIZE * sizeof(__nv_bfloat16);
    struct Region { void* ptr; size_t bytes; };
    const Region regions[] = {
        {state_.gdn_conv_state, linear * C::LIN_QKV_DIM * 3 * sizeof(__nv_bfloat16)},
        {state_.gdn_ssm_state, linear * C::LIN_V_HEADS * 128 * 128 * sizeof(float)},
        {state_.ple_ctx_ids, sizeof(slot.ple_ctx)},
        {state_.ple_conv_state, hc * C::PLE_CONV_STATE_LEN},
        {state_.idx_tail_k, tails * C::IDX_HEAD_DIM * sizeof(__nv_bfloat16)},
        {state_.idx_tail_pos, tails * sizeof(int3)},
        {state_.last_hc_hidden, hc},
        {d_logits_, &slot == &prompt_ ? size_t(w_->vocab_size) * sizeof(__nv_bfloat16) : 0},
    };
    if (!slot.data) {
        if (restore) return false;
        size_t size = dflash2_ ? dflash2_->ring_bytes() : 0;
        for (auto r : regions) size += r.bytes;
        slot.data = static_cast<uint8_t*>(alloc_scratch(size));
        if (!slot.data) {
            cudaGetLastError();  // optional allocation, fall back to host checkpoints
            return false;
        }
    }
    uint8_t* saved = slot.data;
    for (auto r : regions) {
        if (!r.bytes) continue;
        if (cudaMemcpyAsync(restore ? r.ptr : saved, restore ? saved : r.ptr,
                            r.bytes, cudaMemcpyDeviceToDevice, stream_) != cudaSuccess)
            return false;
        saved += r.bytes;
    }
    // Unlike the target KV, the draft window wraps during generation.
    // Save its entire ring even if the corresponding prompt is still resident.
    if (dflash2_) {
        const bool ok = restore ? dflash2_->restore_rings(saved, cudaMemcpyDeviceToDevice, stream_)
                                : dflash2_->snapshot_rings(saved, cudaMemcpyDeviceToDevice, stream_);
        if (!ok) return false;
    }
    if (restore) {
        mtp_base_ = -1;
        state_.cur_pos = static_cast<int>(slot.ids.size());
        std::copy_n(slot.ple_ctx, 2, ple_ctx_host_);
    } else {
        std::copy_n(ple_ctx_host_, 2, slot.ple_ctx);
    }
    return true;
}

void Qwen4Model::remember_prompt(const std::vector<int32_t>& ids, int32_t greedy) {
    prompt_.ids.clear();
    if (ids.empty() || state_.cur_pos != static_cast<int>(ids.size()) || rope_delta_ ||
        !copy_prompt_state(prompt_, false)) return;
    prompt_.ids = ids;
    prompt_greedy_ = greedy;
}

bool Qwen4Model::replay_prompt(const std::vector<int32_t>& ids, int32_t& greedy) {
    if (!has_prompt(ids) || !copy_prompt_state(prompt_, true)) return false;
    greedy = prompt_greedy_;
    return true;
}

void Qwen4Model::remember_chunk(const std::vector<int32_t>& ids) {
    chunk_.ids.clear();
    const int pos = state_.cur_pos;
    if (pos <= 0 || pos % max_chunk_ || size_t(pos) >= ids.size() || rope_delta_ ||
        !copy_prompt_state(chunk_, false)) return;
    chunk_.ids.assign(ids.begin(), ids.begin() + pos);
}

size_t Qwen4Model::matching_chunk(const std::vector<int32_t>& ids) const {
    const auto& prefix = chunk_.ids;
    if (prefix.empty() || prefix.size() >= ids.size() ||
        !std::equal(prefix.begin(), prefix.end(), ids.begin())) return 0;
    return prefix.size();
}

bool Qwen4Model::replay_chunk(const std::vector<int32_t>& ids) {
    if (!matching_chunk(ids)) return false;
    // The new suffix overwrites KV belonging to the previous exact reply.
    prompt_.ids.clear();
    return copy_prompt_state(chunk_, true);
}

namespace {
// Host snapshots store tokens in logical order, independently of the device
// pool and its current owners. Describe the same payload for sizing, validation
// and both directions of transfer. PLE context IDs live in the fixed header.
using Snapshot = Qwen4StateSnapshot;
struct SnapshotRegion {
    using Field = Snapshot::Bytes Snapshot::*;
    Field field;
    void* device;
    size_t bytes;                // Useful bytes per host row
    size_t rows = 1;
    size_t device_pitch = 0;     // Zero for a flat buffer
    bool kv = false;
    size_t unit = 1;             // Tokens per logical element (1 for KV, 4 for idx_compressed_k)
};

std::array<SnapshotRegion, 11> regions(const Qwen4State& s, size_t pos) {
    using C = ModelConfig;
    constexpr size_t bf = sizeof(__nv_bfloat16), hc = C::HC_HIDDEN_SIZE * bf;
    // The extra MTP layer is scratch. No proposal survives a target commit.
    const size_t linear = s.num_linear, full = s.num_full;
    const size_t scale = s.kv_layer_scale_elems * sizeof(uint16_t);
    auto kv = [&](auto field, void* ptr, size_t pitch) {
        return SnapshotRegion{field, ptr, pitch / s.kv_capacity * pos, full, pitch, true, 1};
    };
    // A partial group exists only in the tail until all four keys arrive.
    const size_t index = C::IDX_HEAD_DIM * bf;
    const size_t tail = full * C::IDX_COMPRESS_RATIO;
    return {{
        {&Snapshot::gdn_conv, s.gdn_conv_state, linear * C::LIN_QKV_DIM * 3 * bf},
        {&Snapshot::gdn_ssm, s.gdn_ssm_state, linear * C::LIN_V_HEADS * 128 * 128 * sizeof(float)},
        {&Snapshot::ple_conv, s.ple_conv_state, hc * C::PLE_CONV_STATE_LEN},
        kv(&Snapshot::k_cache, s.k_cache, s.kv_layer_bytes_k),
        kv(&Snapshot::v_cache, s.v_cache, s.kv_layer_bytes_v),
        kv(&Snapshot::k_scale, s.k_scale, scale),
        kv(&Snapshot::v_scale, s.v_scale, scale),
        {&Snapshot::idx_compressed_k, s.idx_compressed_k, pos / C::IDX_COMPRESS_RATIO * index,
         full, static_cast<size_t>(s.idx_capacity_blocks) * index, true, C::IDX_COMPRESS_RATIO},
        {&Snapshot::idx_tail_k, s.idx_tail_k, tail * index},
        {&Snapshot::idx_tail_pos, s.idx_tail_pos, tail * sizeof(int3)},
        {&Snapshot::last_hc_hidden, s.last_hc_hidden, hc}
    }};
}

// Gather or scatter at most one strided copy per contiguous run of pages.
// cudaMemcpy2D advances one layer per row. A final partial page must not
// read uncommitted tokens or overwrite a different worker's cache.
template <typename Host>
bool transfer_snapshot(const Qwen4State& state, const std::vector<int32_t>& table,
                       Host& snap, cudaStream_t stream) {
    constexpr bool restore = std::is_const_v<Host>;
    constexpr size_t page = ModelConfig::KV_BLOCK_SIZE;
    const size_t pos = snap.cur_pos;
    if (!state.owns_kv && (pos + page - 1) / page > table.size()) return false;
    auto copy = [&](auto host, void* device, size_t bytes) {
        if constexpr (restore)
            return cudaMemcpyAsync(device, host, bytes, cudaMemcpyHostToDevice, stream);
        else
            return cudaMemcpyAsync(host, device, bytes, cudaMemcpyDeviceToHost, stream);
    };
    if (copy(snap.ple_ctx_host, state.ple_ctx_ids, sizeof(snap.ple_ctx_host)) != cudaSuccess)
        return false;
    for (const auto& part : regions(state, pos)) {
        if (!part.rows || !part.bytes) continue;
        auto* host = (snap.*part.field).data();
        if (!part.device_pitch) {
            if (copy(host, part.device, part.bytes) != cudaSuccess) return false;
            continue;
        }
        auto slice = [&](size_t logical, size_t physical, size_t bytes) {
            auto* device = static_cast<uint8_t*>(part.device) + physical;
            if constexpr (restore)
                return cudaMemcpy2DAsync(device, part.device_pitch, host + logical, part.bytes,
                                         bytes, part.rows, cudaMemcpyHostToDevice, stream);
            else
                return cudaMemcpy2DAsync(host + logical, part.bytes, device, part.device_pitch,
                                         bytes, part.rows, cudaMemcpyDeviceToHost, stream);
        };
        if (!part.kv || state.owns_kv) {
            if (slice(0, 0, part.bytes) != cudaSuccess) return false;
            continue;
        }
        const size_t n_units = pos / part.unit;
        const size_t units_per_page = page / part.unit;
        const size_t stride = part.bytes / n_units;
        for (size_t first = 0; first * units_per_page < n_units;) {
            size_t end = first + 1;
            while (end * units_per_page < n_units && table[end] == table[end - 1] + 1) ++end;
            const size_t count = std::min(end * units_per_page, n_units) - first * units_per_page;
            if (slice(first * units_per_page * stride, size_t(table[first]) * units_per_page * stride,
                      count * stride) != cudaSuccess) return false;
            first = end;
        }
    }
    return true;
}
} // namespace

size_t Qwen4State::snapshot_bytes(int pos) const {
    if (pos <= 0 || pos > max_seq) return 0;
    size_t bytes = 0;
    for (const auto& part : regions(*this, pos)) bytes += part.bytes * part.rows;
    return bytes;
}

bool Qwen4Model::capture_state_snapshot(Qwen4StateSnapshot& out) const {
    if (!w_ || state_.cur_pos <= 0 || state_.cur_pos > state_.max_seq) return false;
    // Allocate before the first copy. Never expose unwritten bytes or replace
    // a valid checkpoint if a copy fails, including an asynchronous failure.
    Snapshot next;
    next.cur_pos = state_.cur_pos;
    next.rope_delta = rope_delta_;
    next.num_linear = state_.num_linear;
    next.total_full = state_.num_full;
    next.kv_mode = state_.kv_mode;
    try {
        for (const auto& part : regions(state_, next.cur_pos))
            (next.*part.field).resize(part.bytes * part.rows);
        if (dflash2_) next.draft_rings.resize(dflash2_->ring_bytes());
    } catch (const std::bad_alloc&) {
        return false;
    }
    const bool ok = (!dflash2_ || dflash2_->snapshot_rings(next.draft_rings.data(),
                                                           cudaMemcpyDeviceToHost, stream_)) &&
                    transfer_snapshot(state_, h_block_table_, next, stream_);
    if (cudaStreamSynchronize(stream_) != cudaSuccess || !ok) return false;
    out = std::move(next);
    return true;
}

bool Qwen4Model::restore_state_snapshot(const Qwen4StateSnapshot& snap) {
    if (!w_ || snap.cur_pos <= 0 || snap.cur_pos > state_.max_seq ||
        snap.num_linear != state_.num_linear || snap.total_full != state_.num_full ||
        snap.kv_mode != state_.kv_mode ||
        snap.draft_rings.size() != (dflash2_ ? dflash2_->ring_bytes() : 0)) return false;
    for (const auto& part : regions(state_, snap.cur_pos))
        if ((snap.*part.field).size() != part.bytes * part.rows) return false;
    // Acquire the entire logical prefix before mutating any live state.
    if (!ensure_paged_blocks(snap.cur_pos)) return false;
    prompt_.ids.clear();
    chunk_.ids.clear();
    if (!transfer_snapshot(state_, h_block_table_, snap, stream_) ||
        cudaMemcpyAsync(d_rope_delta_, &snap.rope_delta, sizeof(int32_t),
                        cudaMemcpyHostToDevice, stream_) != cudaSuccess ||
        (dflash2_ && !dflash2_->restore_rings(snap.draft_rings.data(), cudaMemcpyHostToDevice, stream_))) {
        cudaStreamSynchronize(stream_);
        return false;
    }
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return false;
    rope_delta_ = snap.rope_delta;
    std::copy_n(snap.ple_ctx_host, 2, ple_ctx_host_);
    mtp_base_ = -1;
    state_.cur_pos = snap.cur_pos;
    return true;
}

void Qwen4Model::decode_experts(const LayerWeights& lw, int rows) {
    launch_moe_routed_and_shared_w4a16_m1(
        d_x_in_, d_moe_ids_, d_moe_wts_,
        lw.moe.experts_gate_up_packed, lw.moe.experts_gate_up_scale,
        lw.moe.experts_down_packed, lw.moe.experts_down_scale,
        lw.moe.shared_gate_proj.packed, lw.moe.shared_gate_proj.scale,
        lw.moe.shared_up_proj.packed, lw.moe.shared_up_proj.scale,
        lw.moe.shared_down_proj.packed, lw.moe.shared_down_proj.scale,
        lw.moe.shared_expert_gate,
        d_moe_interm_, d_sh_act_, d_sh_gate_scalar_, d_blk_out_,
        ModelConfig::HIDDEN_SIZE, ModelConfig::MOE_INTERM_SIZE, ModelConfig::TOP_K, stream_, rows, lw.shared_w8);
}

void Qwen4Model::run_layer(const LayerWeights& lw, int layer_idx, int lin_idx, int full_idx,
                           int T, int pos_start, bool capture_verify, const int3* d_pos_3d,
                           const int32_t* d_pos_start, bool collect_taps, bool dense_qsa) {
    const bool match_dec = capture_verify && !fast_verify_;
    // 1. Optional PLE n-gram injection (layer 1 only)
    if (lw.ple.present) {
        launch_ple_hash_ngrams(
            d_tok_ids_, state_.ple_ctx_ids,
            lw.ple.layer_multipliers, lw.ple.head_vocab_sizes, lw.ple.head_offsets,
            d_ple_rows_, T, ModelConfig::EOS_TOKEN_ID, true, stream_);
        if (lw.ple.table_is_w4) {
            launch_ple_gather_w4(d_ple_rows_, lw.ple.table_packed, lw.ple.table_scale,
                                 d_ple_emb_, T, ModelConfig::NGRAM_HEADS, ModelConfig::NGRAM_HEAD_DIM, stream_);
        } else {
            launch_ple_gather_w8(d_ple_rows_, lw.ple.table_packed, lw.ple.table_scale,
                                 d_ple_emb_, T, ModelConfig::NGRAM_HEADS, ModelConfig::NGRAM_HEAD_DIM, stream_);
        }
        launch_w8a16_linear(d_ple_emb_, lw.ple.key_proj.packed, lw.ple.key_proj.scale,
                            d_ple_k_, T, ModelConfig::HC_HIDDEN_SIZE, ModelConfig::PLE_EMBED_DIM, stream_, match_dec);
        launch_w8a16_linear(d_ple_emb_, lw.ple.value_proj.packed, lw.ple.value_proj.scale,
                            d_ple_v_, T, ModelConfig::HIDDEN_SIZE, ModelConfig::PLE_EMBED_DIM, stream_, match_dec);
        launch_ple_gate_and_norm(d_H_, d_ple_k_, d_ple_v_, lw.ple.norm_key, lw.ple.norm_query, lw.ple.norm_conv,
                                 d_ple_g_, d_ple_gn_, T, ModelConfig::HC_COUNT, ModelConfig::HIDDEN_SIZE, ModelConfig::RMS_EPS, stream_);
        if (capture_verify) {
            cudaMemcpyAsync(d_ple_conv_raw_, d_ple_gn_, static_cast<size_t>(T) * ModelConfig::HC_HIDDEN_SIZE * 2, cudaMemcpyDeviceToDevice, stream_);
        }
        launch_ple_dilated_conv_silu_add(d_H_, d_ple_g_, d_ple_gn_, state_.ple_conv_state, lw.ple.conv1d_w,
                                         T, ModelConfig::HC_HIDDEN_SIZE, ModelConfig::PLE_CONV_K, ModelConfig::PLE_CONV_DILATION, true, stream_);
    }

    // 2. Attention Hyper-Connection mix (skip norm if fused into previous layer's MLP inject)
    bool skip_attn_norm = (layer_idx > 0 && !lw.ple.present);
    if (T == 1) {
        launch_hc_full_m1_coop(
            d_H_,
            skip_attn_norm ? d_blk_out_ : nullptr,
            skip_attn_norm ? d_inject_w_ : nullptr,
            lw.attn_hc.hc_norm, d_H_norm_,
            lw.attn_hc.down.packed, lw.attn_hc.down.scale,
            lw.attn_hc.up.packed, lw.attn_hc.up.scale,
            lw.attn_hc.block_inject,
            d_hc_mid_, d_hc_up_, d_x_in_, d_inject_w_,
            ModelConfig::HC_COUNT, ModelConfig::HIDDEN_SIZE, ModelConfig::HC_LOWRANK,
            ModelConfig::RMS_EPS, stream_);
    } else {
        if (!skip_attn_norm) {
            launch_grouped_gemma_rmsnorm(d_H_, lw.attn_hc.hc_norm, d_H_norm_, T, ModelConfig::HC_COUNT, ModelConfig::HIDDEN_SIZE, ModelConfig::RMS_EPS, stream_);
        }
        launch_hc_mix_and_inject_w8(
            d_H_norm_, lw.attn_hc.down.packed, lw.attn_hc.down.scale, lw.attn_hc.up.packed, lw.attn_hc.up.scale,
            lw.attn_hc.block_inject, d_hc_mid_, d_hc_up_, d_x_in_, d_inject_w_,
            T, ModelConfig::HC_COUNT, ModelConfig::HIDDEN_SIZE, ModelConfig::HC_LOWRANK, stream_);
    }

    if (collect_taps && dflash2_) {
        int tap_slot = dflash2_->tap_slot_for_layer(layer_idx);
        if (tap_slot >= 0) {
            cudaMemcpy2DAsync(
                d_df_taps_ + static_cast<size_t>(tap_slot) * ModelConfig::HIDDEN_SIZE,
                static_cast<size_t>(dflash2_->num_taps()) * ModelConfig::HIDDEN_SIZE * sizeof(__nv_bfloat16),
                d_x_in_,
                static_cast<size_t>(ModelConfig::HIDDEN_SIZE) * sizeof(__nv_bfloat16),
                static_cast<size_t>(ModelConfig::HIDDEN_SIZE) * sizeof(__nv_bfloat16),
                static_cast<size_t>(T),
                cudaMemcpyDeviceToDevice, stream_);
        }
    }

    // 3. Linear Attention (GDN) OR Full Sparse Attention (QSA)
    auto project8 = [&](const QuantLinear& w, const __nv_bfloat16* x, __nv_bfloat16* y) {
        launch_w8a16_linear(x, w.packed, w.scale, y, T, w.N, w.K, stream_, match_dec);
    };
    if (!lw.is_full) {
        __nv_bfloat16* conv_st = state_.gdn_conv_state + static_cast<size_t>(lin_idx) * ModelConfig::LIN_QKV_DIM * 3;
        float* ssm_st = state_.gdn_ssm_state + static_cast<size_t>(lin_idx) * ModelConfig::LIN_V_HEADS * 128 * 128;

        const bool single = T == 1 && !capture_verify;
        // The adjacent core and norm slices are unused until convolution
        // finishes. Together they hold the raw projection during prefill.
        static_assert(ModelConfig::LIN_QKV_DIM <= 2 * ModelConfig::LIN_VAL_DIM);
        const bool tiled_conv = T >= 32 && !capture_verify;
        auto* raw_qkv = tiled_conv ? d_gdn_core_ : d_gdn_qkv_;
        launch_gdn_in_proj_fused(
            d_x_in_,
            lw.lin.in_proj_qkv.packed, lw.lin.in_proj_qkv.scale, raw_qkv, ModelConfig::LIN_QKV_DIM,
            lw.lin.in_proj_z.packed, lw.lin.in_proj_z.scale, d_gdn_z_, ModelConfig::LIN_VAL_DIM,
            lw.lin.in_proj_a, d_gdn_a_, ModelConfig::LIN_V_HEADS,
            lw.lin.in_proj_b, d_gdn_b_, ModelConfig::LIN_V_HEADS,
            T, ModelConfig::HIDDEN_SIZE, stream_, single ? conv_st : nullptr,
            single ? lw.lin.conv1d_w : nullptr, match_dec, lw.attention_w8);
        if (single) {
            launch_gated_deltanet_recurrent_m1_norm(
                d_gdn_qkv_, d_gdn_z_, d_gdn_a_, d_gdn_b_, lw.lin.A_log, lw.lin.dt_bias, lw.lin.norm_w,
                ssm_st, d_gdn_norm_, nullptr,
                ModelConfig::LIN_K_HEADS, ModelConfig::LIN_V_HEADS, ModelConfig::LIN_HEAD_DIM,
                ModelConfig::RMS_EPS, stream_);
        } else {
            __nv_bfloat16* raw_in = capture_verify ? (d_gdn_conv_raw_ + static_cast<size_t>(lin_idx) * MAX_MTP_VERIFY * ModelConfig::LIN_QKV_DIM) : nullptr;
            float* c_decay = capture_verify ? (d_gdn_c_decay_ + static_cast<size_t>(lin_idx) * MAX_MTP_VERIFY * ModelConfig::LIN_V_HEADS) : nullptr;
            float* c_knorm = capture_verify ? (d_gdn_c_knorm_ + static_cast<size_t>(lin_idx) * MAX_MTP_VERIFY * ModelConfig::LIN_K_HEADS * 128) : nullptr;
            float* c_delta = capture_verify ? (d_gdn_c_delta_ + static_cast<size_t>(lin_idx) * MAX_MTP_VERIFY * ModelConfig::LIN_V_HEADS * 128) : nullptr;

            if (tiled_conv) {
                cuda_engines::launch_causal_conv_prefill<ModelConfig::LIN_QKV_DIM, true>(
                    raw_qkv, ModelConfig::LIN_QKV_DIM, conv_st, lw.lin.conv1d_w, d_gdn_qkv_, T, stream_);
            } else {
                launch_causal_conv1d_silu(d_gdn_qkv_, conv_st, lw.lin.conv1d_w, T,
                                          ModelConfig::LIN_QKV_DIM, raw_in, stream_);
            }
            auto* core = d_gdn_core_;
            if (chunkwise_gdn_ && !capture_verify && T >= 32) {
                // WY prep consumes each sub-batch before recurrence runs on
                // this stream. Its 4096-wide output fits in the consumed
                // 8192-wide QKV prefix, even with sub-batches still to come.
                // Leave small arenas alone: the recurrent fallback reads
                // QKV while writing the result. At capacity 128 the original
                // scratch already has 4 MiB, enough for a 2.25 MiB WY chunk.
                static_assert(ModelConfig::LIN_VAL_DIM <= ModelConfig::LIN_QKV_DIM);
                const bool reuse_qkv = T > 64 && max_chunk_ >= 128;
                if (reuse_qkv) core = d_gdn_qkv_;
                auto* scratch = reuse_qkv ? d_gdn_core_ : d_gdn_norm_;
                size_t ws_total_bytes = workspace_floats_ * sizeof(float);
                size_t ws_used_bytes = static_cast<size_t>(reinterpret_cast<const char*>(scratch) -
                                                           reinterpret_cast<const char*>(d_moe_accum_));
                size_t ws_avail_bytes = (ws_total_bytes > ws_used_bytes) ? (ws_total_bytes - ws_used_bytes) : 0;
                launch_gated_deltanet_chunkwise(
                    d_gdn_qkv_, d_gdn_a_, d_gdn_b_, lw.lin.A_log, lw.lin.dt_bias, ssm_st, core,
                    T, ModelConfig::LIN_QKV_DIM, scratch, ws_avail_bytes, stream_);
            } else {
                launch_gated_deltanet_recurrent(
                    d_gdn_qkv_, d_gdn_a_, d_gdn_b_, lw.lin.A_log, lw.lin.dt_bias, ssm_st, d_gdn_core_,
                    T, ModelConfig::LIN_K_HEADS, ModelConfig::LIN_V_HEADS, ModelConfig::LIN_HEAD_DIM,
                    c_decay, c_knorm, c_delta, stream_);
            }
            launch_rmsnorm_gated_sigmoid(
                core, d_gdn_z_, lw.lin.norm_w, d_gdn_norm_,
                T, ModelConfig::LIN_V_HEADS, ModelConfig::LIN_HEAD_DIM, ModelConfig::RMS_EPS, stream_);
        }
        if (lw.attention_w8) project8(lw.lin.out_proj, d_gdn_norm_, d_blk_out_);
        else launch_w4a16_linear(d_gdn_norm_, lw.lin.out_proj.packed, lw.lin.out_proj.scale,
                            d_blk_out_, T, ModelConfig::HIDDEN_SIZE, ModelConfig::LIN_VAL_DIM, stream_, match_dec);
    } else {
        // Verifier rows stay available until the accepted length is known.
        auto* idx_qk = capture_verify
            ? d_idx_qk_raw_ + static_cast<size_t>(full_idx) * MAX_MTP_VERIFY * ModelConfig::IDX_QK_DIM
            : d_idx_qk_;
        // At T=1 there is no cross-row stride. Point the fused W8
        // projection directly at the K rows, leaving their output in
        // the original [Q | K] layout for compression and later sparse use.
        using C = ModelConfig;
        const int skip = dense_qsa && T == 1 ? C::IDX_Q_HEADS * C::IDX_HEAD_DIM : 0;
        const auto& idx = lw.full.indexer.index_qk_proj;
        launch_qsa_qkv_idx_fused(
            d_x_in_,
            lw.full.q_proj.packed, lw.full.q_proj.scale, d_q_gate_, ModelConfig::ATTN_Q_GATE_DIM,
            lw.full.k_proj.packed, lw.full.k_proj.scale, d_k_in_, ModelConfig::ATTN_KV_DIM,
            lw.full.v_proj.packed, lw.full.v_proj.scale, d_v_in_, ModelConfig::ATTN_KV_DIM,
            idx.packed + skip * (C::HIDDEN_SIZE / 4), idx.scale + skip * (C::HIDDEN_SIZE / 128),
            idx_qk + skip, C::IDX_QK_DIM - skip,
            T, ModelConfig::HIDDEN_SIZE, stream_, match_dec, lw.attention_w8);

        uint8_t* kc_base = reinterpret_cast<uint8_t*>(state_.k_cache) + static_cast<size_t>(full_idx) * state_.kv_layer_bytes_k;
        uint8_t* vc_base = reinterpret_cast<uint8_t*>(state_.v_cache) + static_cast<size_t>(full_idx) * state_.kv_layer_bytes_v;
        uint16_t* ks_base = state_.k_scale ? (state_.k_scale + static_cast<size_t>(full_idx) * state_.kv_layer_scale_elems) : nullptr;
        uint16_t* vs_base = state_.v_scale ? (state_.v_scale + static_cast<size_t>(full_idx) * state_.kv_layer_scale_elems) : nullptr;

        const int32_t* delta_ptr = d_pos_3d ? nullptr : d_rope_delta_;
        if (state_.kv_mode == KvCacheMode::BF16) {
            launch_qk_norm_rope_split_gate_bf16(
                d_q_gate_, d_k_in_, d_v_in_, lw.full.q_norm_w, lw.full.k_norm_w,
                d_pos_start, pos_start, T, d_q_, d_gate_,
                reinterpret_cast<__nv_bfloat16*>(kc_base), reinterpret_cast<__nv_bfloat16*>(vc_base),
                ModelConfig::ROPE_THETA, ModelConfig::RMS_EPS, stream_, d_block_table_, d_pos_3d, delta_ptr);
        } else if (state_.kv_mode == KvCacheMode::INT8) {
            launch_qk_norm_rope_split_gate_kv8(
                d_q_gate_, d_k_in_, d_v_in_, lw.full.q_norm_w, lw.full.k_norm_w,
                d_pos_start, pos_start, T, d_q_, d_gate_,
                reinterpret_cast<int8_t*>(kc_base), reinterpret_cast<int8_t*>(vc_base),
                ks_base, vs_base, ModelConfig::ROPE_THETA, ModelConfig::RMS_EPS, stream_, d_block_table_, d_pos_3d, delta_ptr);
        } else {
            launch_qk_norm_rope_split_gate_wht4(
                d_q_gate_, d_k_in_, d_v_in_, lw.full.q_norm_w, lw.full.k_norm_w,
                d_pos_start, pos_start, T, d_q_, d_gate_,
                kc_base, vc_base, ks_base, vs_base, ModelConfig::ROPE_THETA, ModelConfig::RMS_EPS, stream_, d_block_table_, d_pos_3d, delta_ptr, state_.kv_mode);
        }

        // QSA Indexer (index_qk_proj already fused into launch_qsa_qkv_idx_fused above)
        __nv_bfloat16* idx_ck = state_.idx_compressed_k + static_cast<size_t>(full_idx) * state_.idx_capacity_blocks * ModelConfig::IDX_HEAD_DIM;
        __nv_bfloat16* idx_tk = state_.idx_tail_k + static_cast<size_t>(full_idx) * ModelConfig::IDX_COMPRESS_RATIO * ModelConfig::IDX_HEAD_DIM;
        int3* idx_tp = state_.idx_tail_pos + static_cast<size_t>(full_idx) * ModelConfig::IDX_COMPRESS_RATIO;

        launch_qsa_indexer_qk_and_compress(
            idx_qk, lw.full.indexer.q_layernorm, lw.full.indexer.k_layernorm,
            d_pos_start, pos_start, T, dense_qsa ? nullptr : d_idx_q_, idx_ck, idx_tk, idx_tp,
            ModelConfig::ROPE_THETA, ModelConfig::RMS_EPS, !capture_verify, stream_, d_pos_3d, delta_ptr, d_block_table_);
        // These two scratch arrays are private to QSA. All full layers
        // read the very same ordered prefix until the first sparse row.
        if (!dense_qsa || full_idx == 0)
            select_qsa(idx_ck, d_pos_start, pos_start, T, dense_qsa);

        if (state_.kv_mode == KvCacheMode::BF16) {
            launch_qsa_sparse_gqa_bf16(
                d_q_, d_gate_, reinterpret_cast<const __nv_bfloat16*>(kc_base), reinterpret_cast<const __nv_bfloat16*>(vc_base),
                d_idx_sel_, d_idx_nsel_, T, ModelConfig::IDX_MAX_SELECTED, d_attn_out_, stream_, d_block_table_, d_qsa_split_);
        } else if (state_.kv_mode == KvCacheMode::INT8) {
            launch_qsa_sparse_gqa_kv8(
                d_q_, d_gate_, reinterpret_cast<const int8_t*>(kc_base), reinterpret_cast<const int8_t*>(vc_base),
                ks_base, vs_base, d_idx_sel_, d_idx_nsel_, T, ModelConfig::IDX_MAX_SELECTED, d_attn_out_, stream_, d_block_table_, d_qsa_split_);
        } else {
            launch_qsa_sparse_gqa_wht4(
                d_q_, d_gate_, kc_base, vc_base, ks_base, vs_base,
                d_idx_sel_, d_idx_nsel_, T, ModelConfig::IDX_MAX_SELECTED, d_attn_out_, stream_, d_block_table_, d_qsa_split_, state_.kv_mode);
        }

        if (lw.attention_w8) project8(lw.full.o_proj, d_attn_out_, d_blk_out_);
        else launch_w4a16_linear(d_attn_out_, lw.full.o_proj.packed, lw.full.o_proj.scale,
                                d_blk_out_, T, ModelConfig::HIDDEN_SIZE, ModelConfig::ATTN_Q_DIM, stream_, match_dec);
    }

    // 4 & 5. Fused inject attention output into 4-stream H + MLP Hyper-Connection norm (+ fused MoE router at T==1)
    if (T == 1) {
        launch_hc_full_m1_coop(
            d_H_, d_blk_out_, d_inject_w_,
            lw.mlp_hc.hc_norm, d_H_norm_,
            lw.mlp_hc.down.packed, lw.mlp_hc.down.scale,
            lw.mlp_hc.up.packed, lw.mlp_hc.up.scale,
            lw.mlp_hc.block_inject,
            d_hc_mid_, d_hc_up_, d_x_in_, d_inject_w_,
            ModelConfig::HC_COUNT, ModelConfig::HIDDEN_SIZE, ModelConfig::HC_LOWRANK,
            ModelConfig::RMS_EPS, stream_,
            lw.moe.gate_w, d_router_logits_, d_moe_ids_, d_moe_wts_,
            lw.moe.num_experts, ModelConfig::TOP_K, d_router_done_);
    } else {
        launch_hc_inject_and_gemma_rmsnorm(
            d_H_, d_blk_out_, d_inject_w_, lw.mlp_hc.hc_norm, d_H_norm_,
            T, ModelConfig::HC_COUNT, ModelConfig::HIDDEN_SIZE, ModelConfig::RMS_EPS, stream_);
        launch_hc_mix_and_inject_w8(
            d_H_norm_, lw.mlp_hc.down.packed, lw.mlp_hc.down.scale, lw.mlp_hc.up.packed, lw.mlp_hc.up.scale,
            lw.mlp_hc.block_inject, d_hc_mid_, d_hc_up_, d_x_in_, d_inject_w_,
            T, ModelConfig::HC_COUNT, ModelConfig::HIDDEN_SIZE, ModelConfig::HC_LOWRANK, stream_);
    }

    // 6. Sparse MoE (256->top8 routed + 1 gated shared expert)
    if (T != 1) {
        launch_moe_router_topk8(d_x_in_, lw.moe.gate_w, d_moe_ids_, d_moe_wts_, T, ModelConfig::HIDDEN_SIZE, lw.moe.num_experts, ModelConfig::TOP_K, stream_, d_router_logits_, d_router_done_, match_dec);
    }
    // Use identical BF16 rounding and expert accumulation for every verified
    // row unless fast_verify_ is enabled (which shares shared-expert weights across T).
    if ((T == 1 || match_dec) && ModelConfig::MOE_INTERM_SIZE == ModelConfig::SHARED_INTERM_SIZE && ModelConfig::MOE_INTERM_SIZE <= 512) {
        decode_experts(lw, T);
    } else {
        launch_moe_experts_w4a16(
            d_x_in_, d_moe_ids_, d_moe_wts_,
            lw.moe.experts_gate_up_packed, lw.moe.experts_gate_up_scale,
            lw.moe.experts_down_packed, lw.moe.experts_down_scale,
            d_moe_interm_, d_blk_out_, T, ModelConfig::HIDDEN_SIZE, ModelConfig::MOE_INTERM_SIZE, ModelConfig::TOP_K, stream_,
            lw.moe.num_experts, d_moe_exp_offsets_, d_moe_sorted_tk_, d_moe_accum_, tensor_prefill_);

        if (lw.shared_w8) {
            project8(lw.moe.shared_gate_proj, d_x_in_, d_sh_gu_);
            launch_swiglu_split(d_sh_gu_, d_sh_act_, T, ModelConfig::SHARED_INTERM_SIZE, stream_);
            project8(lw.moe.shared_down_proj, d_sh_act_, d_sh_out_);
            launch_moe_shared_gate_add(d_blk_out_, d_sh_out_, d_x_in_, lw.moe.shared_expert_gate, T, ModelConfig::HIDDEN_SIZE, stream_);
        } else if (T < 16) {
            launch_moe_shared_gate_up_swiglu_w4a16(
                d_x_in_, lw.moe.shared_gate_proj.packed, lw.moe.shared_gate_proj.scale,
                lw.moe.shared_up_proj.packed, lw.moe.shared_up_proj.scale,
                d_sh_gu_, d_sh_act_, T, ModelConfig::HIDDEN_SIZE, ModelConfig::SHARED_INTERM_SIZE, stream_,
                lw.moe.shared_expert_gate, d_sh_gate_scalar_);
            launch_moe_shared_down_gate_add_w4a16(
                d_blk_out_, d_sh_act_, lw.moe.shared_down_proj.packed, lw.moe.shared_down_proj.scale,
                d_sh_gate_scalar_, T, ModelConfig::HIDDEN_SIZE, ModelConfig::SHARED_INTERM_SIZE, stream_);
        } else {
            launch_moe_shared_gate_up_swiglu_w4a16(
                d_x_in_, lw.moe.shared_gate_proj.packed, lw.moe.shared_gate_proj.scale,
                lw.moe.shared_up_proj.packed, lw.moe.shared_up_proj.scale,
                d_sh_gu_, d_sh_act_, T, ModelConfig::HIDDEN_SIZE, ModelConfig::SHARED_INTERM_SIZE, stream_);
            launch_w4a16_linear(d_sh_act_, lw.moe.shared_down_proj.packed, lw.moe.shared_down_proj.scale,
                                d_sh_out_, T, ModelConfig::HIDDEN_SIZE, ModelConfig::SHARED_INTERM_SIZE, stream_);
            launch_moe_shared_gate_add(d_blk_out_, d_sh_out_, d_x_in_, lw.moe.shared_expert_gate, T, ModelConfig::HIDDEN_SIZE, stream_);
        }
    }

    // 7. Inject MoE output back into 4-stream H (fused with next layer's attn HC norm when possible)
    if (layer_idx >= 0 && layer_idx + 1 < static_cast<int>(w_->layers.size()) && !w_->layers[layer_idx + 1].ple.present) {
        if (T > 1) {
            launch_hc_inject_and_gemma_rmsnorm(
                d_H_, d_blk_out_, d_inject_w_, w_->layers[layer_idx + 1].attn_hc.hc_norm, d_H_norm_,
                T, ModelConfig::HC_COUNT, ModelConfig::HIDDEN_SIZE, ModelConfig::RMS_EPS, stream_);
        }
    } else {
        launch_hc_inject_add(d_H_, d_blk_out_, d_inject_w_, T, ModelConfig::HC_COUNT, ModelConfig::HIDDEN_SIZE, stream_);
    }
}

int32_t Qwen4Model::forward_tokens(const int32_t* tokens, int T, std::vector<float>* out_logits_host) {
    return forward_multimodal(tokens, T, nullptr, nullptr, nullptr, nullptr, rope_delta_, out_logits_host);
}

void Qwen4Model::reset_sampling_seen() {
    if (d_seen_mask_ && w_) {
        cudaMemsetAsync(d_seen_mask_, 0, static_cast<size_t>(w_->vocab_size), stream_);
    }
}

void Qwen4Model::mark_sampling_seen(int32_t token_id) {
    if (d_seen_mask_ && w_ && token_id >= 0 && token_id < w_->vocab_size) {
        cudaMemsetAsync(d_seen_mask_ + token_id, 1, 1, stream_);
    }
}

bool Qwen4Model::launch_decode_m1(bool sampled) {
    // Re-evaluate after every prefix restore, verification or reset. Both
    // the first sparse row and the last dense row can occur on replay.
    const bool dense = state_.cur_pos < ModelConfig::IDX_MAX_SELECTED;
    auto& entry = decode_graphs_[sampled][dense];
    if (!entry.exec) {
        if (cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal) != cudaSuccess)
            return false;
        enqueue_decode_m1_body(dense);
        if (sampled) {
            launch_sample_candidates_bf16_dyn(
                d_logits_, d_seen_mask_, w_->vocab_size, d_sample_params_,
                d_sample_hist_, d_sample_meta_, d_sample_buf_, stream_);
            cudaMemcpyAsync(h_sample_buf_, d_sample_buf_, sizeof(GpuSampleCandBuf),
                            cudaMemcpyDeviceToHost, stream_);
        } else {
            launch_argmax_bf16(d_logits_, w_->vocab_size, d_argmax_, stream_);
        }
        if (cudaStreamEndCapture(stream_, &entry.graph) != cudaSuccess) return false;
        if (cudaGraphInstantiate(&entry.exec, entry.graph, nullptr, nullptr, 0) != cudaSuccess) {
            cudaGraphDestroy(entry.graph);
            entry = {};
            return false;
        }
    }
    return cudaGraphLaunch(entry.exec, stream_) == cudaSuccess;
}

void Qwen4Model::enqueue_decode_m1_body(bool dense_qsa) {
    launch_embed_lookup_w8(d_tok_ids_, 1, w_->embed_tokens.packed, w_->embed_tokens.scale,
                           d_embed_, ModelConfig::HIDDEN_SIZE, stream_);
    launch_hc_expand(d_embed_, d_H_, 1, ModelConfig::HC_COUNT, ModelConfig::HIDDEN_SIZE, stream_);
    int lin_idx = 0, full_idx = 0;
    for (int l = 0; l < w_->num_layers; ++l) {
        run_layer(w_->layers[l], l, lin_idx, full_idx, 1, 0, false, nullptr, d_cur_pos_, true, dense_qsa);
        if (w_->layers[l].is_full) ++full_idx;
        else ++lin_idx;
    }
    cudaMemcpyAsync(state_.last_hc_hidden, d_H_,
                    ModelConfig::HC_HIDDEN_SIZE * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_);
    launch_hc_full_m1_coop(
        state_.last_hc_hidden, nullptr, nullptr,
        w_->hc_mixer.hc_norm, d_H_norm_,
        w_->hc_mixer.down.packed, w_->hc_mixer.down.scale,
        w_->hc_mixer.up.packed, w_->hc_mixer.up.scale,
        nullptr, d_hc_mid_, d_hc_up_, d_x_in_, nullptr,
        ModelConfig::HC_COUNT, ModelConfig::HIDDEN_SIZE, ModelConfig::HC_LOWRANK,
        ModelConfig::RMS_EPS, stream_);
    launch_w8a16_linear(d_x_in_, w_->lm_head.packed, w_->lm_head.scale, d_logits_, 1, w_->vocab_size, ModelConfig::HIDDEN_SIZE, stream_);
}

int32_t Qwen4Model::finish_sample_from_host_buf(
    const SamplingParams& p, int k,
    const std::vector<int32_t>& gen_history, uint64_t& rng_state, int row) {
    const auto& buf = h_sample_buf_[row];
    const int V = w_->vocab_size;
    const int min_cand = (p.ban_token >= 0 && k < V) ? (k + 1) : k;
    if (buf.total_cand > GpuSampleCandBuf::MAX_CAND || buf.cand_count < min_cand) {
        std::vector<uint16_t> tmp(V);
        const auto read = cudaMemcpyAsync(tmp.data(), d_logits_ + size_t(row) * V,
                                          tmp.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream_);
        if (cudaStreamSynchronize(stream_) != cudaSuccess || read != cudaSuccess) return -1;
        std::vector<float> logits(V);
        for (int i = 0; i < V; ++i) logits[i] = __bfloat162float(__ushort_as_bfloat16(tmp[i]));
        return sample_logits_cpu(logits, p, gen_history, rng_state);
    }

    int order[GpuSampleCandBuf::MAX_CAND];
    float probs[256];
    return finish_candidates(p, rng_state, buf.cand_count, k, buf.vals, buf.ids, order, probs);
}

int32_t Qwen4Model::sample_last_logits_gpu(
    const SamplingParams& p, const std::vector<int32_t>& gen_history, uint64_t& rng_state) {
    const int V = w_->vocab_size;
    const bool use_pen = !gen_history.empty() &&
        ((p.repetition_penalty != 1.0f && p.repetition_penalty > 0.0f) || p.presence_penalty != 0.0f);
    const int k = sample_top_k(p, V);
    const int k_fetch = sample_top_k_fetch(p, V);
    if (k_fetch > 256) {
        std::vector<uint16_t> tmp(V);
        cudaMemcpyAsync(tmp.data(), d_logits_, static_cast<size_t>(V) * 2, cudaMemcpyDeviceToHost, stream_);
        cudaStreamSynchronize(stream_);
        std::vector<float> logits(V);
        for (int i = 0; i < V; ++i) logits[i] = __bfloat162float(__ushort_as_bfloat16(tmp[i]));
        return sample_logits_cpu(logits, p, gen_history, rng_state);
    }

    launch_sample_candidates_bf16(
        d_logits_, use_pen ? d_seen_mask_ : nullptr, V, k_fetch,
        p.repetition_penalty, p.presence_penalty,
        d_sample_hist_, d_sample_meta_, d_sample_buf_, stream_);
    cudaMemcpyAsync(h_sample_buf_, d_sample_buf_, sizeof(GpuSampleCandBuf), cudaMemcpyDeviceToHost, stream_);
    cudaStreamSynchronize(stream_);
    return finish_sample_from_host_buf(p, k, gen_history, rng_state);
}

int32_t Qwen4Model::forward_token_and_sample(
    int32_t token, const SamplingParams& sp,
    const std::vector<int32_t>& gen_history, uint64_t& rng_state) {
    const int V = w_->vocab_size;
    const int k = sample_top_k(sp, V);
    const int k_fetch = sample_top_k_fetch(sp, V);
    if (k_fetch > 256) {
        if (forward_tokens(&token, 1, nullptr) < 0) return -1;
        return sample_last_logits_gpu(sp, gen_history, rng_state);
    }

    if (!ensure_paged_blocks(state_.cur_pos + 1)) return -1;
    const bool use_pen = !gen_history.empty() &&
        ((sp.repetition_penalty != 1.0f && sp.repetition_penalty > 0.0f) || sp.presence_penalty != 0.0f);
    GpuSampleParams gsp{k_fetch, use_pen ? 1 : 0, sp.repetition_penalty, sp.presence_penalty};
    cudaMemcpyAsync(d_tok_ids_, &token, sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    int32_t cur_pos_val = state_.cur_pos;
    cudaMemcpyAsync(d_cur_pos_, &cur_pos_val, sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(d_sample_params_, &gsp, sizeof(GpuSampleParams), cudaMemcpyHostToDevice, stream_);

    if (!launch_decode_m1(true)) return -1;
    if (dflash2_ && dflash2_->loaded()) {
        dflash2_->commit_taps(d_df_taps_, 1, state_.cur_pos, stream_);
    }
    state_.cur_pos += 1;
    if (token == ModelConfig::EOS_TOKEN_ID) {
        ple_ctx_host_[0] = ModelConfig::EOS_TOKEN_ID;
        ple_ctx_host_[1] = ModelConfig::EOS_TOKEN_ID;
    } else {
        ple_ctx_host_[0] = ple_ctx_host_[1];
        ple_ctx_host_[1] = token;
    }
    cudaStreamSynchronize(stream_);
    return finish_sample_from_host_buf(sp, k, gen_history, rng_state);
}

int32_t Qwen4Model::forward_multimodal(
    const int32_t* tokens, int T,
    const int3* pos_3d,
    const std::vector<PreprocessedImage>* images,
    const std::vector<int>* image_starts,
    const VisionEncoder* vision,
    int decode_rope_delta,
    std::vector<float>* out_logits_host) {
    // Fast path: T == 1 text-only decode uses a captured CUDA Graph (eliminates ~700 kernel launches/tok!)
    if (T == 1 && !pos_3d && (!images || images->empty())) {
        if (!ensure_paged_blocks(state_.cur_pos + 1)) return -1;
        if (decode_rope_delta != rope_delta_) {
            rope_delta_ = decode_rope_delta;
            int32_t dval = rope_delta_;
            cudaMemcpyAsync(d_rope_delta_, &dval, sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
        }
        cudaMemcpyAsync(d_tok_ids_, tokens, sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
        int32_t cur_pos_val = state_.cur_pos;
        cudaMemcpyAsync(d_cur_pos_, &cur_pos_val, sizeof(int32_t), cudaMemcpyHostToDevice, stream_);

        if (!launch_decode_m1(false)) return -1;
        if (dflash2_ && dflash2_->loaded()) {
            dflash2_->commit_taps(d_df_taps_, 1, state_.cur_pos, stream_);
        }
        state_.cur_pos += 1;
        int32_t tid = tokens[0];
        if (tid == ModelConfig::EOS_TOKEN_ID) {
            ple_ctx_host_[0] = ModelConfig::EOS_TOKEN_ID;
            ple_ctx_host_[1] = ModelConfig::EOS_TOKEN_ID;
        } else {
            ple_ctx_host_[0] = ple_ctx_host_[1];
            ple_ctx_host_[1] = tid;
        }

        int32_t next_tok = 0;
        cudaMemcpyAsync(&next_tok, d_argmax_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
        if (out_logits_host) {
            std::vector<uint16_t> tmp(w_->vocab_size);
            cudaMemcpyAsync(tmp.data(), d_logits_, static_cast<size_t>(w_->vocab_size) * 2, cudaMemcpyDeviceToHost, stream_);
            cudaStreamSynchronize(stream_);
            out_logits_host->resize(w_->vocab_size);
            for (int i = 0; i < w_->vocab_size; ++i) {
                (*out_logits_host)[i] = __bfloat162float(__ushort_as_bfloat16(tmp[i]));
            }
        } else {
            cudaStreamSynchronize(stream_);
        }
        return next_tok;
    }

    if (!enqueue_prefill(tokens, T, pos_3d, images, image_starts, vision, decode_rope_delta)) return -1;
    // Final hyper_connection_mixer on last token -> lm_head -> argmax
    launch_grouped_gemma_rmsnorm(state_.last_hc_hidden, w_->hc_mixer.hc_norm, d_H_norm_, 1, ModelConfig::HC_COUNT, ModelConfig::HIDDEN_SIZE, ModelConfig::RMS_EPS, stream_);
    launch_hc_mix_and_inject_w8(
        d_H_norm_, w_->hc_mixer.down.packed, w_->hc_mixer.down.scale, w_->hc_mixer.up.packed, w_->hc_mixer.up.scale,
        nullptr, d_hc_mid_, d_hc_up_, d_x_in_, nullptr,
        1, ModelConfig::HC_COUNT, ModelConfig::HIDDEN_SIZE, ModelConfig::HC_LOWRANK, stream_);

    launch_w8a16_linear(d_x_in_, w_->lm_head.packed, w_->lm_head.scale, d_logits_, 1, w_->vocab_size, ModelConfig::HIDDEN_SIZE, stream_);
    launch_argmax_bf16(d_logits_, w_->vocab_size, d_argmax_, stream_);

    int32_t next_tok = 0;
    cudaMemcpyAsync(&next_tok, d_argmax_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
    if (out_logits_host) {
        std::vector<uint16_t> tmp(w_->vocab_size);
        cudaMemcpyAsync(tmp.data(), d_logits_, static_cast<size_t>(w_->vocab_size) * 2, cudaMemcpyDeviceToHost, stream_);
        cudaStreamSynchronize(stream_);
        out_logits_host->resize(w_->vocab_size);
        for (int i = 0; i < w_->vocab_size; ++i) {
            (*out_logits_host)[i] = __bfloat162float(__ushort_as_bfloat16(tmp[i]));
        }
    } else {
        cudaStreamSynchronize(stream_);
    }
    return next_tok;
}

bool Qwen4Model::forward_batch_decode(
    Qwen4Model* const* slots,
    const int32_t* tokens,
    int B,
    int32_t* out_next_tokens,
    const SamplingParams* const* sp,
    const std::vector<int32_t>* const* gen_history,
    uint64_t* const* rng_states) {
    if (!slots || !tokens || !out_next_tokens || B <= 0 || B > MAX_MTP_VERIFY) return false;
    for (int b = 0; b < B; ++b) {
        if (!slots[b] || !slots[b]->capture_id_ || slots[b]->w_ != slots[0]->w_ ||
            tokens[b] < 0 || tokens[b] >= slots[0]->w_->vocab_size ||
            std::find(slots, slots + b, slots[b]) != slots + b) return false;
    }
    if (B == 1) {
        if (sp && sp[0] && gen_history && gen_history[0] && rng_states && rng_states[0]) {
            out_next_tokens[0] = slots[0]->forward_token_and_sample(tokens[0], *sp[0], *gen_history[0], *rng_states[0]);
        } else {
            out_next_tokens[0] = slots[0]->forward_tokens(&tokens[0], 1);
        }
        return out_next_tokens[0] >= 0;
    }

    Qwen4Model& h = *slots[0];
    const ModelWeights& w = *h.w_;
    cudaStream_t s = h.stream_;
    using M = ModelConfig;
    static_assert(M::MOE_INTERM_SIZE == M::SHARED_INTERM_SIZE && M::MOE_INTERM_SIZE <= 512);
    if (B > h.max_chunk_) return false;

    // Complete reservations first. On failure an owner only has to drain
    // its own stream before recycling the worker's cursor or pages.
    for (int b = 0; b < B; ++b)
        if (!slots[b]->ensure_paged_blocks(slots[b]->state_.cur_pos + 1)) return false;
    for (int b = 0; b < B; ++b) {
        auto& m = *slots[b];
        if (cudaMemcpyAsync(m.d_cur_pos_, &m.state_.cur_pos, sizeof(int32_t),
                            cudaMemcpyHostToDevice, m.stream_) != cudaSuccess) return false;
        if (m.stream_ != s && cudaStreamSynchronize(m.stream_) != cudaSuccess) return false;
    }
    if (cudaMemcpyAsync(h.d_tok_ids_, tokens, static_cast<size_t>(B) * sizeof(int32_t),
                        cudaMemcpyHostToDevice, s) != cudaSuccess) return false;

    // Look up or capture a CUDA Graph for this exact worker tuple (eliminates ~900 kernel launches/step).
    BatchGraphEntry* entry = nullptr;
    for (auto& bg : h.batch_graphs_) {
        if (bg.matches(slots, B)) { entry = &bg; break; }
    }

    if (!entry) {
        if (h.batch_graphs_.size() >= 16) {
            if (h.batch_graphs_.front().exec) cudaGraphExecDestroy(h.batch_graphs_.front().exec);
            if (h.batch_graphs_.front().graph) cudaGraphDestroy(h.batch_graphs_.front().graph);
            h.batch_graphs_.erase(h.batch_graphs_.begin());
        }
        BatchGraphEntry bg{};
        bg.B = B;
        for (int b = 0; b < B; ++b) bg.ids[b] = slots[b]->capture_id_;

        if (cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed) != cudaSuccess) return false;
        // Batching unrelated requests must not change a worker's arithmetic.
        // Reuse the default verifier paths, regardless of the speculative flag.
        constexpr bool match_decode = true;

        // 0. Embed all B tokens and expand to 4-stream HC state in one batched pass.
        launch_embed_lookup_w8(h.d_tok_ids_, B, w.embed_tokens.packed, w.embed_tokens.scale,
                               h.d_embed_, M::HIDDEN_SIZE, s);
        launch_hc_expand(h.d_embed_, h.d_H_, B, M::HC_COUNT, M::HIDDEN_SIZE, s);

        auto project8 = [&](const QuantLinear& q, const __nv_bfloat16* x, __nv_bfloat16* y) {
            launch_w8a16_linear(x, q.packed, q.scale, y, B, q.N, q.K, s, match_decode);
        };

        int lin_idx = 0;
        int full_idx = 0;
        for (int layer_idx = 0; layer_idx < static_cast<int>(w.layers.size()); ++layer_idx) {
            const LayerWeights& lw = w.layers[layer_idx];

            // 1. Optional PLE n-gram injection (layer 1 only)
            if (lw.ple.present) {
                for (int b = 0; b < B; ++b) {
                    launch_ple_hash_ngrams(
                        h.d_tok_ids_ + b, slots[b]->state_.ple_ctx_ids,
                        lw.ple.layer_multipliers, lw.ple.head_vocab_sizes, lw.ple.head_offsets,
                        h.d_ple_rows_ + static_cast<size_t>(b) * M::NGRAM_HEADS, 1, M::EOS_TOKEN_ID, true, s);
                }
                if (lw.ple.table_is_w4) {
                    launch_ple_gather_w4(h.d_ple_rows_, lw.ple.table_packed, lw.ple.table_scale,
                                         h.d_ple_emb_, B, M::NGRAM_HEADS, M::NGRAM_HEAD_DIM, s);
                } else {
                    launch_ple_gather_w8(h.d_ple_rows_, lw.ple.table_packed, lw.ple.table_scale,
                                         h.d_ple_emb_, B, M::NGRAM_HEADS, M::NGRAM_HEAD_DIM, s);
                }
                launch_w8a16_linear(h.d_ple_emb_, lw.ple.key_proj.packed, lw.ple.key_proj.scale,
                                    h.d_ple_k_, B, M::HC_HIDDEN_SIZE, M::PLE_EMBED_DIM, s, match_decode);
                launch_w8a16_linear(h.d_ple_emb_, lw.ple.value_proj.packed, lw.ple.value_proj.scale,
                                    h.d_ple_v_, B, M::HIDDEN_SIZE, M::PLE_EMBED_DIM, s, match_decode);
                launch_ple_gate_and_norm(h.d_H_, h.d_ple_k_, h.d_ple_v_, lw.ple.norm_key, lw.ple.norm_query, lw.ple.norm_conv,
                                         h.d_ple_g_, h.d_ple_gn_, B, M::HC_COUNT, M::HIDDEN_SIZE, M::RMS_EPS, s);
                for (int b = 0; b < B; ++b) {
                    size_t off = static_cast<size_t>(b) * M::HC_HIDDEN_SIZE;
                    launch_ple_dilated_conv_silu_add(
                        h.d_H_ + off, h.d_ple_g_ + off, h.d_ple_gn_ + off,
                        slots[b]->state_.ple_conv_state, lw.ple.conv1d_w,
                        1, M::HC_HIDDEN_SIZE, M::PLE_CONV_K, M::PLE_CONV_DILATION, true, s);
                }
            }

            // 2. Attention HC mix (batched B — reads HC weights ONCE)
            bool skip_attn_norm = (layer_idx > 0 && !lw.ple.present);
            if (!skip_attn_norm) {
                launch_grouped_gemma_rmsnorm(h.d_H_, lw.attn_hc.hc_norm, h.d_H_norm_, B, M::HC_COUNT, M::HIDDEN_SIZE, M::RMS_EPS, s);
            }
            launch_hc_mix_and_inject_w8(
                h.d_H_norm_, lw.attn_hc.down.packed, lw.attn_hc.down.scale, lw.attn_hc.up.packed, lw.attn_hc.up.scale,
                lw.attn_hc.block_inject, h.d_hc_mid_, h.d_hc_up_, h.d_x_in_, h.d_inject_w_,
                B, M::HC_COUNT, M::HIDDEN_SIZE, M::HC_LOWRANK, s);

            // Serial decode saves each drafter's input before attention.
            for (int b = 0; b < B; ++b) {
                auto* m = slots[b];
                if (!m->dflash2_) continue;
                const int tap = m->dflash2_->tap_slot_for_layer(layer_idx);
                if (tap >= 0)
                    cudaMemcpyAsync(m->d_df_taps_ + tap * M::HIDDEN_SIZE, h.d_x_in_ + b * M::HIDDEN_SIZE,
                                    M::HIDDEN_SIZE * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, s);
            }

            // 3. Linear Attention (GDN) or Full Sparse Attention (QSA)
            if (!lw.is_full) {
                launch_gdn_in_proj_fused(
                    h.d_x_in_,
                    lw.lin.in_proj_qkv.packed, lw.lin.in_proj_qkv.scale, h.d_gdn_qkv_, M::LIN_QKV_DIM,
                    lw.lin.in_proj_z.packed, lw.lin.in_proj_z.scale, h.d_gdn_z_, M::LIN_VAL_DIM,
                    lw.lin.in_proj_a, h.d_gdn_a_, M::LIN_V_HEADS,
                    lw.lin.in_proj_b, h.d_gdn_b_, M::LIN_V_HEADS,
                    B, M::HIDDEN_SIZE, s, nullptr, nullptr, match_decode, lw.attention_w8);

                for (int b = 0; b < B; ++b) {
                    Qwen4State& st = slots[b]->state_;
                    __nv_bfloat16* conv_st = st.gdn_conv_state + static_cast<size_t>(lin_idx) * M::LIN_QKV_DIM * 3;
                    float* ssm_st = st.gdn_ssm_state + static_cast<size_t>(lin_idx) * M::LIN_V_HEADS * 128 * 128;
                    __nv_bfloat16* qkv_b = h.d_gdn_qkv_ + static_cast<size_t>(b) * M::LIN_QKV_DIM;
                    __nv_bfloat16* z_b   = h.d_gdn_z_   + static_cast<size_t>(b) * M::LIN_VAL_DIM;
                    __nv_bfloat16* a_b   = h.d_gdn_a_   + static_cast<size_t>(b) * M::LIN_V_HEADS;
                    __nv_bfloat16* b_b   = h.d_gdn_b_   + static_cast<size_t>(b) * M::LIN_V_HEADS;
                    __nv_bfloat16* norm_b = h.d_gdn_norm_ + static_cast<size_t>(b) * M::LIN_VAL_DIM;

                    launch_causal_conv1d_silu(qkv_b, conv_st, lw.lin.conv1d_w, 1, M::LIN_QKV_DIM, nullptr, s);
                    launch_gated_deltanet_recurrent_m1_norm(
                        qkv_b, z_b, a_b, b_b, lw.lin.A_log, lw.lin.dt_bias, lw.lin.norm_w,
                        ssm_st, norm_b, nullptr,
                        M::LIN_K_HEADS, M::LIN_V_HEADS, M::LIN_HEAD_DIM, M::RMS_EPS, s);
                }

                if (lw.attention_w8) project8(lw.lin.out_proj, h.d_gdn_norm_, h.d_blk_out_);
                else launch_w4a16_linear(h.d_gdn_norm_, lw.lin.out_proj.packed, lw.lin.out_proj.scale,
                                         h.d_blk_out_, B, M::HIDDEN_SIZE, M::LIN_VAL_DIM, s, match_decode);
                ++lin_idx;
            } else {
                launch_qsa_qkv_idx_fused(
                    h.d_x_in_,
                    lw.full.q_proj.packed, lw.full.q_proj.scale, h.d_q_gate_, M::ATTN_Q_GATE_DIM,
                    lw.full.k_proj.packed, lw.full.k_proj.scale, h.d_k_in_, M::ATTN_KV_DIM,
                    lw.full.v_proj.packed, lw.full.v_proj.scale, h.d_v_in_, M::ATTN_KV_DIM,
                    lw.full.indexer.index_qk_proj.packed, lw.full.indexer.index_qk_proj.scale, h.d_idx_qk_, M::IDX_QK_DIM,
                    B, M::HIDDEN_SIZE, s, match_decode, lw.attention_w8);

                for (int b = 0; b < B; ++b) {
                    Qwen4State& st = slots[b]->state_;
                    const int32_t* d_pos_b = slots[b]->d_cur_pos_;
                    const int32_t* delta_ptr = slots[b]->d_rope_delta_;
                    uint8_t* kc_base = reinterpret_cast<uint8_t*>(st.k_cache) + static_cast<size_t>(full_idx) * st.kv_layer_bytes_k;
                    uint8_t* vc_base = reinterpret_cast<uint8_t*>(st.v_cache) + static_cast<size_t>(full_idx) * st.kv_layer_bytes_v;
                    uint16_t* ks_base = st.k_scale ? (st.k_scale + static_cast<size_t>(full_idx) * st.kv_layer_scale_elems) : nullptr;
                    uint16_t* vs_base = st.v_scale ? (st.v_scale + static_cast<size_t>(full_idx) * st.kv_layer_scale_elems) : nullptr;

                    const __nv_bfloat16* qg_b = h.d_q_gate_ + static_cast<size_t>(b) * M::ATTN_Q_GATE_DIM;
                    const __nv_bfloat16* ki_b = h.d_k_in_   + static_cast<size_t>(b) * M::ATTN_KV_DIM;
                    const __nv_bfloat16* vi_b = h.d_v_in_   + static_cast<size_t>(b) * M::ATTN_KV_DIM;
                    const __nv_bfloat16* iq_b = h.d_idx_qk_ + static_cast<size_t>(b) * M::IDX_QK_DIM;
                    __nv_bfloat16* q_b    = h.d_q_    + static_cast<size_t>(b) * M::ATTN_Q_DIM;
                    __nv_bfloat16* gate_b = h.d_gate_ + static_cast<size_t>(b) * M::ATTN_Q_DIM;
                    __nv_bfloat16* idxq_b = h.d_idx_q_ + static_cast<size_t>(b) * M::IDX_Q_HEADS * M::IDX_HEAD_DIM;

                    if (st.kv_mode == KvCacheMode::BF16) {
                        launch_qk_norm_rope_split_gate_bf16(
                            qg_b, ki_b, vi_b, lw.full.q_norm_w, lw.full.k_norm_w,
                            d_pos_b, 0, 1, q_b, gate_b,
                            reinterpret_cast<__nv_bfloat16*>(kc_base), reinterpret_cast<__nv_bfloat16*>(vc_base),
                            M::ROPE_THETA, M::RMS_EPS, s, slots[b]->d_block_table_, nullptr, delta_ptr);
                    } else if (st.kv_mode == KvCacheMode::INT8) {
                        launch_qk_norm_rope_split_gate_kv8(
                            qg_b, ki_b, vi_b, lw.full.q_norm_w, lw.full.k_norm_w,
                            d_pos_b, 0, 1, q_b, gate_b,
                            reinterpret_cast<int8_t*>(kc_base), reinterpret_cast<int8_t*>(vc_base),
                            ks_base, vs_base, M::ROPE_THETA, M::RMS_EPS, s, slots[b]->d_block_table_, nullptr, delta_ptr);
                    } else {
                        launch_qk_norm_rope_split_gate_wht4(
                            qg_b, ki_b, vi_b, lw.full.q_norm_w, lw.full.k_norm_w,
                            d_pos_b, 0, 1, q_b, gate_b,
                            kc_base, vc_base, ks_base, vs_base, M::ROPE_THETA, M::RMS_EPS, s, slots[b]->d_block_table_, nullptr, delta_ptr, st.kv_mode);
                    }

                    __nv_bfloat16* idx_ck = st.idx_compressed_k + static_cast<size_t>(full_idx) * st.idx_capacity_blocks * M::IDX_HEAD_DIM;
                    __nv_bfloat16* idx_tk = st.idx_tail_k + static_cast<size_t>(full_idx) * M::IDX_COMPRESS_RATIO * M::IDX_HEAD_DIM;
                    int3* idx_tp = st.idx_tail_pos + static_cast<size_t>(full_idx) * M::IDX_COMPRESS_RATIO;
                    launch_qsa_indexer_qk_and_compress(
                        iq_b, lw.full.indexer.q_layernorm, lw.full.indexer.k_layernorm,
                        d_pos_b, 0, 1, idxq_b, idx_ck, idx_tk, idx_tp,
                        M::ROPE_THETA, M::RMS_EPS, true, s, nullptr, delta_ptr, slots[b]->d_block_table_);
                }

                for (int b = 0; b < B; ++b) {
                    Qwen4State& st = slots[b]->state_;
                    __nv_bfloat16* idx_ck = st.idx_compressed_k + static_cast<size_t>(full_idx) * st.idx_capacity_blocks * M::IDX_HEAD_DIM;
                    launch_qsa_indexer_score_topk(
                        h.d_idx_q_ + static_cast<size_t>(b) * M::IDX_Q_HEADS * M::IDX_HEAD_DIM,
                        idx_ck, slots[b]->d_cur_pos_, 0, 1, M::IDX_BUDGET_BLOCKS, slots[b]->d_moe_accum_,
                        h.d_idx_sel_ + static_cast<size_t>(b) * M::IDX_MAX_SELECTED,
                        h.d_idx_nsel_ + b, st.max_blocks, s, slots[b]->radix_qsa_, slots[b]->workspace_floats_,
                        slots[b]->d_block_table_);
                }
                for (int b = 0; b < B; ++b) {
                    Qwen4State& st = slots[b]->state_;
                    uint8_t* kc_base = reinterpret_cast<uint8_t*>(st.k_cache) + static_cast<size_t>(full_idx) * st.kv_layer_bytes_k;
                    uint8_t* vc_base = reinterpret_cast<uint8_t*>(st.v_cache) + static_cast<size_t>(full_idx) * st.kv_layer_bytes_v;
                    uint16_t* ks_base = st.k_scale ? (st.k_scale + static_cast<size_t>(full_idx) * st.kv_layer_scale_elems) : nullptr;
                    uint16_t* vs_base = st.v_scale ? (st.v_scale + static_cast<size_t>(full_idx) * st.kv_layer_scale_elems) : nullptr;
                    const __nv_bfloat16* q_b    = h.d_q_        + static_cast<size_t>(b) * M::ATTN_Q_DIM;
                    const __nv_bfloat16* gate_b = h.d_gate_     + static_cast<size_t>(b) * M::ATTN_Q_DIM;
                    const int32_t* sel_b        = h.d_idx_sel_  + static_cast<size_t>(b) * M::IDX_MAX_SELECTED;
                    const int32_t* nsel_b       = h.d_idx_nsel_ + b;
                    __nv_bfloat16* out_b        = h.d_attn_out_ + static_cast<size_t>(b) * M::ATTN_Q_DIM;

                    if (st.kv_mode == KvCacheMode::BF16) {
                        launch_qsa_sparse_gqa_bf16(
                            q_b, gate_b, reinterpret_cast<const __nv_bfloat16*>(kc_base), reinterpret_cast<const __nv_bfloat16*>(vc_base),
                            sel_b, nsel_b, 1, M::IDX_MAX_SELECTED, out_b, s, slots[b]->d_block_table_, h.d_qsa_split_);
                    } else if (st.kv_mode == KvCacheMode::INT8) {
                        launch_qsa_sparse_gqa_kv8(
                            q_b, gate_b, reinterpret_cast<const int8_t*>(kc_base), reinterpret_cast<const int8_t*>(vc_base),
                            ks_base, vs_base, sel_b, nsel_b, 1, M::IDX_MAX_SELECTED, out_b, s, slots[b]->d_block_table_, h.d_qsa_split_);
                    } else {
                        launch_qsa_sparse_gqa_wht4(
                            q_b, gate_b, kc_base, vc_base, ks_base, vs_base,
                            sel_b, nsel_b, 1, M::IDX_MAX_SELECTED, out_b, s, slots[b]->d_block_table_, h.d_qsa_split_, st.kv_mode);
                    }
                }

                if (lw.attention_w8) project8(lw.full.o_proj, h.d_attn_out_, h.d_blk_out_);
                else launch_w4a16_linear(h.d_attn_out_, lw.full.o_proj.packed, lw.full.o_proj.scale,
                                         h.d_blk_out_, B, M::HIDDEN_SIZE, M::ATTN_Q_DIM, s, match_decode);
                ++full_idx;
            }

            // 4 & 5. Attn inject + MLP HC mix (batched B)
            launch_hc_inject_and_gemma_rmsnorm(
                h.d_H_, h.d_blk_out_, h.d_inject_w_, lw.mlp_hc.hc_norm, h.d_H_norm_,
                B, M::HC_COUNT, M::HIDDEN_SIZE, M::RMS_EPS, s);
            launch_hc_mix_and_inject_w8(
                h.d_H_norm_, lw.mlp_hc.down.packed, lw.mlp_hc.down.scale, lw.mlp_hc.up.packed, lw.mlp_hc.up.scale,
                lw.mlp_hc.block_inject, h.d_hc_mid_, h.d_hc_up_, h.d_x_in_, h.d_inject_w_,
                B, M::HC_COUNT, M::HIDDEN_SIZE, M::HC_LOWRANK, s);

            // 6. Sparse MoE with the same routed and shared reductions as a single row.
            launch_moe_router_topk8(h.d_x_in_, lw.moe.gate_w, h.d_moe_ids_, h.d_moe_wts_,
                                    B, M::HIDDEN_SIZE, lw.moe.num_experts, M::TOP_K, s,
                                    h.d_router_logits_, h.d_router_done_, match_decode);
            h.decode_experts(lw, B);

            // 7. MoE inject into 4-stream H (fused with next layer's attn HC norm when possible)
            if (layer_idx + 1 < static_cast<int>(w.layers.size()) && !w.layers[layer_idx + 1].ple.present) {
                launch_hc_inject_and_gemma_rmsnorm(
                    h.d_H_, h.d_blk_out_, h.d_inject_w_, w.layers[layer_idx + 1].attn_hc.hc_norm, h.d_H_norm_,
                    B, M::HC_COUNT, M::HIDDEN_SIZE, M::RMS_EPS, s);
            } else {
                launch_hc_inject_add(h.d_H_, h.d_blk_out_, h.d_inject_w_, B, M::HC_COUNT, M::HIDDEN_SIZE, s);
            }
        }

        // 8. Final HC mixer and LM head.
        launch_grouped_gemma_rmsnorm(h.d_H_, w.hc_mixer.hc_norm, h.d_H_norm_, B, M::HC_COUNT, M::HIDDEN_SIZE, M::RMS_EPS, s);
        launch_hc_mix_and_inject_w8(
            h.d_H_norm_, w.hc_mixer.down.packed, w.hc_mixer.down.scale, w.hc_mixer.up.packed, w.hc_mixer.up.scale,
            nullptr, h.d_hc_mid_, h.d_hc_up_, h.d_x_in_, nullptr,
            B, M::HC_COUNT, M::HIDDEN_SIZE, M::HC_LOWRANK, s);
        launch_w8a16_linear(h.d_x_in_, w.lm_head.packed, w.lm_head.scale, h.d_logits_, B, w.vocab_size, M::HIDDEN_SIZE, s, match_decode);

        // Save per-slot last_hc_hidden, copy logits for follower slots (for sampling), and compute greedy argmax.
        for (int b = 0; b < B; ++b) {
            Qwen4Model* m = slots[b];
            cudaMemcpyAsync(m->state_.last_hc_hidden, h.d_H_ + static_cast<size_t>(b) * M::HC_HIDDEN_SIZE,
                            M::HC_HIDDEN_SIZE * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, s);
            if (b > 0) {
                cudaMemcpyAsync(m->d_logits_, h.d_logits_ + static_cast<size_t>(b) * w.vocab_size,
                                static_cast<size_t>(w.vocab_size) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, s);
            }
            launch_argmax_bf16(h.d_logits_ + static_cast<size_t>(b) * w.vocab_size, w.vocab_size, h.d_argmax_batch_ + b, s);
        }

        if (cudaStreamEndCapture(s, &bg.graph) != cudaSuccess) return false;
        if (cudaGraphInstantiate(&bg.exec, bg.graph, nullptr, nullptr, 0) != cudaSuccess) {
            cudaGraphDestroy(bg.graph);
            return false;
        }
        h.batch_graphs_.push_back(bg);
        entry = &h.batch_graphs_.back();
    }

    if (cudaGraphLaunch(entry->exec, s) != cudaSuccess) {
        cudaStreamSynchronize(s);
        return false;
    }
    for (int b = 0; b < B; ++b) {
        auto* m = slots[b];
        if (m->dflash2_) m->dflash2_->commit_taps(m->d_df_taps_, 1, m->state_.cur_pos, s);
    }

    int32_t greedy_host[MAX_MTP_VERIFY] = {};
    const auto read = cudaMemcpyAsync(greedy_host, h.d_argmax_batch_, static_cast<size_t>(B) * sizeof(int32_t),
                                      cudaMemcpyDeviceToHost, s);
    if (cudaStreamSynchronize(s) != cudaSuccess || read != cudaSuccess) return false;

    for (int b = 0; b < B; ++b) {
        Qwen4Model* m = slots[b];
        m->state_.cur_pos += 1;
        m->ple_ctx_host_[0] = tokens[b] == M::EOS_TOKEN_ID ? M::EOS_TOKEN_ID : m->ple_ctx_host_[1];
        m->ple_ctx_host_[1] = tokens[b];
        if (sp && sp[b] && gen_history && gen_history[b] && rng_states && rng_states[b]) {
            out_next_tokens[b] = m->sample_last_logits_gpu(*sp[b], *gen_history[b], *rng_states[b]);
        } else {
            out_next_tokens[b] = greedy_host[b];
        }
        if (out_next_tokens[b] < 0) return false;
    }
    return true;
}

bool Qwen4Model::enqueue_prefill(
    const int32_t* tokens, int T,
    const int3* pos_3d,
    const std::vector<PreprocessedImage>* images,
    const std::vector<int>* image_starts,
    const VisionEncoder* vision,
    int decode_rope_delta) {
    if (!ensure_paged_blocks(state_.cur_pos + T)) return false;
    // Encode any images up front on GPU
    std::vector<__nv_bfloat16*> img_embs;
    if (images && !images->empty() && vision && vision->loaded()) {
        img_embs.resize(images->size(), nullptr);
        for (size_t i = 0; i < images->size(); ++i) {
            size_t elems = static_cast<size_t>((*images)[i].num_tokens()) * ModelConfig::HIDDEN_SIZE;
            if (cudaMalloc(&img_embs[i], elems * sizeof(__nv_bfloat16)) != cudaSuccess ||
                !vision->encode_image((*images)[i], img_embs[i], stream_)) {
                for (auto* p : img_embs) if (p) cudaFree(p);
                cudaGetLastError();
                return false;
            }
        }
    }

    int offset = 0;
    while (offset < T) {
        int chunk = (T - offset > max_chunk_) ? max_chunk_ : (T - offset);
        cudaMemcpyAsync(d_tok_ids_, tokens + offset, static_cast<size_t>(chunk) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
        const int3* chunk_pos3d = nullptr;
        if (pos_3d) {
            cudaMemcpyAsync(d_pos_3d_, pos_3d + offset, static_cast<size_t>(chunk) * sizeof(int3), cudaMemcpyHostToDevice, stream_);
            chunk_pos3d = d_pos_3d_;
        }

        // Embed text tokens
        launch_embed_lookup_w8(d_tok_ids_, chunk, w_->embed_tokens.packed, w_->embed_tokens.scale,
                               d_embed_, ModelConfig::HIDDEN_SIZE, stream_);

        // Splice any overlapping vision embeddings into d_embed_
        if (!img_embs.empty() && image_starts) {
            for (size_t i = 0; i < img_embs.size() && i < image_starts->size(); ++i) {
                int img_s = (*image_starts)[i];
                int img_e = img_s + (*images)[i].num_tokens();
                int ov_s = std::max(offset, img_s);
                int ov_e = std::min(offset + chunk, img_e);
                if (ov_s < ov_e) {
                    int n_tok = ov_e - ov_s;
                    cudaMemcpyAsync(
                        d_embed_ + static_cast<size_t>(ov_s - offset) * ModelConfig::HIDDEN_SIZE,
                        img_embs[i] + static_cast<size_t>(ov_s - img_s) * ModelConfig::HIDDEN_SIZE,
                        static_cast<size_t>(n_tok) * ModelConfig::HIDDEN_SIZE * sizeof(__nv_bfloat16),
                        cudaMemcpyDeviceToDevice, stream_);
                }
            }
        }

        launch_hc_expand(d_embed_, d_H_, chunk, ModelConfig::HC_COUNT, ModelConfig::HIDDEN_SIZE, stream_);

        // The draft window only reads the last sliding_window positions.
        // Skip entire chunks that will be overwritten before the next draft.
        const bool taps = dflash2_ && T - offset - chunk < dflash2_->config().sliding_window;
        int lin_idx = 0, full_idx = 0;
        for (int l = 0; l < w_->num_layers; ++l) {
            run_layer(w_->layers[l], l, lin_idx, full_idx, chunk, state_.cur_pos, false,
                      chunk_pos3d, nullptr, taps, state_.cur_pos + chunk <= ModelConfig::IDX_MAX_SELECTED);
            if (w_->layers[l].is_full) ++full_idx;
            else ++lin_idx;
        }
        if (taps) {
            dflash2_->commit_taps(d_df_taps_, chunk, state_.cur_pos, stream_);
        }
        state_.cur_pos += chunk;
        for (int i = 0; i < chunk; ++i) {
            int32_t tid = tokens[offset + i];
            if (tid == ModelConfig::EOS_TOKEN_ID) {
                ple_ctx_host_[0] = ModelConfig::EOS_TOKEN_ID;
                ple_ctx_host_[1] = ModelConfig::EOS_TOKEN_ID;
            } else {
                ple_ctx_host_[0] = ple_ctx_host_[1];
                ple_ctx_host_[1] = tid;
            }
        }

        // Save last token's 4-stream HC hidden state (for MTP!)
        if (offset + chunk == T) {
            cudaMemcpyAsync(state_.last_hc_hidden, d_H_ + static_cast<size_t>(chunk - 1) * ModelConfig::HC_HIDDEN_SIZE,
                            ModelConfig::HC_HIDDEN_SIZE * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_);
        }
        offset += chunk;
    }
    if (decode_rope_delta != rope_delta_) {
        rope_delta_ = decode_rope_delta;
        int32_t dval = rope_delta_;
        cudaMemcpyAsync(d_rope_delta_, &dval, sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    }

    for (auto* p : img_embs) {
        if (p) cudaFree(p);
    }
    return true;
}

int32_t Qwen4Model::mtp_step(int32_t next_token_id, int mtp_pos, std::vector<float>* out_logits_host) {
    if (!w_->mtp.loaded || state_.cur_pos <= 0 || mtp_pos < state_.cur_pos ||
        mtp_pos >= state_.max_seq || next_token_id < 0 || next_token_id >= w_->vocab_size) return -1;
    const int offset = mtp_pos - state_.cur_pos;
    if (offset && (mtp_base_ != state_.cur_pos || mtp_next_ != mtp_pos)) return -1;
    if (!ensure_paged_blocks(mtp_pos + 1)) return -1;
    mtp_base_ = state_.cur_pos;
    mtp_next_ = mtp_pos + 1;
    cudaMemcpyAsync(d_tok_ids_, &next_token_id, sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    launch_embed_lookup_w8(d_tok_ids_, 1, w_->embed_tokens.packed, w_->embed_tokens.scale,
                           d_embed_, ModelConfig::HIDDEN_SIZE, stream_);

    // Fuse embed + 4-stream HC hidden state into d_H_
    launch_mtp_hc_fuse_bf16(
        d_embed_, offset ? d_mtp_hidden_ : state_.last_hc_hidden,
        w_->mtp.pre_fc_norm_emb, w_->mtp.pre_fc_norm_hid,
        w_->mtp.fc_emb, w_->mtp.fc_hid,
        d_x_in_, d_H_norm_, d_H_,
        1, ModelConfig::HC_COUNT, ModelConfig::HIDDEN_SIZE, ModelConfig::RMS_EPS, stream_);

    // Only the target layers saw the prompt. In the separate MTP layer,
    // logical row zero is the first proposal in this chain. Reading rows
    // [0, offset] excludes both previous requests and unaccepted suffixes.
    const int p = mtp_pos + rope_delta_;
    const int3 absolute = make_int3(p, p, p);
    cudaMemcpyAsync(d_pos_3d_, &absolute, sizeof(absolute), cudaMemcpyHostToDevice, stream_);
    run_layer(w_->mtp.layer, -1, 0, state_.num_full, 1, offset, false, d_pos_3d_, nullptr, false);

    cudaMemcpyAsync(d_mtp_hidden_, d_H_, ModelConfig::HC_HIDDEN_SIZE * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_);

    // Final MTP hc_mixer -> shared lm_head -> argmax
    launch_grouped_gemma_rmsnorm(d_H_, w_->mtp.hc_mixer.hc_norm, d_H_norm_, 1, ModelConfig::HC_COUNT, ModelConfig::HIDDEN_SIZE, ModelConfig::RMS_EPS, stream_);
    launch_hc_mix_and_inject_w8(
        d_H_norm_, w_->mtp.hc_mixer.down.packed, w_->mtp.hc_mixer.down.scale, w_->mtp.hc_mixer.up.packed, w_->mtp.hc_mixer.up.scale,
        nullptr, d_hc_mid_, d_hc_up_, d_x_in_, nullptr,
        1, ModelConfig::HC_COUNT, ModelConfig::HIDDEN_SIZE, ModelConfig::HC_LOWRANK, stream_);

    launch_w8a16_linear(d_x_in_, w_->lm_head.packed, w_->lm_head.scale, d_logits_, 1, w_->vocab_size, ModelConfig::HIDDEN_SIZE, stream_);
    launch_argmax_bf16(d_logits_, w_->vocab_size, d_argmax_, stream_);

    int32_t draft_tok = 0;
    cudaMemcpyAsync(&draft_tok, d_argmax_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
    if (out_logits_host) {
        std::vector<uint16_t> tmp(w_->vocab_size);
        cudaMemcpyAsync(tmp.data(), d_logits_, static_cast<size_t>(w_->vocab_size) * 2, cudaMemcpyDeviceToHost, stream_);
        cudaStreamSynchronize(stream_);
        out_logits_host->resize(w_->vocab_size);
        for (int i = 0; i < w_->vocab_size; ++i) {
            (*out_logits_host)[i] = __bfloat162float(__ushort_as_bfloat16(tmp[i]));
        }
    } else {
        cudaStreamSynchronize(stream_);
    }
    return draft_tok;
}

std::vector<int32_t> Qwen4Model::decode_step_mtp_greedy(int32_t cur_token, int num_draft) {
    if (!w_->mtp.loaded || num_draft <= 0) {
        int32_t nxt = forward_tokens(&cur_token, 1);
        return {nxt};
    }
    if (num_draft > MAX_MTP_VERIFY - 1) num_draft = MAX_MTP_VERIFY - 1;

    // Reserve the complete target verification span before drafting.
    if (num_draft + 1 > max_chunk_ || !ensure_paged_blocks(state_.cur_pos + num_draft + 1)) return {};
    // Only the verifier advances the committed target state.
    std::vector<int32_t> drafts;
    drafts.reserve(num_draft);
    int32_t next = cur_token;
    for (int k = 0; k < num_draft; ++k) {
        next = mtp_step(next, state_.cur_pos + k);
        if (next < 0) return {};
        drafts.push_back(next);
    }
    return verify_draft_tokens_greedy(cur_token, drafts);
}

std::vector<int32_t> Qwen4Model::verify_draft_tokens_greedy(
    int32_t cur_token, const std::vector<int32_t>& drafts) {
    uint64_t dummy_rng = 0;
    return verify_draft_tokens_impl(cur_token, drafts, nullptr, nullptr, dummy_rng);
}

std::vector<int32_t> Qwen4Model::verify_draft_tokens_sampled(
    int32_t cur_token, const std::vector<int32_t>& drafts,
    const SamplingParams& sp, const std::vector<int32_t>& gen_history, uint64_t& rng) {
    return verify_draft_tokens_impl(cur_token, drafts, &sp, &gen_history, rng);
}

std::vector<int32_t> Qwen4Model::decode_step_dflash2_greedy(int32_t cur_token, int num_draft,
                                                            DraftSchedule* schedule) {
    uint64_t dummy_rng = 0;
    return verify_draft_tokens_impl(cur_token, {}, nullptr, nullptr, dummy_rng, num_draft, schedule);
}

std::vector<int32_t> Qwen4Model::decode_step_dflash2_sampled(
    int32_t cur_token, int num_draft, const SamplingParams& sp,
    const std::vector<int32_t>& gen_history, uint64_t& rng, DraftSchedule* schedule) {
    return verify_draft_tokens_impl(cur_token, {}, &sp, &gen_history, rng, num_draft, schedule);
}

// An accepted prefix can be read directly from the device on the same
// stream, including when the proposals were generated by a CUDA graph.
static __global__ void mark_draft_seen(uint8_t* mask, const int32_t* id, int vocab) {
    if (*id >= 0 && *id < vocab) mask[*id] = 1;
}

std::vector<int32_t> Qwen4Model::verify_draft_tokens_impl(
    int32_t cur_token, const std::vector<int32_t>& drafts, const SamplingParams* sp,
    const std::vector<int32_t>* gen_history, uint64_t& rng, int dflash_depth, DraftSchedule* schedule) {
    const bool neural = dflash_depth > 0 && dflash2_;
    const int count = neural ? std::min(dflash_depth, dflash2_->max_drafts()) : int(drafts.size());
    int T = 1 + std::min(count, MAX_MTP_VERIFY - 1);
    const int pos_start = state_.cur_pos;
    const int32_t* proposed = drafts.data();
    if (neural && T > 1) {
        const int depth = schedule ? std::clamp(schedule->depth(), T - 1, dflash2_->max_drafts()) : T - 1;
        const DraftProposal* proposal =
            dflash2_->enqueue_draft(cur_token, pos_start, *w_, d_logits_, depth, stream_, d_tok_ids_ + 1);
        if (!proposal || (schedule && cudaStreamSynchronize(stream_) != cudaSuccess)) {
            cudaStreamSynchronize(stream_);
            cudaGetLastError();
            return {};
        }
        proposed = proposal->ids;
        if (schedule) T = 1 + schedule->choose(proposal->confidence, T - 1);
    }
    if (T == 1) {
        if (!sp) return {forward_tokens(&cur_token, 1)};
        return {forward_token_and_sample(cur_token, *sp, *gen_history, rng)};
    }
    if (T > max_chunk_ || !ensure_paged_blocks(pos_start + T)) return {};

    // Only reuse the ordered prefix when every proposed row fits. Even one
    // sparse row needs per-layer scores. Recheck on replay after a restore
    // or partial acceptance, before we know how many rows will be kept.
    const bool dense = pos_start + T <= ModelConfig::IDX_MAX_SELECTED;
    auto& entry = verify_graphs_[dense][T];
    // A failed step may have queued transfers or partially changed device
    // state. Drain before releasing host buffers. The caller resets the worker.
    auto failed = [&]() -> std::vector<int32_t> {
        cudaStreamSynchronize(stream_);
        if (entry.exec) cudaGraphExecDestroy(entry.exec);
        if (entry.graph) cudaGraphDestroy(entry.graph);
        entry = {};
        cudaGetLastError();
        return {};
    };
    if (cudaMemcpyAsync(d_cur_pos_, &pos_start, sizeof(int32_t), cudaMemcpyHostToDevice, stream_) != cudaSuccess ||
        cudaMemcpyAsync(d_tok_ids_, &cur_token, sizeof(int32_t), cudaMemcpyHostToDevice, stream_) != cudaSuccess)
        return failed();
    if (!neural && cudaMemcpyAsync(d_tok_ids_ + 1, proposed, (T - 1) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream_) != cudaSuccess)
        return failed();

    if (!entry.exec) {
        if (cudaStreamBeginCapture(stream_, cudaStreamCaptureModeRelaxed) != cudaSuccess)
            return failed();
        const auto backup = cudaMemcpyAsync(
            d_ple_conv_bak_, state_.ple_conv_state,
            static_cast<size_t>(ModelConfig::HC_HIDDEN_SIZE) * ModelConfig::PLE_CONV_STATE_LEN * 2,
            cudaMemcpyDeviceToDevice, stream_);
        launch_embed_lookup_w8(d_tok_ids_, T, w_->embed_tokens.packed, w_->embed_tokens.scale,
                               d_embed_, ModelConfig::HIDDEN_SIZE, stream_);
        launch_hc_expand(d_embed_, d_H_, T, ModelConfig::HC_COUNT, ModelConfig::HIDDEN_SIZE, stream_);

        int lin_idx = 0, full_idx = 0;
        for (int l = 0; l < w_->num_layers; ++l) {
            run_layer(w_->layers[l], l, lin_idx, full_idx, T, 0, /*capture_verify=*/true,
                      nullptr, d_cur_pos_, /*collect_taps=*/true, dense);
            if (w_->layers[l].is_full) ++full_idx;
            else ++lin_idx;
        }

        launch_grouped_gemma_rmsnorm(d_H_, w_->hc_mixer.hc_norm, d_H_norm_, T, ModelConfig::HC_COUNT, ModelConfig::HIDDEN_SIZE, ModelConfig::RMS_EPS, stream_);
        launch_hc_mix_and_inject_w8(
            d_H_norm_, w_->hc_mixer.down.packed, w_->hc_mixer.down.scale, w_->hc_mixer.up.packed, w_->hc_mixer.up.scale,
            nullptr, d_hc_mid_, d_hc_up_, d_x_in_, nullptr,
            T, ModelConfig::HC_COUNT, ModelConfig::HIDDEN_SIZE, ModelConfig::HC_LOWRANK, stream_);
        launch_w8a16_linear(d_x_in_, w_->lm_head.packed, w_->lm_head.scale, d_logits_, T, w_->vocab_size, ModelConfig::HIDDEN_SIZE, stream_, !fast_verify_);

        // End capture even if a submission failed, before draining the stream.
        const auto launches = cudaGetLastError();
        if (cudaStreamEndCapture(stream_, &entry.graph) != cudaSuccess ||
            backup != cudaSuccess || launches != cudaSuccess ||
            cudaGraphInstantiate(&entry.exec, entry.graph, nullptr, nullptr, 0) != cudaSuccess)
            return failed();
    }

    // The verifier and drafter share a logits buffer. The stream orders the
    // last proposal read before the target head overwrites that buffer.
    if (cudaGraphLaunch(entry.exec, stream_) != cudaSuccess) return failed();

    // Fetch all candidate lists in one transfer. Row j is only consumed if
    // rows 0..j-1 matched, so its penalty mask may assume those drafts won.
    // Never let that speculative mask or an unused RNG draw escape this step.
    const int V = w_->vocab_size;
    int32_t greedy[MAX_MTP_VERIFY];
    int k = 0;
    std::vector<uint16_t> cpu_logits;
    std::vector<int32_t> history;
    bool penalties = false;
    GpuSampleParams params{};
    cudaError_t read;
    if (!sp) {
        for (int j = 0; j < T; ++j)
            launch_argmax_bf16(d_logits_ + size_t(j) * V, V, d_argmax_batch_ + j, stream_);
        read = cudaMemcpyAsync(greedy, d_argmax_batch_, T * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
    } else {
        k = sample_top_k(*sp, V);
        const int k_fetch = sample_top_k_fetch(*sp, V);
        penalties = (sp->repetition_penalty != 1.0f && sp->repetition_penalty > 0.0f) ||
                    sp->presence_penalty != 0.0f;
        // Only the CPU fallback for requests with penalties needs the history.
        if (penalties && gen_history) history = *gen_history;
        if (k_fetch <= 256) {
            params = {k_fetch, int(penalties), sp->repetition_penalty, sp->presence_penalty};
            if (cudaMemcpyAsync(d_sample_params_, &params, sizeof(params), cudaMemcpyHostToDevice, stream_) != cudaSuccess ||
                (penalties && cudaMemcpyAsync(d_verify_seen_, d_seen_mask_, V, cudaMemcpyDeviceToDevice, stream_) != cudaSuccess))
                return failed();
            for (int j = 0; j < T; ++j) {
                if (penalties && j)
                    mark_draft_seen<<<1, 1, 0, stream_>>>(d_verify_seen_, d_tok_ids_ + j, V);
                launch_sample_candidates_bf16_dyn(
                    d_logits_ + size_t(j) * V, d_verify_seen_, V, d_sample_params_,
                    d_sample_hist_, d_sample_meta_, d_sample_buf_ + j, stream_);
            }
            read = cudaMemcpyAsync(h_sample_buf_, d_sample_buf_, T * sizeof(GpuSampleCandBuf),
                                   cudaMemcpyDeviceToHost, stream_);
        } else {
            cpu_logits.resize(size_t(T) * V);
            read = cudaMemcpyAsync(cpu_logits.data(), d_logits_, cpu_logits.size() * sizeof(uint16_t),
                                   cudaMemcpyDeviceToHost, stream_);
        }
    }
    if (read != cudaSuccess || cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(stream_) != cudaSuccess)
        return failed();
    uint64_t step_rng = rng;
    std::vector<int32_t> emitted;
    emitted.reserve(T);
    for (int j = 0; j < T; ++j) {
        int32_t pred;
        if (!sp) pred = greedy[j];
        else if (sample_top_k_fetch(*sp, V) <= 256) pred = finish_sample_from_host_buf(*sp, k, history, step_rng, j);
        else {
            std::vector<float> row(V);
            for (int v = 0; v < V; ++v)
                row[v] = __bfloat162float(__ushort_as_bfloat16(cpu_logits[size_t(j) * V + v]));
            pred = sample_logits_cpu(row, *sp, history, step_rng);
        }
        if (pred < 0 || pred >= V) return failed();
        emitted.push_back(pred);
        if (pred == ModelConfig::EOS_TOKEN_ID || j + 1 == T || pred != proposed[j]) break;
        if (penalties) history.push_back(pred);
    }
    const int n_accept = static_cast<int>(emitted.size());

    // Publish host progress only after the accepted prefix is committed.
    if (cudaMemcpyAsync(state_.last_hc_hidden,
                        d_H_ + static_cast<size_t>(n_accept - 1) * ModelConfig::HC_HIDDEN_SIZE,
                        ModelConfig::HC_HIDDEN_SIZE * 2, cudaMemcpyDeviceToDevice, stream_) != cudaSuccess)
        return failed();

    int32_t next_ctx[2] = {ple_ctx_host_[0], ple_ctx_host_[1]};
    for (int i = 0; i < n_accept; ++i) {
        int32_t tid = i == 0 ? cur_token : proposed[i - 1];
        if (penalties && i && cudaMemsetAsync(d_seen_mask_ + tid, 1, 1, stream_) != cudaSuccess)
            return failed();
        next_ctx[0] = tid == ModelConfig::EOS_TOKEN_ID ? tid : next_ctx[1];
        next_ctx[1] = tid;
    }

    // Commit GDN in two grids. Input captures have a fixed
    // MAX_MTP_VERIFY stride, regardless of the number of accepted rows.
    launch_commit_compact_conv(state_.gdn_conv_state, d_gdn_conv_raw_, state_.gdn_conv_state,
                               ModelConfig::LIN_QKV_DIM, 3, n_accept, stream_,
                               state_.num_linear, MAX_MTP_VERIFY);
    launch_commit_compact_gdn(state_.gdn_ssm_state, d_gdn_c_decay_, d_gdn_c_knorm_,
                              d_gdn_c_delta_, state_.gdn_ssm_state, ModelConfig::LIN_K_HEADS,
                              ModelConfig::LIN_V_HEADS, ModelConfig::LIN_HEAD_DIM,
                              n_accept, stream_, state_.num_linear, MAX_MTP_VERIFY);

    // Verification already compressed every complete accepted group using
    // the original tail. Later groups remain outside the causal range.
    launch_commit_qsa_indexer_tail(d_idx_qk_raw_, state_.idx_tail_k, state_.idx_tail_pos,
                                   state_.num_full, MAX_MTP_VERIFY, pos_start, n_accept,
                                   d_rope_delta_, stream_);

    std::copy_n(next_ctx, 2, ple_ctx_host_);
    if (n_accept < T) {
        if (cudaMemcpyAsync(state_.ple_ctx_ids, ple_ctx_host_, sizeof(ple_ctx_host_), cudaMemcpyHostToDevice, stream_) != cudaSuccess)
            return failed();
        launch_commit_compact_conv(d_ple_conv_bak_, d_ple_conv_raw_, state_.ple_conv_state,
                                   ModelConfig::HC_HIDDEN_SIZE, ModelConfig::PLE_CONV_STATE_LEN, n_accept, stream_);
    }

    // 6. Commit accepted target taps [0 .. n_accept-1] into DFlash 2 KV rings if loaded
    if (dflash2_ && dflash2_->loaded()) {
        dflash2_->commit_taps(d_df_taps_, n_accept, pos_start, stream_);
    }
    if (cudaGetLastError() != cudaSuccess) return failed();
    state_.cur_pos = pos_start + n_accept;
    rng = step_rng;
    return emitted;
}

bool Qwen4Model::forward_batch_verify(BatchVerifyRequest* reqs, int B) {
    if (!reqs || B <= 0 || B > MAX_BATCH_DECODE) return false;
    for (int b = 0; b < B; ++b) {
        reqs[b].ok = false;
        reqs[b].emitted.clear();
        if (!reqs[b].model || !reqs[b].model->capture_id_ ||
            reqs[b].model->w_ != reqs[0].model->w_ ||
            !reqs[b].model->dflash2_ || !reqs[b].model->dflash2_->loaded() ||
            reqs[b].cur_token < 0 || reqs[b].cur_token >= reqs[0].model->w_->vocab_size) {
            return false;
        }
        for (int p = 0; p < b; ++p) {
            if (reqs[p].model == reqs[b].model) return false;
        }
    }
    if (B <= 2) {
        for (int b = 0; b < B; ++b) {
            auto& r = reqs[b];
            r.emitted = (r.sp && r.gen_history && r.rng)
                ? r.model->decode_step_dflash2_sampled(r.cur_token, r.num_draft, *r.sp, *r.gen_history, *r.rng, r.schedule)
                : r.model->decode_step_dflash2_greedy(r.cur_token, r.num_draft, r.schedule);
            r.ok = !r.emitted.empty();
            if (!r.ok) return false;
        }
        return true;
    }

    Qwen4Model& h = *reqs[0].model;
    const ModelWeights& w = *h.w_;
    cudaStream_t s = h.stream_;
    using M = ModelConfig;
    static_assert(M::MOE_INTERM_SIZE == M::SHARED_INTERM_SIZE && M::MOE_INTERM_SIZE <= 512);
    const int V = w.vocab_size;

    // 1. Overlap DFlash-2 drafting across all B workers on their own streams.
    const DraftProposal* proposals[MAX_BATCH_DECODE] = {};
    int pos_starts[MAX_BATCH_DECODE] = {};
    int T_arr[MAX_BATCH_DECODE] = {};
    int off_arr[MAX_BATCH_DECODE] = {};
    int32_t all_toks[MAX_BATCH_DECODE * MAX_MTP_VERIFY] = {};
    uint8_t dense_mask = 0;
    int T_tot = 0;

    for (int b = 0; b < B; ++b) {
        auto& r = reqs[b];
        Qwen4Model* m = r.model;
        pos_starts[b] = m->state_.cur_pos;
        const int count = std::min(r.num_draft, std::min(m->dflash2_->max_drafts(), MAX_MTP_VERIFY - 1));
        if (count > 0) {
            const int depth = r.schedule ? std::clamp(r.schedule->depth(), count, m->dflash2_->max_drafts()) : count;
            proposals[b] = m->dflash2_->enqueue_draft(
                r.cur_token, pos_starts[b], w, m->d_logits_, depth, m->stream_, m->d_tok_ids_ + 1);
            if (!proposals[b]) {
                for (int j = 0; j <= b; ++j) cudaStreamSynchronize(reqs[j].model->stream_);
                cudaGetLastError();
                return false;
            }
        }
    }
    for (int b = 0; b < B; ++b) {
        if (cudaStreamSynchronize(reqs[b].model->stream_) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        auto& r = reqs[b];
        const int count = std::min(r.num_draft, std::min(r.model->dflash2_->max_drafts(), MAX_MTP_VERIFY - 1));
        int Tb = 1;
        if (proposals[b] && count > 0) {
            // Keep uniform per-slot verification depth across B >= 2 so all steps for a worker
            // set hit a single captured CUDA Graph instead of combinatorially thrashing the cache.
            Tb = 1 + count;
        }
        T_arr[b] = Tb;
        off_arr[b] = T_tot;
        all_toks[T_tot] = r.cur_token;
        for (int j = 1; j < Tb; ++j) all_toks[T_tot + j] = proposals[b]->ids[j - 1];
        if (pos_starts[b] + Tb <= M::IDX_MAX_SELECTED) dense_mask |= static_cast<uint8_t>(1u << b);
        T_tot += Tb;
    }
    if (T_tot > h.max_chunk_) return false;

    // 2. Reserve KV pages and upload per-slot positions & packed token IDs.
    for (int b = 0; b < B; ++b) {
        if (!reqs[b].model->ensure_paged_blocks(pos_starts[b] + T_arr[b])) return false;
    }
    for (int b = 0; b < B; ++b) {
        if (cudaMemcpyAsync(reqs[b].model->d_cur_pos_, &pos_starts[b], sizeof(int32_t),
                            cudaMemcpyHostToDevice, s) != cudaSuccess) return false;
    }
    if (cudaMemcpyAsync(h.d_tok_ids_, all_toks, static_cast<size_t>(T_tot) * sizeof(int32_t),
                        cudaMemcpyHostToDevice, s) != cudaSuccess) return false;

    // 3. Look up or capture (on 2nd hit) a CUDA Graph for this (slots, T_arr, dense_mask) shape.
    BatchVerifyGraphEntry* gentry = nullptr;
    for (auto& g : h.batch_verify_graphs_) {
        if (g.matches(reqs, T_arr, B, dense_mask)) { gentry = &g; break; }
    }
    if (!gentry) {
        if (h.batch_verify_graphs_.size() >= 32) {
            auto& front = h.batch_verify_graphs_.front();
            if (front.exec) cudaGraphExecDestroy(front.exec);
            if (front.graph) cudaGraphDestroy(front.graph);
            h.batch_verify_graphs_.erase(h.batch_verify_graphs_.begin());
        }
        BatchVerifyGraphEntry bg{};
        bg.B = B;
        bg.dense_mask = dense_mask;
        bg.seen = 1;
        for (int b = 0; b < B; ++b) {
            bg.ids[b] = reqs[b].model->capture_id_;
            bg.rows[b] = static_cast<uint8_t>(T_arr[b]);
        }
        h.batch_verify_graphs_.push_back(bg);
        gentry = &h.batch_verify_graphs_.back();
    } else {
        ++gentry->seen;
    }

    // Multi-slot batched verification (B >= 2, T_tot = 12..36): use Tensor Core MMA so
    // weights (HC, GDN, QSA, shared MoE, lm_head) are read ONCE across all slots instead of
    // repeating 8-row serial kernels 2-5x. Single-slot (B == 1) stays on the bit-exact path.
    const bool match_decode = false;
    auto enqueue_body = [&]() -> bool {
        for (int b = 0; b < B; ++b) {
            Qwen4Model* m = reqs[b].model;
            if (cudaMemcpyAsync(
                    m->d_ple_conv_bak_, m->state_.ple_conv_state,
                    static_cast<size_t>(M::HC_HIDDEN_SIZE) * M::PLE_CONV_STATE_LEN * 2,
                    cudaMemcpyDeviceToDevice, s) != cudaSuccess) return false;
        }
        launch_embed_lookup_w8(h.d_tok_ids_, T_tot, w.embed_tokens.packed, w.embed_tokens.scale,
                               h.d_embed_, M::HIDDEN_SIZE, s);
        launch_hc_expand(h.d_embed_, h.d_H_, T_tot, M::HC_COUNT, M::HIDDEN_SIZE, s);

        auto project8 = [&](const QuantLinear& q, const __nv_bfloat16* x, __nv_bfloat16* y) {
            launch_w8a16_linear(x, q.packed, q.scale, y, T_tot, q.N, q.K, s, match_decode);
        };

        int lin_idx = 0;
        int full_idx = 0;
        for (int layer_idx = 0; layer_idx < static_cast<int>(w.layers.size()); ++layer_idx) {
            const LayerWeights& lw = w.layers[layer_idx];

            if (lw.ple.present) {
                for (int b = 0; b < B; ++b) {
                    launch_ple_hash_ngrams(
                        h.d_tok_ids_ + off_arr[b], reqs[b].model->state_.ple_ctx_ids,
                        lw.ple.layer_multipliers, lw.ple.head_vocab_sizes, lw.ple.head_offsets,
                        h.d_ple_rows_ + static_cast<size_t>(off_arr[b]) * M::NGRAM_HEADS,
                        T_arr[b], M::EOS_TOKEN_ID, true, s);
                }
                if (lw.ple.table_is_w4) {
                    launch_ple_gather_w4(h.d_ple_rows_, lw.ple.table_packed, lw.ple.table_scale,
                                         h.d_ple_emb_, T_tot, M::NGRAM_HEADS, M::NGRAM_HEAD_DIM, s);
                } else {
                    launch_ple_gather_w8(h.d_ple_rows_, lw.ple.table_packed, lw.ple.table_scale,
                                         h.d_ple_emb_, T_tot, M::NGRAM_HEADS, M::NGRAM_HEAD_DIM, s);
                }
                launch_w8a16_linear(h.d_ple_emb_, lw.ple.key_proj.packed, lw.ple.key_proj.scale,
                                    h.d_ple_k_, T_tot, M::HC_HIDDEN_SIZE, M::PLE_EMBED_DIM, s, match_decode);
                launch_w8a16_linear(h.d_ple_emb_, lw.ple.value_proj.packed, lw.ple.value_proj.scale,
                                    h.d_ple_v_, T_tot, M::HIDDEN_SIZE, M::PLE_EMBED_DIM, s, match_decode);
                launch_ple_gate_and_norm(h.d_H_, h.d_ple_k_, h.d_ple_v_, lw.ple.norm_key, lw.ple.norm_query, lw.ple.norm_conv,
                                         h.d_ple_g_, h.d_ple_gn_, T_tot, M::HC_COUNT, M::HIDDEN_SIZE, M::RMS_EPS, s);
                for (int b = 0; b < B; ++b) {
                    size_t off = static_cast<size_t>(off_arr[b]) * M::HC_HIDDEN_SIZE;
                    cudaMemcpyAsync(reqs[b].model->d_ple_conv_raw_, h.d_ple_gn_ + off,
                                    static_cast<size_t>(T_arr[b]) * M::HC_HIDDEN_SIZE * 2,
                                    cudaMemcpyDeviceToDevice, s);
                    launch_ple_dilated_conv_silu_add(
                        h.d_H_ + off, h.d_ple_g_ + off, h.d_ple_gn_ + off,
                        reqs[b].model->state_.ple_conv_state, lw.ple.conv1d_w,
                        T_arr[b], M::HC_HIDDEN_SIZE, M::PLE_CONV_K, M::PLE_CONV_DILATION, true, s);
                }
            }

            bool skip_attn_norm = (layer_idx > 0 && !lw.ple.present);
            if (!skip_attn_norm) {
                launch_grouped_gemma_rmsnorm(h.d_H_, lw.attn_hc.hc_norm, h.d_H_norm_, T_tot, M::HC_COUNT, M::HIDDEN_SIZE, M::RMS_EPS, s);
            }
            launch_hc_mix_and_inject_w8(
                h.d_H_norm_, lw.attn_hc.down.packed, lw.attn_hc.down.scale, lw.attn_hc.up.packed, lw.attn_hc.up.scale,
                lw.attn_hc.block_inject, h.d_hc_mid_, h.d_hc_up_, h.d_x_in_, h.d_inject_w_,
                T_tot, M::HC_COUNT, M::HIDDEN_SIZE, M::HC_LOWRANK, s, match_decode);

            for (int b = 0; b < B; ++b) {
                Qwen4Model* m = reqs[b].model;
                const int tap = m->dflash2_->tap_slot_for_layer(layer_idx);
                if (tap >= 0) {
                    cudaMemcpy2DAsync(
                        m->d_df_taps_ + static_cast<size_t>(tap) * M::HIDDEN_SIZE,
                        static_cast<size_t>(m->dflash2_->num_taps()) * M::HIDDEN_SIZE * sizeof(__nv_bfloat16),
                        h.d_x_in_ + static_cast<size_t>(off_arr[b]) * M::HIDDEN_SIZE,
                        static_cast<size_t>(M::HIDDEN_SIZE) * sizeof(__nv_bfloat16),
                        static_cast<size_t>(M::HIDDEN_SIZE) * sizeof(__nv_bfloat16),
                        T_arr[b], cudaMemcpyDeviceToDevice, s);
                }
            }

            if (!lw.is_full) {
                launch_gdn_in_proj_fused(
                    h.d_x_in_,
                    lw.lin.in_proj_qkv.packed, lw.lin.in_proj_qkv.scale, h.d_gdn_qkv_, M::LIN_QKV_DIM,
                    lw.lin.in_proj_z.packed, lw.lin.in_proj_z.scale, h.d_gdn_z_, M::LIN_VAL_DIM,
                    lw.lin.in_proj_a, h.d_gdn_a_, M::LIN_V_HEADS,
                    lw.lin.in_proj_b, h.d_gdn_b_, M::LIN_V_HEADS,
                    T_tot, M::HIDDEN_SIZE, s, nullptr, nullptr, match_decode, lw.attention_w8);

                for (int b = 0; b < B; ++b) {
                    Qwen4Model* m = reqs[b].model;
                    Qwen4State& st = m->state_;
                    __nv_bfloat16* conv_st = st.gdn_conv_state + static_cast<size_t>(lin_idx) * M::LIN_QKV_DIM * 3;
                    float* ssm_st = st.gdn_ssm_state + static_cast<size_t>(lin_idx) * M::LIN_V_HEADS * 128 * 128;
                    __nv_bfloat16* raw_in = m->d_gdn_conv_raw_ + static_cast<size_t>(lin_idx) * MAX_MTP_VERIFY * M::LIN_QKV_DIM;
                    float* c_decay = m->d_gdn_c_decay_ + static_cast<size_t>(lin_idx) * MAX_MTP_VERIFY * M::LIN_V_HEADS;
                    float* c_knorm = m->d_gdn_c_knorm_ + static_cast<size_t>(lin_idx) * MAX_MTP_VERIFY * M::LIN_K_HEADS * 128;
                    float* c_delta = m->d_gdn_c_delta_ + static_cast<size_t>(lin_idx) * MAX_MTP_VERIFY * M::LIN_V_HEADS * 128;

                    __nv_bfloat16* qkv_b  = h.d_gdn_qkv_  + static_cast<size_t>(off_arr[b]) * M::LIN_QKV_DIM;
                    __nv_bfloat16* a_b    = h.d_gdn_a_    + static_cast<size_t>(off_arr[b]) * M::LIN_V_HEADS;
                    __nv_bfloat16* b_b    = h.d_gdn_b_    + static_cast<size_t>(off_arr[b]) * M::LIN_V_HEADS;
                    __nv_bfloat16* core_b = h.d_gdn_core_ + static_cast<size_t>(off_arr[b]) * M::LIN_VAL_DIM;

                    launch_causal_conv1d_silu(qkv_b, conv_st, lw.lin.conv1d_w, T_arr[b], M::LIN_QKV_DIM, raw_in, s);
                    launch_gated_deltanet_recurrent(
                        qkv_b, a_b, b_b, lw.lin.A_log, lw.lin.dt_bias, ssm_st, core_b,
                        T_arr[b], M::LIN_K_HEADS, M::LIN_V_HEADS, M::LIN_HEAD_DIM,
                        c_decay, c_knorm, c_delta, s);
                }

                launch_rmsnorm_gated_sigmoid(
                    h.d_gdn_core_, h.d_gdn_z_, lw.lin.norm_w, h.d_gdn_norm_,
                    T_tot, M::LIN_V_HEADS, M::LIN_HEAD_DIM, M::RMS_EPS, s);
                if (lw.attention_w8) project8(lw.lin.out_proj, h.d_gdn_norm_, h.d_blk_out_);
                else launch_w4a16_linear(h.d_gdn_norm_, lw.lin.out_proj.packed, lw.lin.out_proj.scale,
                                         h.d_blk_out_, T_tot, M::HIDDEN_SIZE, M::LIN_VAL_DIM, s, match_decode);
                ++lin_idx;
            } else {
                launch_qsa_qkv_idx_fused(
                    h.d_x_in_,
                    lw.full.q_proj.packed, lw.full.q_proj.scale, h.d_q_gate_, M::ATTN_Q_GATE_DIM,
                    lw.full.k_proj.packed, lw.full.k_proj.scale, h.d_k_in_, M::ATTN_KV_DIM,
                    lw.full.v_proj.packed, lw.full.v_proj.scale, h.d_v_in_, M::ATTN_KV_DIM,
                    lw.full.indexer.index_qk_proj.packed, lw.full.indexer.index_qk_proj.scale, h.d_idx_qk_, M::IDX_QK_DIM,
                    T_tot, M::HIDDEN_SIZE, s, match_decode, lw.attention_w8);

                for (int b = 0; b < B; ++b) {
                    Qwen4Model* m = reqs[b].model;
                    Qwen4State& st = m->state_;
                    const int Tb = T_arr[b];
                    const int off = off_arr[b];
                    const bool dense_b = (dense_mask & (1u << b)) != 0;
                    const int32_t* d_pos_b = m->d_cur_pos_;
                    const int32_t* delta_ptr = m->d_rope_delta_;
                    uint8_t* kc_base = reinterpret_cast<uint8_t*>(st.k_cache) + static_cast<size_t>(full_idx) * st.kv_layer_bytes_k;
                    uint8_t* vc_base = reinterpret_cast<uint8_t*>(st.v_cache) + static_cast<size_t>(full_idx) * st.kv_layer_bytes_v;
                    uint16_t* ks_base = st.k_scale ? (st.k_scale + static_cast<size_t>(full_idx) * st.kv_layer_scale_elems) : nullptr;
                    uint16_t* vs_base = st.v_scale ? (st.v_scale + static_cast<size_t>(full_idx) * st.kv_layer_scale_elems) : nullptr;

                    const __nv_bfloat16* qg_b = h.d_q_gate_ + static_cast<size_t>(off) * M::ATTN_Q_GATE_DIM;
                    const __nv_bfloat16* ki_b = h.d_k_in_   + static_cast<size_t>(off) * M::ATTN_KV_DIM;
                    const __nv_bfloat16* vi_b = h.d_v_in_   + static_cast<size_t>(off) * M::ATTN_KV_DIM;
                    const __nv_bfloat16* iq_b = h.d_idx_qk_ + static_cast<size_t>(off) * M::IDX_QK_DIM;
                    __nv_bfloat16* q_b    = h.d_q_    + static_cast<size_t>(off) * M::ATTN_Q_DIM;
                    __nv_bfloat16* gate_b = h.d_gate_ + static_cast<size_t>(off) * M::ATTN_Q_DIM;
                    __nv_bfloat16* idxq_b = h.d_idx_q_ + static_cast<size_t>(off) * M::IDX_Q_HEADS * M::IDX_HEAD_DIM;

                    __nv_bfloat16* idx_qk_raw = m->d_idx_qk_raw_ + static_cast<size_t>(full_idx) * MAX_MTP_VERIFY * M::IDX_QK_DIM;
                    cudaMemcpyAsync(idx_qk_raw, iq_b, static_cast<size_t>(Tb) * M::IDX_QK_DIM * sizeof(__nv_bfloat16),
                                    cudaMemcpyDeviceToDevice, s);

                    if (st.kv_mode == KvCacheMode::BF16) {
                        launch_qk_norm_rope_split_gate_bf16(
                            qg_b, ki_b, vi_b, lw.full.q_norm_w, lw.full.k_norm_w,
                            d_pos_b, 0, Tb, q_b, gate_b,
                            reinterpret_cast<__nv_bfloat16*>(kc_base), reinterpret_cast<__nv_bfloat16*>(vc_base),
                            M::ROPE_THETA, M::RMS_EPS, s, m->d_block_table_, nullptr, delta_ptr);
                    } else if (st.kv_mode == KvCacheMode::INT8) {
                        launch_qk_norm_rope_split_gate_kv8(
                            qg_b, ki_b, vi_b, lw.full.q_norm_w, lw.full.k_norm_w,
                            d_pos_b, 0, Tb, q_b, gate_b,
                            reinterpret_cast<int8_t*>(kc_base), reinterpret_cast<int8_t*>(vc_base),
                            ks_base, vs_base, M::ROPE_THETA, M::RMS_EPS, s, m->d_block_table_, nullptr, delta_ptr);
                    } else {
                        launch_qk_norm_rope_split_gate_wht4(
                            qg_b, ki_b, vi_b, lw.full.q_norm_w, lw.full.k_norm_w,
                            d_pos_b, 0, Tb, q_b, gate_b,
                            kc_base, vc_base, ks_base, vs_base, M::ROPE_THETA, M::RMS_EPS, s, m->d_block_table_, nullptr, delta_ptr, st.kv_mode);
                    }

                    __nv_bfloat16* idx_ck = st.idx_compressed_k + static_cast<size_t>(full_idx) * st.idx_capacity_blocks * M::IDX_HEAD_DIM;
                    __nv_bfloat16* idx_tk = st.idx_tail_k + static_cast<size_t>(full_idx) * M::IDX_COMPRESS_RATIO * M::IDX_HEAD_DIM;
                    int3* idx_tp = st.idx_tail_pos + static_cast<size_t>(full_idx) * M::IDX_COMPRESS_RATIO;
                    launch_qsa_indexer_qk_and_compress(
                        idx_qk_raw, lw.full.indexer.q_layernorm, lw.full.indexer.k_layernorm,
                        d_pos_b, 0, Tb, dense_b ? nullptr : idxq_b, idx_ck, idx_tk, idx_tp,
                        M::ROPE_THETA, M::RMS_EPS, false, s, nullptr, delta_ptr, m->d_block_table_);

                    if (!dense_b || full_idx == 0) {
                        int blocks = dense_b ? std::min(st.max_blocks, M::IDX_BUDGET_BLOCKS) : st.max_blocks;
                        launch_qsa_indexer_score_topk(
                            idxq_b, idx_ck, d_pos_b, 0, Tb, M::IDX_BUDGET_BLOCKS, m->d_moe_accum_,
                            h.d_idx_sel_ + static_cast<size_t>(off) * M::IDX_MAX_SELECTED,
                            h.d_idx_nsel_ + off, blocks, s, m->radix_qsa_, m->workspace_floats_, m->d_block_table_);
                    }

                    const int32_t* sel_b  = h.d_idx_sel_  + static_cast<size_t>(off) * M::IDX_MAX_SELECTED;
                    const int32_t* nsel_b = h.d_idx_nsel_ + off;
                    __nv_bfloat16* out_b  = h.d_attn_out_ + static_cast<size_t>(off) * M::ATTN_Q_DIM;
                    if (st.kv_mode == KvCacheMode::BF16) {
                        launch_qsa_sparse_gqa_bf16(
                            q_b, gate_b, reinterpret_cast<const __nv_bfloat16*>(kc_base), reinterpret_cast<const __nv_bfloat16*>(vc_base),
                            sel_b, nsel_b, Tb, M::IDX_MAX_SELECTED, out_b, s, m->d_block_table_, h.d_qsa_split_);
                    } else if (st.kv_mode == KvCacheMode::INT8) {
                        launch_qsa_sparse_gqa_kv8(
                            q_b, gate_b, reinterpret_cast<const int8_t*>(kc_base), reinterpret_cast<const int8_t*>(vc_base),
                            ks_base, vs_base, sel_b, nsel_b, Tb, M::IDX_MAX_SELECTED, out_b, s, m->d_block_table_, h.d_qsa_split_);
                    } else {
                        launch_qsa_sparse_gqa_wht4(
                            q_b, gate_b, kc_base, vc_base, ks_base, vs_base,
                            sel_b, nsel_b, Tb, M::IDX_MAX_SELECTED, out_b, s, m->d_block_table_, h.d_qsa_split_, st.kv_mode);
                    }
                }

                if (lw.attention_w8) project8(lw.full.o_proj, h.d_attn_out_, h.d_blk_out_);
                else launch_w4a16_linear(h.d_attn_out_, lw.full.o_proj.packed, lw.full.o_proj.scale,
                                         h.d_blk_out_, T_tot, M::HIDDEN_SIZE, M::ATTN_Q_DIM, s, match_decode);
                ++full_idx;
            }

            launch_hc_inject_and_gemma_rmsnorm(
                h.d_H_, h.d_blk_out_, h.d_inject_w_, lw.mlp_hc.hc_norm, h.d_H_norm_,
                T_tot, M::HC_COUNT, M::HIDDEN_SIZE, M::RMS_EPS, s);
            launch_hc_mix_and_inject_w8(
                h.d_H_norm_, lw.mlp_hc.down.packed, lw.mlp_hc.down.scale, lw.mlp_hc.up.packed, lw.mlp_hc.up.scale,
                lw.mlp_hc.block_inject, h.d_hc_mid_, h.d_hc_up_, h.d_x_in_, h.d_inject_w_,
                T_tot, M::HC_COUNT, M::HIDDEN_SIZE, M::HC_LOWRANK, s, match_decode);

            launch_moe_router_topk8(h.d_x_in_, lw.moe.gate_w, h.d_moe_ids_, h.d_moe_wts_,
                                    T_tot, M::HIDDEN_SIZE, lw.moe.num_experts, M::TOP_K, s,
                                    h.d_router_logits_, h.d_router_done_, match_decode);
            // Grouped routed MoE + batched shared expert so all B slots share expert weight reads.
            launch_moe_experts_w4a16(
                h.d_x_in_, h.d_moe_ids_, h.d_moe_wts_,
                lw.moe.experts_gate_up_packed, lw.moe.experts_gate_up_scale,
                lw.moe.experts_down_packed, lw.moe.experts_down_scale,
                h.d_moe_interm_, h.d_blk_out_, T_tot, M::HIDDEN_SIZE, M::MOE_INTERM_SIZE, M::TOP_K, s,
                lw.moe.num_experts, h.d_moe_exp_offsets_, h.d_moe_sorted_tk_, h.d_moe_accum_, h.tensor_prefill_);
            if (lw.shared_w8) {
                project8(lw.moe.shared_gate_proj, h.d_x_in_, h.d_sh_gu_);
                launch_swiglu_split(h.d_sh_gu_, h.d_sh_act_, T_tot, M::SHARED_INTERM_SIZE, s);
                project8(lw.moe.shared_down_proj, h.d_sh_act_, h.d_sh_out_);
                launch_moe_shared_gate_add(h.d_blk_out_, h.d_sh_out_, h.d_x_in_, lw.moe.shared_expert_gate, T_tot, M::HIDDEN_SIZE, s);
            } else if (T_tot < 16) {
                launch_moe_shared_gate_up_swiglu_w4a16(
                    h.d_x_in_, lw.moe.shared_gate_proj.packed, lw.moe.shared_gate_proj.scale,
                    lw.moe.shared_up_proj.packed, lw.moe.shared_up_proj.scale,
                    h.d_sh_gu_, h.d_sh_act_, T_tot, M::HIDDEN_SIZE, M::SHARED_INTERM_SIZE, s,
                    lw.moe.shared_expert_gate, h.d_sh_gate_scalar_);
                launch_moe_shared_down_gate_add_w4a16(
                    h.d_blk_out_, h.d_sh_act_, lw.moe.shared_down_proj.packed, lw.moe.shared_down_proj.scale,
                    h.d_sh_gate_scalar_, T_tot, M::HIDDEN_SIZE, M::SHARED_INTERM_SIZE, s);
            } else {
                launch_moe_shared_gate_up_swiglu_w4a16(
                    h.d_x_in_, lw.moe.shared_gate_proj.packed, lw.moe.shared_gate_proj.scale,
                    lw.moe.shared_up_proj.packed, lw.moe.shared_up_proj.scale,
                    h.d_sh_gu_, h.d_sh_act_, T_tot, M::HIDDEN_SIZE, M::SHARED_INTERM_SIZE, s);
                launch_w4a16_linear(h.d_sh_act_, lw.moe.shared_down_proj.packed, lw.moe.shared_down_proj.scale,
                                    h.d_sh_out_, T_tot, M::HIDDEN_SIZE, M::SHARED_INTERM_SIZE, s);
                launch_moe_shared_gate_add(h.d_blk_out_, h.d_sh_out_, h.d_x_in_, lw.moe.shared_expert_gate, T_tot, M::HIDDEN_SIZE, s);
            }

            if (layer_idx + 1 < static_cast<int>(w.layers.size()) && !w.layers[layer_idx + 1].ple.present) {
                launch_hc_inject_and_gemma_rmsnorm(
                    h.d_H_, h.d_blk_out_, h.d_inject_w_, w.layers[layer_idx + 1].attn_hc.hc_norm, h.d_H_norm_,
                    T_tot, M::HC_COUNT, M::HIDDEN_SIZE, M::RMS_EPS, s);
            } else {
                launch_hc_inject_add(h.d_H_, h.d_blk_out_, h.d_inject_w_, T_tot, M::HC_COUNT, M::HIDDEN_SIZE, s);
            }
        }

        launch_grouped_gemma_rmsnorm(h.d_H_, w.hc_mixer.hc_norm, h.d_H_norm_, T_tot, M::HC_COUNT, M::HIDDEN_SIZE, M::RMS_EPS, s);
        launch_hc_mix_and_inject_w8(
            h.d_H_norm_, w.hc_mixer.down.packed, w.hc_mixer.down.scale, w.hc_mixer.up.packed, w.hc_mixer.up.scale,
            nullptr, h.d_hc_mid_, h.d_hc_up_, h.d_x_in_, nullptr,
            T_tot, M::HC_COUNT, M::HIDDEN_SIZE, M::HC_LOWRANK, s, match_decode);

        const size_t batch_logits_bytes = static_cast<size_t>(T_tot) * V * sizeof(__nv_bfloat16);
        if (batch_logits_bytes <= h.workspace_floats_ * sizeof(float)) {
            auto* batch_logits = reinterpret_cast<__nv_bfloat16*>(h.d_moe_accum_);
            launch_w8a16_linear(h.d_x_in_, w.lm_head.packed, w.lm_head.scale, batch_logits,
                                T_tot, V, M::HIDDEN_SIZE, s, match_decode);
            for (int b = 0; b < B; ++b) {
                cudaMemcpyAsync(reqs[b].model->d_logits_,
                                batch_logits + static_cast<size_t>(off_arr[b]) * V,
                                static_cast<size_t>(T_arr[b]) * V * sizeof(__nv_bfloat16),
                                cudaMemcpyDeviceToDevice, s);
            }
        } else {
            for (int b = 0; b < B; ++b) {
                launch_w8a16_linear(h.d_x_in_ + static_cast<size_t>(off_arr[b]) * M::HIDDEN_SIZE,
                                    w.lm_head.packed, w.lm_head.scale, reqs[b].model->d_logits_,
                                    T_arr[b], V, M::HIDDEN_SIZE, s, match_decode);
            }
        }
        return cudaGetLastError() == cudaSuccess;
    };

    if (gentry->exec) {
        if (cudaGraphLaunch(gentry->exec, s) != cudaSuccess) {
            cudaStreamSynchronize(s);
            return false;
        }
    } else if (gentry->seen >= 2) {
        if (cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed) != cudaSuccess) return false;
        const bool ok_body = enqueue_body();
        const bool end_ok = cudaStreamEndCapture(s, &gentry->graph) == cudaSuccess;
        if (!ok_body || !end_ok ||
            cudaGraphInstantiate(&gentry->exec, gentry->graph, nullptr, nullptr, 0) != cudaSuccess) {
            if (gentry->exec) cudaGraphExecDestroy(gentry->exec);
            if (gentry->graph) cudaGraphDestroy(gentry->graph);
            gentry->exec = nullptr;
            gentry->graph = nullptr;
            cudaStreamSynchronize(s);
            cudaGetLastError();
            return false;
        }
        if (cudaGraphLaunch(gentry->exec, s) != cudaSuccess) {
            cudaStreamSynchronize(s);
            return false;
        }
    } else {
        if (!enqueue_body()) {
            cudaStreamSynchronize(s);
            cudaGetLastError();
            return false;
        }
    }

    // 4. Queue per-slot candidate / argmax readback across all B slots before one sync.
    int32_t greedy_host[MAX_BATCH_DECODE][MAX_MTP_VERIFY] = {};
    int k_arr[MAX_BATCH_DECODE] = {};
    bool pen_arr[MAX_BATCH_DECODE] = {};
    std::vector<uint16_t> cpu_logits[MAX_BATCH_DECODE];
    std::vector<int32_t> histories[MAX_BATCH_DECODE];

    for (int b = 0; b < B; ++b) {
        auto& r = reqs[b];
        Qwen4Model* m = r.model;
        const int Tb = T_arr[b];
        if (!r.sp) {
            for (int j = 0; j < Tb; ++j)
                launch_argmax_bf16(m->d_logits_ + size_t(j) * V, V, m->d_argmax_batch_ + j, s);
            if (cudaMemcpyAsync(greedy_host[b], m->d_argmax_batch_, Tb * sizeof(int32_t),
                                cudaMemcpyDeviceToHost, s) != cudaSuccess) {
                cudaStreamSynchronize(s);
                return false;
            }
        } else {
            const SamplingParams& sp = *r.sp;
            int k = sample_top_k(sp, V);
            int k_fetch = sample_top_k_fetch(sp, V);
            bool penalties = (sp.repetition_penalty != 1.0f && sp.repetition_penalty > 0.0f) ||
                             sp.presence_penalty != 0.0f;
            k_arr[b] = k;
            pen_arr[b] = penalties;
            if (penalties && r.gen_history) histories[b] = *r.gen_history;
            if (k_fetch <= 256) {
                GpuSampleParams params{k_fetch, int(penalties), sp.repetition_penalty, sp.presence_penalty};
                if (cudaMemcpyAsync(m->d_sample_params_, &params, sizeof(params), cudaMemcpyHostToDevice, s) != cudaSuccess ||
                    (penalties && cudaMemcpyAsync(m->d_verify_seen_, m->d_seen_mask_, V, cudaMemcpyDeviceToDevice, s) != cudaSuccess)) {
                    cudaStreamSynchronize(s);
                    return false;
                }
                for (int j = 0; j < Tb; ++j) {
                    if (penalties && j)
                        mark_draft_seen<<<1, 1, 0, s>>>(m->d_verify_seen_, h.d_tok_ids_ + off_arr[b] + j, V);
                    launch_sample_candidates_bf16_dyn(
                        m->d_logits_ + size_t(j) * V, m->d_verify_seen_, V, m->d_sample_params_,
                        m->d_sample_hist_, m->d_sample_meta_, m->d_sample_buf_ + j, s);
                }
                if (cudaMemcpyAsync(m->h_sample_buf_, m->d_sample_buf_, Tb * sizeof(GpuSampleCandBuf),
                                    cudaMemcpyDeviceToHost, s) != cudaSuccess) {
                    cudaStreamSynchronize(s);
                    return false;
                }
            } else {
                cpu_logits[b].resize(size_t(Tb) * V);
                if (cudaMemcpyAsync(cpu_logits[b].data(), m->d_logits_, cpu_logits[b].size() * sizeof(uint16_t),
                                    cudaMemcpyDeviceToHost, s) != cudaSuccess) {
                    cudaStreamSynchronize(s);
                    return false;
                }
            }
        }
    }
    if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(s) != cudaSuccess) return false;

    // 5. Accept/reject and commit each slot's accepted prefix on stream s.
    for (int b = 0; b < B; ++b) {
        auto& r = reqs[b];
        Qwen4Model* m = r.model;
        const int Tb = T_arr[b];
        uint64_t step_rng = r.rng ? *r.rng : 0;
        r.emitted.reserve(Tb);
        for (int j = 0; j < Tb; ++j) {
            int32_t pred;
            if (!r.sp) {
                pred = greedy_host[b][j];
            } else if (sample_top_k_fetch(*r.sp, V) <= 256) {
                pred = m->finish_sample_from_host_buf(*r.sp, k_arr[b], histories[b], step_rng, j);
            } else {
                std::vector<float> row(V);
                for (int v = 0; v < V; ++v)
                    row[v] = __bfloat162float(__ushort_as_bfloat16(cpu_logits[b][size_t(j) * V + v]));
                pred = sample_logits_cpu(row, *r.sp, histories[b], step_rng);
            }
            if (pred < 0 || pred >= V) return false;
            r.emitted.push_back(pred);
            if (pred == M::EOS_TOKEN_ID || j + 1 == Tb || pred != all_toks[off_arr[b] + j + 1]) break;
            if (pen_arr[b]) histories[b].push_back(pred);
        }
        const int n_accept = static_cast<int>(r.emitted.size());

        if (cudaMemcpyAsync(m->state_.last_hc_hidden,
                            h.d_H_ + static_cast<size_t>(off_arr[b] + n_accept - 1) * M::HC_HIDDEN_SIZE,
                            M::HC_HIDDEN_SIZE * 2, cudaMemcpyDeviceToDevice, s) != cudaSuccess)
            return false;

        int32_t next_ctx[2] = {m->ple_ctx_host_[0], m->ple_ctx_host_[1]};
        for (int i = 0; i < n_accept; ++i) {
            int32_t tid = all_toks[off_arr[b] + i];
            if (pen_arr[b] && i && cudaMemsetAsync(m->d_seen_mask_ + tid, 1, 1, s) != cudaSuccess)
                return false;
            next_ctx[0] = tid == M::EOS_TOKEN_ID ? tid : next_ctx[1];
            next_ctx[1] = tid;
        }

        launch_commit_compact_conv(m->state_.gdn_conv_state, m->d_gdn_conv_raw_, m->state_.gdn_conv_state,
                                   M::LIN_QKV_DIM, 3, n_accept, s, m->state_.num_linear, MAX_MTP_VERIFY);
        launch_commit_compact_gdn(m->state_.gdn_ssm_state, m->d_gdn_c_decay_, m->d_gdn_c_knorm_,
                                  m->d_gdn_c_delta_, m->state_.gdn_ssm_state, M::LIN_K_HEADS,
                                  M::LIN_V_HEADS, M::LIN_HEAD_DIM, n_accept, s, m->state_.num_linear, MAX_MTP_VERIFY);
        launch_commit_qsa_indexer_tail(m->d_idx_qk_raw_, m->state_.idx_tail_k, m->state_.idx_tail_pos,
                                       m->state_.num_full, MAX_MTP_VERIFY, pos_starts[b], n_accept,
                                       m->d_rope_delta_, s);

        std::copy_n(next_ctx, 2, m->ple_ctx_host_);
        if (n_accept < Tb) {
            if (cudaMemcpyAsync(m->state_.ple_ctx_ids, m->ple_ctx_host_, sizeof(m->ple_ctx_host_),
                                cudaMemcpyHostToDevice, s) != cudaSuccess) return false;
            launch_commit_compact_conv(m->d_ple_conv_bak_, m->d_ple_conv_raw_, m->state_.ple_conv_state,
                                       M::HC_HIDDEN_SIZE, M::PLE_CONV_STATE_LEN, n_accept, s);
        }
        m->dflash2_->commit_taps(m->d_df_taps_, n_accept, pos_starts[b], s);
        m->state_.cur_pos = pos_starts[b] + n_accept;
        if (r.rng) *r.rng = step_rng;
        r.ok = true;
    }

    // Ensure every slot's state commit on stream s is visible before follower streams run next draft!
    if (cudaStreamSynchronize(s) != cudaSuccess) return false;
    return true;
}


void Qwen4Model::profile_breakdown(int long_ctx_pos) {
    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    auto timed = [&](auto&& fn) -> double {
        cudaEventRecord(ev0, stream_);
        fn();
        cudaEventRecord(ev1, stream_);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        return static_cast<double>(ms);
    };

    auto run_profile_case = [&](const char* label, int T, int pos_start) {
        std::vector<int32_t> toks(T, 100);
        for (int i = 0; i < T; ++i) toks[i] = 100 + i;
        cudaMemcpyAsync(d_tok_ids_, toks.data(), static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
        int32_t pval = pos_start;
        cudaMemcpyAsync(d_cur_pos_, &pval, sizeof(int32_t), cudaMemcpyHostToDevice, stream_);

        // Warmup 1 pass
        launch_embed_lookup_w8(d_tok_ids_, T, w_->embed_tokens.packed, w_->embed_tokens.scale, d_embed_, ModelConfig::HIDDEN_SIZE, stream_);
        launch_hc_expand(d_embed_, d_H_, T, ModelConfig::HC_COUNT, ModelConfig::HIDDEN_SIZE, stream_);
        cudaStreamSynchronize(stream_);

        double t_embed = 0, t_ple = 0, t_hc = 0, t_hc_inj = 0;
        double t_gdn_proj = 0, t_gdn_conv = 0, t_gdn_rec = 0, t_gdn_norm = 0, t_gdn_o = 0;
        double t_qsa_proj = 0, t_qsa_qk = 0, t_qsa_idx_comp = 0, t_qsa_idx_sel = 0, t_qsa_attn = 0, t_qsa_o = 0;
        double t_moe_router = 0, t_moe_routed = 0, t_moe_shared = 0;
        double t_final_hc = 0, t_lm_head = 0, t_argmax = 0;

        const bool dense_qsa = (pos_start + T <= ModelConfig::IDX_MAX_SELECTED);

        t_embed += timed([&] {
            launch_embed_lookup_w8(d_tok_ids_, T, w_->embed_tokens.packed, w_->embed_tokens.scale, d_embed_, ModelConfig::HIDDEN_SIZE, stream_);
            launch_hc_expand(d_embed_, d_H_, T, ModelConfig::HC_COUNT, ModelConfig::HIDDEN_SIZE, stream_);
        });

        int lin_idx = 0, full_idx = 0;
        for (int l = 0; l < w_->num_layers; ++l) {
            const auto& lw = w_->layers[l];
            auto project8 = [&](const QuantLinear& q, const __nv_bfloat16* x, __nv_bfloat16* y) {
                launch_w8a16_linear(x, q.packed, q.scale, y, T, q.N, q.K, stream_);
            };
            if (lw.ple.present) {
                t_ple += timed([&] {
                    launch_ple_hash_ngrams(d_tok_ids_, state_.ple_ctx_ids,
                                           lw.ple.layer_multipliers, lw.ple.head_vocab_sizes, lw.ple.head_offsets,
                                           d_ple_rows_, T, ModelConfig::EOS_TOKEN_ID, true, stream_);
                    if (lw.ple.table_is_w4)
                        launch_ple_gather_w4(d_ple_rows_, lw.ple.table_packed, lw.ple.table_scale,
                                             d_ple_emb_, T, ModelConfig::NGRAM_HEADS, ModelConfig::NGRAM_HEAD_DIM, stream_);
                    else
                        launch_ple_gather_w8(d_ple_rows_, lw.ple.table_packed, lw.ple.table_scale,
                                             d_ple_emb_, T, ModelConfig::NGRAM_HEADS, ModelConfig::NGRAM_HEAD_DIM, stream_);
                    launch_w8a16_linear(d_ple_emb_, lw.ple.key_proj.packed, lw.ple.key_proj.scale,
                                        d_ple_k_, T, ModelConfig::HC_HIDDEN_SIZE, ModelConfig::PLE_EMBED_DIM, stream_);
                    launch_w8a16_linear(d_ple_emb_, lw.ple.value_proj.packed, lw.ple.value_proj.scale,
                                        d_ple_v_, T, ModelConfig::HIDDEN_SIZE, ModelConfig::PLE_EMBED_DIM, stream_);
                    launch_ple_gate_and_norm(d_H_, d_ple_k_, d_ple_v_, lw.ple.norm_key, lw.ple.norm_query, lw.ple.norm_conv,
                                             d_ple_g_, d_ple_gn_, T, ModelConfig::HC_COUNT, ModelConfig::HIDDEN_SIZE, ModelConfig::RMS_EPS, stream_);
                    launch_ple_dilated_conv_silu_add(d_H_, d_ple_g_, d_ple_gn_, state_.ple_conv_state, lw.ple.conv1d_w,
                                                     T, ModelConfig::HC_HIDDEN_SIZE, ModelConfig::PLE_CONV_K, ModelConfig::PLE_CONV_DILATION, true, stream_);
                });
            }

            bool skip_attn_norm = (l > 0 && !lw.ple.present);
            t_hc += timed([&] {
                if (T == 1) {
                    launch_hc_full_m1_coop(
                        d_H_,
                        skip_attn_norm ? d_blk_out_ : nullptr,
                        skip_attn_norm ? d_inject_w_ : nullptr,
                        lw.attn_hc.hc_norm, d_H_norm_,
                        lw.attn_hc.down.packed, lw.attn_hc.down.scale,
                        lw.attn_hc.up.packed, lw.attn_hc.up.scale,
                        lw.attn_hc.block_inject,
                        d_hc_mid_, d_hc_up_, d_x_in_, d_inject_w_,
                        ModelConfig::HC_COUNT, ModelConfig::HIDDEN_SIZE, ModelConfig::HC_LOWRANK,
                        ModelConfig::RMS_EPS, stream_);
                } else {
                    if (!skip_attn_norm) {
                        launch_grouped_gemma_rmsnorm(d_H_, lw.attn_hc.hc_norm, d_H_norm_, T, ModelConfig::HC_COUNT, ModelConfig::HIDDEN_SIZE, ModelConfig::RMS_EPS, stream_);
                    }
                    launch_hc_mix_and_inject_w8(
                        d_H_norm_, lw.attn_hc.down.packed, lw.attn_hc.down.scale, lw.attn_hc.up.packed, lw.attn_hc.up.scale,
                        lw.attn_hc.block_inject, d_hc_mid_, d_hc_up_, d_x_in_, d_inject_w_,
                        T, ModelConfig::HC_COUNT, ModelConfig::HIDDEN_SIZE, ModelConfig::HC_LOWRANK, stream_);
                }
            });

            if (!lw.is_full) {
                __nv_bfloat16* conv_st = state_.gdn_conv_state + static_cast<size_t>(lin_idx) * ModelConfig::LIN_QKV_DIM * 3;
                float* ssm_st = state_.gdn_ssm_state + static_cast<size_t>(lin_idx) * ModelConfig::LIN_V_HEADS * 128 * 128;
                const bool tiled_conv = T >= 32;
                auto* raw_qkv = tiled_conv ? d_gdn_core_ : d_gdn_qkv_;
                if (T == 1) {
                    t_gdn_proj += timed([&] {
                        launch_gdn_in_proj_fused(
                            d_x_in_,
                            lw.lin.in_proj_qkv.packed, lw.lin.in_proj_qkv.scale, d_gdn_qkv_, ModelConfig::LIN_QKV_DIM,
                            lw.lin.in_proj_z.packed, lw.lin.in_proj_z.scale, d_gdn_z_, ModelConfig::LIN_VAL_DIM,
                            lw.lin.in_proj_a, d_gdn_a_, ModelConfig::LIN_V_HEADS,
                            lw.lin.in_proj_b, d_gdn_b_, ModelConfig::LIN_V_HEADS,
                            1, ModelConfig::HIDDEN_SIZE, stream_, conv_st, lw.lin.conv1d_w, false, lw.attention_w8);
                    });
                    t_gdn_rec += timed([&] {
                        launch_gated_deltanet_recurrent_m1_norm(
                            d_gdn_qkv_, d_gdn_z_, d_gdn_a_, d_gdn_b_, lw.lin.A_log, lw.lin.dt_bias, lw.lin.norm_w,
                            ssm_st, d_gdn_norm_, nullptr,
                            ModelConfig::LIN_K_HEADS, ModelConfig::LIN_V_HEADS, ModelConfig::LIN_HEAD_DIM,
                            ModelConfig::RMS_EPS, stream_);
                    });
                    t_gdn_o += timed([&] {
                        if (lw.attention_w8) project8(lw.lin.out_proj, d_gdn_norm_, d_blk_out_);
                        else launch_w4a16_linear(d_gdn_norm_, lw.lin.out_proj.packed, lw.lin.out_proj.scale,
                                                 d_blk_out_, 1, ModelConfig::HIDDEN_SIZE, ModelConfig::LIN_VAL_DIM, stream_);
                    });
                } else {
                    t_gdn_proj += timed([&] {
                        launch_gdn_in_proj_fused(
                            d_x_in_,
                            lw.lin.in_proj_qkv.packed, lw.lin.in_proj_qkv.scale, raw_qkv, ModelConfig::LIN_QKV_DIM,
                            lw.lin.in_proj_z.packed, lw.lin.in_proj_z.scale, d_gdn_z_, ModelConfig::LIN_VAL_DIM,
                            lw.lin.in_proj_a, d_gdn_a_, ModelConfig::LIN_V_HEADS,
                            lw.lin.in_proj_b, d_gdn_b_, ModelConfig::LIN_V_HEADS,
                            T, ModelConfig::HIDDEN_SIZE, stream_, nullptr, nullptr, false, lw.attention_w8);
                    });
                    t_gdn_conv += timed([&] {
                        if (tiled_conv) {
                            cuda_engines::launch_causal_conv_prefill<ModelConfig::LIN_QKV_DIM, true>(
                                raw_qkv, ModelConfig::LIN_QKV_DIM, conv_st, lw.lin.conv1d_w, d_gdn_qkv_, T, stream_);
                        } else {
                            launch_causal_conv1d_silu(d_gdn_qkv_, conv_st, lw.lin.conv1d_w, T, ModelConfig::LIN_QKV_DIM, nullptr, stream_);
                        }
                    });
                    auto* core = d_gdn_core_;
                    t_gdn_rec += timed([&] {
                        if (chunkwise_gdn_ && T >= 32) {
                            const bool reuse_qkv = T > 64 && max_chunk_ >= 128;
                            if (reuse_qkv) core = d_gdn_qkv_;
                            auto* scratch = reuse_qkv ? d_gdn_core_ : d_gdn_norm_;
                            size_t ws_total_bytes = workspace_floats_ * sizeof(float);
                            size_t ws_used_bytes = static_cast<size_t>(reinterpret_cast<const char*>(scratch) -
                                                                       reinterpret_cast<const char*>(d_moe_accum_));
                            size_t ws_avail_bytes = (ws_total_bytes > ws_used_bytes) ? (ws_total_bytes - ws_used_bytes) : 0;
                            launch_gated_deltanet_chunkwise(
                                d_gdn_qkv_, d_gdn_a_, d_gdn_b_, lw.lin.A_log, lw.lin.dt_bias, ssm_st, core,
                                T, ModelConfig::LIN_QKV_DIM, scratch, ws_avail_bytes, stream_);
                        } else {
                            launch_gated_deltanet_recurrent(
                                d_gdn_qkv_, d_gdn_a_, d_gdn_b_, lw.lin.A_log, lw.lin.dt_bias, ssm_st, d_gdn_core_,
                                T, ModelConfig::LIN_K_HEADS, ModelConfig::LIN_V_HEADS, ModelConfig::LIN_HEAD_DIM,
                                nullptr, nullptr, nullptr, stream_);
                        }
                    });
                    t_gdn_norm += timed([&] {
                        launch_rmsnorm_gated_sigmoid(
                            core, d_gdn_z_, lw.lin.norm_w, d_gdn_norm_,
                            T, ModelConfig::LIN_V_HEADS, ModelConfig::LIN_HEAD_DIM, ModelConfig::RMS_EPS, stream_);
                    });
                    t_gdn_o += timed([&] {
                        if (lw.attention_w8) project8(lw.lin.out_proj, d_gdn_norm_, d_blk_out_);
                        else launch_w4a16_linear(d_gdn_norm_, lw.lin.out_proj.packed, lw.lin.out_proj.scale,
                                                 d_blk_out_, T, ModelConfig::HIDDEN_SIZE, ModelConfig::LIN_VAL_DIM, stream_);
                    });
                }
                ++lin_idx;
            } else {
                using C = ModelConfig;
                const int skip = dense_qsa && T == 1 ? C::IDX_Q_HEADS * C::IDX_HEAD_DIM : 0;
                const auto& idx = lw.full.indexer.index_qk_proj;
                t_qsa_proj += timed([&] {
                    launch_qsa_qkv_idx_fused(
                        d_x_in_,
                        lw.full.q_proj.packed, lw.full.q_proj.scale, d_q_gate_, ModelConfig::ATTN_Q_GATE_DIM,
                        lw.full.k_proj.packed, lw.full.k_proj.scale, d_k_in_, ModelConfig::ATTN_KV_DIM,
                        lw.full.v_proj.packed, lw.full.v_proj.scale, d_v_in_, ModelConfig::ATTN_KV_DIM,
                        idx.packed + skip * (C::HIDDEN_SIZE / 4), idx.scale + skip * (C::HIDDEN_SIZE / 128),
                        d_idx_qk_ + skip, C::IDX_QK_DIM - skip,
                        T, ModelConfig::HIDDEN_SIZE, stream_, false, lw.attention_w8);
                });
                uint8_t* kc_base = reinterpret_cast<uint8_t*>(state_.k_cache) + static_cast<size_t>(full_idx) * state_.kv_layer_bytes_k;
                uint8_t* vc_base = reinterpret_cast<uint8_t*>(state_.v_cache) + static_cast<size_t>(full_idx) * state_.kv_layer_bytes_v;
                uint16_t* ks_base = state_.k_scale ? (state_.k_scale + static_cast<size_t>(full_idx) * state_.kv_layer_scale_elems) : nullptr;
                uint16_t* vs_base = state_.v_scale ? (state_.v_scale + static_cast<size_t>(full_idx) * state_.kv_layer_scale_elems) : nullptr;
                t_qsa_qk += timed([&] {
                    if (state_.kv_mode == KvCacheMode::BF16)
                        launch_qk_norm_rope_split_gate_bf16(d_q_gate_, d_k_in_, d_v_in_, lw.full.q_norm_w, lw.full.k_norm_w,
                                                            nullptr, pos_start, T, d_q_, d_gate_,
                                                            reinterpret_cast<__nv_bfloat16*>(kc_base), reinterpret_cast<__nv_bfloat16*>(vc_base),
                                                            ModelConfig::ROPE_THETA, ModelConfig::RMS_EPS, stream_, nullptr, nullptr, d_rope_delta_);
                    else if (state_.kv_mode == KvCacheMode::INT8)
                        launch_qk_norm_rope_split_gate_kv8(d_q_gate_, d_k_in_, d_v_in_, lw.full.q_norm_w, lw.full.k_norm_w,
                                                           nullptr, pos_start, T, d_q_, d_gate_,
                                                           reinterpret_cast<int8_t*>(kc_base), reinterpret_cast<int8_t*>(vc_base),
                                                           ks_base, vs_base, ModelConfig::ROPE_THETA, ModelConfig::RMS_EPS, stream_, nullptr, nullptr, d_rope_delta_);
                    else
                        launch_qk_norm_rope_split_gate_wht4(d_q_gate_, d_k_in_, d_v_in_, lw.full.q_norm_w, lw.full.k_norm_w,
                                                            nullptr, pos_start, T, d_q_, d_gate_,
                                                            kc_base, vc_base, ks_base, vs_base, ModelConfig::ROPE_THETA, ModelConfig::RMS_EPS, stream_, nullptr, nullptr, d_rope_delta_, state_.kv_mode);
                });
                __nv_bfloat16* idx_ck = state_.idx_compressed_k + static_cast<size_t>(full_idx) * state_.idx_capacity_blocks * ModelConfig::IDX_HEAD_DIM;
                __nv_bfloat16* idx_tk = state_.idx_tail_k + static_cast<size_t>(full_idx) * ModelConfig::IDX_COMPRESS_RATIO * ModelConfig::IDX_HEAD_DIM;
                int3* idx_tp = state_.idx_tail_pos + static_cast<size_t>(full_idx) * ModelConfig::IDX_COMPRESS_RATIO;
                t_qsa_idx_comp += timed([&] {
                    launch_qsa_indexer_qk_and_compress(d_idx_qk_, lw.full.indexer.q_layernorm, lw.full.indexer.k_layernorm,
                                                       nullptr, pos_start, T, dense_qsa ? nullptr : d_idx_q_, idx_ck, idx_tk, idx_tp,
                                                       ModelConfig::ROPE_THETA, ModelConfig::RMS_EPS, true, stream_, nullptr, d_rope_delta_, d_block_table_);
                });
                t_qsa_idx_sel += timed([&] {
                    if (!dense_qsa || full_idx == 0)
                        select_qsa(idx_ck, nullptr, pos_start, T, dense_qsa);
                });
                t_qsa_attn += timed([&] {
                    if (state_.kv_mode == KvCacheMode::BF16)
                        launch_qsa_sparse_gqa_bf16(d_q_, d_gate_, reinterpret_cast<const __nv_bfloat16*>(kc_base), reinterpret_cast<const __nv_bfloat16*>(vc_base),
                                                   d_idx_sel_, d_idx_nsel_, T, ModelConfig::IDX_MAX_SELECTED, d_attn_out_, stream_, nullptr, d_qsa_split_);
                    else if (state_.kv_mode == KvCacheMode::INT8)
                        launch_qsa_sparse_gqa_kv8(d_q_, d_gate_, reinterpret_cast<const int8_t*>(kc_base), reinterpret_cast<const int8_t*>(vc_base),
                                                  ks_base, vs_base, d_idx_sel_, d_idx_nsel_, T, ModelConfig::IDX_MAX_SELECTED, d_attn_out_, stream_, nullptr, d_qsa_split_);
                    else
                        launch_qsa_sparse_gqa_wht4(d_q_, d_gate_, kc_base, vc_base, ks_base, vs_base,
                                                   d_idx_sel_, d_idx_nsel_, T, ModelConfig::IDX_MAX_SELECTED, d_attn_out_, stream_, nullptr, d_qsa_split_, state_.kv_mode);
                });
                t_qsa_o += timed([&] {
                    if (lw.attention_w8) project8(lw.full.o_proj, d_attn_out_, d_blk_out_);
                    else launch_w4a16_linear(d_attn_out_, lw.full.o_proj.packed, lw.full.o_proj.scale,
                                             d_blk_out_, T, ModelConfig::HIDDEN_SIZE, ModelConfig::ATTN_Q_DIM, stream_);
                });
                ++full_idx;
            }

            if (T == 1) {
                t_hc += timed([&] {
                    launch_hc_full_m1_coop(
                        d_H_, d_blk_out_, d_inject_w_,
                        lw.mlp_hc.hc_norm, d_H_norm_,
                        lw.mlp_hc.down.packed, lw.mlp_hc.down.scale,
                        lw.mlp_hc.up.packed, lw.mlp_hc.up.scale,
                        lw.mlp_hc.block_inject,
                        d_hc_mid_, d_hc_up_, d_x_in_, d_inject_w_,
                        ModelConfig::HC_COUNT, ModelConfig::HIDDEN_SIZE, ModelConfig::HC_LOWRANK,
                        ModelConfig::RMS_EPS, stream_,
                        lw.moe.gate_w, d_router_logits_, d_moe_ids_, d_moe_wts_,
                        lw.moe.num_experts, ModelConfig::TOP_K, d_router_done_);
                });
            } else {
                t_hc += timed([&] {
                    launch_hc_inject_and_gemma_rmsnorm(
                        d_H_, d_blk_out_, d_inject_w_, lw.mlp_hc.hc_norm, d_H_norm_,
                        T, ModelConfig::HC_COUNT, ModelConfig::HIDDEN_SIZE, ModelConfig::RMS_EPS, stream_);
                    launch_hc_mix_and_inject_w8(
                        d_H_norm_, lw.mlp_hc.down.packed, lw.mlp_hc.down.scale, lw.mlp_hc.up.packed, lw.mlp_hc.up.scale,
                        lw.mlp_hc.block_inject, d_hc_mid_, d_hc_up_, d_x_in_, d_inject_w_,
                        T, ModelConfig::HC_COUNT, ModelConfig::HIDDEN_SIZE, ModelConfig::HC_LOWRANK, stream_);
                });
                t_moe_router += timed([&] {
                    launch_moe_router_topk8(d_x_in_, lw.moe.gate_w, d_moe_ids_, d_moe_wts_, T, ModelConfig::HIDDEN_SIZE, lw.moe.num_experts, ModelConfig::TOP_K, stream_, d_router_logits_, d_router_done_);
                });
            }
            if (T == 1 && ModelConfig::MOE_INTERM_SIZE == ModelConfig::SHARED_INTERM_SIZE && ModelConfig::MOE_INTERM_SIZE <= 512) {
                t_moe_routed += timed([&] {
                    decode_experts(lw, 1);
                });
            } else {
                t_moe_routed += timed([&] {
                    launch_moe_experts_w4a16(d_x_in_, d_moe_ids_, d_moe_wts_,
                                             lw.moe.experts_gate_up_packed, lw.moe.experts_gate_up_scale,
                                             lw.moe.experts_down_packed, lw.moe.experts_down_scale,
                                             d_moe_interm_, d_blk_out_, T, ModelConfig::HIDDEN_SIZE, ModelConfig::MOE_INTERM_SIZE, ModelConfig::TOP_K, stream_,
                                             lw.moe.num_experts, d_moe_exp_offsets_, d_moe_sorted_tk_, d_moe_accum_, tensor_prefill_);
                });
                t_moe_shared += timed([&] {
                    if (lw.shared_w8) {
                        project8(lw.moe.shared_gate_proj, d_x_in_, d_sh_gu_);
                        launch_swiglu_split(d_sh_gu_, d_sh_act_, T, ModelConfig::SHARED_INTERM_SIZE, stream_);
                        project8(lw.moe.shared_down_proj, d_sh_act_, d_sh_out_);
                        launch_moe_shared_gate_add(d_blk_out_, d_sh_out_, d_x_in_, lw.moe.shared_expert_gate, T, ModelConfig::HIDDEN_SIZE, stream_);
                    } else if (T < 16) {
                        launch_moe_shared_gate_up_swiglu_w4a16(
                            d_x_in_, lw.moe.shared_gate_proj.packed, lw.moe.shared_gate_proj.scale,
                            lw.moe.shared_up_proj.packed, lw.moe.shared_up_proj.scale,
                            d_sh_gu_, d_sh_act_, T, ModelConfig::HIDDEN_SIZE, ModelConfig::SHARED_INTERM_SIZE, stream_,
                            lw.moe.shared_expert_gate, d_sh_gate_scalar_);
                        launch_moe_shared_down_gate_add_w4a16(
                            d_blk_out_, d_sh_act_, lw.moe.shared_down_proj.packed, lw.moe.shared_down_proj.scale,
                            d_sh_gate_scalar_, T, ModelConfig::HIDDEN_SIZE, ModelConfig::SHARED_INTERM_SIZE, stream_);
                    } else {
                        launch_moe_shared_gate_up_swiglu_w4a16(
                            d_x_in_, lw.moe.shared_gate_proj.packed, lw.moe.shared_gate_proj.scale,
                            lw.moe.shared_up_proj.packed, lw.moe.shared_up_proj.scale,
                            d_sh_gu_, d_sh_act_, T, ModelConfig::HIDDEN_SIZE, ModelConfig::SHARED_INTERM_SIZE, stream_);
                        launch_w4a16_linear(d_sh_act_, lw.moe.shared_down_proj.packed, lw.moe.shared_down_proj.scale,
                                            d_sh_out_, T, ModelConfig::HIDDEN_SIZE, ModelConfig::SHARED_INTERM_SIZE, stream_);
                        launch_moe_shared_gate_add(d_blk_out_, d_sh_out_, d_x_in_, lw.moe.shared_expert_gate, T, ModelConfig::HIDDEN_SIZE, stream_);
                    }
                });
            }
            if (l + 1 < static_cast<int>(w_->layers.size()) && !w_->layers[l + 1].ple.present) {
                if (T > 1) {
                    t_hc_inj += timed([&] {
                        launch_hc_inject_and_gemma_rmsnorm(
                            d_H_, d_blk_out_, d_inject_w_, w_->layers[l + 1].attn_hc.hc_norm, d_H_norm_,
                            T, ModelConfig::HC_COUNT, ModelConfig::HIDDEN_SIZE, ModelConfig::RMS_EPS, stream_);
                    });
                }
            } else {
                t_hc_inj += timed([&] {
                    launch_hc_inject_add(d_H_, d_blk_out_, d_inject_w_, T, ModelConfig::HC_COUNT, ModelConfig::HIDDEN_SIZE, stream_);
                });
            }
        }

        int lm_T = (T <= MAX_MTP_VERIFY) ? T : 1;
        t_final_hc += timed([&] {
            if (lm_T == 1) {
                launch_hc_full_m1_coop(
                    d_H_, nullptr, nullptr,
                    w_->hc_mixer.hc_norm, d_H_norm_,
                    w_->hc_mixer.down.packed, w_->hc_mixer.down.scale,
                    w_->hc_mixer.up.packed, w_->hc_mixer.up.scale,
                    nullptr, d_hc_mid_, d_hc_up_, d_x_in_, nullptr,
                    ModelConfig::HC_COUNT, ModelConfig::HIDDEN_SIZE, ModelConfig::HC_LOWRANK,
                    ModelConfig::RMS_EPS, stream_);
            } else {
                launch_grouped_gemma_rmsnorm(d_H_, w_->hc_mixer.hc_norm, d_H_norm_, lm_T, ModelConfig::HC_COUNT, ModelConfig::HIDDEN_SIZE, ModelConfig::RMS_EPS, stream_);
                launch_hc_mix_and_inject_w8(
                    d_H_norm_, w_->hc_mixer.down.packed, w_->hc_mixer.down.scale, w_->hc_mixer.up.packed, w_->hc_mixer.up.scale,
                    nullptr, d_hc_mid_, d_hc_up_, d_x_in_, nullptr,
                    lm_T, ModelConfig::HC_COUNT, ModelConfig::HIDDEN_SIZE, ModelConfig::HC_LOWRANK, stream_);
            }
        });
        t_lm_head += timed([&] {
            launch_w8a16_linear(d_x_in_, w_->lm_head.packed, w_->lm_head.scale, d_logits_, lm_T, w_->vocab_size, ModelConfig::HIDDEN_SIZE, stream_);
        });
        t_argmax += timed([&] {
            for (int j = 0; j < lm_T; ++j)
                launch_argmax_bf16(d_logits_ + static_cast<size_t>(j) * w_->vocab_size, w_->vocab_size, d_argmax_, stream_);
        });

        double total = t_embed + t_ple + t_hc + t_hc_inj + t_gdn_proj + t_gdn_conv + t_gdn_rec + t_gdn_norm + t_gdn_o
                     + t_qsa_proj + t_qsa_qk + t_qsa_idx_comp + t_qsa_idx_sel + t_qsa_attn + t_qsa_o
                     + t_moe_router + t_moe_routed + t_moe_shared + t_final_hc + t_lm_head + t_argmax;
        printf("\n=== PROFILE [%s] T=%d pos=%d dense_qsa=%d | sum=%.2f ms (%.1f tok/s) ===\n",
               label, T, pos_start, dense_qsa ? 1 : 0, total, 1000.0 * T / std::max(total, 1e-3));
        auto row = [&](const char* name, double ms) {
            printf("  %-18s : %7.2f ms (%5.1f%%)\n", name, ms, 100.0 * ms / std::max(total, 1e-6));
        };
        row("embed+expand", t_embed);
        row("ple", t_ple);
        row("hc_norm+mix (80x)", t_hc);
        row("hc_inject (80x)", t_hc_inj);
        row("gdn_proj (30x)", t_gdn_proj);
        row("gdn_conv (30x)", t_gdn_conv);
        row("gdn_recur (30x)", t_gdn_rec);
        row("gdn_norm (30x)", t_gdn_norm);
        row("gdn_o_proj (30x)", t_gdn_o);
        row("qsa_qkv (10x)", t_qsa_proj);
        row("qsa_qk_rope (10x)", t_qsa_qk);
        row("qsa_idx_comp (10x)", t_qsa_idx_comp);
        row("qsa_idx_sel (10x)", t_qsa_idx_sel);
        row("qsa_attn (10x)", t_qsa_attn);
        row("qsa_o_proj (10x)", t_qsa_o);
        row("moe_router (40x)", t_moe_router);
        row("moe_routed (40x)", t_moe_routed);
        row("moe_shared (40x)", t_moe_shared);
        row("final_hc", t_final_hc);
        row("lm_head", t_lm_head);
        row("argmax", t_argmax);
    };

    size_t vram_free = 0, vram_total = 0;
    cudaMemGetInfo(&vram_free, &vram_total);
    printf("\n=== VRAM SUMMARY (ctx=%d, max_chunk=%d, kv_mode=%d) ===\n",
           state_.max_seq, max_chunk_, static_cast<int>(state_.kv_mode));
    printf("  GPU used / total   : %.1f / %.1f MiB (free %.1f MiB)\n",
           (vram_total - vram_free) / 1048576.0, vram_total / 1048576.0, vram_free / 1048576.0);
    printf("  state snapshot@max : %.1f MiB (KV=%.1f MiB, idx_ck=%.1f MiB, GDN=%.1f MiB)\n",
           state_.snapshot_bytes(state_.max_seq) / 1048576.0,
           static_cast<size_t>(state_.num_full) * (state_.kv_layer_bytes_k + state_.kv_layer_bytes_v + 2 * state_.kv_layer_scale_elems * 2) / 1048576.0,
           static_cast<size_t>(state_.num_full) * state_.max_blocks * ModelConfig::IDX_HEAD_DIM * 2 / 1048576.0,
           static_cast<size_t>(state_.num_linear) * ModelConfig::LIN_V_HEADS * 128 * 128 * 4 / 1048576.0);

    reset_state();
    run_profile_case("decode_short", 1, 64);
    if (long_ctx_pos + 1 < state_.max_seq) {
        run_profile_case("decode_long_qsa", 1, long_ctx_pos);
    }
    run_profile_case("verify_T6", 6, 64);
    run_profile_case("prefill_T64_dense", std::min(64, max_chunk_), 0);
    if (max_chunk_ >= 256) {
        run_profile_case("prefill_T256_dense", 256, 0);
    }
    if (max_chunk_ >= 512) {
        run_profile_case("prefill_T512_dense", 512, 0);
        if (long_ctx_pos + 512 <= state_.max_seq) {
            run_profile_case("prefill_T512_sparse", 512, long_ctx_pos);
        }
    }
    if (max_chunk_ >= 1024) {
        run_profile_case("prefill_T1024_dense", 1024, 0);
        if (long_ctx_pos + 1024 <= state_.max_seq) {
            run_profile_case("prefill_T1024_sparse", 1024, long_ctx_pos);
        }
    }

    if (w_->mtp.loaded) {
        // Seed the committed hidden state outside the draft timer.
        reset_state();
        const std::vector<int32_t> prefix(64, 100);
        int32_t pending = forward_tokens(prefix.data(), int(prefix.size()));
        double t_mtp = timed([&] { mtp_step(pending, int(prefix.size())); });
        printf("\n=== PROFILE [mtp_step (1 draft)] ===\n  mtp_step_total     : %7.2f ms\n", t_mtp);
    }
    reset_state();
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
}

}  // namespace qwen4
