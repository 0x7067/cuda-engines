#include <chrono>
#include "model.hpp"
#include "kernels.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>

namespace qwen4 {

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

    if (p.temperature <= 1e-5f) {
        int best = 0;
        float best_v = logits[0];
        for (int i = 1; i < V; ++i) {
            if (logits[i] > best_v) { best_v = logits[i]; best = i; }
        }
        return best;
    }

    int k = (p.top_k > 0 && p.top_k < V) ? p.top_k : std::min(V, 256);
    std::vector<int> idx(V);
    std::iota(idx.begin(), idx.end(), 0);
    std::nth_element(idx.begin(), idx.begin() + k, idx.end(),
                     [&](int a, int b) { return logits[a] > logits[b]; });
    idx.resize(k);
    std::sort(idx.begin(), idx.end(), [&](int a, int b) { return logits[a] > logits[b]; });

    float inv_t = 1.0f / p.temperature;
    float max_l = logits[idx[0]] * inv_t;
    std::vector<float> probs(k);
    float sum_p = 0.0f;
    for (int i = 0; i < k; ++i) {
        probs[i] = std::exp(logits[idx[i]] * inv_t - max_l);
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
    float target = static_cast<float>(u) * keep_sum;

    float acc = 0.0f;
    for (int i = 0; i < keep; ++i) {
        acc += probs[i];
        if (acc >= target) return idx[i];
    }
    return idx[keep - 1];
}

bool PagedKvPool::init(int total_tokens_req, int total_full_layers, KvCacheMode mode) {
    free_all();
    if (total_tokens_req <= 0 || total_full_layers <= 0) return false;
    total_blocks = (total_tokens_req + ModelConfig::KV_BLOCK_SIZE - 1) / ModelConfig::KV_BLOCK_SIZE;
    total_tokens = total_blocks * ModelConfig::KV_BLOCK_SIZE;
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
              cudaMalloc(&v_cache, static_cast<size_t>(total_full) * kv_layer_bytes_v) == cudaSuccess;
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
    free_blocks.clear();
    total_tokens = 0;
    total_blocks = 0;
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
    std::lock_guard<std::mutex> lk(mu);
    free_blocks.insert(free_blocks.end(), blocks.begin(), blocks.end());
    blocks.clear();
}

bool Qwen4State::allocate(int n_linear, int n_full, int max_seq_len, KvCacheMode mode,
                          bool with_mtp, PagedKvPool* kv_pool) {
    free_all();
    num_linear = n_linear;
    num_full = n_full;
    max_seq = max_seq_len;
    max_blocks = (max_seq + ModelConfig::IDX_COMPRESS_RATIO - 1) / ModelConfig::IDX_COMPRESS_RATIO;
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
        }

        allocate_array(&idx_compressed_k, static_cast<size_t>(total_full) * max_blocks * ModelConfig::IDX_HEAD_DIM * sizeof(__nv_bfloat16));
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
    } else {
        k_cache = nullptr;
        v_cache = nullptr;
        k_scale = nullptr;
        v_scale = nullptr;
    }
    owns_kv = true;
    cf(idx_compressed_k);
    cf(idx_tail_k);
    cf(idx_tail_pos);
    cf(last_hc_hidden);
    cur_pos = 0;
}

Qwen4Model::~Qwen4Model() { free_all(); }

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
    if (decode_graph_exec_) { cudaGraphExecDestroy(decode_graph_exec_); decode_graph_exec_ = nullptr; }
    if (decode_graph_) { cudaGraphDestroy(decode_graph_); decode_graph_ = nullptr; }
    if (decode_sample_graph_exec_) { cudaGraphExecDestroy(decode_sample_graph_exec_); decode_sample_graph_exec_ = nullptr; }
    if (decode_sample_graph_) { cudaGraphDestroy(decode_sample_graph_); decode_sample_graph_ = nullptr; }
    for (int i = 0; i <= MAX_MTP_VERIFY; ++i) {
        if (verify_graph_exec_[i]) { cudaGraphExecDestroy(verify_graph_exec_[i]); verify_graph_exec_[i] = nullptr; }
        if (verify_graph_[i]) { cudaGraphDestroy(verify_graph_[i]); verify_graph_[i] = nullptr; }
    }
    for (auto& bg : batch_graphs_) {
        if (bg.exec) cudaGraphExecDestroy(bg.exec);
        if (bg.graph) cudaGraphDestroy(bg.graph);
    }
    batch_graphs_.clear();
    if (kv_pool_) {
        kv_pool_->release_blocks(h_block_table_);
        kv_pool_ = nullptr;
    }
    d_block_table_ = nullptr;
    state_.free_all();
    for (void* p : scratch_allocs_) cudaFree(p);
    scratch_allocs_.clear();
    dflash2_ = nullptr;
    d_df_taps_ = nullptr;
    prompt_ = {};
    chunk_ = {};
    if (h_sample_buf_) { cudaFreeHost(h_sample_buf_); h_sample_buf_ = nullptr; }
    if (stream_) { cudaStreamDestroy(stream_); stream_ = nullptr; }
    w_ = nullptr;
}

bool Qwen4Model::ensure_paged_blocks(int required_tokens) {
    if (!kv_pool_) return true;
    int need_blocks = (required_tokens + ModelConfig::KV_BLOCK_SIZE - 1) / ModelConfig::KV_BLOCK_SIZE;
    int have_blocks = static_cast<int>(h_block_table_.size());
    if (need_blocks <= have_blocks) return true;
    if (!kv_pool_->allocate_blocks(need_blocks - have_blocks, h_block_table_)) {
        fprintf(stderr, "PagedKvPool exhausted (need %d blocks, have %d)\n", need_blocks, have_blocks);
        return false;
    }
    cudaMemcpyAsync(d_block_table_ + have_blocks, h_block_table_.data() + have_blocks,
                    static_cast<size_t>(need_blocks - have_blocks) * sizeof(int32_t),
                    cudaMemcpyHostToDevice, stream_);
    return true;
}

bool Qwen4Model::init(const ModelWeights& weights, int max_seq_len, int max_chunk, KvCacheMode kv_mode,
                      bool radix_qsa, bool tensor_prefill, PagedKvPool* kv_pool, bool fast_verify) {
    free_all();
    tensor_prefill_ = tensor_prefill;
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
        d_block_table_ = reinterpret_cast<int32_t*>(alloc_scratch(static_cast<size_t>(max_kv_blocks) * sizeof(int32_t)));
        if (!d_block_table_) return false;
    }

    size_t C = static_cast<size_t>(max_chunk_);
    gdn_completion_ = static_cast<int32_t*>(alloc_scratch(32 * sizeof(int32_t)));
    if (!gdn_completion_) return false;
    cudaMemsetAsync(gdn_completion_, 0, 32 * sizeof(int32_t), stream_);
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

    // Speculative verification rollback buffers
    if (n_lin > 0) {
        d_gdn_conv_raw_ = reinterpret_cast<__nv_bfloat16*>(alloc_scratch(static_cast<size_t>(n_lin) * MAX_MTP_VERIFY * ModelConfig::LIN_QKV_DIM * 2));
        d_gdn_c_decay_  = reinterpret_cast<float*>(alloc_scratch(static_cast<size_t>(n_lin) * MAX_MTP_VERIFY * ModelConfig::LIN_V_HEADS * 4));
        d_gdn_c_knorm_  = reinterpret_cast<float*>(alloc_scratch(static_cast<size_t>(n_lin) * MAX_MTP_VERIFY * ModelConfig::LIN_K_HEADS * 128 * 4));
        d_gdn_c_delta_  = reinterpret_cast<float*>(alloc_scratch(static_cast<size_t>(n_lin) * MAX_MTP_VERIFY * ModelConfig::LIN_V_HEADS * 128 * 4));
    }
    d_ple_conv_bak_ = reinterpret_cast<__nv_bfloat16*>(alloc_scratch(static_cast<size_t>(ModelConfig::HC_HIDDEN_SIZE) * ModelConfig::PLE_CONV_STATE_LEN * 2));
    d_ple_conv_raw_ = reinterpret_cast<__nv_bfloat16*>(alloc_scratch(static_cast<size_t>(MAX_MTP_VERIFY) * ModelConfig::HC_HIDDEN_SIZE * 2));
    int total_full = n_full + (w_->mtp.loaded ? 1 : 0);
    if (total_full > 0) {
        d_idx_tk_bak_ = reinterpret_cast<__nv_bfloat16*>(alloc_scratch(static_cast<size_t>(total_full) * ModelConfig::IDX_COMPRESS_RATIO * ModelConfig::IDX_HEAD_DIM * 2));
        d_idx_tp_bak_ = reinterpret_cast<int3*>(alloc_scratch(static_cast<size_t>(total_full) * ModelConfig::IDX_COMPRESS_RATIO * sizeof(int3)));
    }
    if (n_full > 0) {
        d_idx_qk_raw_ = reinterpret_cast<__nv_bfloat16*>(alloc_scratch(static_cast<size_t>(n_full) * MAX_MTP_VERIFY * ModelConfig::IDX_QK_DIM * 2));
    }
    ple_ctx_host_[0] = ModelConfig::EOS_TOKEN_ID;
    ple_ctx_host_[1] = ModelConfig::EOS_TOKEN_ID;
    int32_t zero_delta = 0;
    cudaMemcpyAsync(d_rope_delta_, &zero_delta, sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    return cudaGetLastError() == cudaSuccess;
}

bool Qwen4Model::attach_dflash2(DFlash2Drafter* df) {
    // Only an attached drafter consumes target-layer taps. Allocate them
    // before any graph captures the address, using its actual layer count.
    if (!df || !df->loaded() || df->num_taps() <= 0 || dflash2_ || decode_graph_ || decode_sample_graph_)
        return false;
    if (state_.cur_pos || prompt_.data || chunk_.data) return false;
    for (auto graph : verify_graph_) if (graph) return false;
    size_t elements = size_t(max_chunk_) * df->num_taps() * ModelConfig::HIDDEN_SIZE;
    d_df_taps_ = static_cast<__nv_bfloat16*>(alloc_scratch(elements * sizeof(__nv_bfloat16)));
    if (!d_df_taps_) return false;
    dflash2_ = df;
    return true;
}

void Qwen4Model::select_qsa(const __nv_bfloat16* keys, const int32_t* device_pos, int pos, int rows) {
    launch_qsa_indexer_score_topk(d_idx_q_, keys, device_pos, pos, rows,
        ModelConfig::IDX_BUDGET_BLOCKS, d_moe_accum_, d_idx_sel_, d_idx_nsel_,
        state_.max_blocks, stream_, radix_qsa_, workspace_floats_);
}

void Qwen4Model::reset_state() {
    prompt_.ids.clear();
    chunk_.ids.clear();
    if (kv_pool_) kv_pool_->release_blocks(h_block_table_);
    state_.reset(stream_);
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
        if (restore) dflash2_->restore_rings(saved, cudaMemcpyDeviceToDevice, stream_);
        else dflash2_->snapshot_rings(saved, cudaMemcpyDeviceToDevice, stream_);
    }
    if (restore) {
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

// Size of the host cache payload, excluding the fixed-size snapshot header.
size_t Qwen4State::snapshot_bytes(int pos) const {
    using C = ModelConfig;
    const size_t hc = C::HC_HIDDEN_SIZE * sizeof(__nv_bfloat16);
    const size_t recurrent = size_t(num_linear) * (C::LIN_QKV_DIM * 3 * sizeof(__nv_bfloat16)
        + C::LIN_V_HEADS * 128 * 128 * sizeof(float)) + hc * (C::PLE_CONV_STATE_LEN + 1);
    const size_t blocks = (pos + C::IDX_COMPRESS_RATIO - 1) / C::IDX_COMPRESS_RATIO;
    const size_t index = (blocks + C::IDX_COMPRESS_RATIO) * C::IDX_HEAD_DIM * sizeof(__nv_bfloat16)
                       + C::IDX_COMPRESS_RATIO * sizeof(int3);
    const size_t kv = (kv_layer_bytes_k + kv_layer_bytes_v + 2 * kv_layer_scale_elems * sizeof(uint16_t))
                    / max_seq * pos;
    return recurrent + (num_full + int(has_mtp)) * (index + kv);
}

bool Qwen4Model::capture_state_snapshot(Qwen4StateSnapshot& out) const {
    if (!w_ || state_.cur_pos <= 0 || state_.cur_pos > state_.max_seq) return false;
    const int pos = state_.cur_pos;
    const int n_lin = state_.num_linear;
    const int total_full = state_.num_full + (state_.has_mtp ? 1 : 0);
    const int n_blocks = (pos + ModelConfig::IDX_COMPRESS_RATIO - 1) / ModelConfig::IDX_COMPRESS_RATIO;

    out.cur_pos = pos;
    out.rope_delta = rope_delta_;
    out.num_linear = n_lin;
    out.total_full = total_full;
    out.kv_mode = state_.kv_mode;
    out.draft_rings.resize(dflash2_ ? dflash2_->ring_bytes() : 0);
    if (dflash2_) dflash2_->snapshot_rings(out.draft_rings.data(), cudaMemcpyDeviceToHost, stream_);

    if (n_lin > 0) {
        size_t conv_b = static_cast<size_t>(n_lin) * ModelConfig::LIN_QKV_DIM * 3 * sizeof(__nv_bfloat16);
        size_t ssm_b = static_cast<size_t>(n_lin) * ModelConfig::LIN_V_HEADS * 128 * 128 * sizeof(float);
        out.gdn_conv.resize(conv_b);
        out.gdn_ssm.resize(ssm_b);
        cudaMemcpyAsync(out.gdn_conv.data(), state_.gdn_conv_state, conv_b, cudaMemcpyDeviceToHost, stream_);
        cudaMemcpyAsync(out.gdn_ssm.data(), state_.gdn_ssm_state, ssm_b, cudaMemcpyDeviceToHost, stream_);
    } else {
        out.gdn_conv.clear();
        out.gdn_ssm.clear();
    }

    cudaMemcpyAsync(out.ple_ctx_host, state_.ple_ctx_ids, 2 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
    size_t ple_b = static_cast<size_t>(ModelConfig::HC_HIDDEN_SIZE) * ModelConfig::PLE_CONV_STATE_LEN * sizeof(__nv_bfloat16);
    out.ple_conv.resize(ple_b);
    cudaMemcpyAsync(out.ple_conv.data(), state_.ple_conv_state, ple_b, cudaMemcpyDeviceToHost, stream_);

    if (total_full > 0) {
        const size_t tok_k_b = state_.kv_layer_bytes_k / static_cast<size_t>(state_.max_seq);
        const size_t tok_v_b = state_.kv_layer_bytes_v / static_cast<size_t>(state_.max_seq);
        const size_t row_k_b = static_cast<size_t>(pos) * tok_k_b;
        const size_t row_v_b = static_cast<size_t>(pos) * tok_v_b;
        out.k_cache.resize(static_cast<size_t>(total_full) * row_k_b);
        out.v_cache.resize(static_cast<size_t>(total_full) * row_v_b);
        cudaMemcpy2DAsync(out.k_cache.data(), row_k_b,
                          state_.k_cache, state_.kv_layer_bytes_k,
                          row_k_b, static_cast<size_t>(total_full),
                          cudaMemcpyDeviceToHost, stream_);
        cudaMemcpy2DAsync(out.v_cache.data(), row_v_b,
                          state_.v_cache, state_.kv_layer_bytes_v,
                          row_v_b, static_cast<size_t>(total_full),
                          cudaMemcpyDeviceToHost, stream_);
        if (state_.kv_layer_scale_elems > 0) {
            const size_t sc_pitch = state_.kv_layer_scale_elems * sizeof(uint16_t);
            const size_t sc_row = static_cast<size_t>(pos) * ModelConfig::ATTN_KV_HEADS * sizeof(uint16_t);
            out.k_scale.resize(static_cast<size_t>(total_full) * sc_row);
            out.v_scale.resize(static_cast<size_t>(total_full) * sc_row);
            cudaMemcpy2DAsync(out.k_scale.data(), sc_row,
                              state_.k_scale, sc_pitch,
                              sc_row, static_cast<size_t>(total_full),
                              cudaMemcpyDeviceToHost, stream_);
            cudaMemcpy2DAsync(out.v_scale.data(), sc_row,
                              state_.v_scale, sc_pitch,
                              sc_row, static_cast<size_t>(total_full),
                              cudaMemcpyDeviceToHost, stream_);
        } else {
            out.k_scale.clear();
            out.v_scale.clear();
        }

        const size_t idx_pitch = static_cast<size_t>(state_.max_blocks) * ModelConfig::IDX_HEAD_DIM * sizeof(__nv_bfloat16);
        const size_t idx_row = static_cast<size_t>(n_blocks) * ModelConfig::IDX_HEAD_DIM * sizeof(__nv_bfloat16);
        out.idx_compressed_k.resize(static_cast<size_t>(total_full) * idx_row);
        if (idx_row > 0) {
            cudaMemcpy2DAsync(out.idx_compressed_k.data(), idx_row,
                              state_.idx_compressed_k, idx_pitch,
                              idx_row, static_cast<size_t>(total_full),
                              cudaMemcpyDeviceToHost, stream_);
        }
        size_t tk_b = static_cast<size_t>(total_full) * ModelConfig::IDX_COMPRESS_RATIO * ModelConfig::IDX_HEAD_DIM * sizeof(__nv_bfloat16);
        size_t tp_b = static_cast<size_t>(total_full) * ModelConfig::IDX_COMPRESS_RATIO * sizeof(int3);
        out.idx_tail_k.resize(tk_b);
        out.idx_tail_pos.resize(tp_b);
        cudaMemcpyAsync(out.idx_tail_k.data(), state_.idx_tail_k, tk_b, cudaMemcpyDeviceToHost, stream_);
        cudaMemcpyAsync(out.idx_tail_pos.data(), state_.idx_tail_pos, tp_b, cudaMemcpyDeviceToHost, stream_);
    } else {
        out.k_cache.clear();
        out.v_cache.clear();
        out.k_scale.clear();
        out.v_scale.clear();
        out.idx_compressed_k.clear();
        out.idx_tail_k.clear();
        out.idx_tail_pos.clear();
    }

    size_t hc_b = static_cast<size_t>(ModelConfig::HC_HIDDEN_SIZE) * sizeof(__nv_bfloat16);
    out.last_hc_hidden.resize(hc_b);
    cudaMemcpyAsync(out.last_hc_hidden.data(), state_.last_hc_hidden, hc_b, cudaMemcpyDeviceToHost, stream_);
    return cudaStreamSynchronize(stream_) == cudaSuccess;
}

bool Qwen4Model::restore_state_snapshot(const Qwen4StateSnapshot& snap) {
    prompt_.ids.clear();
    chunk_.ids.clear();
    const int total_full = state_.num_full + (state_.has_mtp ? 1 : 0);
    if (!w_ || snap.cur_pos <= 0 || snap.cur_pos > state_.max_seq ||
        snap.num_linear != state_.num_linear || snap.total_full != total_full ||
        snap.kv_mode != state_.kv_mode ||
        snap.draft_rings.size() != (dflash2_ ? dflash2_->ring_bytes() : 0)) {
        return false;
    }
    const int pos = snap.cur_pos;
    const int n_blocks = (pos + ModelConfig::IDX_COMPRESS_RATIO - 1) / ModelConfig::IDX_COMPRESS_RATIO;

    if (state_.num_linear > 0) {
        cudaMemcpyAsync(state_.gdn_conv_state, snap.gdn_conv.data(), snap.gdn_conv.size(), cudaMemcpyHostToDevice, stream_);
        cudaMemcpyAsync(state_.gdn_ssm_state, snap.gdn_ssm.data(), snap.gdn_ssm.size(), cudaMemcpyHostToDevice, stream_);
    }
    cudaMemcpyAsync(state_.ple_ctx_ids, snap.ple_ctx_host, 2 * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(state_.ple_conv_state, snap.ple_conv.data(), snap.ple_conv.size(), cudaMemcpyHostToDevice, stream_);

    if (total_full > 0) {
        const size_t tok_k_b = state_.kv_layer_bytes_k / static_cast<size_t>(state_.max_seq);
        const size_t tok_v_b = state_.kv_layer_bytes_v / static_cast<size_t>(state_.max_seq);
        const size_t row_k_b = static_cast<size_t>(pos) * tok_k_b;
        const size_t row_v_b = static_cast<size_t>(pos) * tok_v_b;
        cudaMemcpy2DAsync(state_.k_cache, state_.kv_layer_bytes_k,
                          snap.k_cache.data(), row_k_b,
                          row_k_b, static_cast<size_t>(total_full),
                          cudaMemcpyHostToDevice, stream_);
        cudaMemcpy2DAsync(state_.v_cache, state_.kv_layer_bytes_v,
                          snap.v_cache.data(), row_v_b,
                          row_v_b, static_cast<size_t>(total_full),
                          cudaMemcpyHostToDevice, stream_);
        if (state_.kv_layer_scale_elems > 0) {
            const size_t sc_pitch = state_.kv_layer_scale_elems * sizeof(uint16_t);
            const size_t sc_row = static_cast<size_t>(pos) * ModelConfig::ATTN_KV_HEADS * sizeof(uint16_t);
            cudaMemcpy2DAsync(state_.k_scale, sc_pitch,
                              snap.k_scale.data(), sc_row,
                              sc_row, static_cast<size_t>(total_full),
                              cudaMemcpyHostToDevice, stream_);
            cudaMemcpy2DAsync(state_.v_scale, sc_pitch,
                              snap.v_scale.data(), sc_row,
                              sc_row, static_cast<size_t>(total_full),
                              cudaMemcpyHostToDevice, stream_);
        }
        const size_t idx_pitch = static_cast<size_t>(state_.max_blocks) * ModelConfig::IDX_HEAD_DIM * sizeof(__nv_bfloat16);
        const size_t idx_row = static_cast<size_t>(n_blocks) * ModelConfig::IDX_HEAD_DIM * sizeof(__nv_bfloat16);
        if (idx_row > 0) {
            cudaMemcpy2DAsync(state_.idx_compressed_k, idx_pitch,
                              snap.idx_compressed_k.data(), idx_row,
                              idx_row, static_cast<size_t>(total_full),
                              cudaMemcpyHostToDevice, stream_);
        }
        cudaMemcpyAsync(state_.idx_tail_k, snap.idx_tail_k.data(), snap.idx_tail_k.size(), cudaMemcpyHostToDevice, stream_);
        cudaMemcpyAsync(state_.idx_tail_pos, snap.idx_tail_pos.data(), snap.idx_tail_pos.size(), cudaMemcpyHostToDevice, stream_);
    }

    cudaMemcpyAsync(state_.last_hc_hidden, snap.last_hc_hidden.data(), snap.last_hc_hidden.size(), cudaMemcpyHostToDevice, stream_);
    rope_delta_ = snap.rope_delta;
    int32_t dval = rope_delta_;
    cudaMemcpyAsync(d_rope_delta_, &dval, sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    ple_ctx_host_[0] = snap.ple_ctx_host[0];
    ple_ctx_host_[1] = snap.ple_ctx_host[1];
    state_.cur_pos = pos;
    if (dflash2_) dflash2_->restore_rings(snap.draft_rings.data(), cudaMemcpyHostToDevice, stream_);
    return cudaStreamSynchronize(stream_) == cudaSuccess;
}
void Qwen4Model::run_layer(const LayerWeights& lw, int layer_idx, int lin_idx, int full_idx,
                           int T, int pos_start, bool capture_verify, const int3* d_pos_3d,
                           const int32_t* d_pos_start, bool collect_taps) {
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
        launch_gdn_in_proj_fused(
            d_x_in_,
            lw.lin.in_proj_qkv.packed, lw.lin.in_proj_qkv.scale, d_gdn_qkv_, ModelConfig::LIN_QKV_DIM,
            lw.lin.in_proj_z.packed, lw.lin.in_proj_z.scale, d_gdn_z_, ModelConfig::LIN_VAL_DIM,
            lw.lin.in_proj_a, d_gdn_a_, ModelConfig::LIN_V_HEADS,
            lw.lin.in_proj_b, d_gdn_b_, ModelConfig::LIN_V_HEADS,
            T, ModelConfig::HIDDEN_SIZE, stream_, single ? conv_st : nullptr,
            single ? lw.lin.conv1d_w : nullptr, match_dec, lw.attention_w8);
        if (single) {
            launch_gated_deltanet_recurrent_m1_norm(
                d_gdn_qkv_, d_gdn_z_, d_gdn_a_, d_gdn_b_, lw.lin.A_log, lw.lin.dt_bias, lw.lin.norm_w,
                ssm_st, d_gdn_norm_, gdn_completion_,
                ModelConfig::LIN_K_HEADS, ModelConfig::LIN_V_HEADS, ModelConfig::LIN_HEAD_DIM,
                ModelConfig::RMS_EPS, stream_);
        } else {
            __nv_bfloat16* raw_in = capture_verify ? (d_gdn_conv_raw_ + static_cast<size_t>(lin_idx) * MAX_MTP_VERIFY * ModelConfig::LIN_QKV_DIM) : nullptr;
            float* c_decay = capture_verify ? (d_gdn_c_decay_ + static_cast<size_t>(lin_idx) * MAX_MTP_VERIFY * ModelConfig::LIN_V_HEADS) : nullptr;
            float* c_knorm = capture_verify ? (d_gdn_c_knorm_ + static_cast<size_t>(lin_idx) * MAX_MTP_VERIFY * ModelConfig::LIN_K_HEADS * 128) : nullptr;
            float* c_delta = capture_verify ? (d_gdn_c_delta_ + static_cast<size_t>(lin_idx) * MAX_MTP_VERIFY * ModelConfig::LIN_V_HEADS * 128) : nullptr;

            launch_causal_conv1d_silu(d_gdn_qkv_, conv_st, lw.lin.conv1d_w, T, ModelConfig::LIN_QKV_DIM, raw_in, stream_);
            if (!capture_verify && T >= 32) {
                size_t ws_total_bytes = workspace_floats_ * sizeof(float);
                size_t ws_used_bytes = static_cast<size_t>(reinterpret_cast<const char*>(d_gdn_norm_) -
                                                           reinterpret_cast<const char*>(d_moe_accum_));
                size_t ws_avail_bytes = (ws_total_bytes > ws_used_bytes) ? (ws_total_bytes - ws_used_bytes) : 0;
                launch_gated_deltanet_chunkwise(
                    d_gdn_qkv_, d_gdn_a_, d_gdn_b_, lw.lin.A_log, lw.lin.dt_bias, ssm_st, d_gdn_core_,
                    T, ModelConfig::LIN_QKV_DIM, d_gdn_norm_, ws_avail_bytes, stream_);
            } else {
                launch_gated_deltanet_recurrent(
                    d_gdn_qkv_, d_gdn_a_, d_gdn_b_, lw.lin.A_log, lw.lin.dt_bias, ssm_st, d_gdn_core_,
                    T, ModelConfig::LIN_K_HEADS, ModelConfig::LIN_V_HEADS, ModelConfig::LIN_HEAD_DIM,
                    c_decay, c_knorm, c_delta, stream_);
            }
            launch_rmsnorm_gated_sigmoid(
                d_gdn_core_, d_gdn_z_, lw.lin.norm_w, d_gdn_norm_,
                T, ModelConfig::LIN_V_HEADS, ModelConfig::LIN_HEAD_DIM, ModelConfig::RMS_EPS, stream_);
        }
        if (lw.attention_w8) project8(lw.lin.out_proj, d_gdn_norm_, d_blk_out_);
        else launch_w4a16_linear(d_gdn_norm_, lw.lin.out_proj.packed, lw.lin.out_proj.scale,
                            d_blk_out_, T, ModelConfig::HIDDEN_SIZE, ModelConfig::LIN_VAL_DIM, stream_, match_dec);
    } else {
        launch_qsa_qkv_idx_fused(
            d_x_in_,
            lw.full.q_proj.packed, lw.full.q_proj.scale, d_q_gate_, ModelConfig::ATTN_Q_GATE_DIM,
            lw.full.k_proj.packed, lw.full.k_proj.scale, d_k_in_, ModelConfig::ATTN_KV_DIM,
            lw.full.v_proj.packed, lw.full.v_proj.scale, d_v_in_, ModelConfig::ATTN_KV_DIM,
            lw.full.indexer.index_qk_proj.packed, lw.full.indexer.index_qk_proj.scale, d_idx_qk_, ModelConfig::IDX_QK_DIM,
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
        __nv_bfloat16* idx_ck = state_.idx_compressed_k + static_cast<size_t>(full_idx) * state_.max_blocks * ModelConfig::IDX_HEAD_DIM;
        __nv_bfloat16* idx_tk = state_.idx_tail_k + static_cast<size_t>(full_idx) * ModelConfig::IDX_COMPRESS_RATIO * ModelConfig::IDX_HEAD_DIM;
        int3* idx_tp = state_.idx_tail_pos + static_cast<size_t>(full_idx) * ModelConfig::IDX_COMPRESS_RATIO;

        if (capture_verify && full_idx < state_.num_full) {
            cudaMemcpyAsync(d_idx_qk_raw_ + static_cast<size_t>(full_idx) * MAX_MTP_VERIFY * ModelConfig::IDX_QK_DIM,
                            d_idx_qk_, static_cast<size_t>(T) * ModelConfig::IDX_QK_DIM * 2, cudaMemcpyDeviceToDevice, stream_);
        }
        launch_qsa_indexer_qk_and_compress(
            d_idx_qk_, lw.full.indexer.q_layernorm, lw.full.indexer.k_layernorm,
            d_pos_start, pos_start, T, d_idx_q_, idx_ck, idx_tk, idx_tp,
            ModelConfig::ROPE_THETA, ModelConfig::RMS_EPS, true, stream_, d_pos_3d, delta_ptr);
        select_qsa(idx_ck, d_pos_start, pos_start, T);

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
        launch_moe_routed_and_shared_w4a16_m1(
            d_x_in_, d_moe_ids_, d_moe_wts_,
            lw.moe.experts_gate_up_packed, lw.moe.experts_gate_up_scale,
            lw.moe.experts_down_packed, lw.moe.experts_down_scale,
            lw.moe.shared_gate_proj.packed, lw.moe.shared_gate_proj.scale,
            lw.moe.shared_up_proj.packed, lw.moe.shared_up_proj.scale,
            lw.moe.shared_down_proj.packed, lw.moe.shared_down_proj.scale,
            lw.moe.shared_expert_gate,
            d_moe_interm_, d_sh_act_, d_sh_gate_scalar_, d_blk_out_,
            ModelConfig::HIDDEN_SIZE, ModelConfig::MOE_INTERM_SIZE, ModelConfig::TOP_K, stream_, T, lw.shared_w8);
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

void Qwen4Model::enqueue_decode_m1_body() {
    launch_embed_lookup_w8(d_tok_ids_, 1, w_->embed_tokens.packed, w_->embed_tokens.scale,
                           d_embed_, ModelConfig::HIDDEN_SIZE, stream_);
    launch_hc_expand(d_embed_, d_H_, 1, ModelConfig::HC_COUNT, ModelConfig::HIDDEN_SIZE, stream_);
    int lin_idx = 0, full_idx = 0;
    for (int l = 0; l < w_->num_layers; ++l) {
        run_layer(w_->layers[l], l, lin_idx, full_idx, 1, 0, false, nullptr, d_cur_pos_);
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
    if (buf.total_cand > GpuSampleCandBuf::MAX_CAND || buf.cand_count < k) {
        std::vector<uint16_t> tmp(V);
        cudaMemcpyAsync(tmp.data(), d_logits_ + size_t(row) * V, static_cast<size_t>(V) * 2, cudaMemcpyDeviceToHost, stream_);
        cudaStreamSynchronize(stream_);
        std::vector<float> logits(V);
        for (int i = 0; i < V; ++i) logits[i] = __bfloat162float(__ushort_as_bfloat16(tmp[i]));
        return sample_logits_cpu(logits, p, gen_history, rng_state);
    }

    const int n = buf.cand_count;
    if (p.temperature <= 1e-5f) {
        int best_id = buf.ids[0];
        float best_v = buf.vals[0];
        for (int i = 1; i < n; ++i) {
            float v = buf.vals[i];
            int id = buf.ids[i];
            if (v > best_v || (v == best_v && id < best_id)) {
                best_v = v;
                best_id = id;
            }
        }
        return best_id;
    }

    int ord[GpuSampleCandBuf::MAX_CAND];
    for (int i = 0; i < n; ++i) ord[i] = i;
    auto cmp = [&](int a, int b) {
        float va = buf.vals[a], vb = buf.vals[b];
        if (va != vb) return va > vb;
        return buf.ids[a] < buf.ids[b];
    };
    if (k < n) {
        std::nth_element(ord, ord + k, ord + n, cmp);
    }
    std::sort(ord, ord + k, cmp);

    float inv_t = 1.0f / p.temperature;
    float max_l = buf.vals[ord[0]] * inv_t;
    float probs[256];
    float sum_p = 0.0f;
    for (int i = 0; i < k; ++i) {
        probs[i] = std::exp(buf.vals[ord[i]] * inv_t - max_l);
        sum_p += probs[i];
    }
    float inv_sum = (sum_p > 0.0f) ? (1.0f / sum_p) : 1.0f;
    for (int i = 0; i < k; ++i) probs[i] *= inv_sum;

    int keep = k;
    if (p.min_p > 0.0f && p.min_p < 1.0f && keep > 1) {
        float thresh = p.min_p * probs[0];
        int mp_keep = 1;
        while (mp_keep < keep && probs[mp_keep] >= thresh) ++mp_keep;
        keep = mp_keep;
    }
    if (p.top_p > 0.0f && p.top_p < 1.0f) {
        float cum = 0.0f;
        for (int i = 0; i < keep; ++i) {
            cum += probs[i];
            if (cum >= p.top_p) { keep = i + 1; break; }
        }
    }
    float keep_sum = 0.0f;
    for (int i = 0; i < keep; ++i) keep_sum += probs[i];

    if (rng_state == 0) rng_state = 0x9E3779B97F4A7C15ULL;
    rng_state ^= rng_state >> 12;
    rng_state ^= rng_state << 25;
    rng_state ^= rng_state >> 27;
    double u = static_cast<double>((rng_state * 0x2545F4914F6CDD1DULL) >> 11) * (1.0 / 9007199254740992.0);
    float target = static_cast<float>(u) * keep_sum;

    float acc = 0.0f;
    for (int i = 0; i < keep; ++i) {
        acc += probs[i];
        if (acc >= target) return buf.ids[ord[i]];
    }
    return buf.ids[ord[keep - 1]];
}

int32_t Qwen4Model::sample_last_logits_gpu(
    const SamplingParams& p, const std::vector<int32_t>& gen_history, uint64_t& rng_state) {
    const int V = w_->vocab_size;
    if (!ensure_paged_blocks(state_.cur_pos + 1)) return -1;
    const bool use_pen = !gen_history.empty() &&
        ((p.repetition_penalty != 1.0f && p.repetition_penalty > 0.0f) || p.presence_penalty != 0.0f);
    const int k = (p.temperature <= 1e-5f)
        ? 1
        : ((p.top_k > 0 && p.top_k < V) ? p.top_k : std::min(V, 256));
    if (k > 256) {
        std::vector<uint16_t> tmp(V);
        cudaMemcpyAsync(tmp.data(), d_logits_, static_cast<size_t>(V) * 2, cudaMemcpyDeviceToHost, stream_);
        cudaStreamSynchronize(stream_);
        std::vector<float> logits(V);
        for (int i = 0; i < V; ++i) logits[i] = __bfloat162float(__ushort_as_bfloat16(tmp[i]));
        return sample_logits_cpu(logits, p, gen_history, rng_state);
    }

    launch_sample_candidates_bf16(
        d_logits_, use_pen ? d_seen_mask_ : nullptr, V, k,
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
    const int k = (sp.temperature <= 1e-5f)
        ? 1
        : ((sp.top_k > 0 && sp.top_k < V) ? sp.top_k : std::min(V, 256));
    if (k > 256) {
        forward_tokens(&token, 1, nullptr);
        return sample_last_logits_gpu(sp, gen_history, rng_state);
    }

    if (!ensure_paged_blocks(state_.cur_pos + 1)) return -1;
    const bool use_pen = !gen_history.empty() &&
        ((sp.repetition_penalty != 1.0f && sp.repetition_penalty > 0.0f) || sp.presence_penalty != 0.0f);
    GpuSampleParams gsp{k, use_pen ? 1 : 0, sp.repetition_penalty, sp.presence_penalty};
    cudaMemcpyAsync(d_tok_ids_, &token, sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    int32_t cur_pos_val = state_.cur_pos;
    cudaMemcpyAsync(d_cur_pos_, &cur_pos_val, sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(d_sample_params_, &gsp, sizeof(GpuSampleParams), cudaMemcpyHostToDevice, stream_);

    if (!decode_sample_graph_exec_) {
        cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal);
        enqueue_decode_m1_body();
        launch_sample_candidates_bf16_dyn(
            d_logits_, d_seen_mask_, V, d_sample_params_,
            d_sample_hist_, d_sample_meta_, d_sample_buf_, stream_);
        cudaMemcpyAsync(h_sample_buf_, d_sample_buf_, sizeof(GpuSampleCandBuf),
                        cudaMemcpyDeviceToHost, stream_);
        cudaStreamEndCapture(stream_, &decode_sample_graph_);
        cudaGraphInstantiate(&decode_sample_graph_exec_, decode_sample_graph_, nullptr, nullptr, 0);
    }

    cudaGraphLaunch(decode_sample_graph_exec_, stream_);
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

        if (!decode_graph_exec_) {
            cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal);
            enqueue_decode_m1_body();
            launch_argmax_bf16(d_logits_, w_->vocab_size, d_argmax_, stream_);
            cudaStreamEndCapture(stream_, &decode_graph_);
            cudaGraphInstantiate(&decode_graph_exec_, decode_graph_, nullptr, nullptr, 0);
        }

        cudaGraphLaunch(decode_graph_exec_, stream_);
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

    // Ensure paged blocks & stream sync + upload dynamic tokens and per-slot positions BEFORE graph launch.
    for (int b = 0; b < B; ++b) {
        if (!slots[b]->ensure_paged_blocks(slots[b]->state_.cur_pos + 1)) return false;
        if (b > 0 && slots[b]->stream_ != s) {
            cudaStreamSynchronize(slots[b]->stream_);
        }
        int32_t pos_val = slots[b]->state_.cur_pos;
        cudaMemcpyAsync(slots[b]->d_cur_pos_, &pos_val, sizeof(int32_t), cudaMemcpyHostToDevice, s);
    }
    cudaMemcpyAsync(h.d_tok_ids_, tokens, static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyHostToDevice, s);

    // Look up or capture a CUDA Graph for this exact worker tuple (eliminates ~900 kernel launches/step).
    BatchGraphEntry* entry = nullptr;
    for (auto& bg : h.batch_graphs_) {
        if (bg.B == B) {
            bool same = true;
            for (int b = 0; b < B; ++b) {
                if (bg.slots[b] != slots[b]) { same = false; break; }
            }
            if (same) { entry = &bg; break; }
        }
    }

    if (!entry) {
        if (h.batch_graphs_.size() >= 16) {
            if (h.batch_graphs_.front().exec) cudaGraphExecDestroy(h.batch_graphs_.front().exec);
            if (h.batch_graphs_.front().graph) cudaGraphDestroy(h.batch_graphs_.front().graph);
            h.batch_graphs_.erase(h.batch_graphs_.begin());
        }
        BatchGraphEntry bg{};
        bg.B = B;
        for (int b = 0; b < B; ++b) bg.slots[b] = slots[b];

        cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed);

        // 0. Embed all B tokens and expand to 4-stream HC state in one batched pass.
        launch_embed_lookup_w8(h.d_tok_ids_, B, w.embed_tokens.packed, w.embed_tokens.scale,
                               h.d_embed_, M::HIDDEN_SIZE, s);
        launch_hc_expand(h.d_embed_, h.d_H_, B, M::HC_COUNT, M::HIDDEN_SIZE, s);

        auto project8 = [&](const QuantLinear& q, const __nv_bfloat16* x, __nv_bfloat16* y) {
            launch_w8a16_linear(x, q.packed, q.scale, y, B, q.N, q.K, s, false);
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
                                    h.d_ple_k_, B, M::HC_HIDDEN_SIZE, M::PLE_EMBED_DIM, s, false);
                launch_w8a16_linear(h.d_ple_emb_, lw.ple.value_proj.packed, lw.ple.value_proj.scale,
                                    h.d_ple_v_, B, M::HIDDEN_SIZE, M::PLE_EMBED_DIM, s, false);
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

            // 3. Linear Attention (GDN) or Full Sparse Attention (QSA)
            if (!lw.is_full) {
                launch_gdn_in_proj_fused(
                    h.d_x_in_,
                    lw.lin.in_proj_qkv.packed, lw.lin.in_proj_qkv.scale, h.d_gdn_qkv_, M::LIN_QKV_DIM,
                    lw.lin.in_proj_z.packed, lw.lin.in_proj_z.scale, h.d_gdn_z_, M::LIN_VAL_DIM,
                    lw.lin.in_proj_a, h.d_gdn_a_, M::LIN_V_HEADS,
                    lw.lin.in_proj_b, h.d_gdn_b_, M::LIN_V_HEADS,
                    B, M::HIDDEN_SIZE, s, nullptr, nullptr, false, lw.attention_w8);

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
                        ssm_st, norm_b, h.gdn_completion_,
                        M::LIN_K_HEADS, M::LIN_V_HEADS, M::LIN_HEAD_DIM, M::RMS_EPS, s);
                }

                if (lw.attention_w8) project8(lw.lin.out_proj, h.d_gdn_norm_, h.d_blk_out_);
                else launch_w4a16_linear(h.d_gdn_norm_, lw.lin.out_proj.packed, lw.lin.out_proj.scale,
                                         h.d_blk_out_, B, M::HIDDEN_SIZE, M::LIN_VAL_DIM, s, false);
                ++lin_idx;
            } else {
                launch_qsa_qkv_idx_fused(
                    h.d_x_in_,
                    lw.full.q_proj.packed, lw.full.q_proj.scale, h.d_q_gate_, M::ATTN_Q_GATE_DIM,
                    lw.full.k_proj.packed, lw.full.k_proj.scale, h.d_k_in_, M::ATTN_KV_DIM,
                    lw.full.v_proj.packed, lw.full.v_proj.scale, h.d_v_in_, M::ATTN_KV_DIM,
                    lw.full.indexer.index_qk_proj.packed, lw.full.indexer.index_qk_proj.scale, h.d_idx_qk_, M::IDX_QK_DIM,
                    B, M::HIDDEN_SIZE, s, false, lw.attention_w8);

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

                    __nv_bfloat16* idx_ck = st.idx_compressed_k + static_cast<size_t>(full_idx) * st.max_blocks * M::IDX_HEAD_DIM;
                    __nv_bfloat16* idx_tk = st.idx_tail_k + static_cast<size_t>(full_idx) * M::IDX_COMPRESS_RATIO * M::IDX_HEAD_DIM;
                    int3* idx_tp = st.idx_tail_pos + static_cast<size_t>(full_idx) * M::IDX_COMPRESS_RATIO;
                    launch_qsa_indexer_qk_and_compress(
                        iq_b, lw.full.indexer.q_layernorm, lw.full.indexer.k_layernorm,
                        d_pos_b, 0, 1, idxq_b, idx_ck, idx_tk, idx_tp,
                        M::ROPE_THETA, M::RMS_EPS, true, s, nullptr, delta_ptr);
                }

                for (int b = 0; b < B; ++b) {
                    Qwen4State& st = slots[b]->state_;
                    __nv_bfloat16* idx_ck = st.idx_compressed_k + static_cast<size_t>(full_idx) * st.max_blocks * M::IDX_HEAD_DIM;
                    launch_qsa_indexer_score_topk(
                        h.d_idx_q_ + static_cast<size_t>(b) * M::IDX_Q_HEADS * M::IDX_HEAD_DIM,
                        idx_ck, slots[b]->d_cur_pos_, 0, 1, M::IDX_BUDGET_BLOCKS, h.d_moe_accum_,
                        h.d_idx_sel_ + static_cast<size_t>(b) * M::IDX_MAX_SELECTED,
                        h.d_idx_nsel_ + b, st.max_blocks, s, h.radix_qsa_, h.workspace_floats_);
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
                                         h.d_blk_out_, B, M::HIDDEN_SIZE, M::ATTN_Q_DIM, s, false);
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

            // 6. Sparse MoE (batched B: shared expert weights read ONCE for all B sequences!)
            launch_moe_router_topk8(h.d_x_in_, lw.moe.gate_w, h.d_moe_ids_, h.d_moe_wts_,
                                    B, M::HIDDEN_SIZE, lw.moe.num_experts, M::TOP_K, s,
                                    h.d_router_logits_, h.d_router_done_, false);
            launch_moe_experts_w4a16(
                h.d_x_in_, h.d_moe_ids_, h.d_moe_wts_,
                lw.moe.experts_gate_up_packed, lw.moe.experts_gate_up_scale,
                lw.moe.experts_down_packed, lw.moe.experts_down_scale,
                h.d_moe_interm_, h.d_blk_out_, B, M::HIDDEN_SIZE, M::MOE_INTERM_SIZE, M::TOP_K, s,
                lw.moe.num_experts, h.d_moe_exp_offsets_, h.d_moe_sorted_tk_, h.d_moe_accum_, h.tensor_prefill_);
            if (lw.shared_w8) {
                project8(lw.moe.shared_gate_proj, h.d_x_in_, h.d_sh_gu_);
                launch_swiglu_split(h.d_sh_gu_, h.d_sh_act_, B, M::SHARED_INTERM_SIZE, s);
                project8(lw.moe.shared_down_proj, h.d_sh_act_, h.d_sh_out_);
                launch_moe_shared_gate_add(h.d_blk_out_, h.d_sh_out_, h.d_x_in_, lw.moe.shared_expert_gate, B, M::HIDDEN_SIZE, s);
            } else {
                launch_moe_shared_gate_up_swiglu_w4a16(
                    h.d_x_in_, lw.moe.shared_gate_proj.packed, lw.moe.shared_gate_proj.scale,
                    lw.moe.shared_up_proj.packed, lw.moe.shared_up_proj.scale,
                    h.d_sh_gu_, h.d_sh_act_, B, M::HIDDEN_SIZE, M::SHARED_INTERM_SIZE, s,
                    lw.moe.shared_expert_gate, h.d_sh_gate_scalar_);
                launch_moe_shared_down_gate_add_w4a16(
                    h.d_blk_out_, h.d_sh_act_, lw.moe.shared_down_proj.packed, lw.moe.shared_down_proj.scale,
                    h.d_sh_gate_scalar_, B, M::HIDDEN_SIZE, M::SHARED_INTERM_SIZE, s);
            }

            // 7. MoE inject into 4-stream H (fused with next layer's attn HC norm when possible)
            if (layer_idx + 1 < static_cast<int>(w.layers.size()) && !w.layers[layer_idx + 1].ple.present) {
                launch_hc_inject_and_gemma_rmsnorm(
                    h.d_H_, h.d_blk_out_, h.d_inject_w_, w.layers[layer_idx + 1].attn_hc.hc_norm, h.d_H_norm_,
                    B, M::HC_COUNT, M::HIDDEN_SIZE, M::RMS_EPS, s);
            } else {
                launch_hc_inject_add(h.d_H_, h.d_blk_out_, h.d_inject_w_, B, M::HC_COUNT, M::HIDDEN_SIZE, s);
            }
        }

        // 8. Final HC mixer + LM head (reads 508 MB LM head ONCE for all B sequences!)
        launch_grouped_gemma_rmsnorm(h.d_H_, w.hc_mixer.hc_norm, h.d_H_norm_, B, M::HC_COUNT, M::HIDDEN_SIZE, M::RMS_EPS, s);
        launch_hc_mix_and_inject_w8(
            h.d_H_norm_, w.hc_mixer.down.packed, w.hc_mixer.down.scale, w.hc_mixer.up.packed, w.hc_mixer.up.scale,
            nullptr, h.d_hc_mid_, h.d_hc_up_, h.d_x_in_, nullptr,
            B, M::HC_COUNT, M::HIDDEN_SIZE, M::HC_LOWRANK, s);
        launch_w8a16_linear(h.d_x_in_, w.lm_head.packed, w.lm_head.scale, h.d_logits_, B, w.vocab_size, M::HIDDEN_SIZE, s, false);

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

        cudaStreamEndCapture(s, &bg.graph);
        cudaGraphInstantiate(&bg.exec, bg.graph, nullptr, nullptr, 0);
        h.batch_graphs_.push_back(bg);
        entry = &h.batch_graphs_.back();
    }

    cudaGraphLaunch(entry->exec, s);

    int32_t greedy_host[MAX_MTP_VERIFY] = {};
    cudaMemcpyAsync(greedy_host, h.d_argmax_batch_, static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyDeviceToHost, s);
    if (cudaStreamSynchronize(s) != cudaSuccess) return false;

    for (int b = 0; b < B; ++b) {
        Qwen4Model* m = slots[b];
        m->state_.cur_pos += 1;
        m->ple_ctx_host_[0] = m->ple_ctx_host_[1];
        m->ple_ctx_host_[1] = tokens[b];
        if (sp && sp[b] && gen_history && gen_history[b] && rng_states && rng_states[b]) {
            out_next_tokens[b] = m->sample_last_logits_gpu(*sp[b], *gen_history[b], *rng_states[b]);
        } else {
            out_next_tokens[b] = greedy_host[b];
        }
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
                      chunk_pos3d, nullptr, taps);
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
    if (!w_->mtp.loaded) return -1;
    cudaMemcpyAsync(d_tok_ids_, &next_token_id, sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    launch_embed_lookup_w8(d_tok_ids_, 1, w_->embed_tokens.packed, w_->embed_tokens.scale,
                           d_embed_, ModelConfig::HIDDEN_SIZE, stream_);

    // Fuse embed + 4-stream HC hidden state into d_H_
    launch_mtp_hc_fuse_bf16(
        d_embed_, state_.last_hc_hidden,
        w_->mtp.pre_fc_norm_emb, w_->mtp.pre_fc_norm_hid,
        w_->mtp.fc_emb, w_->mtp.fc_hid,
        d_x_in_, d_H_norm_, d_H_,
        1, ModelConfig::HC_COUNT, ModelConfig::HIDDEN_SIZE, ModelConfig::RMS_EPS, stream_);

    // Run 1-layer MTP decoder (full attention slot = state_.num_full)
    run_layer(w_->mtp.layer, -1, 0, state_.num_full, 1, mtp_pos);

    // Save chained 4-stream HC state for multi-step MTP
    cudaMemcpyAsync(state_.last_hc_hidden, d_H_, ModelConfig::HC_HIDDEN_SIZE * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_);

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

    // MTP only proposes IDs. The same verifier handles all draft sources
    // and replaces the chained HC state with the last accepted target row.
    std::vector<int32_t> drafts;
    drafts.reserve(num_draft);
    int32_t next = cur_token;
    for (int k = 0; k < num_draft; ++k) {
        next = mtp_step(next, state_.cur_pos + k);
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

std::vector<int32_t> Qwen4Model::decode_step_dflash2_greedy(int32_t cur_token, int num_draft) {
    uint64_t dummy_rng = 0;
    return verify_draft_tokens_impl(cur_token, {}, nullptr, nullptr, dummy_rng, num_draft);
}

std::vector<int32_t> Qwen4Model::decode_step_dflash2_sampled(
    int32_t cur_token, int num_draft, const SamplingParams& sp,
    const std::vector<int32_t>& gen_history, uint64_t& rng) {
    return verify_draft_tokens_impl(cur_token, {}, &sp, &gen_history, rng, num_draft);
}

// An accepted prefix can be read directly from the device on the same
// stream, including when the proposals were generated by a CUDA graph.
static __global__ void mark_draft_seen(uint8_t* mask, const int32_t* id, int vocab) {
    if (*id >= 0 && *id < vocab) mask[*id] = 1;
}

std::vector<int32_t> Qwen4Model::verify_draft_tokens_impl(
    int32_t cur_token, const std::vector<int32_t>& drafts, const SamplingParams* sp,
    const std::vector<int32_t>* gen_history, uint64_t& rng, int dflash_depth) {
    const bool neural = dflash_depth > 0 && dflash2_;
    const int count = neural ? std::min(dflash_depth, dflash2_->max_drafts()) : int(drafts.size());
    const int T = 1 + std::min(count, MAX_MTP_VERIFY - 1);
    if (T == 1) {
        if (!sp) return {forward_tokens(&cur_token, 1)};
        return {forward_token_and_sample(cur_token, *sp, *gen_history, rng)};
    }
    const int pos_start = state_.cur_pos;
    if (!ensure_paged_blocks(pos_start + T)) return {};
    cudaMemcpyAsync(d_cur_pos_, &pos_start, sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(d_tok_ids_, &cur_token, sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    const int32_t* proposed = drafts.data();
    if (neural)
        proposed = dflash2_->enqueue_draft(cur_token, pos_start, *w_, d_logits_, T - 1, stream_, d_tok_ids_ + 1);
    else
        cudaMemcpyAsync(d_tok_ids_ + 1, proposed, (T - 1) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);

    // The verifier and drafter share a logits buffer. The stream orders the
    // last proposal read before the target head overwrites that buffer.
    if (!verify_graph_exec_[T]) {
        cudaStreamBeginCapture(stream_, cudaStreamCaptureModeRelaxed);
        cudaMemcpyAsync(d_ple_conv_bak_, state_.ple_conv_state,
                        static_cast<size_t>(ModelConfig::HC_HIDDEN_SIZE) * ModelConfig::PLE_CONV_STATE_LEN * 2,
                        cudaMemcpyDeviceToDevice, stream_);
        if (state_.num_full > 0) {
            cudaMemcpyAsync(d_idx_tk_bak_, state_.idx_tail_k,
                            static_cast<size_t>(state_.num_full) * ModelConfig::IDX_COMPRESS_RATIO * ModelConfig::IDX_HEAD_DIM * 2,
                            cudaMemcpyDeviceToDevice, stream_);
            cudaMemcpyAsync(d_idx_tp_bak_, state_.idx_tail_pos,
                            static_cast<size_t>(state_.num_full) * ModelConfig::IDX_COMPRESS_RATIO * sizeof(int3),
                            cudaMemcpyDeviceToDevice, stream_);
        }
        launch_embed_lookup_w8(d_tok_ids_, T, w_->embed_tokens.packed, w_->embed_tokens.scale,
                               d_embed_, ModelConfig::HIDDEN_SIZE, stream_);
        launch_hc_expand(d_embed_, d_H_, T, ModelConfig::HC_COUNT, ModelConfig::HIDDEN_SIZE, stream_);

        int lin_idx = 0, full_idx = 0;
        for (int l = 0; l < w_->num_layers; ++l) {
            run_layer(w_->layers[l], l, lin_idx, full_idx, T, 0, /*capture_verify=*/true, nullptr, d_cur_pos_);
            if (w_->layers[l].is_full) ++full_idx;
            else ++lin_idx;
        }

        launch_grouped_gemma_rmsnorm(d_H_, w_->hc_mixer.hc_norm, d_H_norm_, T, ModelConfig::HC_COUNT, ModelConfig::HIDDEN_SIZE, ModelConfig::RMS_EPS, stream_);
        launch_hc_mix_and_inject_w8(
            d_H_norm_, w_->hc_mixer.down.packed, w_->hc_mixer.down.scale, w_->hc_mixer.up.packed, w_->hc_mixer.up.scale,
            nullptr, d_hc_mid_, d_hc_up_, d_x_in_, nullptr,
            T, ModelConfig::HC_COUNT, ModelConfig::HIDDEN_SIZE, ModelConfig::HC_LOWRANK, stream_);
        launch_w8a16_linear(d_x_in_, w_->lm_head.packed, w_->lm_head.scale, d_logits_, T, w_->vocab_size, ModelConfig::HIDDEN_SIZE, stream_, !fast_verify_);

        cudaStreamEndCapture(stream_, &verify_graph_[T]);
        cudaGraphInstantiate(&verify_graph_exec_[T], verify_graph_[T], nullptr, nullptr, 0);
    }

    cudaGraphLaunch(verify_graph_exec_[T], stream_);

    // Fetch all candidate lists in one transfer. Row j is only consumed if
    // rows 0..j-1 matched, so its penalty mask may assume those drafts won.
    // Never let that speculative mask or an unused RNG draw escape this step.
    const int V = w_->vocab_size;
    int32_t greedy[MAX_MTP_VERIFY];
    int k = 0;
    std::vector<uint16_t> cpu_logits;
    std::vector<int32_t> history;
    bool penalties = false;
    if (!sp) {
        for (int j = 0; j < T; ++j)
            launch_argmax_bf16(d_logits_ + size_t(j) * V, V, d_argmax_batch_ + j, stream_);
        cudaMemcpyAsync(greedy, d_argmax_batch_, T * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
    } else {
        k = sp->temperature <= 1e-5f ? 1 :
            (sp->top_k > 0 && sp->top_k < V ? sp->top_k : std::min(V, 256));
        penalties = (sp->repetition_penalty != 1.0f && sp->repetition_penalty > 0.0f) ||
                    sp->presence_penalty != 0.0f;
        // Only the CPU fallback for requests with penalties needs the history.
        if (penalties && gen_history) history = *gen_history;
        if (k <= 256) {
            GpuSampleParams params{k, int(penalties), sp->repetition_penalty, sp->presence_penalty};
            cudaMemcpyAsync(d_sample_params_, &params, sizeof(params), cudaMemcpyHostToDevice, stream_);
            if (penalties)
                cudaMemcpyAsync(d_verify_seen_, d_seen_mask_, V, cudaMemcpyDeviceToDevice, stream_);
            for (int j = 0; j < T; ++j) {
                if (penalties && j)
                    mark_draft_seen<<<1, 1, 0, stream_>>>(d_verify_seen_, d_tok_ids_ + j, V);
                launch_sample_candidates_bf16_dyn(
                    d_logits_ + size_t(j) * V, d_verify_seen_, V, d_sample_params_,
                    d_sample_hist_, d_sample_meta_, d_sample_buf_ + j, stream_);
            }
            cudaMemcpyAsync(h_sample_buf_, d_sample_buf_, T * sizeof(GpuSampleCandBuf),
                            cudaMemcpyDeviceToHost, stream_);
        } else {
            cpu_logits.resize(size_t(T) * V);
            cudaMemcpyAsync(cpu_logits.data(), d_logits_, cpu_logits.size() * sizeof(uint16_t),
                            cudaMemcpyDeviceToHost, stream_);
        }
    }
    cudaStreamSynchronize(stream_);
    std::vector<int32_t> emitted;
    emitted.reserve(T);
    for (int j = 0; j < T; ++j) {
        int32_t pred;
        if (!sp) pred = greedy[j];
        else if (k <= 256) pred = finish_sample_from_host_buf(*sp, k, history, rng, j);
        else {
            std::vector<float> row(V);
            for (int v = 0; v < V; ++v)
                row[v] = __bfloat162float(__ushort_as_bfloat16(cpu_logits[size_t(j) * V + v]));
            pred = sample_logits_cpu(row, *sp, history, rng);
        }
        emitted.push_back(pred);
        if (pred == ModelConfig::EOS_TOKEN_ID || j + 1 == T || pred != proposed[j]) break;
        if (penalties) {
            history.push_back(pred);
            mark_sampling_seen(pred);
        }
    }
    const int n_accept = static_cast<int>(emitted.size());

    // 5. Commit exact state at pos_start + n_accept
    state_.cur_pos = pos_start + n_accept;
    cudaMemcpyAsync(state_.last_hc_hidden,
                    d_H_ + static_cast<size_t>(n_accept - 1) * ModelConfig::HC_HIDDEN_SIZE,
                    ModelConfig::HC_HIDDEN_SIZE * 2, cudaMemcpyDeviceToDevice, stream_);

    for (int i = 0; i < n_accept; ++i) {
        int32_t tid = i == 0 ? cur_token : proposed[i - 1];
        if (tid == ModelConfig::EOS_TOKEN_ID) {
            ple_ctx_host_[0] = ModelConfig::EOS_TOKEN_ID;
            ple_ctx_host_[1] = ModelConfig::EOS_TOKEN_ID;
        } else {
            ple_ctx_host_[0] = ple_ctx_host_[1];
            ple_ctx_host_[1] = tid;
        }
    }

    // Commit every layer in two grids. Input captures have a fixed
    // MAX_MTP_VERIFY stride, regardless of the number of accepted rows.
    launch_commit_compact_conv(state_.gdn_conv_state, d_gdn_conv_raw_, state_.gdn_conv_state,
                               ModelConfig::LIN_QKV_DIM, 3, n_accept, stream_,
                               state_.num_linear, MAX_MTP_VERIFY);
    launch_commit_compact_gdn(state_.gdn_ssm_state, d_gdn_c_decay_, d_gdn_c_knorm_,
                              d_gdn_c_delta_, state_.gdn_ssm_state, ModelConfig::LIN_K_HEADS,
                              ModelConfig::LIN_V_HEADS, ModelConfig::LIN_HEAD_DIM,
                              n_accept, stream_, state_.num_linear, MAX_MTP_VERIFY);

    if (n_accept < T) {
        cudaMemcpyAsync(state_.ple_ctx_ids, ple_ctx_host_, 2 * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
        launch_commit_compact_conv(d_ple_conv_bak_, d_ple_conv_raw_, state_.ple_conv_state,
                                   ModelConfig::HC_HIDDEN_SIZE, ModelConfig::PLE_CONV_STATE_LEN, n_accept, stream_);

        int fi = 0;
        for (int l = 0; l < w_->num_layers; ++l) {
            const auto& lw = w_->layers[l];
            if (lw.is_full) {
                __nv_bfloat16* idx_ck = state_.idx_compressed_k + static_cast<size_t>(fi) * state_.max_blocks * ModelConfig::IDX_HEAD_DIM;
                __nv_bfloat16* idx_tk = state_.idx_tail_k + static_cast<size_t>(fi) * ModelConfig::IDX_COMPRESS_RATIO * ModelConfig::IDX_HEAD_DIM;
                int3* idx_tp = state_.idx_tail_pos + static_cast<size_t>(fi) * ModelConfig::IDX_COMPRESS_RATIO;
                const __nv_bfloat16* tk_bak = d_idx_tk_bak_ + static_cast<size_t>(fi) * ModelConfig::IDX_COMPRESS_RATIO * ModelConfig::IDX_HEAD_DIM;
                const int3* tp_bak = d_idx_tp_bak_ + static_cast<size_t>(fi) * ModelConfig::IDX_COMPRESS_RATIO;
                const __nv_bfloat16* qk_raw = d_idx_qk_raw_ + static_cast<size_t>(fi) * MAX_MTP_VERIFY * ModelConfig::IDX_QK_DIM;

                cudaMemcpyAsync(idx_tk, tk_bak, ModelConfig::IDX_COMPRESS_RATIO * ModelConfig::IDX_HEAD_DIM * 2, cudaMemcpyDeviceToDevice, stream_);
                cudaMemcpyAsync(idx_tp, tp_bak, ModelConfig::IDX_COMPRESS_RATIO * sizeof(int3), cudaMemcpyDeviceToDevice, stream_);
                launch_qsa_indexer_qk_and_compress(
                    qk_raw, lw.full.indexer.q_layernorm, lw.full.indexer.k_layernorm,
                    nullptr, pos_start, n_accept, d_idx_q_, idx_ck, idx_tk, idx_tp,
                    ModelConfig::ROPE_THETA, ModelConfig::RMS_EPS, true, stream_);
                ++fi;
            }
        }
    }

    // 6. Commit accepted target taps [0 .. n_accept-1] into DFlash 2 KV rings if loaded
    if (dflash2_ && dflash2_->loaded()) {
        dflash2_->commit_taps(d_df_taps_, n_accept, pos_start, stream_);
    }
    cudaStreamSynchronize(stream_);
    return emitted;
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
        double t_gdn_proj = 0, t_gdn_conv = 0, t_gdn_rec = 0, t_gdn_norm_out = 0;
        double t_qsa_proj = 0, t_qsa_qk = 0, t_qsa_idx = 0, t_qsa_attn = 0, t_qsa_o = 0;
        double t_moe_router = 0, t_moe_routed = 0, t_moe_shared = 0;
        double t_final_hc = 0, t_lm_head = 0, t_argmax = 0;

        t_embed += timed([&] {
            launch_embed_lookup_w8(d_tok_ids_, T, w_->embed_tokens.packed, w_->embed_tokens.scale, d_embed_, ModelConfig::HIDDEN_SIZE, stream_);
            launch_hc_expand(d_embed_, d_H_, T, ModelConfig::HC_COUNT, ModelConfig::HIDDEN_SIZE, stream_);
        });

        int lin_idx = 0, full_idx = 0;
        for (int l = 0; l < w_->num_layers; ++l) {
            const auto& lw = w_->layers[l];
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
                if (T == 1) {
                    t_gdn_proj += timed([&] {
                        launch_gdn_in_proj_fused(
                            d_x_in_,
                            lw.lin.in_proj_qkv.packed, lw.lin.in_proj_qkv.scale, d_gdn_qkv_, ModelConfig::LIN_QKV_DIM,
                            lw.lin.in_proj_z.packed, lw.lin.in_proj_z.scale, d_gdn_z_, ModelConfig::LIN_VAL_DIM,
                            lw.lin.in_proj_a, d_gdn_a_, ModelConfig::LIN_V_HEADS,
                            lw.lin.in_proj_b, d_gdn_b_, ModelConfig::LIN_V_HEADS,
                            1, ModelConfig::HIDDEN_SIZE, stream_, conv_st, lw.lin.conv1d_w);
                    });
                    t_gdn_rec += timed([&] {
                        launch_gated_deltanet_recurrent_m1_norm(
                            d_gdn_qkv_, d_gdn_z_, d_gdn_a_, d_gdn_b_, lw.lin.A_log, lw.lin.dt_bias, lw.lin.norm_w,
                            ssm_st, d_gdn_norm_, gdn_completion_,
                            ModelConfig::LIN_K_HEADS, ModelConfig::LIN_V_HEADS, ModelConfig::LIN_HEAD_DIM,
                            ModelConfig::RMS_EPS, stream_);
                    });
                    t_gdn_norm_out += timed([&] {
                        launch_w4a16_linear(d_gdn_norm_, lw.lin.out_proj.packed, lw.lin.out_proj.scale,
                                            d_blk_out_, 1, ModelConfig::HIDDEN_SIZE, ModelConfig::LIN_VAL_DIM, stream_);
                    });
                } else {
                    t_gdn_proj += timed([&] {
                        launch_gdn_in_proj_fused(
                            d_x_in_,
                            lw.lin.in_proj_qkv.packed, lw.lin.in_proj_qkv.scale, d_gdn_qkv_, ModelConfig::LIN_QKV_DIM,
                            lw.lin.in_proj_z.packed, lw.lin.in_proj_z.scale, d_gdn_z_, ModelConfig::LIN_VAL_DIM,
                            lw.lin.in_proj_a, d_gdn_a_, ModelConfig::LIN_V_HEADS,
                            lw.lin.in_proj_b, d_gdn_b_, ModelConfig::LIN_V_HEADS,
                            T, ModelConfig::HIDDEN_SIZE, stream_);
                    });
                    t_gdn_conv += timed([&] {
                        launch_causal_conv1d_silu(d_gdn_qkv_, conv_st, lw.lin.conv1d_w, T, ModelConfig::LIN_QKV_DIM, nullptr, stream_);
                    });
                    t_gdn_rec += timed([&] {
                        launch_gated_deltanet_recurrent(
                            d_gdn_qkv_, d_gdn_a_, d_gdn_b_, lw.lin.A_log, lw.lin.dt_bias, ssm_st, d_gdn_core_,
                            T, ModelConfig::LIN_K_HEADS, ModelConfig::LIN_V_HEADS, ModelConfig::LIN_HEAD_DIM,
                            nullptr, nullptr, nullptr, stream_);
                    });
                    t_gdn_norm_out += timed([&] {
                        launch_rmsnorm_gated_sigmoid(
                            d_gdn_core_, d_gdn_z_, lw.lin.norm_w, d_gdn_norm_,
                            T, ModelConfig::LIN_V_HEADS, ModelConfig::LIN_HEAD_DIM, ModelConfig::RMS_EPS, stream_);
                        launch_w4a16_linear(d_gdn_norm_, lw.lin.out_proj.packed, lw.lin.out_proj.scale,
                                            d_blk_out_, T, ModelConfig::HIDDEN_SIZE, ModelConfig::LIN_VAL_DIM, stream_);
                    });
                }
                ++lin_idx;
            } else {
                t_qsa_proj += timed([&] {
                    launch_qsa_qkv_idx_fused(
                        d_x_in_,
                        lw.full.q_proj.packed, lw.full.q_proj.scale, d_q_gate_, ModelConfig::ATTN_Q_GATE_DIM,
                        lw.full.k_proj.packed, lw.full.k_proj.scale, d_k_in_, ModelConfig::ATTN_KV_DIM,
                        lw.full.v_proj.packed, lw.full.v_proj.scale, d_v_in_, ModelConfig::ATTN_KV_DIM,
                        lw.full.indexer.index_qk_proj.packed, lw.full.indexer.index_qk_proj.scale, d_idx_qk_, ModelConfig::IDX_QK_DIM,
                        T, ModelConfig::HIDDEN_SIZE, stream_);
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
                __nv_bfloat16* idx_ck = state_.idx_compressed_k + static_cast<size_t>(full_idx) * state_.max_blocks * ModelConfig::IDX_HEAD_DIM;
                __nv_bfloat16* idx_tk = state_.idx_tail_k + static_cast<size_t>(full_idx) * ModelConfig::IDX_COMPRESS_RATIO * ModelConfig::IDX_HEAD_DIM;
                int3* idx_tp = state_.idx_tail_pos + static_cast<size_t>(full_idx) * ModelConfig::IDX_COMPRESS_RATIO;
                t_qsa_idx += timed([&] {
                    launch_qsa_indexer_qk_and_compress(d_idx_qk_, lw.full.indexer.q_layernorm, lw.full.indexer.k_layernorm,
                                                       nullptr, pos_start, T, d_idx_q_, idx_ck, idx_tk, idx_tp,
                                                       ModelConfig::ROPE_THETA, ModelConfig::RMS_EPS, true, stream_, nullptr, d_rope_delta_);
                    select_qsa(idx_ck, nullptr, pos_start, T);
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
                    launch_w4a16_linear(d_attn_out_, lw.full.o_proj.packed, lw.full.o_proj.scale,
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
                    launch_moe_routed_and_shared_w4a16_m1(
                        d_x_in_, d_moe_ids_, d_moe_wts_,
                        lw.moe.experts_gate_up_packed, lw.moe.experts_gate_up_scale,
                        lw.moe.experts_down_packed, lw.moe.experts_down_scale,
                        lw.moe.shared_gate_proj.packed, lw.moe.shared_gate_proj.scale,
                        lw.moe.shared_up_proj.packed, lw.moe.shared_up_proj.scale,
                        lw.moe.shared_down_proj.packed, lw.moe.shared_down_proj.scale,
                        lw.moe.shared_expert_gate,
                        d_moe_interm_, d_sh_act_, d_sh_gate_scalar_, d_blk_out_,
                        ModelConfig::HIDDEN_SIZE, ModelConfig::MOE_INTERM_SIZE, ModelConfig::TOP_K, stream_);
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
                    if (T < 16) {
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

        double total = t_embed + t_ple + t_hc + t_hc_inj + t_gdn_proj + t_gdn_conv + t_gdn_rec + t_gdn_norm_out
                     + t_qsa_proj + t_qsa_qk + t_qsa_idx + t_qsa_attn + t_qsa_o
                     + t_moe_router + t_moe_routed + t_moe_shared + t_final_hc + t_lm_head + t_argmax;
        printf("\n=== PROFILE [%s] T=%d pos=%d | sum=%.2f ms (%.1f tok/s) ===\n",
               label, T, pos_start, total, 1000.0 * T / std::max(total, 1e-3));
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
        row("gdn_norm+o (30x)", t_gdn_norm_out);
        row("qsa_qkv (10x)", t_qsa_proj);
        row("qsa_qk_rope (10x)", t_qsa_qk);
        row("qsa_indexer (10x)", t_qsa_idx);
        row("qsa_attn (10x)", t_qsa_attn);
        row("qsa_o_proj (10x)", t_qsa_o);
        row("moe_router (40x)", t_moe_router);
        row("moe_routed (40x)", t_moe_routed);
        row("moe_shared (40x)", t_moe_shared);
        row("final_hc", t_final_hc);
        row("lm_head", t_lm_head);
        row("argmax", t_argmax);
    };

    reset_state();
    run_profile_case("decode_short", 1, 64);
    if (long_ctx_pos + 1 < state_.max_seq) {
        run_profile_case("decode_long_qsa", 1, long_ctx_pos);
    }
    run_profile_case("verify_T4", 4, 64);
    run_profile_case("verify_T8", 8, 64);
    run_profile_case("prefill_T64", std::min(64, max_chunk_), 0);
    if (max_chunk_ >= 256) {
        run_profile_case("prefill_T256", 256, 0);
    }

    if (w_->mtp.loaded) {
        double t_mtp = timed([&] { mtp_step(100, 64); });
        printf("\n=== PROFILE [mtp_step (1 draft)] ===\n  mtp_step_total     : %7.2f ms\n", t_mtp);
    }
    reset_state();
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
}

}  // namespace qwen4
