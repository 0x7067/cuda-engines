#include "model.hpp"
#include "kernels.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace qwen {

namespace {

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err__ = (call);                                             \
        if (err__ != cudaSuccess) {                                             \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,       \
                    cudaGetErrorString(err__));                                 \
            throw std::runtime_error(cudaGetErrorString(err__));                \
        }                                                                       \
    } while (0)

inline uint64_t xorshift64(uint64_t& state) {
    uint64_t x = state ? state : 0x9E3779B97F4A7C15ULL;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    state = x;
    return x * 0x2545F4914F6CDD1DULL;
}

inline double rand_uniform01(uint64_t& state) {
    double u = static_cast<double>(xorshift64(state) >> 11) * (1.0 / 9007199254740992.0);
    return (u >= 1.0) ? 0.9999999999 : u;
}

inline void dispatch_w4a16(const ModelWeights& w, const QuantLinear& ql,
                           const __nv_bfloat16* x, __nv_bfloat16* out,
                           int M, cudaStream_t s) {
    if (w.is_marlin) {
        launch_w4a16_marlin(x, ql.packed, ql.scale, out, M, ql.N, ql.K, s);
    } else {
        launch_w4a16_linear(x, ql.packed, ql.scale, out, M, ql.N, ql.K, s);
    }
}

inline void dispatch_w8a16(const ModelWeights& w, const QuantLinear& ql,
                           const __nv_bfloat16* x, __nv_bfloat16* out,
                           int M, cudaStream_t s) {
    if (w.is_marlin) {
        launch_w8a16_marlin(x, ql.packed, ql.scale, out, M, ql.N, ql.K, s);
    } else {
        launch_w8a16_linear(x, ql.packed, ql.scale, out, M, ql.N, ql.K, s);
    }
}

size_t common_prefix_len(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
    size_t n = std::min(a.size(), b.size());
    size_t i = 0;
    while (i < n && a[i] == b[i]) ++i;
    return i;
}

}  // namespace

QwenEngine::~QwenEngine() {
    clear_prefix_cache();
    free_runtime_buffers();
    if (stream_) cudaStreamDestroy(stream_);
}

void* QwenEngine::alloc_dev(size_t bytes) {
    void* p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, bytes));
    engine_allocs_.push_back(p);
    runtime_vram_bytes_ += bytes;
    return p;
}

void QwenEngine::free_runtime_buffers() {
    if (graph_t1_) { cudaGraphExecDestroy(graph_t1_); graph_t1_ = nullptr; graph_t1_captured_ = false; }
    if (graph_t5_greedy_) { cudaGraphExecDestroy(graph_t5_greedy_); graph_t5_greedy_ = nullptr; graph_t5_greedy_captured_ = false; }
    if (graph_t5_sample_) { cudaGraphExecDestroy(graph_t5_sample_); graph_t5_sample_ = nullptr; graph_t5_sample_captured_ = false; }
    if (graph_mtp_t1_) { cudaGraphExecDestroy(graph_mtp_t1_); graph_mtp_t1_ = nullptr; graph_mtp_t1_captured_ = false; }
    if (graph_mtp_draft3_greedy_) {
        cudaGraphExecDestroy(graph_mtp_draft3_greedy_);
        graph_mtp_draft3_greedy_ = nullptr;
        graph_mtp_draft3_greedy_captured_ = false;
    }
    for (void* p : engine_allocs_) {
        if (p) cudaFree(p);
    }
    engine_allocs_.clear();
    k_cache_.clear();
    v_cache_.clear();
    k_cache_i8_.clear();
    v_cache_i8_.clear();
    k_scale_.clear();
    v_scale_.clear();
    conv_state_.clear();
    ssm_state_.clear();
    kv_blocks_.clear();
    active_blocks_.clear();
    active_tokens_.clear();
    d_block_table_ = nullptr;
    mtp_k_cache_ = nullptr;
    mtp_v_cache_ = nullptr;
    mtp_k_cache_i8_ = nullptr;
    mtp_v_cache_i8_ = nullptr;
    mtp_k_scale_ = nullptr;
    mtp_v_scale_ = nullptr;
    conv_hist_ = nullptr;
    ssm_hist_ = nullptr;
    d_cur_last_hid_ = nullptr;
    d_mtp_tok_in_ = nullptr;
    d_mtp_pos_in_ = nullptr;
    d_mtp_hid_in_ = nullptr;
    d_draft_u_ = nullptr;
    d_draft_probs_ = nullptr;
    runtime_vram_bytes_ = 0;
}

void QwenEngine::clear_prefix_cache() {
    for (auto& ck : prefix_checkpoints_) {
        if (ck.conv_host) cudaFreeHost(ck.conv_host);
        if (ck.ssm_host) cudaFreeHost(ck.ssm_host);
        if (ck.last_hid_host) cudaFreeHost(ck.last_hid_host);
    }
    prefix_checkpoints_.clear();
    for (auto& blk : kv_blocks_) {
        blk.sealed = false;
        blk.epoch++;
        if (!blk.in_active) blk.last_used_tick = 0;
    }
}

bool QwenEngine::alloc_runtime_buffers(bool need_mtp_buffers) {
    clear_prefix_cache();
    free_runtime_buffers();
    init_kernel_attributes();
    if (!stream_) CUDA_CHECK(cudaStreamCreate(&stream_));

    num_kv_blocks_ = (max_ctx_ + KV_BLOCK_SIZE - 1) / KV_BLOCK_SIZE;
    int kv_slots = num_kv_blocks_ * KV_BLOCK_SIZE;
    kv_blocks_.resize(num_kv_blocks_);
    d_block_table_ = static_cast<int32_t*>(alloc_dev(num_kv_blocks_ * sizeof(int32_t)));

    // Full attention paged KV cache: 16 layers (+ 1 MTP if loaded)
    if (kv_type_ == KvCacheType::INT8) {
        size_t kv_i8_bytes = static_cast<size_t>(kv_slots) * 4 * 256 * sizeof(int8_t);
        size_t kv_sc_bytes = static_cast<size_t>(kv_slots) * 4 * sizeof(uint16_t);
        k_cache_i8_.resize(ModelConfig::NUM_FULL);
        v_cache_i8_.resize(ModelConfig::NUM_FULL);
        k_scale_.resize(ModelConfig::NUM_FULL);
        v_scale_.resize(ModelConfig::NUM_FULL);
        for (int i = 0; i < ModelConfig::NUM_FULL; ++i) {
            k_cache_i8_[i] = static_cast<int8_t*>(alloc_dev(kv_i8_bytes));
            v_cache_i8_[i] = static_cast<int8_t*>(alloc_dev(kv_i8_bytes));
            k_scale_[i] = static_cast<uint16_t*>(alloc_dev(kv_sc_bytes));
            v_scale_[i] = static_cast<uint16_t*>(alloc_dev(kv_sc_bytes));
        }
    } else {
        size_t kv_layer_bytes = static_cast<size_t>(kv_slots) * 4 * 256 * sizeof(__nv_bfloat16);
        k_cache_.resize(ModelConfig::NUM_FULL);
        v_cache_.resize(ModelConfig::NUM_FULL);
        for (int i = 0; i < ModelConfig::NUM_FULL; ++i) {
            k_cache_[i] = static_cast<__nv_bfloat16*>(alloc_dev(kv_layer_bytes));
            v_cache_[i] = static_cast<__nv_bfloat16*>(alloc_dev(kv_layer_bytes));
        }
    }

    // GDN states: 48 layers
    size_t conv_bytes = 10240ULL * 3 * sizeof(__nv_bfloat16);
    size_t ssm_bytes = 48ULL * 128 * 128 * sizeof(float);
    conv_state_.resize(ModelConfig::NUM_LINEAR);
    ssm_state_.resize(ModelConfig::NUM_LINEAR);
    for (int i = 0; i < ModelConfig::NUM_LINEAR; ++i) {
        conv_state_[i] = static_cast<__nv_bfloat16*>(alloc_dev(conv_bytes));
        ssm_state_[i] = static_cast<float*>(alloc_dev(ssm_bytes));
    }

    // Scratch buffers
    d_tok_ids_ = static_cast<int32_t*>(alloc_dev(MAX_CHUNK * sizeof(int32_t)));
    d_pos_ = static_cast<int32_t*>(alloc_dev(sizeof(int32_t)));
    d_x_ = static_cast<__nv_bfloat16*>(alloc_dev(MAX_CHUNK * 5120ULL * sizeof(__nv_bfloat16)));
    d_norm_ = static_cast<__nv_bfloat16*>(alloc_dev(MAX_CHUNK * 5120ULL * sizeof(__nv_bfloat16)));
    d_last_hid_ = static_cast<__nv_bfloat16*>(alloc_dev(MAX_CHUNK * 5120ULL * sizeof(__nv_bfloat16)));
    d_cur_last_hid_ = static_cast<__nv_bfloat16*>(alloc_dev(5120ULL * sizeof(__nv_bfloat16)));

    d_lin_qkvz_ = static_cast<__nv_bfloat16*>(alloc_dev(MAX_CHUNK * 16384ULL * sizeof(__nv_bfloat16)));
    if (!w_.has_fused_qkv) {
        d_lin_qkv_ = static_cast<__nv_bfloat16*>(alloc_dev(MAX_CHUNK * 10240ULL * sizeof(__nv_bfloat16)));
        d_lin_z_ = static_cast<__nv_bfloat16*>(alloc_dev(MAX_CHUNK * 6144ULL * sizeof(__nv_bfloat16)));
    }
    d_lin_a_ = static_cast<__nv_bfloat16*>(alloc_dev(MAX_CHUNK * 48ULL * sizeof(__nv_bfloat16)));
    d_lin_b_ = static_cast<__nv_bfloat16*>(alloc_dev(MAX_CHUNK * 48ULL * sizeof(__nv_bfloat16)));
    d_lin_core_ = static_cast<__nv_bfloat16*>(alloc_dev(MAX_CHUNK * 6144ULL * sizeof(__nv_bfloat16)));
    d_attn_out_ = static_cast<__nv_bfloat16*>(alloc_dev(MAX_CHUNK * 6144ULL * sizeof(__nv_bfloat16)));
    d_proj_out_ = static_cast<__nv_bfloat16*>(alloc_dev(MAX_CHUNK * 5120ULL * sizeof(__nv_bfloat16)));

    d_full_qkv_ = static_cast<__nv_bfloat16*>(alloc_dev(MAX_CHUNK * 14336ULL * sizeof(__nv_bfloat16)));
    d_q_gate_ = static_cast<__nv_bfloat16*>(alloc_dev(MAX_CHUNK * 12288ULL * sizeof(__nv_bfloat16)));
    d_k_in_ = static_cast<__nv_bfloat16*>(alloc_dev(MAX_CHUNK * 1024ULL * sizeof(__nv_bfloat16)));
    d_v_in_ = static_cast<__nv_bfloat16*>(alloc_dev(MAX_CHUNK * 1024ULL * sizeof(__nv_bfloat16)));
    d_q_rot_ = static_cast<__nv_bfloat16*>(alloc_dev(MAX_CHUNK * 6144ULL * sizeof(__nv_bfloat16)));
    d_gate_rot_ = static_cast<__nv_bfloat16*>(alloc_dev(MAX_CHUNK * 6144ULL * sizeof(__nv_bfloat16)));
    d_gqa_split_ = static_cast<float*>(alloc_dev(8ULL * 24 * 32 * 258 * sizeof(float)));

    d_mlp_gate_up_ = static_cast<__nv_bfloat16*>(alloc_dev(MAX_CHUNK * 34816ULL * sizeof(__nv_bfloat16)));
    d_mlp_gate_ = static_cast<__nv_bfloat16*>(alloc_dev(MAX_CHUNK * 17408ULL * sizeof(__nv_bfloat16)));
    d_mlp_up_ = static_cast<__nv_bfloat16*>(alloc_dev(MAX_CHUNK * 17408ULL * sizeof(__nv_bfloat16)));
    d_mlp_act_ = static_cast<__nv_bfloat16*>(alloc_dev(MAX_CHUNK * 17408ULL * sizeof(__nv_bfloat16)));

    d_logits_ = static_cast<__nv_bfloat16*>(alloc_dev(6ULL * ModelConfig::VOCAB_SIZE * sizeof(__nv_bfloat16)));
    d_logits_f32_ = static_cast<float*>(alloc_dev(ModelConfig::VOCAB_SIZE * sizeof(float)));
    d_argmax_out_ = static_cast<int32_t*>(alloc_dev(6 * sizeof(int32_t)));
    d_argmax_vals_ = static_cast<float*>(alloc_dev(6 * 256 * sizeof(float)));
    d_argmax_idxs_ = static_cast<int32_t*>(alloc_dev(6 * 256 * sizeof(int32_t)));
    d_probs_f32_ = static_cast<float*>(alloc_dev(5ULL * ModelConfig::VOCAB_SIZE * sizeof(float)));
    d_residual_row_ = static_cast<float*>(alloc_dev(ModelConfig::VOCAB_SIZE * sizeof(float)));
    d_sample_scratch_ = static_cast<float*>(alloc_dev(5ULL * 16384 * sizeof(float)));
    d_sample_tok_ = static_cast<int32_t*>(alloc_dev(sizeof(int32_t)));
    d_sample_prob_ = static_cast<float*>(alloc_dev(sizeof(float)));
    d_ver_p_ = static_cast<float*>(alloc_dev(4 * sizeof(float)));
    d_seen_toks_ = static_cast<int32_t*>(alloc_dev(MAX_SEEN_CAP * sizeof(int32_t)));
    seen_mask_.assign(ModelConfig::VOCAB_SIZE, 0);
    unique_seen_toks_.clear();

    if (need_mtp_buffers && w_.mtp.loaded) {
        if (kv_type_ == KvCacheType::INT8) {
            size_t kv_i8_bytes = static_cast<size_t>(kv_slots) * 4 * 256 * sizeof(int8_t);
            size_t kv_sc_bytes = static_cast<size_t>(kv_slots) * 4 * sizeof(uint16_t);
            mtp_k_cache_i8_ = static_cast<int8_t*>(alloc_dev(kv_i8_bytes));
            mtp_v_cache_i8_ = static_cast<int8_t*>(alloc_dev(kv_i8_bytes));
            mtp_k_scale_ = static_cast<uint16_t*>(alloc_dev(kv_sc_bytes));
            mtp_v_scale_ = static_cast<uint16_t*>(alloc_dev(kv_sc_bytes));
        } else {
            size_t kv_layer_bytes = static_cast<size_t>(kv_slots) * 4 * 256 * sizeof(__nv_bfloat16);
            mtp_k_cache_ = static_cast<__nv_bfloat16*>(alloc_dev(kv_layer_bytes));
            mtp_v_cache_ = static_cast<__nv_bfloat16*>(alloc_dev(kv_layer_bytes));
        }
        conv_hist_ = static_cast<__nv_bfloat16*>(alloc_dev(ModelConfig::NUM_LINEAR * 4 * conv_bytes));
        ssm_hist_ = static_cast<float*>(alloc_dev(ModelConfig::NUM_LINEAR * 4 * ssm_bytes));
        d_mtp_emb_ = static_cast<__nv_bfloat16*>(alloc_dev(MAX_CHUNK * 5120ULL * sizeof(__nv_bfloat16)));
        d_mtp_cat_ = static_cast<__nv_bfloat16*>(alloc_dev(MAX_CHUNK * 10240ULL * sizeof(__nv_bfloat16)));
        d_mtp_hid_ = static_cast<__nv_bfloat16*>(alloc_dev(MAX_CHUNK * 5120ULL * sizeof(__nv_bfloat16)));
        d_mtp_out_ = static_cast<__nv_bfloat16*>(alloc_dev(MAX_CHUNK * 5120ULL * sizeof(__nv_bfloat16)));
        d_mtp_logits_ = static_cast<__nv_bfloat16*>(alloc_dev(ModelConfig::MTP_DRAFT_VOCAB * sizeof(__nv_bfloat16)));
        d_mtp_probs_f32_ = static_cast<float*>(alloc_dev(4ULL * ModelConfig::MTP_DRAFT_VOCAB * sizeof(float)));
        d_mtp_tok_in_ = static_cast<int32_t*>(alloc_dev(sizeof(int32_t)));
        d_mtp_pos_in_ = static_cast<int32_t*>(alloc_dev(sizeof(int32_t)));
        d_mtp_hid_in_ = static_cast<__nv_bfloat16*>(alloc_dev(5120ULL * sizeof(__nv_bfloat16)));
        d_draft_u_ = static_cast<float*>(alloc_dev(4 * sizeof(float)));
        d_draft_probs_ = static_cast<float*>(alloc_dev(4 * sizeof(float)));
    }

    reset_state();
    std::fprintf(stderr, "Allocated runtime buffers (ctx=%d, blocks=%d, kv=%s, prefix_slots=%d, runtime VRAM=%.2f GiB)\n",
                 max_ctx_, num_kv_blocks_, kv_type_ == KvCacheType::INT8 ? "int8" : "bf16",
                 prefix_cache_slots_, runtime_vram_bytes_ / double(1ULL << 30));
    return true;
}

bool QwenEngine::init_from_safetensors(const std::string& model_dir, int max_ctx,
                                       bool embed_uva, bool load_mtp,
                                       KvCacheType kv_type, int prefix_cache_slots) {
    max_ctx_ = max_ctx;
    kv_type_ = kv_type;
    prefix_cache_slots_ = std::max(0, prefix_cache_slots);
    if (!tok_.load_from_json_file(model_dir + "/tokenizer.json")) {
        std::fprintf(stderr, "Failed to load tokenizer.json from %s\n", model_dir.c_str());
        return false;
    }
    if (!w_.load_from_safetensors(model_dir, embed_uva, load_mtp)) {
        return false;
    }
    return alloc_runtime_buffers(load_mtp);
}

bool QwenEngine::init_from_qbin(const std::string& qbin_path, int max_ctx,
                                bool embed_uva, bool load_mtp,
                                KvCacheType kv_type, int prefix_cache_slots) {
    max_ctx_ = max_ctx;
    kv_type_ = kv_type;
    prefix_cache_slots_ = std::max(0, prefix_cache_slots);
    std::vector<uint8_t> tok_blob;
    if (!w_.load_from_qbin(qbin_path, embed_uva, load_mtp, tok_blob)) {
        return false;
    }
    if (!tok_.load_from_binary(tok_blob.data(), tok_blob.size())) {
        std::fprintf(stderr, "Failed to deserialize tokenizer from .qbin\n");
        return false;
    }
    return alloc_runtime_buffers(load_mtp);
}

void QwenEngine::clear_active_block_flags() {
    for (int32_t b : active_blocks_) {
        if (b >= 0 && b < num_kv_blocks_) kv_blocks_[b].in_active = false;
    }
    active_blocks_.clear();
}

int32_t QwenEngine::alloc_kv_block() {
    int32_t victim = -1;
    int64_t best_tick = std::numeric_limits<int64_t>::max();
    for (int i = 0; i < num_kv_blocks_; ++i) {
        if (kv_blocks_[i].in_active) continue;
        if (kv_blocks_[i].last_used_tick == 0) {
            victim = i;
            break;
        }
        if (kv_blocks_[i].last_used_tick < best_tick) {
            best_tick = kv_blocks_[i].last_used_tick;
            victim = i;
        }
    }
    if (victim < 0) {
        throw std::runtime_error("KV block pool exhausted");
    }
    kv_blocks_[victim].epoch++;
    kv_blocks_[victim].sealed = false;
    kv_blocks_[victim].in_active = true;
    kv_blocks_[victim].last_used_tick = ++lru_clock_;
    return victim;
}

void QwenEngine::copy_kv_page_dev(int32_t src_blk, int32_t dst_blk) {
    if (kv_type_ == KvCacheType::INT8) {
        constexpr size_t page_bytes = KV_BLOCK_SIZE * 4ULL * 256ULL * sizeof(int8_t);
        constexpr size_t sc_bytes = KV_BLOCK_SIZE * 4ULL * sizeof(uint16_t);
        size_t p_off_s = static_cast<size_t>(src_blk) * page_bytes;
        size_t p_off_d = static_cast<size_t>(dst_blk) * page_bytes;
        size_t s_off_s = static_cast<size_t>(src_blk) * sc_bytes;
        size_t s_off_d = static_cast<size_t>(dst_blk) * sc_bytes;
        for (int i = 0; i < ModelConfig::NUM_FULL; ++i) {
            CUDA_CHECK(cudaMemcpyAsync(k_cache_i8_[i] + p_off_d, k_cache_i8_[i] + p_off_s, page_bytes, cudaMemcpyDeviceToDevice, stream_));
            CUDA_CHECK(cudaMemcpyAsync(v_cache_i8_[i] + p_off_d, v_cache_i8_[i] + p_off_s, page_bytes, cudaMemcpyDeviceToDevice, stream_));
            CUDA_CHECK(cudaMemcpyAsync(k_scale_[i] + s_off_d / 2, k_scale_[i] + s_off_s / 2, sc_bytes, cudaMemcpyDeviceToDevice, stream_));
            CUDA_CHECK(cudaMemcpyAsync(v_scale_[i] + s_off_d / 2, v_scale_[i] + s_off_s / 2, sc_bytes, cudaMemcpyDeviceToDevice, stream_));
        }
        if (mtp_k_cache_i8_) {
            CUDA_CHECK(cudaMemcpyAsync(mtp_k_cache_i8_ + p_off_d, mtp_k_cache_i8_ + p_off_s, page_bytes, cudaMemcpyDeviceToDevice, stream_));
            CUDA_CHECK(cudaMemcpyAsync(mtp_v_cache_i8_ + p_off_d, mtp_v_cache_i8_ + p_off_s, page_bytes, cudaMemcpyDeviceToDevice, stream_));
            CUDA_CHECK(cudaMemcpyAsync(mtp_k_scale_ + s_off_d / 2, mtp_k_scale_ + s_off_s / 2, sc_bytes, cudaMemcpyDeviceToDevice, stream_));
            CUDA_CHECK(cudaMemcpyAsync(mtp_v_scale_ + s_off_d / 2, mtp_v_scale_ + s_off_s / 2, sc_bytes, cudaMemcpyDeviceToDevice, stream_));
        }
    } else {
        constexpr size_t page_elems = KV_BLOCK_SIZE * 4ULL * 256ULL;
        constexpr size_t page_bytes = page_elems * sizeof(__nv_bfloat16);
        size_t off_s = static_cast<size_t>(src_blk) * page_elems;
        size_t off_d = static_cast<size_t>(dst_blk) * page_elems;
        for (int i = 0; i < ModelConfig::NUM_FULL; ++i) {
            CUDA_CHECK(cudaMemcpyAsync(k_cache_[i] + off_d, k_cache_[i] + off_s, page_bytes, cudaMemcpyDeviceToDevice, stream_));
            CUDA_CHECK(cudaMemcpyAsync(v_cache_[i] + off_d, v_cache_[i] + off_s, page_bytes, cudaMemcpyDeviceToDevice, stream_));
        }
        if (mtp_k_cache_) {
            CUDA_CHECK(cudaMemcpyAsync(mtp_k_cache_ + off_d, mtp_k_cache_ + off_s, page_bytes, cudaMemcpyDeviceToDevice, stream_));
            CUDA_CHECK(cudaMemcpyAsync(mtp_v_cache_ + off_d, mtp_v_cache_ + off_s, page_bytes, cudaMemcpyDeviceToDevice, stream_));
        }
    }
}

void QwenEngine::sync_block_table_range(int first_lb, int end_lb) {
    if (first_lb >= end_lb) return;
    CUDA_CHECK(cudaMemcpyAsync(d_block_table_ + first_lb,
                               active_blocks_.data() + first_lb,
                               static_cast<size_t>(end_lb - first_lb) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream_));
}

void QwenEngine::ensure_blocks_writable(int pos_start, int count, bool include_mtp_prev) {
    if (count <= 0) return;
    int min_pos = (include_mtp_prev && pos_start > 0) ? (pos_start - 1) : pos_start;
    int first_lb = min_pos >> 4;
    int last_lb = (pos_start + count - 1) >> 4;
    if (last_lb >= num_kv_blocks_) {
        throw std::runtime_error("Context length exceeded KV block pool");
    }

    int dirty_begin = -1;
    int dirty_end = -1;
    auto mark_dirty = [&](int lb) {
        if (dirty_begin < 0 || lb < dirty_begin) dirty_begin = lb;
        if (lb + 1 > dirty_end) dirty_end = lb + 1;
    };

    while (static_cast<int>(active_blocks_.size()) <= last_lb) {
        int lb = static_cast<int>(active_blocks_.size());
        int32_t nb = alloc_kv_block();
        active_blocks_.push_back(nb);
        mark_dirty(lb);
    }

    for (int lb = first_lb; lb <= last_lb; ++lb) {
        int32_t cur_b = active_blocks_[lb];
        if (kv_blocks_[cur_b].sealed) {
            int32_t new_b = alloc_kv_block();
            copy_kv_page_dev(cur_b, new_b);
            kv_blocks_[cur_b].in_active = false;
            active_blocks_[lb] = new_b;
            mark_dirty(lb);
        }
    }

    if (dirty_begin >= 0) {
        sync_block_table_range(dirty_begin, dirty_end);
        prune_invalid_checkpoints();
    }
}

void QwenEngine::reset_state() {
    cur_pos_ = 0;
    mtp_pos_ = 0;
    mtp_kv_valid_len_ = 0;
    mtp_last_synced_tok_ = -1;
    active_tokens_.clear();
    clear_active_block_flags();
    for (int32_t id : unique_seen_toks_) {
        if (id >= 0 && id < ModelConfig::VOCAB_SIZE) seen_mask_[id] = 0;
    }
    unique_seen_toks_.clear();
    size_t conv_bytes = 10240ULL * 3 * sizeof(__nv_bfloat16);
    size_t ssm_bytes = 48ULL * 128 * 128 * sizeof(float);
    for (int i = 0; i < ModelConfig::NUM_LINEAR; ++i) {
        CUDA_CHECK(cudaMemsetAsync(conv_state_[i], 0, conv_bytes, stream_));
        CUDA_CHECK(cudaMemsetAsync(ssm_state_[i], 0, ssm_bytes, stream_));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void QwenEngine::mark_seen_token(int32_t tok) {
    if (tok < 0 || tok >= ModelConfig::VOCAB_SIZE) return;
    if (!seen_mask_[tok]) {
        seen_mask_[tok] = 1;
        if (static_cast<int>(unique_seen_toks_.size()) < MAX_SEEN_CAP) {
            unique_seen_toks_.push_back(tok);
        }
    }
}

void QwenEngine::sync_seen_tokens_from_prefix(const std::vector<int32_t>& prefix) {
    for (int32_t id : unique_seen_toks_) {
        if (id >= 0 && id < ModelConfig::VOCAB_SIZE) seen_mask_[id] = 0;
    }
    unique_seen_toks_.clear();
    for (int32_t id : prefix) mark_seen_token(id);
}

void QwenEngine::upload_new_seen_tokens(int& uploaded_count) {
    int total = static_cast<int>(unique_seen_toks_.size());
    if (total <= uploaded_count) return;
    CUDA_CHECK(cudaMemcpyAsync(d_seen_toks_ + uploaded_count,
                               unique_seen_toks_.data() + uploaded_count,
                               (total - uploaded_count) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream_));
    uploaded_count = total;
}

void QwenEngine::prune_invalid_checkpoints() {
    for (size_t i = 0; i < prefix_checkpoints_.size();) {
        const auto& ck = prefix_checkpoints_[i];
        bool ok = !ck.block_ids.empty() && (ck.block_ids.size() == ck.block_epochs.size());
        for (size_t j = 0; ok && j < ck.block_ids.size(); ++j) {
            int32_t bid = ck.block_ids[j];
            if (bid < 0 || bid >= num_kv_blocks_ || kv_blocks_[bid].epoch != ck.block_epochs[j]) {
                ok = false;
            }
        }
        if (!ok) {
            if (prefix_checkpoints_[i].conv_host) cudaFreeHost(prefix_checkpoints_[i].conv_host);
            if (prefix_checkpoints_[i].ssm_host) cudaFreeHost(prefix_checkpoints_[i].ssm_host);
            if (prefix_checkpoints_[i].last_hid_host) cudaFreeHost(prefix_checkpoints_[i].last_hid_host);
            prefix_checkpoints_[i] = std::move(prefix_checkpoints_.back());
            prefix_checkpoints_.pop_back();
        } else {
            ++i;
        }
    }
}

void QwenEngine::save_prefix_checkpoint(const std::vector<int32_t>& tokens_prefix, bool has_mtp_kv,
                                        bool pinned_keep) {
    if (prefix_cache_slots_ <= 0 || tokens_prefix.empty()) return;
    int need_blocks = static_cast<int>((tokens_prefix.size() + KV_BLOCK_SIZE - 1) / KV_BLOCK_SIZE);
    if (need_blocks > static_cast<int>(active_blocks_.size())) return;

    int64_t tick = ++lru_clock_;
    std::vector<int32_t> bids(active_blocks_.begin(), active_blocks_.begin() + need_blocks);
    std::vector<uint64_t> bepochs(need_blocks);
    for (int i = 0; i < need_blocks; ++i) {
        kv_blocks_[bids[i]].sealed = true;
        kv_blocks_[bids[i]].last_used_tick = tick;
        bepochs[i] = kv_blocks_[bids[i]].epoch;
    }

    for (auto& ck : prefix_checkpoints_) {
        if (ck.tokens == tokens_prefix) {
            ck.block_ids = std::move(bids);
            ck.block_epochs = std::move(bepochs);
            ck.lru_tick = tick;
            if (has_mtp_kv) ck.has_mtp_kv = true;
            if (pinned_keep) ck.pinned_keep = true;
            return;
        }
    }

    // Reuse an existing non-pinned session-tip checkpoint if this extends it cleanly
    int reuse_idx = -1;
    if (!pinned_keep) {
        for (size_t i = 0; i < prefix_checkpoints_.size(); ++i) {
            const auto& ck = prefix_checkpoints_[i];
            if (!ck.pinned_keep &&
                ck.tokens.size() < tokens_prefix.size() &&
                tokens_prefix.size() - ck.tokens.size() < 4096 &&
                std::equal(ck.tokens.begin(), ck.tokens.end(), tokens_prefix.begin())) {
                if (reuse_idx < 0 || ck.tokens.size() > prefix_checkpoints_[reuse_idx].tokens.size()) {
                    reuse_idx = static_cast<int>(i);
                }
            }
        }
    }

    constexpr size_t conv_bytes = 10240ULL * 3 * sizeof(__nv_bfloat16);
    constexpr size_t ssm_bytes = 48ULL * 128 * 128 * sizeof(float);
    PrefixCheckpoint ck;
    if (reuse_idx >= 0) {
        ck.conv_host = prefix_checkpoints_[reuse_idx].conv_host;
        ck.ssm_host = prefix_checkpoints_[reuse_idx].ssm_host;
        ck.last_hid_host = prefix_checkpoints_[reuse_idx].last_hid_host;
        prefix_checkpoints_.erase(prefix_checkpoints_.begin() + reuse_idx);
    } else if (static_cast<int>(prefix_checkpoints_.size()) >= prefix_cache_slots_) {
        size_t vic = 0;
        for (size_t i = 1; i < prefix_checkpoints_.size(); ++i) {
            if (prefix_checkpoints_[i].lru_tick < prefix_checkpoints_[vic].lru_tick) vic = i;
        }
        ck.conv_host = prefix_checkpoints_[vic].conv_host;
        ck.ssm_host = prefix_checkpoints_[vic].ssm_host;
        ck.last_hid_host = prefix_checkpoints_[vic].last_hid_host;
        prefix_checkpoints_.erase(prefix_checkpoints_.begin() + vic);
    } else {
        CUDA_CHECK(cudaHostAlloc(&ck.conv_host, ModelConfig::NUM_LINEAR * conv_bytes, cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&ck.ssm_host, ModelConfig::NUM_LINEAR * ssm_bytes, cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&ck.last_hid_host, 5120ULL * sizeof(__nv_bfloat16), cudaHostAllocDefault));
    }

    ck.tokens = tokens_prefix;
    ck.block_ids = std::move(bids);
    ck.block_epochs = std::move(bepochs);
    ck.lru_tick = tick;
    ck.has_mtp_kv = has_mtp_kv;
    ck.pinned_keep = pinned_keep;
    uint8_t* ch = reinterpret_cast<uint8_t*>(ck.conv_host);
    uint8_t* sh = reinterpret_cast<uint8_t*>(ck.ssm_host);
    for (int i = 0; i < ModelConfig::NUM_LINEAR; ++i) {
        CUDA_CHECK(cudaMemcpyAsync(ch + i * conv_bytes, conv_state_[i], conv_bytes, cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaMemcpyAsync(sh + i * ssm_bytes, ssm_state_[i], ssm_bytes, cudaMemcpyDeviceToHost, stream_));
    }
    CUDA_CHECK(cudaMemcpyAsync(ck.last_hid_host, d_cur_last_hid_, 5120ULL * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    prefix_checkpoints_.push_back(std::move(ck));
}

void QwenEngine::restore_prefix_checkpoint(const PrefixCheckpoint& ckpt) {
    constexpr size_t conv_bytes = 10240ULL * 3 * sizeof(__nv_bfloat16);
    constexpr size_t ssm_bytes = 48ULL * 128 * 128 * sizeof(float);
    const uint8_t* ch = reinterpret_cast<const uint8_t*>(ckpt.conv_host);
    const uint8_t* sh = reinterpret_cast<const uint8_t*>(ckpt.ssm_host);
    for (int i = 0; i < ModelConfig::NUM_LINEAR; ++i) {
        CUDA_CHECK(cudaMemcpyAsync(conv_state_[i], ch + i * conv_bytes, conv_bytes, cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(ssm_state_[i], sh + i * ssm_bytes, ssm_bytes, cudaMemcpyHostToDevice, stream_));
    }
    CUDA_CHECK(cudaMemcpyAsync(d_cur_last_hid_, ckpt.last_hid_host, 5120ULL * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream_));

    clear_active_block_flags();
    active_blocks_ = ckpt.block_ids;
    int64_t tick = ++lru_clock_;
    for (int32_t b : active_blocks_) {
        kv_blocks_[b].in_active = true;
        kv_blocks_[b].sealed = true;
        kv_blocks_[b].last_used_tick = tick;
    }
    sync_block_table_range(0, static_cast<int>(active_blocks_.size()));
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    cur_pos_ = static_cast<int>(ckpt.tokens.size());
    active_tokens_ = ckpt.tokens;
    mtp_kv_valid_len_ = ckpt.has_mtp_kv ? std::max(0, cur_pos_ - 1) : 0;
    mtp_last_synced_tok_ = -1;
}

void QwenEngine::run_target_layers(int T, int pos_start, bool use_d_pos, bool record_hist) {
    const int32_t* d_pos_arg = use_d_pos ? d_pos_ : nullptr;
    int kv_hint = use_d_pos ? max_ctx_ : (pos_start + T);

    int lin_idx = 0;
    int full_idx = 0;

    for (int l = 0; l < ModelConfig::NUM_LAYERS; ++l) {
        const LayerWeights& lw = w_.layers[l];
        if (l == 0) {
            launch_gemma_rmsnorm(d_x_, lw.input_norm, d_norm_, T, 5120, ModelConfig::RMS_EPS, stream_);
        } else {
            launch_fused_add_gemma_rmsnorm(d_proj_out_, d_x_, lw.input_norm, d_norm_, T, 5120, ModelConfig::RMS_EPS, stream_);
        }

        if (!lw.is_full) {
            const auto& lin = lw.lin;
            __nv_bfloat16* c_hist = record_hist ? (conv_hist_ + lin_idx * 4ULL * 10240 * 3) : nullptr;
            float* s_hist = record_hist ? (ssm_hist_ + lin_idx * 4ULL * 48 * 128 * 128) : nullptr;

            __nv_bfloat16* qkv_ptr = nullptr;
            const __nv_bfloat16* z_ptr = nullptr;
            int qkv_stride = 10240;
            int z_stride = 6144;
            if (w_.has_fused_qkv) {
                dispatch_w4a16(w_, lin.in_proj_qkvz, d_norm_, d_lin_qkvz_, T, stream_);
                qkv_ptr = d_lin_qkvz_;
                z_ptr = d_lin_qkvz_ + 10240;
                qkv_stride = 16384;
                z_stride = 16384;
            } else {
                dispatch_w4a16(w_, lin.in_proj_qkv, d_norm_, d_lin_qkv_, T, stream_);
                dispatch_w4a16(w_, lin.in_proj_z, d_norm_, d_lin_z_, T, stream_);
                qkv_ptr = d_lin_qkv_;
                z_ptr = d_lin_z_;
            }
            launch_bf16_linear(d_norm_, lin.in_proj_a, d_lin_a_, T, 48, 5120, stream_);
            launch_bf16_linear(d_norm_, lin.in_proj_b, d_lin_b_, T, 48, 5120, stream_);

            launch_causal_conv1d_silu(qkv_ptr, conv_state_[lin_idx], lin.conv1d_w,
                                      T, c_hist, stream_, qkv_stride);
            if (T >= 32 && !record_hist) {
                launch_gated_deltanet_chunkwise(
                    qkv_ptr, d_lin_a_, d_lin_b_, lin.A_log, lin.dt_bias,
                    ssm_state_[lin_idx], d_lin_core_, T, qkv_stride,
                    d_mlp_gate_up_, stream_);
            } else {
                launch_gated_deltanet_recurrent(
                    qkv_ptr, d_lin_a_, d_lin_b_, lin.A_log, lin.dt_bias,
                    ssm_state_[lin_idx], d_lin_core_, T, s_hist, stream_, qkv_stride);
            }
            launch_rmsnorm_gated_silu(d_lin_core_, z_ptr, lin.norm_w, d_attn_out_,
                                      T, 48, 128, ModelConfig::RMS_EPS, stream_, z_stride);
            dispatch_w4a16(w_, lin.out_proj, d_attn_out_, d_proj_out_, T, stream_);
            ++lin_idx;
        } else {
            const auto& fa = lw.full;
            const __nv_bfloat16* qg_ptr = nullptr;
            const __nv_bfloat16* k_ptr = nullptr;
            const __nv_bfloat16* v_ptr = nullptr;
            int qg_stride = 12288;
            int kv_stride = 1024;
            if (w_.has_fused_qkv) {
                dispatch_w4a16(w_, fa.qkv_proj, d_norm_, d_full_qkv_, T, stream_);
                qg_ptr = d_full_qkv_;
                k_ptr = d_full_qkv_ + 12288;
                v_ptr = d_full_qkv_ + 13312;
                qg_stride = 14336;
                kv_stride = 14336;
            } else {
                dispatch_w4a16(w_, fa.q_proj, d_norm_, d_q_gate_, T, stream_);
                dispatch_w4a16(w_, fa.k_proj, d_norm_, d_k_in_, T, stream_);
                dispatch_w4a16(w_, fa.v_proj, d_norm_, d_v_in_, T, stream_);
                qg_ptr = d_q_gate_;
                k_ptr = d_k_in_;
                v_ptr = d_v_in_;
            }

            if (kv_type_ == KvCacheType::INT8) {
                launch_qk_norm_rope_split_gate_kv8(
                    qg_ptr, k_ptr, v_ptr, fa.q_norm_w, fa.k_norm_w, d_pos_arg, pos_start, T,
                    d_q_rot_, d_gate_rot_, k_cache_i8_[full_idx], v_cache_i8_[full_idx],
                    k_scale_[full_idx], v_scale_[full_idx],
                    ModelConfig::ROPE_THETA, ModelConfig::RMS_EPS, stream_,
                    qg_stride, kv_stride, d_block_table_);
                launch_gqa_attention_gated_kv8(
                    d_q_rot_, d_gate_rot_, k_cache_i8_[full_idx], v_cache_i8_[full_idx],
                    k_scale_[full_idx], v_scale_[full_idx],
                    d_pos_arg, pos_start, T, kv_hint, d_gqa_split_, d_attn_out_, stream_,
                    d_block_table_);
            } else {
                launch_qk_norm_rope_split_gate(
                    qg_ptr, k_ptr, v_ptr, fa.q_norm_w, fa.k_norm_w, d_pos_arg, pos_start, T,
                    d_q_rot_, d_gate_rot_, k_cache_[full_idx], v_cache_[full_idx],
                    ModelConfig::ROPE_THETA, ModelConfig::RMS_EPS, stream_,
                    qg_stride, kv_stride, d_block_table_);
                launch_gqa_attention_gated(
                    d_q_rot_, d_gate_rot_, k_cache_[full_idx], v_cache_[full_idx],
                    d_pos_arg, pos_start, T, kv_hint, d_gqa_split_, d_attn_out_, stream_,
                    d_block_table_);
            }
            dispatch_w4a16(w_, fa.o_proj, d_attn_out_, d_proj_out_, T, stream_);
            ++full_idx;
        }

        launch_fused_add_gemma_rmsnorm(d_proj_out_, d_x_, lw.post_norm, d_norm_,
                                       T, 5120, ModelConfig::RMS_EPS, stream_);

        if (w_.has_fused_qkv) {
            dispatch_w4a16(w_, lw.gate_up_proj, d_norm_, d_mlp_gate_up_, T, stream_);
            launch_swiglu_split(d_mlp_gate_up_, d_mlp_act_, T, 17408, stream_);
        } else {
            dispatch_w4a16(w_, lw.gate_proj, d_norm_, d_mlp_gate_, T, stream_);
            dispatch_w4a16(w_, lw.up_proj, d_norm_, d_mlp_up_, T, stream_);
            launch_swiglu(d_mlp_gate_, d_mlp_up_, d_mlp_act_, T * 17408, stream_);
        }
        dispatch_w4a16(w_, lw.down_proj, d_mlp_act_, d_proj_out_, T, stream_);
    }

    launch_fused_add_gemma_rmsnorm(d_proj_out_, d_x_, w_.final_norm, d_last_hid_,
                                   T, 5120, ModelConfig::RMS_EPS, stream_);
}

void QwenEngine::run_target_t1_graph() {
    if (!graph_t1_captured_) {
        CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
        launch_embed_lookup_w8(d_tok_ids_, 1, w_.embed_tokens.packed, w_.embed_tokens.scale,
                               d_x_, stream_);
        run_target_layers(1, 0, /*use_d_pos=*/true, /*record_hist=*/false);
        dispatch_w8a16(w_, w_.lm_head, d_last_hid_, d_logits_, 1, stream_);
        launch_argmax_bf16(d_logits_, 1, ModelConfig::VOCAB_SIZE, d_argmax_out_,
                           d_argmax_vals_, d_argmax_idxs_, stream_);
        cudaGraph_t graph = nullptr;
        CUDA_CHECK(cudaStreamEndCapture(stream_, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&graph_t1_, graph, nullptr, nullptr, 0));
        cudaGraphDestroy(graph);
        graph_t1_captured_ = true;
    }
    CUDA_CHECK(cudaGraphLaunch(graph_t1_, stream_));
}

void QwenEngine::run_target_t5_greedy_graph() {
    if (!graph_t5_greedy_captured_) {
        CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
        launch_embed_lookup_w8(d_tok_ids_, 5, w_.embed_tokens.packed, w_.embed_tokens.scale,
                               d_x_, stream_);
        run_target_layers(5, 0, /*use_d_pos=*/true, /*record_hist=*/true);
        dispatch_w8a16(w_, w_.lm_head, d_last_hid_, d_logits_, 5, stream_);
        launch_argmax_bf16(d_logits_, 5, ModelConfig::VOCAB_SIZE, d_argmax_out_,
                           d_argmax_vals_, d_argmax_idxs_, stream_);
        cudaGraph_t graph = nullptr;
        CUDA_CHECK(cudaStreamEndCapture(stream_, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&graph_t5_greedy_, graph, nullptr, nullptr, 0));
        cudaGraphDestroy(graph);
        graph_t5_greedy_captured_ = true;
    }
    CUDA_CHECK(cudaGraphLaunch(graph_t5_greedy_, stream_));
}

void QwenEngine::run_target_t5_sample_graph() {
    if (!graph_t5_sample_captured_) {
        CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
        launch_embed_lookup_w8(d_tok_ids_, 5, w_.embed_tokens.packed, w_.embed_tokens.scale,
                               d_x_, stream_);
        run_target_layers(5, 0, /*use_d_pos=*/true, /*record_hist=*/true);
        dispatch_w8a16(w_, w_.lm_head, d_last_hid_, d_logits_, 5, stream_);
        cudaGraph_t graph = nullptr;
        CUDA_CHECK(cudaStreamEndCapture(stream_, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&graph_t5_sample_, graph, nullptr, nullptr, 0));
        cudaGraphDestroy(graph);
        graph_t5_sample_captured_ = true;
    }
    CUDA_CHECK(cudaGraphLaunch(graph_t5_sample_, stream_));
}

void QwenEngine::emit_mtp_t1_ops() {
    const auto& m = w_.mtp;
    launch_embed_lookup_w8(d_mtp_tok_in_, 1, w_.embed_tokens.packed, w_.embed_tokens.scale,
                           d_mtp_emb_, stream_);
    launch_concat_normed_mtp(d_mtp_emb_, m.pre_fc_norm_emb, d_mtp_hid_in_, m.pre_fc_norm_hid,
                             d_mtp_cat_, 1, 5120, ModelConfig::RMS_EPS, stream_);
    dispatch_w8a16(w_, m.fc, d_mtp_cat_, d_mtp_hid_, 1, stream_);
    launch_gemma_rmsnorm(d_mtp_hid_, m.input_norm, d_norm_, 1, 5120, ModelConfig::RMS_EPS, stream_);
    dispatch_w8a16(w_, m.q_proj, d_norm_, d_q_gate_, 1, stream_);
    dispatch_w8a16(w_, m.k_proj, d_norm_, d_k_in_, 1, stream_);
    dispatch_w8a16(w_, m.v_proj, d_norm_, d_v_in_, 1, stream_);
    if (kv_type_ == KvCacheType::INT8) {
        launch_qk_norm_rope_split_gate_kv8(
            d_q_gate_, d_k_in_, d_v_in_, m.q_norm_w, m.k_norm_w, d_mtp_pos_in_, 0, 1,
            d_q_rot_, d_gate_rot_, mtp_k_cache_i8_, mtp_v_cache_i8_,
            mtp_k_scale_, mtp_v_scale_, ModelConfig::ROPE_THETA, ModelConfig::RMS_EPS, stream_,
            12288, 1024, d_block_table_);
        launch_gqa_attention_gated_kv8(
            d_q_rot_, d_gate_rot_, mtp_k_cache_i8_, mtp_v_cache_i8_,
            mtp_k_scale_, mtp_v_scale_, d_mtp_pos_in_, 0, 1, max_ctx_,
            d_gqa_split_, d_attn_out_, stream_, d_block_table_);
    } else {
        launch_qk_norm_rope_split_gate(
            d_q_gate_, d_k_in_, d_v_in_, m.q_norm_w, m.k_norm_w, d_mtp_pos_in_, 0, 1,
            d_q_rot_, d_gate_rot_, mtp_k_cache_, mtp_v_cache_,
            ModelConfig::ROPE_THETA, ModelConfig::RMS_EPS, stream_,
            12288, 1024, d_block_table_);
        launch_gqa_attention_gated(
            d_q_rot_, d_gate_rot_, mtp_k_cache_, mtp_v_cache_,
            d_mtp_pos_in_, 0, 1, max_ctx_, d_gqa_split_, d_attn_out_, stream_, d_block_table_);
    }
    dispatch_w8a16(w_, m.o_proj, d_attn_out_, d_proj_out_, 1, stream_);
    launch_fused_add_gemma_rmsnorm(d_proj_out_, d_mtp_hid_, m.post_norm, d_norm_,
                                   1, 5120, ModelConfig::RMS_EPS, stream_);
    dispatch_w8a16(w_, m.gate_proj, d_norm_, d_mlp_gate_, 1, stream_);
    dispatch_w8a16(w_, m.up_proj, d_norm_, d_mlp_up_, 1, stream_);
    launch_swiglu(d_mlp_gate_, d_mlp_up_, d_mlp_act_, 17408, stream_);
    dispatch_w8a16(w_, m.down_proj, d_mlp_act_, d_proj_out_, 1, stream_);
    launch_fused_add_gemma_rmsnorm(d_proj_out_, d_mtp_hid_, m.norm_w, d_mtp_out_,
                                   1, 5120, ModelConfig::RMS_EPS, stream_);
    dispatch_w8a16(w_, m.draft_lm_head, d_mtp_out_, d_mtp_logits_, 1, stream_);
}

void QwenEngine::run_mtp_t1_graph() {
    if (!graph_mtp_t1_captured_) {
        CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
        emit_mtp_t1_ops();
        cudaGraph_t graph = nullptr;
        CUDA_CHECK(cudaStreamEndCapture(stream_, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&graph_mtp_t1_, graph, nullptr, nullptr, 0));
        cudaGraphDestroy(graph);
        graph_mtp_t1_captured_ = true;
    }
    CUDA_CHECK(cudaGraphLaunch(graph_mtp_t1_, stream_));
}

void QwenEngine::run_mtp_draft3_greedy_graph() {
    if (!graph_mtp_draft3_greedy_captured_) {
        CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
        for (int d = 1; d <= 3; ++d) {
            emit_mtp_t1_ops();
            launch_argmax_bf16(d_mtp_logits_, 1, ModelConfig::MTP_DRAFT_VOCAB, d_argmax_out_,
                               d_argmax_vals_, d_argmax_idxs_, stream_);
            launch_map_draft_id(d_argmax_out_, w_.mtp.draft_vocab_ids, d_tok_ids_ + (d + 1), stream_);
            if (d < 3) {
                CUDA_CHECK(cudaMemcpyAsync(d_mtp_tok_in_, d_tok_ids_ + (d + 1), sizeof(int32_t),
                                           cudaMemcpyDeviceToDevice, stream_));
                CUDA_CHECK(cudaMemcpyAsync(d_mtp_hid_in_, d_mtp_out_, 5120ULL * sizeof(__nv_bfloat16),
                                           cudaMemcpyDeviceToDevice, stream_));
                launch_inc_int32(d_mtp_pos_in_, 1, stream_);
            }
        }
        cudaGraph_t graph = nullptr;
        CUDA_CHECK(cudaStreamEndCapture(stream_, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&graph_mtp_draft3_greedy_, graph, nullptr, nullptr, 0));
        cudaGraphDestroy(graph);
        graph_mtp_draft3_greedy_captured_ = true;
    }
    CUDA_CHECK(cudaGraphLaunch(graph_mtp_draft3_greedy_, stream_));
}

void QwenEngine::forward_tokens(const int32_t* h_tokens, int T, bool compute_last_logits,
                                bool all_logits) {
    if (T <= 0) return;
    if (cur_pos_ + T > max_ctx_) {
        throw std::runtime_error("Context length exceeded max_ctx");
    }

    active_tokens_.resize(cur_pos_);
    ensure_blocks_writable(cur_pos_, T, w_.mtp.loaded);

    int offset = 0;
    while (offset < T) {
        int c = std::min(T - offset, MAX_CHUNK);
        bool is_last_chunk = (offset + c == T);
        CUDA_CHECK(cudaMemcpyAsync(d_tok_ids_, h_tokens + offset,
                                   c * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        launch_embed_lookup_w8(d_tok_ids_, c, w_.embed_tokens.packed, w_.embed_tokens.scale,
                               d_x_, stream_);
        run_target_layers(c, cur_pos_, /*use_d_pos=*/false, /*record_hist=*/false);
        cur_pos_ += c;
        for (int i = 0; i < c; ++i) {
            active_tokens_.push_back(h_tokens[offset + i]);
            mark_seen_token(h_tokens[offset + i]);
        }
        CUDA_CHECK(cudaMemcpyAsync(d_cur_last_hid_,
                                   d_last_hid_ + static_cast<int64_t>(c - 1) * 5120,
                                   5120ULL * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));

        if (is_last_chunk && compute_last_logits) {
            if (all_logits && c <= 6) {
                dispatch_w8a16(w_, w_.lm_head, d_last_hid_, d_logits_, c, stream_);
            } else {
                const __nv_bfloat16* last_row = d_last_hid_ + static_cast<int64_t>(c - 1) * 5120;
                dispatch_w8a16(w_, w_.lm_head, last_row, d_logits_, 1, stream_);
            }
        }
        offset += c;
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

std::vector<std::pair<int32_t, float>> QwenEngine::top_logprobs(int k, int row_idx) {
    const __nv_bfloat16* row = d_logits_ + static_cast<int64_t>(row_idx) * ModelConfig::VOCAB_SIZE;
    launch_bf16_to_f32(row, d_logits_f32_, ModelConfig::VOCAB_SIZE, stream_);
    std::vector<float> logits(ModelConfig::VOCAB_SIZE);
    CUDA_CHECK(cudaMemcpyAsync(logits.data(), d_logits_f32_,
                               ModelConfig::VOCAB_SIZE * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    float mx = *std::max_element(logits.begin(), logits.end());
    double sum_exp = 0.0;
    for (float v : logits) sum_exp += std::exp(static_cast<double>(v - mx));
    double log_z = mx + std::log(sum_exp);

    std::vector<int32_t> idx(ModelConfig::VOCAB_SIZE);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                      [&](int32_t a, int32_t b) { return logits[a] > logits[b]; });
    std::vector<std::pair<int32_t, float>> res;
    res.reserve(k);
    for (int i = 0; i < k; ++i) {
        int32_t id = idx[i];
        res.emplace_back(id, static_cast<float>(logits[id] - log_z));
    }
    return res;
}

void QwenEngine::sample_target_probs_row(
    int row_idx, const GenParams& params, uint64_t& rng_state,
    const float* override_probs, const float* fallback_probs,
    int32_t& out_tok, float& out_prob) {
    float* prob_row = override_probs
        ? const_cast<float*>(override_probs)
        : (d_probs_f32_ + static_cast<int64_t>(row_idx) * ModelConfig::VOCAB_SIZE);

    if (!override_probs) {
        __nv_bfloat16* lrow = d_logits_ + static_cast<int64_t>(row_idx) * ModelConfig::VOCAB_SIZE;
        if (params.repetition_penalty != 1.0f || params.presence_penalty != 0.0f) {
            launch_apply_penalties_bf16(lrow, 1, ModelConfig::VOCAB_SIZE,
                                        d_seen_toks_, static_cast<int>(unique_seen_toks_.size()),
                                        params.repetition_penalty, params.presence_penalty, stream_);
        }
        launch_softmax_probs_bf16(lrow, prob_row, 1, ModelConfig::VOCAB_SIZE,
                                  1.0f / params.temperature, params.min_p,
                                  d_sample_scratch_, stream_);
        if (params.top_p < 0.9999f || (params.top_k > 0 && params.top_k < ModelConfig::VOCAB_SIZE)) {
            launch_topk_topp_filter_probs(prob_row, 1, ModelConfig::VOCAB_SIZE,
                                          params.top_k, params.top_p, d_sample_scratch_, stream_);
        }
    }

    float u = static_cast<float>(rand_uniform01(rng_state));
    launch_sample_from_probs(prob_row, fallback_probs, ModelConfig::VOCAB_SIZE, u, nullptr,
                             d_sample_tok_, d_sample_prob_, d_sample_scratch_, stream_);
    CUDA_CHECK(cudaMemcpyAsync(&out_tok, d_sample_tok_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(&out_prob, d_sample_prob_, sizeof(float), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void QwenEngine::run_mtp_forward_and_draft(
    const int32_t* h_toks, const __nv_bfloat16* d_prev_hids,
    int T, int pos_start, const GenParams* samp, uint64_t* rng_state,
    int draft_slot, int32_t& out_draft_tok, float& out_draft_prob) {
    const auto& m = w_.mtp;
    CUDA_CHECK(cudaMemcpyAsync(d_tok_ids_, h_toks, T * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    launch_embed_lookup_w8(d_tok_ids_, T, w_.embed_tokens.packed, w_.embed_tokens.scale,
                           d_mtp_emb_, stream_);
    launch_concat_normed_mtp(d_mtp_emb_, m.pre_fc_norm_emb, d_prev_hids, m.pre_fc_norm_hid,
                             d_mtp_cat_, T, 5120, ModelConfig::RMS_EPS, stream_);
    dispatch_w8a16(w_, m.fc, d_mtp_cat_, d_mtp_hid_, T, stream_);

    launch_gemma_rmsnorm(d_mtp_hid_, m.input_norm, d_norm_, T, 5120, ModelConfig::RMS_EPS, stream_);
    dispatch_w8a16(w_, m.q_proj, d_norm_, d_q_gate_, T, stream_);
    dispatch_w8a16(w_, m.k_proj, d_norm_, d_k_in_, T, stream_);
    dispatch_w8a16(w_, m.v_proj, d_norm_, d_v_in_, T, stream_);
    if (kv_type_ == KvCacheType::INT8) {
        launch_qk_norm_rope_split_gate_kv8(
            d_q_gate_, d_k_in_, d_v_in_, m.q_norm_w, m.k_norm_w, nullptr, pos_start, T,
            d_q_rot_, d_gate_rot_, mtp_k_cache_i8_, mtp_v_cache_i8_,
            mtp_k_scale_, mtp_v_scale_, ModelConfig::ROPE_THETA, ModelConfig::RMS_EPS, stream_,
            12288, 1024, d_block_table_);
        launch_gqa_attention_gated_kv8(
            d_q_rot_, d_gate_rot_, mtp_k_cache_i8_, mtp_v_cache_i8_,
            mtp_k_scale_, mtp_v_scale_, nullptr, pos_start, T, pos_start + T,
            d_gqa_split_, d_attn_out_, stream_, d_block_table_);
    } else {
        launch_qk_norm_rope_split_gate(
            d_q_gate_, d_k_in_, d_v_in_, m.q_norm_w, m.k_norm_w, nullptr, pos_start, T,
            d_q_rot_, d_gate_rot_, mtp_k_cache_, mtp_v_cache_,
            ModelConfig::ROPE_THETA, ModelConfig::RMS_EPS, stream_,
            12288, 1024, d_block_table_);
        launch_gqa_attention_gated(
            d_q_rot_, d_gate_rot_, mtp_k_cache_, mtp_v_cache_,
            nullptr, pos_start, T, pos_start + T, d_gqa_split_, d_attn_out_, stream_, d_block_table_);
    }
    dispatch_w8a16(w_, m.o_proj, d_attn_out_, d_proj_out_, T, stream_);

    launch_fused_add_gemma_rmsnorm(d_proj_out_, d_mtp_hid_, m.post_norm, d_norm_,
                                   T, 5120, ModelConfig::RMS_EPS, stream_);
    dispatch_w8a16(w_, m.gate_proj, d_norm_, d_mlp_gate_, T, stream_);
    dispatch_w8a16(w_, m.up_proj, d_norm_, d_mlp_up_, T, stream_);
    launch_swiglu(d_mlp_gate_, d_mlp_up_, d_mlp_act_, T * 17408, stream_);
    dispatch_w8a16(w_, m.down_proj, d_mlp_act_, d_proj_out_, T, stream_);

    launch_fused_add_gemma_rmsnorm(d_proj_out_, d_mtp_hid_, m.norm_w, d_mtp_out_,
                                   T, 5120, ModelConfig::RMS_EPS, stream_);

    if (draft_slot < 0) {
        out_draft_tok = 0;
        out_draft_prob = 1.0f;
        return;
    }

    const __nv_bfloat16* last_out = d_mtp_out_ + static_cast<int64_t>(T - 1) * 5120;
    dispatch_w8a16(w_, m.draft_lm_head, last_out, d_mtp_logits_, 1, stream_);

    if (samp != nullptr && samp->temperature > 0.0f && rng_state != nullptr) {
        float* q_row = d_mtp_probs_f32_ + static_cast<int64_t>(draft_slot) * ModelConfig::MTP_DRAFT_VOCAB;
        launch_softmax_probs_bf16(d_mtp_logits_, q_row, 1, ModelConfig::MTP_DRAFT_VOCAB,
                                  1.0f / samp->temperature, samp->min_p, d_sample_scratch_, stream_);
        if (samp->top_p < 0.9999f || (samp->top_k > 0 && samp->top_k < ModelConfig::MTP_DRAFT_VOCAB)) {
            launch_topk_topp_filter_probs(q_row, 1, ModelConfig::MTP_DRAFT_VOCAB,
                                          samp->top_k, samp->top_p, d_sample_scratch_, stream_);
        }
        float u = static_cast<float>(rand_uniform01(*rng_state));
        launch_sample_from_probs(q_row, nullptr, ModelConfig::MTP_DRAFT_VOCAB, u, nullptr,
                                 d_sample_tok_, d_sample_prob_, d_sample_scratch_, stream_);
        launch_map_draft_id(d_sample_tok_, m.draft_vocab_ids, d_argmax_out_, stream_);
        CUDA_CHECK(cudaMemcpyAsync(&out_draft_tok, d_argmax_out_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaMemcpyAsync(&out_draft_prob, d_sample_prob_, sizeof(float), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
    } else {
        launch_argmax_bf16(d_mtp_logits_, 1, ModelConfig::MTP_DRAFT_VOCAB, d_argmax_out_,
                           d_argmax_vals_, d_argmax_idxs_, stream_);
        launch_map_draft_id(d_argmax_out_, m.draft_vocab_ids, d_sample_tok_, stream_);
        CUDA_CHECK(cudaMemcpyAsync(&out_draft_tok, d_sample_tok_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        out_draft_prob = 1.0f;
    }
}

GenStats QwenEngine::generate(
    const std::vector<int32_t>& prompt_tokens,
    const GenParams& params,
    std::vector<int32_t>& out_tokens,
    const std::function<bool(int32_t tok, const std::string& text_chunk)>& on_piece) {
    GenStats stats;
    stats.prompt_tokens = static_cast<int>(prompt_tokens.size());
    out_tokens.clear();
    if (prompt_tokens.empty() || params.max_tokens <= 0) return stats;

    auto t_start = std::chrono::steady_clock::now();
    int N = static_cast<int>(prompt_tokens.size());
    if (N >= max_ctx_) {
        throw std::runtime_error("Prompt length exceeded max_ctx");
    }

    int use_mtp = (params.mtp_steps > 0 && w_.mtp.loaded) ? 4 : 0;

    // 1. Multi-session paged prefix cache resolution (compare live state + all checkpoints)
    int cached = 0;
    prune_invalid_checkpoints();
    if (params.enable_prefix_cache) {
        size_t live_lcp = common_prefix_len(active_tokens_, prompt_tokens);
        if (live_lcp >= static_cast<size_t>(N)) live_lcp = static_cast<size_t>(N - 1);
        bool live_ok = (live_lcp > 0 && static_cast<int>(live_lcp) == cur_pos_ &&
                        (!use_mtp || mtp_kv_valid_len_ >= cur_pos_ - 1));

        const PrefixCheckpoint* best = nullptr;
        size_t best_len = live_ok ? live_lcp : 0;
        for (const auto& ck : prefix_checkpoints_) {
            if (use_mtp && !ck.has_mtp_kv) continue;
            size_t ck_lcp = common_prefix_len(ck.tokens, prompt_tokens);
            if (ck_lcp == ck.tokens.size() && ck_lcp < static_cast<size_t>(N) && ck_lcp > best_len) {
                best = &ck;
                best_len = ck_lcp;
            }
        }

        if (best != nullptr) {
            const_cast<PrefixCheckpoint*>(best)->lru_tick = ++lru_clock_;
            restore_prefix_checkpoint(*best);
            cached = cur_pos_;
        } else if (live_ok) {
            cached = cur_pos_;
        } else {
            reset_state();
            cached = 0;
        }
    } else {
        reset_state();
        cached = 0;
    }

    stats.cached_tokens = cached;
    active_tokens_.resize(cur_pos_);
    if (cur_pos_ == 0) {
        mtp_kv_valid_len_ = 0;
        mtp_last_synced_tok_ = -1;
    }

    int seen_uploaded = 0;
    bool need_penalties = (params.temperature > 0.0f) &&
                          (params.repetition_penalty != 1.0f || params.presence_penalty != 0.0f);
    if (need_penalties) {
        sync_seen_tokens_from_prefix(active_tokens_);
        upload_new_seen_tokens(seen_uploaded);
    }

    // Locate natural end of system turn (`<|im_start|>system ... <|im_end|>\n`) for sticky system checkpoint
    int sys_boundary = -1;
    if (prefix_cache_slots_ > 0 && N > 128 && prompt_tokens[0] == Tokenizer::TOK_IM_START) {
        for (int i = 1; i < N - 1; ++i) {
            if (prompt_tokens[i] == Tokenizer::TOK_IM_END) {
                int cand = (i + 1 < N && prompt_tokens[i + 1] == 198) ? (i + 2) : (i + 1);
                if (cand >= 128 && cand > cached && cand < N) sys_boundary = cand;
                break;
            }
        }
    }

    // 2. Chunked prefill of [cached .. N - 1]
    uint64_t rng = params.seed;
    int32_t next_tok = 0;
    int32_t drafts[4] = {};
    float draft_probs[4] = {};
    int last_ckpt_pos = cached;
    int32_t dummy_tok = 0;
    float dummy_prob = 0.0f;

    int offset = cached;
    while (offset < N) {
        int max_step = MAX_CHUNK;
        if (sys_boundary > offset && offset + max_step > sys_boundary) {
            max_step = sys_boundary - offset;
        }
        int c = std::min(N - offset, max_step);
        bool is_last = (offset + c == N);
        int chunk_pos = cur_pos_;

        ensure_blocks_writable(chunk_pos, c, (use_mtp > 0 || w_.mtp.loaded));

        if (use_mtp > 0 && chunk_pos > 0) {
            if (mtp_kv_valid_len_ < chunk_pos ||
                (mtp_kv_valid_len_ == chunk_pos && mtp_last_synced_tok_ != prompt_tokens[chunk_pos])) {
                int32_t bridge_tok = prompt_tokens[chunk_pos];
                run_mtp_forward_and_draft(&bridge_tok, d_cur_last_hid_, 1, chunk_pos - 1,
                                          nullptr, nullptr, -1, dummy_tok, dummy_prob);
                mtp_kv_valid_len_ = chunk_pos;
                mtp_last_synced_tok_ = bridge_tok;
            }
        }

        CUDA_CHECK(cudaMemcpyAsync(d_tok_ids_, prompt_tokens.data() + offset,
                                   c * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        launch_embed_lookup_w8(d_tok_ids_, c, w_.embed_tokens.packed, w_.embed_tokens.scale,
                               d_x_, stream_);
        run_target_layers(c, chunk_pos, false, false);
        cur_pos_ += c;
        for (int i = 0; i < c; ++i) {
            active_tokens_.push_back(prompt_tokens[offset + i]);
            if (need_penalties) mark_seen_token(prompt_tokens[offset + i]);
        }
        CUDA_CHECK(cudaMemcpyAsync(d_cur_last_hid_,
                                   d_last_hid_ + static_cast<int64_t>(c - 1) * 5120,
                                   5120ULL * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));

        if (use_mtp > 0 && c > 1) {
            run_mtp_forward_and_draft(prompt_tokens.data() + offset + 1, d_last_hid_,
                                      c - 1, chunk_pos, nullptr, nullptr, -1,
                                      dummy_tok, dummy_prob);
            mtp_kv_valid_len_ = cur_pos_ - 1;
            mtp_last_synced_tok_ = -1;
        } else if (use_mtp > 0) {
            mtp_kv_valid_len_ = cur_pos_ - 1;
            mtp_last_synced_tok_ = -1;
        }

        bool at_sys = (cur_pos_ == sys_boundary);
        bool at_step = (cur_pos_ - last_ckpt_pos >= 4096);
        bool at_tail = (is_last && c >= 64);
        if (prefix_cache_slots_ > 0 && params.enable_prefix_cache && (at_sys || at_step || at_tail)) {
            save_prefix_checkpoint(active_tokens_, (use_mtp > 0), (at_sys || at_step));
            last_ckpt_pos = cur_pos_;
        }

        if (is_last) {
            if (need_penalties) upload_new_seen_tokens(seen_uploaded);
            dispatch_w8a16(w_, w_.lm_head, d_cur_last_hid_, d_logits_, 1, stream_);
            if (params.temperature <= 0.0f) {
                launch_argmax_bf16(d_logits_, 1, ModelConfig::VOCAB_SIZE, d_argmax_out_,
                                   d_argmax_vals_, d_argmax_idxs_, stream_);
                CUDA_CHECK(cudaMemcpyAsync(&next_tok, d_argmax_out_, sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, stream_));
                CUDA_CHECK(cudaStreamSynchronize(stream_));
            } else {
                float p_dummy = 0.0f;
                sample_target_probs_row(0, params, rng, nullptr, nullptr, next_tok, p_dummy);
            }

            if (use_mtp > 0) {
                run_mtp_forward_and_draft(&next_tok, d_cur_last_hid_, 1, cur_pos_ - 1,
                                          &params, &rng, 0, drafts[0], draft_probs[0]);
                mtp_kv_valid_len_ = cur_pos_;
                mtp_last_synced_tok_ = next_tok;
            }
        }
        offset += c;
    }

    auto t_prefill = std::chrono::steady_clock::now();
    stats.prefill_ms = std::chrono::duration<double, std::milli>(t_prefill - t_start).count();
    stats.first_token_ms = stats.prefill_ms;

    // 3. Emit + stop-sequence detection
    std::string accum_text;
    size_t max_stop_len = 0;
    for (const auto& s : params.stop_sequences) {
        if (s.size() > max_stop_len) max_stop_len = s.size();
    }
    StreamUtf8Decoder utf8_dec;
    auto emit = [&](int32_t tok) -> bool {
        out_tokens.push_back(tok);
        stats.gen_tokens++;
        if (params.stop_on_eos && tok_.is_eos(tok)) return false;

        std::string piece = utf8_dec.push_token(tok_, tok, true);
        if (max_stop_len > 0 && !piece.empty()) {
            accum_text += piece;
            size_t scan_from = (accum_text.size() > max_stop_len + piece.size() + 8)
                ? (accum_text.size() - max_stop_len - piece.size() - 8) : 0;
            for (const auto& st : params.stop_sequences) {
                if (!st.empty() && accum_text.find(st, scan_from) != std::string::npos) {
                    stats.stopped_by_stop_seq = true;
                    if (on_piece) on_piece(tok, piece);
                    return false;
                }
            }
        }
        if (on_piece && !on_piece(tok, piece)) return false;
        return true;
    };

    if (!emit(next_tok) || stats.gen_tokens >= params.max_tokens) {
        if (on_piece) {
            std::string tail = utf8_dec.flush();
            if (!tail.empty()) on_piece(-1, tail);
        }
        if (prefix_cache_slots_ > 0 && params.enable_prefix_cache && cur_pos_ >= 64 &&
            cur_pos_ > last_ckpt_pos) {
            save_prefix_checkpoint(active_tokens_, (use_mtp > 0), false);
        }
        stats.decode_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_prefill).count();
        return stats;
    }

    if (use_mtp == 0) {
        while (stats.gen_tokens < params.max_tokens && cur_pos_ < max_ctx_) {
            ensure_blocks_writable(cur_pos_, 1, w_.mtp.loaded);
            CUDA_CHECK(cudaMemcpyAsync(d_tok_ids_, &next_tok, sizeof(int32_t),
                                       cudaMemcpyHostToDevice, stream_));
            CUDA_CHECK(cudaMemcpyAsync(d_pos_, &cur_pos_, sizeof(int32_t),
                                       cudaMemcpyHostToDevice, stream_));
            run_target_t1_graph();
            active_tokens_.push_back(next_tok);
            cur_pos_ += 1;
            CUDA_CHECK(cudaMemcpyAsync(d_cur_last_hid_, d_last_hid_,
                                       5120ULL * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));
            if (need_penalties) {
                mark_seen_token(next_tok);
                upload_new_seen_tokens(seen_uploaded);
            }

            if (params.temperature <= 0.0f) {
                CUDA_CHECK(cudaMemcpyAsync(&next_tok, d_argmax_out_, sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, stream_));
                CUDA_CHECK(cudaStreamSynchronize(stream_));
            } else {
                float p_dummy = 0.0f;
                sample_target_probs_row(0, params, rng, nullptr, nullptr, next_tok, p_dummy);
            }
            if (!emit(next_tok)) break;
        }
    } else {
        constexpr int K = 4;
        constexpr int T_ver = 5;
        bool prof = (std::getenv("QWEN_PROFILE") != nullptr);
        double prof_draft = 0, prof_ver = 0, prof_rb = 0, prof_sync = 0;
        int prof_steps = 0;

        while (stats.gen_tokens < params.max_tokens && cur_pos_ + T_ver <= max_ctx_) {
            auto tp0 = std::chrono::steady_clock::now();
            ensure_blocks_writable(cur_pos_, T_ver, true);

            int accepted = 0;
            bool stopped = false;
            int32_t ver_init[2] = {next_tok, drafts[0]};
            int pos_before = cur_pos_;
            auto tp1 = tp0;

            if (params.temperature <= 0.0f) {
                CUDA_CHECK(cudaMemcpyAsync(d_tok_ids_, ver_init, 2 * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
                CUDA_CHECK(cudaMemcpyAsync(d_mtp_tok_in_, &drafts[0], sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
                CUDA_CHECK(cudaMemcpyAsync(d_mtp_pos_in_, &pos_before, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
                CUDA_CHECK(cudaMemcpyAsync(d_pos_, &pos_before, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
                CUDA_CHECK(cudaMemcpyAsync(d_mtp_hid_in_, d_mtp_out_,
                                           5120ULL * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));

                run_mtp_draft3_greedy_graph();
                if (prof) {
                    CUDA_CHECK(cudaStreamSynchronize(stream_));
                    tp1 = std::chrono::steady_clock::now();
                }
                stats.draft_proposed += K;

                run_target_t5_greedy_graph();
                int32_t target_picks[6] = {};
                CUDA_CHECK(cudaMemcpyAsync(drafts + 1, d_tok_ids_ + 2, 3 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
                CUDA_CHECK(cudaMemcpyAsync(target_picks, d_argmax_out_, T_ver * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
                CUDA_CHECK(cudaStreamSynchronize(stream_));
                auto tp2 = std::chrono::steady_clock::now();
                if (prof) {
                    prof_draft += std::chrono::duration<double, std::milli>(tp1 - tp0).count();
                    prof_ver += std::chrono::duration<double, std::milli>(tp2 - tp1).count();
                }

                for (int d = 0; d < K; ++d) {
                    if (target_picks[d] == drafts[d]) {
                        ++accepted;
                        stats.draft_accepted++;
                        if (!emit(drafts[d]) || stats.gen_tokens >= params.max_tokens) {
                            stopped = true;
                            break;
                        }
                    } else {
                        break;
                    }
                }
                if (!stopped && stats.gen_tokens < params.max_tokens) {
                    next_tok = target_picks[accepted];
                    if (!emit(next_tok) || stats.gen_tokens >= params.max_tokens) {
                        stopped = true;
                    }
                }
            } else {
                float h_u[3];
                for (int d = 0; d < 3; ++d) h_u[d] = static_cast<float>(rand_uniform01(rng));
                CUDA_CHECK(cudaMemcpyAsync(d_draft_u_, h_u, 3 * sizeof(float), cudaMemcpyHostToDevice, stream_));
                CUDA_CHECK(cudaMemcpyAsync(d_tok_ids_, ver_init, 2 * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
                CUDA_CHECK(cudaMemcpyAsync(d_mtp_tok_in_, &drafts[0], sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
                CUDA_CHECK(cudaMemcpyAsync(d_mtp_pos_in_, &pos_before, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
                CUDA_CHECK(cudaMemcpyAsync(d_pos_, &pos_before, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
                CUDA_CHECK(cudaMemcpyAsync(d_mtp_hid_in_, d_mtp_out_,
                                           5120ULL * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));

                for (int d = 1; d < K; ++d) {
                    run_mtp_t1_graph();
                    float* q_row = d_mtp_probs_f32_ + static_cast<int64_t>(d) * ModelConfig::MTP_DRAFT_VOCAB;
                    launch_softmax_probs_bf16(d_mtp_logits_, q_row, 1, ModelConfig::MTP_DRAFT_VOCAB,
                                              1.0f / params.temperature, params.min_p, d_sample_scratch_, stream_);
                    if (params.top_p < 0.9999f || (params.top_k > 0 && params.top_k < ModelConfig::MTP_DRAFT_VOCAB)) {
                        launch_topk_topp_filter_probs(q_row, 1, ModelConfig::MTP_DRAFT_VOCAB,
                                                      params.top_k, params.top_p, d_sample_scratch_, stream_);
                    }
                    launch_sample_from_probs(q_row, nullptr, ModelConfig::MTP_DRAFT_VOCAB, 0.0f,
                                             d_draft_u_ + (d - 1), d_sample_tok_, d_draft_probs_ + d,
                                             d_sample_scratch_, stream_);
                    launch_map_draft_id(d_sample_tok_, w_.mtp.draft_vocab_ids, d_tok_ids_ + (d + 1), stream_);
                    if (d + 1 < K) {
                        CUDA_CHECK(cudaMemcpyAsync(d_mtp_tok_in_, d_tok_ids_ + (d + 1), sizeof(int32_t),
                                                   cudaMemcpyDeviceToDevice, stream_));
                        CUDA_CHECK(cudaMemcpyAsync(d_mtp_hid_in_, d_mtp_out_, 5120ULL * sizeof(__nv_bfloat16),
                                                   cudaMemcpyDeviceToDevice, stream_));
                        launch_inc_int32(d_mtp_pos_in_, 1, stream_);
                    }
                }
                if (prof) {
                    CUDA_CHECK(cudaStreamSynchronize(stream_));
                    tp1 = std::chrono::steady_clock::now();
                }
                stats.draft_proposed += K;

                run_target_t5_sample_graph();
                if (need_penalties) {
                    upload_new_seen_tokens(seen_uploaded);
                    launch_apply_penalties_bf16(d_logits_, T_ver, ModelConfig::VOCAB_SIZE,
                                                d_seen_toks_, static_cast<int>(unique_seen_toks_.size()),
                                                params.repetition_penalty, params.presence_penalty, stream_);
                }
                launch_softmax_probs_bf16(d_logits_, d_probs_f32_, T_ver, ModelConfig::VOCAB_SIZE,
                                          1.0f / params.temperature, params.min_p,
                                          d_sample_scratch_, stream_);
                if (params.top_p < 0.9999f || (params.top_k > 0 && params.top_k < ModelConfig::VOCAB_SIZE)) {
                    launch_topk_topp_filter_probs(d_probs_f32_, T_ver, ModelConfig::VOCAB_SIZE,
                                                  params.top_k, params.top_p, d_sample_scratch_, stream_);
                }
                launch_gather_draft_probs(d_probs_f32_, d_tok_ids_ + 1, d_ver_p_, K, ModelConfig::VOCAB_SIZE, stream_);

                float p_ver[4] = {};
                CUDA_CHECK(cudaMemcpyAsync(drafts + 1, d_tok_ids_ + 2, 3 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
                CUDA_CHECK(cudaMemcpyAsync(draft_probs + 1, d_draft_probs_ + 1, 3 * sizeof(float), cudaMemcpyDeviceToHost, stream_));
                CUDA_CHECK(cudaMemcpyAsync(p_ver, d_ver_p_, K * sizeof(float), cudaMemcpyDeviceToHost, stream_));
                CUDA_CHECK(cudaStreamSynchronize(stream_));
                auto tp2 = std::chrono::steady_clock::now();
                if (prof) {
                    prof_draft += std::chrono::duration<double, std::milli>(tp1 - tp0).count();
                    prof_ver += std::chrono::duration<double, std::milli>(tp2 - tp1).count();
                }

                for (int d = 0; d < K; ++d) {
                    float p = p_ver[d];
                    float q = draft_probs[d];
                    double u = rand_uniform01(rng);
                    bool acc = (q <= 0.0f) ? (p > 0.0f) : (u * static_cast<double>(q) < static_cast<double>(p));
                    if (acc) {
                        ++accepted;
                        stats.draft_accepted++;
                        if (!emit(drafts[d]) || stats.gen_tokens >= params.max_tokens) {
                            stopped = true;
                            break;
                        }
                    } else {
                        break;
                    }
                }
                if (!stopped && stats.gen_tokens < params.max_tokens) {
                    float p_dummy = 0.0f;
                    if (accepted == K) {
                        sample_target_probs_row(K, params, rng,
                                                d_probs_f32_ + static_cast<int64_t>(K) * ModelConfig::VOCAB_SIZE,
                                                nullptr, next_tok, p_dummy);
                    } else {
                        const float* target_row = d_probs_f32_ + static_cast<int64_t>(accepted) * ModelConfig::VOCAB_SIZE;
                        const float* draft_row = d_mtp_probs_f32_ + static_cast<int64_t>(accepted) * ModelConfig::MTP_DRAFT_VOCAB;
                        launch_residual_probs(target_row, draft_row, w_.mtp.draft_vocab_ids,
                                              ModelConfig::VOCAB_SIZE, ModelConfig::MTP_DRAFT_VOCAB,
                                              d_residual_row_, stream_);
                        sample_target_probs_row(accepted, params, rng, d_residual_row_, target_row,
                                                next_tok, p_dummy);
                    }
                    if (!emit(next_tok) || stats.gen_tokens >= params.max_tokens) {
                        stopped = true;
                    }
                }
            }

            auto tp2_done = std::chrono::steady_clock::now();
            int keep_steps = accepted + 1;
            int hist_slot = keep_steps - 1;
            int32_t ver_toks[5] = {ver_init[0], drafts[0], drafts[1], drafts[2], drafts[3]};
            for (int i = 0; i < keep_steps; ++i) {
                active_tokens_.push_back(ver_toks[i]);
                if (need_penalties) mark_seen_token(ver_toks[i]);
            }
            if (need_penalties && !stopped) mark_seen_token(next_tok);
            cur_pos_ += keep_steps;

            CUDA_CHECK(cudaMemcpyAsync(d_cur_last_hid_,
                                       d_last_hid_ + static_cast<int64_t>(hist_slot) * 5120,
                                       5120ULL * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));

            if (keep_steps < T_ver) {
                size_t conv_bytes = 10240ULL * 3 * sizeof(__nv_bfloat16);
                size_t ssm_bytes = 48ULL * 128 * 128 * sizeof(float);
                for (int i = 0; i < ModelConfig::NUM_LINEAR; ++i) {
                    CUDA_CHECK(cudaMemcpyAsync(
                        conv_state_[i],
                        conv_hist_ + (i * 4ULL + hist_slot) * 10240 * 3,
                        conv_bytes, cudaMemcpyDeviceToDevice, stream_));
                    CUDA_CHECK(cudaMemcpyAsync(
                        ssm_state_[i],
                        ssm_hist_ + (i * 4ULL + hist_slot) * 48 * 128 * 128,
                        ssm_bytes, cudaMemcpyDeviceToDevice, stream_));
                }
            }
            if (prof) CUDA_CHECK(cudaStreamSynchronize(stream_));
            auto tp3 = std::chrono::steady_clock::now();

            if (stopped) {
                if (accepted > 0) {
                    run_mtp_forward_and_draft(drafts, d_last_hid_, accepted, pos_before,
                                              nullptr, nullptr, -1, dummy_tok, dummy_prob);
                    mtp_kv_valid_len_ = pos_before + accepted;
                } else {
                    mtp_kv_valid_len_ = pos_before;
                }
                mtp_last_synced_tok_ = -1;
                if (prof) {
                    prof_rb += std::chrono::duration<double, std::milli>(tp3 - tp2_done).count();
                    ++prof_steps;
                }
                break;
            }

            int32_t sync_toks[5];
            for (int i = 0; i < accepted; ++i) sync_toks[i] = drafts[i];
            sync_toks[accepted] = next_tok;
            run_mtp_forward_and_draft(sync_toks, d_last_hid_, keep_steps, pos_before,
                                      &params, &rng, 0, drafts[0], draft_probs[0]);
            mtp_kv_valid_len_ = cur_pos_;
            mtp_last_synced_tok_ = next_tok;

            if (accepted > 0) {
                CUDA_CHECK(cudaMemcpyAsync(d_mtp_out_,
                                           d_mtp_out_ + static_cast<int64_t>(accepted) * 5120,
                                           5120ULL * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));
            }
            if (prof) {
                CUDA_CHECK(cudaStreamSynchronize(stream_));
                auto tp4 = std::chrono::steady_clock::now();
                prof_rb += std::chrono::duration<double, std::milli>(tp3 - tp2_done).count();
                prof_sync += std::chrono::duration<double, std::milli>(tp4 - tp3).count();
                ++prof_steps;
            }
        }
        if (prof && prof_steps > 0) {
            std::fprintf(stderr, "[MTP PROFILE %d steps] avg/step: draft1-3=%.2f ms, verify_t5=%.2f ms, rollback=%.2f ms, mtp_sync=%.2f ms\n",
                         prof_steps, prof_draft / prof_steps, prof_ver / prof_steps,
                         prof_rb / prof_steps, prof_sync / prof_steps);
        }
    }

    if (on_piece) {
        std::string tail = utf8_dec.flush();
        if (!tail.empty()) on_piece(-1, tail);
    }

    if (prefix_cache_slots_ > 0 && params.enable_prefix_cache && cur_pos_ >= 64 &&
        (cur_pos_ > last_ckpt_pos || stats.gen_tokens > 0)) {
        save_prefix_checkpoint(active_tokens_, (use_mtp > 0), false);
    }

    auto t_end = std::chrono::steady_clock::now();
    stats.decode_ms = std::chrono::duration<double, std::milli>(t_end - t_prefill).count();
    return stats;
}

}  // namespace qwen
