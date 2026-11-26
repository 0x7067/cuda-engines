#include "model.hpp"
#include "kernels.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
    if (graph_t5_) { cudaGraphExecDestroy(graph_t5_); graph_t5_ = nullptr; graph_t5_captured_ = false; }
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
    mtp_k_cache_ = nullptr;
    mtp_v_cache_ = nullptr;
    mtp_k_cache_i8_ = nullptr;
    mtp_v_cache_i8_ = nullptr;
    mtp_k_scale_ = nullptr;
    mtp_v_scale_ = nullptr;
    conv_backup_ = nullptr;
    ssm_backup_ = nullptr;
    conv_hist_ = nullptr;
    ssm_hist_ = nullptr;
    d_cur_last_hid_ = nullptr;
    runtime_vram_bytes_ = 0;
}

void QwenEngine::clear_prefix_cache() {
    for (auto& ck : prefix_checkpoints_) {
        if (ck.conv_host) cudaFreeHost(ck.conv_host);
        if (ck.ssm_host) cudaFreeHost(ck.ssm_host);
        if (ck.last_hid_host) cudaFreeHost(ck.last_hid_host);
    }
    prefix_checkpoints_.clear();
}

bool QwenEngine::alloc_runtime_buffers(bool need_mtp_buffers) {
    clear_prefix_cache();
    free_runtime_buffers();
    init_kernel_attributes();
    if (!stream_) CUDA_CHECK(cudaStreamCreate(&stream_));

    // Full attention KV cache: 16 layers (+ 1 MTP if loaded)
    if (kv_type_ == KvCacheType::INT8) {
        size_t kv_i8_bytes = static_cast<size_t>(max_ctx_) * 4 * 256 * sizeof(int8_t);
        size_t kv_sc_bytes = static_cast<size_t>(max_ctx_) * 4 * sizeof(uint16_t);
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
        size_t kv_layer_bytes = static_cast<size_t>(max_ctx_) * 4 * 256 * sizeof(__nv_bfloat16);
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
    d_lin_qkv_ = static_cast<__nv_bfloat16*>(alloc_dev(MAX_CHUNK * 10240ULL * sizeof(__nv_bfloat16)));
    d_lin_z_ = static_cast<__nv_bfloat16*>(alloc_dev(MAX_CHUNK * 6144ULL * sizeof(__nv_bfloat16)));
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
    d_gqa_split_ = static_cast<float*>(alloc_dev(8ULL * 24 * 16 * 258 * sizeof(float)));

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
    d_sample_scratch_ = static_cast<float*>(alloc_dev(20480ULL * sizeof(float)));
    d_sample_tok_ = static_cast<int32_t*>(alloc_dev(sizeof(int32_t)));
    d_sample_prob_ = static_cast<float*>(alloc_dev(sizeof(float)));
    d_ver_p_ = static_cast<float*>(alloc_dev(4 * sizeof(float)));
    d_seen_toks_ = static_cast<int32_t*>(alloc_dev(MAX_SEEN_CAP * sizeof(int32_t)));
    seen_mask_.assign(ModelConfig::VOCAB_SIZE, 0);
    unique_seen_toks_.clear();

    if (need_mtp_buffers && w_.mtp.loaded) {
        if (kv_type_ == KvCacheType::INT8) {
            size_t kv_i8_bytes = static_cast<size_t>(max_ctx_) * 4 * 256 * sizeof(int8_t);
            size_t kv_sc_bytes = static_cast<size_t>(max_ctx_) * 4 * sizeof(uint16_t);
            mtp_k_cache_i8_ = static_cast<int8_t*>(alloc_dev(kv_i8_bytes));
            mtp_v_cache_i8_ = static_cast<int8_t*>(alloc_dev(kv_i8_bytes));
            mtp_k_scale_ = static_cast<uint16_t*>(alloc_dev(kv_sc_bytes));
            mtp_v_scale_ = static_cast<uint16_t*>(alloc_dev(kv_sc_bytes));
        } else {
            size_t kv_layer_bytes = static_cast<size_t>(max_ctx_) * 4 * 256 * sizeof(__nv_bfloat16);
            mtp_k_cache_ = static_cast<__nv_bfloat16*>(alloc_dev(kv_layer_bytes));
            mtp_v_cache_ = static_cast<__nv_bfloat16*>(alloc_dev(kv_layer_bytes));
        }
        conv_backup_ = static_cast<__nv_bfloat16*>(alloc_dev(ModelConfig::NUM_LINEAR * conv_bytes));
        ssm_backup_ = static_cast<float*>(alloc_dev(ModelConfig::NUM_LINEAR * ssm_bytes));
        conv_hist_ = static_cast<__nv_bfloat16*>(alloc_dev(ModelConfig::NUM_LINEAR * 5 * conv_bytes));
        ssm_hist_ = static_cast<float*>(alloc_dev(ModelConfig::NUM_LINEAR * 5 * ssm_bytes));
        d_mtp_emb_ = static_cast<__nv_bfloat16*>(alloc_dev(MAX_CHUNK * 5120ULL * sizeof(__nv_bfloat16)));
        d_mtp_cat_ = static_cast<__nv_bfloat16*>(alloc_dev(MAX_CHUNK * 10240ULL * sizeof(__nv_bfloat16)));
        d_mtp_hid_ = static_cast<__nv_bfloat16*>(alloc_dev(MAX_CHUNK * 5120ULL * sizeof(__nv_bfloat16)));
        d_mtp_out_ = static_cast<__nv_bfloat16*>(alloc_dev(MAX_CHUNK * 5120ULL * sizeof(__nv_bfloat16)));
        d_mtp_logits_ = static_cast<__nv_bfloat16*>(alloc_dev(ModelConfig::MTP_DRAFT_VOCAB * sizeof(__nv_bfloat16)));
        d_mtp_probs_f32_ = static_cast<float*>(alloc_dev(4ULL * ModelConfig::MTP_DRAFT_VOCAB * sizeof(float)));
    }

    reset_state();
    std::fprintf(stderr, "Allocated runtime buffers (ctx=%d, kv=%s, prefix_slots=%d, runtime VRAM=%.2f GiB)\n",
                 max_ctx_, kv_type_ == KvCacheType::INT8 ? "int8" : "bf16",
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

void QwenEngine::reset_state() {
    cur_pos_ = 0;
    mtp_pos_ = 0;
    mtp_kv_valid_len_ = 0;
    mtp_last_synced_tok_ = -1;
    kv_tokens_.clear();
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
        bool ok = (ck.tokens.size() <= kv_tokens_.size()) &&
                  std::equal(ck.tokens.begin(), ck.tokens.end(), kv_tokens_.begin());
        if (!ok) {
            if (prefix_checkpoints_[i].conv_host) cudaFreeHost(prefix_checkpoints_[i].conv_host);
            if (prefix_checkpoints_[i].ssm_host) cudaFreeHost(prefix_checkpoints_[i].ssm_host);
            if (prefix_checkpoints_[i].last_hid_host) cudaFreeHost(prefix_checkpoints_[i].last_hid_host);
            prefix_checkpoints_[i] = prefix_checkpoints_.back();
            prefix_checkpoints_.pop_back();
        } else {
            ++i;
        }
    }
}

void QwenEngine::save_prefix_checkpoint(const std::vector<int32_t>& tokens_prefix, bool has_mtp_kv) {
    if (prefix_cache_slots_ <= 0 || tokens_prefix.empty()) return;
    for (auto& ck : prefix_checkpoints_) {
        if (ck.tokens == tokens_prefix) {
            ck.lru_tick = ++lru_clock_;
            if (has_mtp_kv && !ck.has_mtp_kv) {
                ck.has_mtp_kv = true;
            }
            return;
        }
    }

    constexpr size_t conv_bytes = 10240ULL * 3 * sizeof(__nv_bfloat16);
    constexpr size_t ssm_bytes = 48ULL * 128 * 128 * sizeof(float);
    PrefixCheckpoint ck;
    if (static_cast<int>(prefix_checkpoints_.size()) >= prefix_cache_slots_) {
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
    ck.lru_tick = ++lru_clock_;
    ck.has_mtp_kv = has_mtp_kv;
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
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    cur_pos_ = static_cast<int>(ckpt.tokens.size());
    kv_tokens_ = ckpt.tokens;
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
            if (w_.has_fused_qkv && T == 1) {
                dispatch_w4a16(w_, lin.in_proj_qkvz, d_norm_, d_lin_qkvz_, 1, stream_);
                launch_bf16_linear(d_norm_, lin.in_proj_a, d_lin_a_, 1, 48, 5120, stream_);
                launch_bf16_linear(d_norm_, lin.in_proj_b, d_lin_b_, 1, 48, 5120, stream_);

                __nv_bfloat16* c_hist = record_hist ? (conv_hist_ + lin_idx * 5ULL * 10240 * 3) : nullptr;
                float* s_hist = record_hist ? (ssm_hist_ + lin_idx * 5ULL * 48 * 128 * 128) : nullptr;

                launch_causal_conv1d_silu(d_lin_qkvz_, conv_state_[lin_idx], lin.conv1d_w, 1, c_hist, stream_);
                launch_gated_deltanet_recurrent(d_lin_qkvz_, d_lin_a_, d_lin_b_,
                                                lin.A_log, lin.dt_bias, ssm_state_[lin_idx],
                                                d_lin_core_, 1, s_hist, stream_);
                launch_rmsnorm_gated_silu(d_lin_core_, d_lin_qkvz_ + 10240, lin.norm_w, d_attn_out_,
                                          1, 48, 128, ModelConfig::RMS_EPS, stream_);
            } else {
                if (w_.has_fused_qkv) {
                    dispatch_w4a16(w_, lin.in_proj_qkvz, d_norm_, d_lin_qkvz_, T, stream_);
                    launch_deinterleave_2(d_lin_qkvz_, d_lin_qkv_, d_lin_z_, T, 10240, 6144, stream_);
                } else {
                    dispatch_w4a16(w_, lin.in_proj_qkv, d_norm_, d_lin_qkv_, T, stream_);
                    dispatch_w4a16(w_, lin.in_proj_z, d_norm_, d_lin_z_, T, stream_);
                }
                launch_bf16_linear(d_norm_, lin.in_proj_a, d_lin_a_, T, 48, 5120, stream_);
                launch_bf16_linear(d_norm_, lin.in_proj_b, d_lin_b_, T, 48, 5120, stream_);

                __nv_bfloat16* c_hist = record_hist ? (conv_hist_ + lin_idx * 5ULL * 10240 * 3) : nullptr;
                float* s_hist = record_hist ? (ssm_hist_ + lin_idx * 5ULL * 48 * 128 * 128) : nullptr;

                launch_causal_conv1d_silu(d_lin_qkv_, conv_state_[lin_idx], lin.conv1d_w, T, c_hist, stream_);
                launch_gated_deltanet_recurrent(d_lin_qkv_, d_lin_a_, d_lin_b_,
                                                lin.A_log, lin.dt_bias, ssm_state_[lin_idx],
                                                d_lin_core_, T, s_hist, stream_);
                launch_rmsnorm_gated_silu(d_lin_core_, d_lin_z_, lin.norm_w, d_attn_out_,
                                          T, 48, 128, ModelConfig::RMS_EPS, stream_);
            }
            dispatch_w4a16(w_, lin.out_proj, d_attn_out_, d_proj_out_, T, stream_);
            ++lin_idx;
        } else {
            const auto& fa = lw.full;
            const __nv_bfloat16* qg_ptr = nullptr;
            const __nv_bfloat16* k_ptr = nullptr;
            const __nv_bfloat16* v_ptr = nullptr;
            if (w_.has_fused_qkv && T == 1) {
                dispatch_w4a16(w_, fa.qkv_proj, d_norm_, d_full_qkv_, 1, stream_);
                qg_ptr = d_full_qkv_;
                k_ptr = d_full_qkv_ + 12288;
                v_ptr = d_full_qkv_ + 13312;
            } else {
                if (w_.has_fused_qkv) {
                    dispatch_w4a16(w_, fa.qkv_proj, d_norm_, d_full_qkv_, T, stream_);
                    launch_deinterleave_3(d_full_qkv_, d_q_gate_, d_k_in_, d_v_in_,
                                          T, 12288, 1024, 1024, stream_);
                } else {
                    dispatch_w4a16(w_, fa.q_proj, d_norm_, d_q_gate_, T, stream_);
                    dispatch_w4a16(w_, fa.k_proj, d_norm_, d_k_in_, T, stream_);
                    dispatch_w4a16(w_, fa.v_proj, d_norm_, d_v_in_, T, stream_);
                }
                qg_ptr = d_q_gate_;
                k_ptr = d_k_in_;
                v_ptr = d_v_in_;
            }

            if (kv_type_ == KvCacheType::INT8) {
                launch_qk_norm_rope_split_gate_kv8(
                    qg_ptr, k_ptr, v_ptr, fa.q_norm_w, fa.k_norm_w, d_pos_arg, pos_start, T,
                    d_q_rot_, d_gate_rot_, k_cache_i8_[full_idx], v_cache_i8_[full_idx],
                    k_scale_[full_idx], v_scale_[full_idx],
                    ModelConfig::ROPE_THETA, ModelConfig::RMS_EPS, stream_);
                launch_gqa_attention_gated_kv8(
                    d_q_rot_, d_gate_rot_, k_cache_i8_[full_idx], v_cache_i8_[full_idx],
                    k_scale_[full_idx], v_scale_[full_idx],
                    d_pos_arg, pos_start, T, kv_hint, d_gqa_split_, d_attn_out_, stream_);
            } else {
                launch_qk_norm_rope_split_gate(
                    qg_ptr, k_ptr, v_ptr, fa.q_norm_w, fa.k_norm_w, d_pos_arg, pos_start, T,
                    d_q_rot_, d_gate_rot_, k_cache_[full_idx], v_cache_[full_idx],
                    ModelConfig::ROPE_THETA, ModelConfig::RMS_EPS, stream_);
                launch_gqa_attention_gated(
                    d_q_rot_, d_gate_rot_, k_cache_[full_idx], v_cache_[full_idx],
                    d_pos_arg, pos_start, T, kv_hint, d_gqa_split_, d_attn_out_, stream_);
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

void QwenEngine::run_target_t5_graph() {
    if (!graph_t5_captured_) {
        CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
        launch_embed_lookup_w8(d_tok_ids_, 5, w_.embed_tokens.packed, w_.embed_tokens.scale,
                               d_x_, stream_);
        run_target_layers(5, 0, /*use_d_pos=*/true, /*record_hist=*/true);
        dispatch_w8a16(w_, w_.lm_head, d_last_hid_, d_logits_, 5, stream_);
        launch_argmax_bf16(d_logits_, 5, ModelConfig::VOCAB_SIZE, d_argmax_out_,
                           d_argmax_vals_, d_argmax_idxs_, stream_);
        cudaGraph_t graph = nullptr;
        CUDA_CHECK(cudaStreamEndCapture(stream_, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&graph_t5_, graph, nullptr, nullptr, 0));
        cudaGraphDestroy(graph);
        graph_t5_captured_ = true;
    }
    CUDA_CHECK(cudaGraphLaunch(graph_t5_, stream_));
}

void QwenEngine::forward_tokens(const int32_t* h_tokens, int T, bool compute_last_logits,
                                bool all_logits) {
    if (T <= 0) return;
    if (cur_pos_ + T > max_ctx_) {
        throw std::runtime_error("Context length exceeded max_ctx");
    }

    kv_tokens_.resize(cur_pos_);
    prune_invalid_checkpoints();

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
            kv_tokens_.push_back(h_tokens[offset + i]);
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
            launch_topk_topp_filter_probs(prob_row, ModelConfig::VOCAB_SIZE,
                                          params.top_k, params.top_p, d_sample_scratch_, stream_);
        }
    }

    float u = static_cast<float>(rand_uniform01(rng_state));
    launch_sample_from_probs(prob_row, fallback_probs, ModelConfig::VOCAB_SIZE, u,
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
            mtp_k_scale_, mtp_v_scale_, ModelConfig::ROPE_THETA, ModelConfig::RMS_EPS, stream_);
        launch_gqa_attention_gated_kv8(
            d_q_rot_, d_gate_rot_, mtp_k_cache_i8_, mtp_v_cache_i8_,
            mtp_k_scale_, mtp_v_scale_, nullptr, pos_start, T, pos_start + T,
            d_gqa_split_, d_attn_out_, stream_);
    } else {
        launch_qk_norm_rope_split_gate(
            d_q_gate_, d_k_in_, d_v_in_, m.q_norm_w, m.k_norm_w, nullptr, pos_start, T,
            d_q_rot_, d_gate_rot_, mtp_k_cache_, mtp_v_cache_,
            ModelConfig::ROPE_THETA, ModelConfig::RMS_EPS, stream_);
        launch_gqa_attention_gated(
            d_q_rot_, d_gate_rot_, mtp_k_cache_, mtp_v_cache_,
            nullptr, pos_start, T, pos_start + T, d_gqa_split_, d_attn_out_, stream_);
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

    int32_t sub_id = 0;
    if (samp != nullptr && samp->temperature > 0.0f && rng_state != nullptr) {
        float* q_row = d_mtp_probs_f32_ + static_cast<int64_t>(draft_slot) * ModelConfig::MTP_DRAFT_VOCAB;
        launch_softmax_probs_bf16(d_mtp_logits_, q_row, 1, ModelConfig::MTP_DRAFT_VOCAB,
                                  1.0f / samp->temperature, samp->min_p, d_sample_scratch_, stream_);
        if (samp->top_p < 0.9999f || (samp->top_k > 0 && samp->top_k < ModelConfig::MTP_DRAFT_VOCAB)) {
            launch_topk_topp_filter_probs(q_row, ModelConfig::MTP_DRAFT_VOCAB,
                                          samp->top_k, samp->top_p, d_sample_scratch_, stream_);
        }
        float u = static_cast<float>(rand_uniform01(*rng_state));
        launch_sample_from_probs(q_row, nullptr, ModelConfig::MTP_DRAFT_VOCAB, u,
                                 d_sample_tok_, d_sample_prob_, d_sample_scratch_, stream_);
        CUDA_CHECK(cudaMemcpyAsync(&sub_id, d_sample_tok_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaMemcpyAsync(&out_draft_prob, d_sample_prob_, sizeof(float), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
    } else {
        launch_argmax_bf16(d_mtp_logits_, 1, ModelConfig::MTP_DRAFT_VOCAB, d_argmax_out_,
                           d_argmax_vals_, d_argmax_idxs_, stream_);
        CUDA_CHECK(cudaMemcpyAsync(&sub_id, d_argmax_out_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        out_draft_prob = 1.0f;
    }

    int64_t full_id = 0;
    CUDA_CHECK(cudaMemcpy(&full_id, m.draft_vocab_ids + sub_id, sizeof(int64_t), cudaMemcpyDeviceToHost));
    out_draft_tok = static_cast<int32_t>(full_id);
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

    int use_mtp = (params.mtp_steps > 0 && w_.mtp.loaded)
        ? std::min(params.mtp_steps, 4) : 0;

    // 1. Prefix cache resolution
    int cached = 0;
    if (params.enable_prefix_cache) {
        size_t lcp = common_prefix_len(kv_tokens_, prompt_tokens);
        if (lcp >= static_cast<size_t>(N)) lcp = static_cast<size_t>(N - 1);

        if (lcp > 0 && static_cast<int>(lcp) == cur_pos_ &&
            (!use_mtp || mtp_kv_valid_len_ >= cur_pos_ - 1)) {
            // Direct live GPU state hit (0 ms restore!)
            cached = cur_pos_;
        } else if (lcp > 0) {
            const PrefixCheckpoint* best = nullptr;
            for (const auto& ck : prefix_checkpoints_) {
                if (ck.tokens.size() <= lcp && (!use_mtp || ck.has_mtp_kv) &&
                    std::equal(ck.tokens.begin(), ck.tokens.end(), kv_tokens_.begin())) {
                    if (!best || ck.tokens.size() > best->tokens.size()) {
                        best = &ck;
                    }
                }
            }
            if (best) {
                const_cast<PrefixCheckpoint*>(best)->lru_tick = ++lru_clock_;
                restore_prefix_checkpoint(*best);
                cached = cur_pos_;
            } else {
                reset_state();
                cached = 0;
            }
        } else {
            reset_state();
            cached = 0;
        }
    } else {
        reset_state();
        cached = 0;
    }

    stats.cached_tokens = cached;
    kv_tokens_.resize(cur_pos_);
    prune_invalid_checkpoints();
    if (cur_pos_ == 0) {
        mtp_kv_valid_len_ = 0;
        mtp_last_synced_tok_ = -1;
    }

    int seen_uploaded = 0;
    bool need_penalties = (params.temperature > 0.0f) &&
                          (params.repetition_penalty != 1.0f || params.presence_penalty != 0.0f);
    if (need_penalties) {
        sync_seen_tokens_from_prefix(kv_tokens_);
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
            kv_tokens_.push_back(prompt_tokens[offset + i]);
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

        bool want_ckpt = (prefix_cache_slots_ > 0 && params.enable_prefix_cache) &&
                         ((cur_pos_ == sys_boundary) ||
                          (cur_pos_ - last_ckpt_pos >= 4096) ||
                          (is_last && c >= 64));
        if (want_ckpt) {
            save_prefix_checkpoint(kv_tokens_, (use_mtp > 0));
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
        stats.decode_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_prefill).count();
        return stats;
    }

    if (use_mtp == 0) {
        while (stats.gen_tokens < params.max_tokens && cur_pos_ < max_ctx_) {
            CUDA_CHECK(cudaMemcpyAsync(d_tok_ids_, &next_tok, sizeof(int32_t),
                                       cudaMemcpyHostToDevice, stream_));
            CUDA_CHECK(cudaMemcpyAsync(d_pos_, &cur_pos_, sizeof(int32_t),
                                       cudaMemcpyHostToDevice, stream_));
            run_target_t1_graph();
            kv_tokens_.push_back(next_tok);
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
        int K = use_mtp;
        // Note: on initial step, `run_mtp_forward_and_draft` already placed output row 0 in `d_mtp_out_`!
        bool prof = (std::getenv("QWEN_PROFILE") != nullptr);
        double prof_draft = 0, prof_ver = 0, prof_rb = 0, prof_sync = 0;
        int prof_steps = 0;

        while (stats.gen_tokens < params.max_tokens && cur_pos_ + K + 1 <= max_ctx_) {
            auto tp0 = std::chrono::steady_clock::now();
            // Save `d_mtp_out_`[0] into `d_mlp_up_`[0..5119] temporarily for draft chain?
            // Note `run_mtp_forward_and_draft` writes `d_mtp_out_` AFTER reading `d_prev_hids`, so reuse `d_proj_out_`!
            CUDA_CHECK(cudaMemcpyAsync(d_proj_out_, d_mtp_out_,
                                       5120ULL * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));
            int mtp_cur_pos = cur_pos_;
            for (int d = 1; d < K; ++d) {
                run_mtp_forward_and_draft(&drafts[d - 1], d_proj_out_, 1, mtp_cur_pos + d - 1,
                                          &params, &rng, d, drafts[d], draft_probs[d]);
                CUDA_CHECK(cudaMemcpyAsync(d_proj_out_, d_mtp_out_,
                                           5120ULL * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));
            }
            stats.draft_proposed += K;
            auto tp1 = std::chrono::steady_clock::now();

            int T_ver = K + 1;  // 5
            int32_t ver_toks[5] = {next_tok, drafts[0], drafts[1], drafts[2], drafts[3]};
            CUDA_CHECK(cudaMemcpyAsync(d_tok_ids_, ver_toks, T_ver * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
            CUDA_CHECK(cudaMemcpyAsync(d_pos_, &cur_pos_, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
            run_target_t5_graph();

            int accepted = 0;
            bool stopped = false;

            if (params.temperature <= 0.0f) {
                int32_t target_picks[6] = {};
                CUDA_CHECK(cudaMemcpyAsync(target_picks, d_argmax_out_,
                                           T_ver * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
                CUDA_CHECK(cudaStreamSynchronize(stream_));
                auto tp2 = std::chrono::steady_clock::now();
                if (prof) prof_ver += std::chrono::duration<double, std::milli>(tp2 - tp1).count();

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
                    for (int r = 0; r < T_ver; ++r) {
                        launch_topk_topp_filter_probs(
                            d_probs_f32_ + static_cast<int64_t>(r) * ModelConfig::VOCAB_SIZE,
                            ModelConfig::VOCAB_SIZE, params.top_k, params.top_p,
                            d_sample_scratch_, stream_);
                    }
                }
                // Copy draft tokens `[0..K-1]` to `d_argmax_out_` to gather their target probs `p_i(draft_i)`
                CUDA_CHECK(cudaMemcpyAsync(d_argmax_out_, drafts, K * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
                launch_gather_draft_probs(d_probs_f32_, d_argmax_out_, d_ver_p_, K, ModelConfig::VOCAB_SIZE, stream_);
                float p_ver[4] = {};
                CUDA_CHECK(cudaMemcpyAsync(p_ver, d_ver_p_, K * sizeof(float), cudaMemcpyDeviceToHost, stream_));
                CUDA_CHECK(cudaStreamSynchronize(stream_));
                auto tp2 = std::chrono::steady_clock::now();
                if (prof) prof_ver += std::chrono::duration<double, std::milli>(tp2 - tp1).count();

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
            int pos_before = cur_pos_;
            int keep_steps = accepted + 1;
            int hist_slot = keep_steps - 1;
            for (int i = 0; i < keep_steps; ++i) {
                kv_tokens_.push_back(ver_toks[i]);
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
                        conv_hist_ + (i * 5ULL + hist_slot) * 10240 * 3,
                        conv_bytes, cudaMemcpyDeviceToDevice, stream_));
                    CUDA_CHECK(cudaMemcpyAsync(
                        ssm_state_[i],
                        ssm_hist_ + (i * 5ULL + hist_slot) * 48 * 128 * 128,
                        ssm_bytes, cudaMemcpyDeviceToDevice, stream_));
                }
            }
            if (prof) CUDA_CHECK(cudaStreamSynchronize(stream_));
            auto tp3 = std::chrono::steady_clock::now();

            if (stopped) {
                // Keep MTP KV synchronized strictly on target-committed positions [0 .. cur_pos_ - 2]
                if (accepted > 0) {
                    run_mtp_forward_and_draft(drafts, d_last_hid_, accepted, pos_before,
                                              nullptr, nullptr, -1, dummy_tok, dummy_prob);
                    mtp_kv_valid_len_ = pos_before + accepted;  // == cur_pos_ - 1
                } else {
                    mtp_kv_valid_len_ = pos_before;  // == cur_pos_ - 1 (since keep_steps == 1)
                }
                mtp_last_synced_tok_ = -1;
                if (prof) {
                    prof_draft += std::chrono::duration<double, std::milli>(tp1 - tp0).count();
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

            // Shift `d_mtp_out_`[accepted] -> `d_mtp_out_`[0] for next draft iteration
            if (accepted > 0) {
                CUDA_CHECK(cudaMemcpyAsync(d_mtp_out_,
                                           d_mtp_out_ + static_cast<int64_t>(accepted) * 5120,
                                           5120ULL * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));
            }
            if (prof) {
                CUDA_CHECK(cudaStreamSynchronize(stream_));
                auto tp4 = std::chrono::steady_clock::now();
                prof_draft += std::chrono::duration<double, std::milli>(tp1 - tp0).count();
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

    if (prefix_cache_slots_ > 0 && params.enable_prefix_cache && stats.gen_tokens >= 32) {
        save_prefix_checkpoint(kv_tokens_, (use_mtp > 0));
    }

    auto t_end = std::chrono::steady_clock::now();
    stats.decode_ms = std::chrono::duration<double, std::milli>(t_end - t_prefill).count();
    return stats;
}

}  // namespace qwen
