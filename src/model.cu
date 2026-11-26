#include "model.hpp"
#include "kernels.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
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
    return static_cast<double>(xorshift64(state) >> 11) * (1.0 / 9007199254740992.0);
}

}  // namespace

QwenEngine::~QwenEngine() {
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
    conv_state_.clear();
    ssm_state_.clear();
    mtp_k_cache_ = nullptr;
    mtp_v_cache_ = nullptr;
    conv_backup_ = nullptr;
    ssm_backup_ = nullptr;
    conv_hist_ = nullptr;
    ssm_hist_ = nullptr;
    runtime_vram_bytes_ = 0;
}

bool QwenEngine::alloc_runtime_buffers(bool need_mtp_buffers) {
    free_runtime_buffers();
    init_kernel_attributes();
    if (!stream_) CUDA_CHECK(cudaStreamCreate(&stream_));

    // Full attention KV cache: 16 layers * 2 * max_ctx * 4 * 256 * 2B
    size_t kv_layer_bytes = static_cast<size_t>(max_ctx_) * 4 * 256 * sizeof(__nv_bfloat16);
    k_cache_.resize(ModelConfig::NUM_FULL);
    v_cache_.resize(ModelConfig::NUM_FULL);
    for (int i = 0; i < ModelConfig::NUM_FULL; ++i) {
        k_cache_[i] = static_cast<__nv_bfloat16*>(alloc_dev(kv_layer_bytes));
        v_cache_[i] = static_cast<__nv_bfloat16*>(alloc_dev(kv_layer_bytes));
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

    if (need_mtp_buffers && w_.mtp.loaded) {
        mtp_k_cache_ = static_cast<__nv_bfloat16*>(alloc_dev(kv_layer_bytes));
        mtp_v_cache_ = static_cast<__nv_bfloat16*>(alloc_dev(kv_layer_bytes));
        conv_backup_ = static_cast<__nv_bfloat16*>(alloc_dev(ModelConfig::NUM_LINEAR * conv_bytes));
        ssm_backup_ = static_cast<float*>(alloc_dev(ModelConfig::NUM_LINEAR * ssm_bytes));
        conv_hist_ = static_cast<__nv_bfloat16*>(alloc_dev(ModelConfig::NUM_LINEAR * 5 * conv_bytes));
        ssm_hist_ = static_cast<float*>(alloc_dev(ModelConfig::NUM_LINEAR * 5 * ssm_bytes));
        d_mtp_emb_ = static_cast<__nv_bfloat16*>(alloc_dev(MAX_CHUNK * 5120ULL * sizeof(__nv_bfloat16)));
        d_mtp_cat_ = static_cast<__nv_bfloat16*>(alloc_dev(MAX_CHUNK * 10240ULL * sizeof(__nv_bfloat16)));
        d_mtp_hid_ = static_cast<__nv_bfloat16*>(alloc_dev(MAX_CHUNK * 5120ULL * sizeof(__nv_bfloat16)));
        d_mtp_out_ = static_cast<__nv_bfloat16*>(alloc_dev(MAX_CHUNK * 5120ULL * sizeof(__nv_bfloat16)));
        d_mtp_logits_ = static_cast<__nv_bfloat16*>(alloc_dev(ModelConfig::MTP_DRAFT_VOCAB * sizeof(__nv_bfloat16)));
    }

    reset_state();
    std::fprintf(stderr, "Allocated runtime buffers (ctx=%d, runtime VRAM=%.2f GiB)\n",
                 max_ctx_, runtime_vram_bytes_ / double(1ULL << 30));
    return true;
}

bool QwenEngine::init_from_safetensors(const std::string& model_dir, int max_ctx,
                                       bool embed_uva, bool load_mtp) {
    max_ctx_ = max_ctx;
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
                                bool embed_uva, bool load_mtp) {
    max_ctx_ = max_ctx;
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
    size_t conv_bytes = 10240ULL * 3 * sizeof(__nv_bfloat16);
    size_t ssm_bytes = 48ULL * 128 * 128 * sizeof(float);
    for (int i = 0; i < ModelConfig::NUM_LINEAR; ++i) {
        CUDA_CHECK(cudaMemsetAsync(conv_state_[i], 0, conv_bytes, stream_));
        CUDA_CHECK(cudaMemsetAsync(ssm_state_[i], 0, ssm_bytes, stream_));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_));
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
                // Output [1, 16384] -> [qkv(10240), z(6144)] directly contiguous!
                launch_w4a16_linear(d_norm_, lin.in_proj_qkvz.packed, lin.in_proj_qkvz.scale,
                                    d_lin_qkvz_, 1, 16384, 5120, stream_);
                // Copy/alias: d_lin_qkvz_[0..10239] is qkv, [10240..16383] is z
                // Since causal_conv1d_silu modifies qkv in-place, run on d_lin_qkvz_ directly and pass d_lin_qkvz_+10240 as z!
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
                if (w_.has_fused_qkv && T <= 8) {
                    launch_w4a16_linear(d_norm_, lin.in_proj_qkvz.packed, lin.in_proj_qkvz.scale,
                                        d_lin_qkvz_, T, 16384, 5120, stream_);
                    launch_deinterleave_2(d_lin_qkvz_, d_lin_qkv_, d_lin_z_, T, 10240, 6144, stream_);
                } else {
                    launch_w4a16_linear(d_norm_, lin.in_proj_qkv.packed, lin.in_proj_qkv.scale,
                                        d_lin_qkv_, T, 10240, 5120, stream_);
                    launch_w4a16_linear(d_norm_, lin.in_proj_z.packed, lin.in_proj_z.scale,
                                        d_lin_z_, T, 6144, 5120, stream_);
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
            launch_w4a16_linear(d_attn_out_, lin.out_proj.packed, lin.out_proj.scale,
                                d_proj_out_, T, 5120, 6144, stream_);
            ++lin_idx;
        } else {
            const auto& fa = lw.full;
            if (w_.has_fused_qkv && T == 1) {
                launch_w4a16_linear(d_norm_, fa.qkv_proj.packed, fa.qkv_proj.scale,
                                    d_full_qkv_, 1, 14336, 5120, stream_);
                launch_qk_norm_rope_split_gate(
                    d_full_qkv_, d_full_qkv_ + 12288, d_full_qkv_ + 13312,
                    fa.q_norm_w, fa.k_norm_w, d_pos_arg, pos_start, 1,
                    d_q_rot_, d_gate_rot_, k_cache_[full_idx], v_cache_[full_idx],
                    ModelConfig::ROPE_THETA, ModelConfig::RMS_EPS, stream_);
            } else {
                if (w_.has_fused_qkv && T <= 8) {
                    launch_w4a16_linear(d_norm_, fa.qkv_proj.packed, fa.qkv_proj.scale,
                                        d_full_qkv_, T, 14336, 5120, stream_);
                    launch_deinterleave_3(d_full_qkv_, d_q_gate_, d_k_in_, d_v_in_,
                                          T, 12288, 1024, 1024, stream_);
                } else {
                    launch_w4a16_linear(d_norm_, fa.q_proj.packed, fa.q_proj.scale,
                                        d_q_gate_, T, 12288, 5120, stream_);
                    launch_w4a16_linear(d_norm_, fa.k_proj.packed, fa.k_proj.scale,
                                        d_k_in_, T, 1024, 5120, stream_);
                    launch_w4a16_linear(d_norm_, fa.v_proj.packed, fa.v_proj.scale,
                                        d_v_in_, T, 1024, 5120, stream_);
                }
                launch_qk_norm_rope_split_gate(
                    d_q_gate_, d_k_in_, d_v_in_,
                    fa.q_norm_w, fa.k_norm_w, d_pos_arg, pos_start, T,
                    d_q_rot_, d_gate_rot_, k_cache_[full_idx], v_cache_[full_idx],
                    ModelConfig::ROPE_THETA, ModelConfig::RMS_EPS, stream_);
            }
            launch_gqa_attention_gated(
                d_q_rot_, d_gate_rot_, k_cache_[full_idx], v_cache_[full_idx],
                d_pos_arg, pos_start, T, kv_hint, d_gqa_split_, d_attn_out_, stream_);
            launch_w4a16_linear(d_attn_out_, fa.o_proj.packed, fa.o_proj.scale,
                                d_proj_out_, T, 5120, 6144, stream_);
            ++full_idx;
        }

        // Post-attention norm + fused residual add
        launch_fused_add_gemma_rmsnorm(d_proj_out_, d_x_, lw.post_norm, d_norm_,
                                       T, 5120, ModelConfig::RMS_EPS, stream_);

        // MLP
        if (w_.has_fused_qkv) {
            launch_w4a16_linear(d_norm_, lw.gate_up_proj.packed, lw.gate_up_proj.scale,
                                d_mlp_gate_up_, T, 34816, 5120, stream_);
            launch_swiglu_split(d_mlp_gate_up_, d_mlp_act_, T, 17408, stream_);
        } else {
            launch_w4a16_linear(d_norm_, lw.gate_proj.packed, lw.gate_proj.scale,
                                d_mlp_gate_, T, 17408, 5120, stream_);
            launch_w4a16_linear(d_norm_, lw.up_proj.packed, lw.up_proj.scale,
                                d_mlp_up_, T, 17408, 5120, stream_);
            launch_swiglu(d_mlp_gate_, d_mlp_up_, d_mlp_act_, T * 17408, stream_);
        }
        launch_w4a16_linear(d_mlp_act_, lw.down_proj.packed, lw.down_proj.scale,
                            d_proj_out_, T, 5120, 17408, stream_);
    }

    // Final layer residual add + final norm -> d_last_hid_
    launch_fused_add_gemma_rmsnorm(d_proj_out_, d_x_, w_.final_norm, d_last_hid_,
                                   T, 5120, ModelConfig::RMS_EPS, stream_);
}

void QwenEngine::run_target_t1_graph() {
    if (!graph_t1_captured_) {
        CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
        launch_embed_lookup_w8(d_tok_ids_, 1, w_.embed_tokens.packed, w_.embed_tokens.scale,
                               d_x_, stream_);
        run_target_layers(1, 0, /*use_d_pos=*/true, /*record_hist=*/false);
        launch_w8a16_linear(d_last_hid_, w_.lm_head.packed, w_.lm_head.scale,
                            d_logits_, 1, ModelConfig::VOCAB_SIZE, 5120, stream_);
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
        launch_w8a16_linear(d_last_hid_, w_.lm_head.packed, w_.lm_head.scale,
                            d_logits_, 5, ModelConfig::VOCAB_SIZE, 5120, stream_);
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

        if (is_last_chunk && compute_last_logits) {
            if (all_logits && c <= 6) {
                launch_w8a16_linear(d_last_hid_, w_.lm_head.packed, w_.lm_head.scale,
                                    d_logits_, c, ModelConfig::VOCAB_SIZE, 5120, stream_);
            } else {
                const __nv_bfloat16* last_row = d_last_hid_ + static_cast<int64_t>(c - 1) * 5120;
                launch_w8a16_linear(last_row, w_.lm_head.packed, w_.lm_head.scale,
                                    d_logits_, 1, ModelConfig::VOCAB_SIZE, 5120, stream_);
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

int32_t QwenEngine::sample_from_logits_row(int row_idx, float temp, float top_p, int top_k,
                                           uint64_t& rng_state) {
    if (temp <= 0.0f) {
        const __nv_bfloat16* row = d_logits_ + static_cast<int64_t>(row_idx) * ModelConfig::VOCAB_SIZE;
        launch_argmax_bf16(row, 1, ModelConfig::VOCAB_SIZE, d_argmax_out_,
                           d_argmax_vals_, d_argmax_idxs_, stream_);
        int32_t tok = 0;
        CUDA_CHECK(cudaMemcpyAsync(&tok, d_argmax_out_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        return tok;
    }

    const __nv_bfloat16* row = d_logits_ + static_cast<int64_t>(row_idx) * ModelConfig::VOCAB_SIZE;
    launch_bf16_to_f32(row, d_logits_f32_, ModelConfig::VOCAB_SIZE, stream_);
    std::vector<float> logits(ModelConfig::VOCAB_SIZE);
    CUDA_CHECK(cudaMemcpyAsync(logits.data(), d_logits_f32_,
                               ModelConfig::VOCAB_SIZE * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    int K = (top_k > 0 && top_k < ModelConfig::VOCAB_SIZE) ? top_k : 256;
    std::vector<int32_t> idx(ModelConfig::VOCAB_SIZE);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + K, idx.end(),
                      [&](int32_t a, int32_t b) { return logits[a] > logits[b]; });

    float mx = logits[idx[0]];
    std::vector<double> probs(K);
    double sum = 0.0;
    for (int i = 0; i < K; ++i) {
        double p = std::exp((static_cast<double>(logits[idx[i]]) - mx) / temp);
        probs[i] = p;
        sum += p;
    }
    for (int i = 0; i < K; ++i) probs[i] /= sum;

    if (top_p < 1.0f) {
        double cum = 0.0;
        int cut = K;
        for (int i = 0; i < K; ++i) {
            cum += probs[i];
            if (cum >= top_p) {
                cut = i + 1;
                break;
            }
        }
        double rsum = 0.0;
        for (int i = 0; i < cut; ++i) rsum += probs[i];
        double r = rand_uniform01(rng_state) * rsum;
        double acc = 0.0;
        for (int i = 0; i < cut; ++i) {
            acc += probs[i];
            if (r <= acc) return idx[i];
        }
        return idx[cut - 1];
    }

    double r = rand_uniform01(rng_state);
    double acc = 0.0;
    for (int i = 0; i < K; ++i) {
        acc += probs[i];
        if (r <= acc) return idx[i];
    }
    return idx[K - 1];
}

void QwenEngine::run_mtp_forward_and_draft(
    const int32_t* h_toks, const __nv_bfloat16* d_prev_hids,
    int T, int pos_start, int32_t& out_draft_tok) {
    const auto& m = w_.mtp;
    CUDA_CHECK(cudaMemcpyAsync(d_tok_ids_, h_toks, T * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    launch_embed_lookup_w8(d_tok_ids_, T, w_.embed_tokens.packed, w_.embed_tokens.scale,
                           d_mtp_emb_, stream_);
    launch_concat_normed_mtp(d_mtp_emb_, m.pre_fc_norm_emb, d_prev_hids, m.pre_fc_norm_hid,
                             d_mtp_cat_, T, 5120, ModelConfig::RMS_EPS, stream_);
    launch_w8a16_linear(d_mtp_cat_, m.fc.packed, m.fc.scale, d_mtp_hid_, T, 5120, 10240, stream_);

    launch_gemma_rmsnorm(d_mtp_hid_, m.input_norm, d_norm_, T, 5120, ModelConfig::RMS_EPS, stream_);
    launch_w8a16_linear(d_norm_, m.q_proj.packed, m.q_proj.scale, d_q_gate_, T, 12288, 5120, stream_);
    launch_w8a16_linear(d_norm_, m.k_proj.packed, m.k_proj.scale, d_k_in_, T, 1024, 5120, stream_);
    launch_w8a16_linear(d_norm_, m.v_proj.packed, m.v_proj.scale, d_v_in_, T, 1024, 5120, stream_);
    launch_qk_norm_rope_split_gate(
        d_q_gate_, d_k_in_, d_v_in_, m.q_norm_w, m.k_norm_w, nullptr, pos_start, T,
        d_q_rot_, d_gate_rot_, mtp_k_cache_, mtp_v_cache_,
        ModelConfig::ROPE_THETA, ModelConfig::RMS_EPS, stream_);
    launch_gqa_attention_gated(
        d_q_rot_, d_gate_rot_, mtp_k_cache_, mtp_v_cache_,
        nullptr, pos_start, T, pos_start + T, d_gqa_split_, d_attn_out_, stream_);
    launch_w8a16_linear(d_attn_out_, m.o_proj.packed, m.o_proj.scale, d_proj_out_, T, 5120, 6144, stream_);

    launch_fused_add_gemma_rmsnorm(d_proj_out_, d_mtp_hid_, m.post_norm, d_norm_,
                                   T, 5120, ModelConfig::RMS_EPS, stream_);
    launch_w8a16_linear(d_norm_, m.gate_proj.packed, m.gate_proj.scale, d_mlp_gate_, T, 17408, 5120, stream_);
    launch_w8a16_linear(d_norm_, m.up_proj.packed, m.up_proj.scale, d_mlp_up_, T, 17408, 5120, stream_);
    launch_swiglu(d_mlp_gate_, d_mlp_up_, d_mlp_act_, T * 17408, stream_);
    launch_w8a16_linear(d_mlp_act_, m.down_proj.packed, m.down_proj.scale, d_proj_out_, T, 5120, 17408, stream_);

    launch_fused_add_gemma_rmsnorm(d_proj_out_, d_mtp_hid_, m.norm_w, d_mtp_out_,
                                   T, 5120, ModelConfig::RMS_EPS, stream_);

    const __nv_bfloat16* last_out = d_mtp_out_ + static_cast<int64_t>(T - 1) * 5120;
    launch_w8a16_linear(last_out, m.draft_lm_head.packed, m.draft_lm_head.scale,
                        d_mtp_logits_, 1, ModelConfig::MTP_DRAFT_VOCAB, 5120, stream_);
    launch_argmax_bf16(d_mtp_logits_, 1, ModelConfig::MTP_DRAFT_VOCAB, d_argmax_out_,
                       d_argmax_vals_, d_argmax_idxs_, stream_);

    int32_t sub_id = 0;
    CUDA_CHECK(cudaMemcpyAsync(&sub_id, d_argmax_out_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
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
    int use_mtp = (params.mtp_steps > 0 && w_.mtp.loaded && params.temperature <= 0.0f)
        ? std::min(params.mtp_steps, 4) : 0;

    int32_t next_tok = 0;
    int32_t first_draft_tok = 0;

    if (use_mtp == 0) {
        forward_tokens(prompt_tokens.data(), static_cast<int>(prompt_tokens.size()), true, false);
        auto t_prefill = std::chrono::steady_clock::now();
        stats.prefill_ms = std::chrono::duration<double, std::milli>(t_prefill - t_start).count();
        uint64_t rng = params.seed;
        next_tok = sample_from_logits_row(0, params.temperature, params.top_p, params.top_k, rng);
    } else {
        // Chunked prefill + synced MTP KV cache population
        int N = static_cast<int>(prompt_tokens.size());
        if (cur_pos_ + N > max_ctx_) throw std::runtime_error("Context length exceeded max_ctx");
        int offset = 0;
        while (offset < N) {
            int c = std::min(N - offset, MAX_CHUNK);
            bool is_last = (offset + c == N);
            int chunk_pos = cur_pos_;
            CUDA_CHECK(cudaMemcpyAsync(d_tok_ids_, prompt_tokens.data() + offset,
                                       c * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
            launch_embed_lookup_w8(d_tok_ids_, c, w_.embed_tokens.packed, w_.embed_tokens.scale,
                                   d_x_, stream_);
            run_target_layers(c, chunk_pos, false, false);
            cur_pos_ += c;

            if (!is_last) {
                // Shifted prompt tokens [offset+1 .. offset+c] are already known!
                run_mtp_forward_and_draft(prompt_tokens.data() + offset + 1, d_last_hid_,
                                          c, chunk_pos, first_draft_tok);
            } else {
                const __nv_bfloat16* last_row = d_last_hid_ + static_cast<int64_t>(c - 1) * 5120;
                launch_w8a16_linear(last_row, w_.lm_head.packed, w_.lm_head.scale,
                                    d_logits_, 1, ModelConfig::VOCAB_SIZE, 5120, stream_);
                launch_argmax_bf16(d_logits_, 1, ModelConfig::VOCAB_SIZE, d_argmax_out_,
                                   d_argmax_vals_, d_argmax_idxs_, stream_);
                CUDA_CHECK(cudaMemcpyAsync(&next_tok, d_argmax_out_, sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, stream_));
                CUDA_CHECK(cudaStreamSynchronize(stream_));

                // Shifted prompt tokens [offset+1 .. N-1, next_tok] -> populate last chunk of MTP KV + draft[0]!
                std::vector<int32_t> mtp_chunk(c);
                for (int i = 0; i < c - 1; ++i) mtp_chunk[i] = prompt_tokens[offset + 1 + i];
                mtp_chunk[c - 1] = next_tok;
                run_mtp_forward_and_draft(mtp_chunk.data(), d_last_hid_, c, chunk_pos, first_draft_tok);
            }
            offset += c;
        }
    }

    auto t_prefill = std::chrono::steady_clock::now();
    stats.prefill_ms = std::chrono::duration<double, std::milli>(t_prefill - t_start).count();
    uint64_t rng = params.seed;
    stats.first_token_ms = stats.prefill_ms;

    StreamUtf8Decoder utf8_dec;
    auto emit = [&](int32_t tok) -> bool {
        out_tokens.push_back(tok);
        stats.gen_tokens++;
        if (params.stop_on_eos && tok_.is_eos(tok)) return false;
        if (on_piece) {
            std::string piece = utf8_dec.push_token(tok_, tok, true);
            if (!on_piece(tok, piece)) return false;
        }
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
            if (params.temperature <= 0.0f) {
                CUDA_CHECK(cudaMemcpyAsync(d_tok_ids_, &next_tok, sizeof(int32_t),
                                           cudaMemcpyHostToDevice, stream_));
                CUDA_CHECK(cudaMemcpyAsync(d_pos_, &cur_pos_, sizeof(int32_t),
                                           cudaMemcpyHostToDevice, stream_));
                run_target_t1_graph();
                cur_pos_ += 1;
                CUDA_CHECK(cudaMemcpyAsync(&next_tok, d_argmax_out_, sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, stream_));
                CUDA_CHECK(cudaStreamSynchronize(stream_));
            } else {
                forward_tokens(&next_tok, 1, true, false);
                next_tok = sample_from_logits_row(0, params.temperature, params.top_p, params.top_k, rng);
            }
            if (!emit(next_tok)) break;
        }
    } else {
        int K = use_mtp;
        int32_t drafts[4] = {};
        drafts[0] = first_draft_tok;

        // Hidden state from last MTP output (`d_mtp_out_` last row) is already positioned for draft 1
        // Wait: `d_mtp_out_` currently holds `[c, 5120]`, whose last row is at `(c - 1) * 5120`,
        // OR if we copy that 10 KiB row to `d_mtp_out_`[0] before stepping d=1..K-1, let's keep a dedicated 1-row pointer:
        // Note: `run_mtp_forward_and_draft` writes to `d_mtp_out_`[0..T-1], so for T=1 we pass `d_mtp_emb_`? No, `d_prev_hids` is read BEFORE `d_mtp_out_` is written!
        // Copy last row of `d_mtp_out_` into `d_last_hid_`[0] as input `prev_hid` for d=1!
        int last_mtp_rows = (stats.prompt_tokens - 1) % MAX_CHUNK;  // T - 1 of last chunk
        CUDA_CHECK(cudaMemcpyAsync(d_last_hid_, d_mtp_out_ + static_cast<int64_t>(last_mtp_rows) * 5120,
                                   5120 * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));

        bool prof = (std::getenv("QWEN_PROFILE") != nullptr);
        double prof_draft = 0, prof_ver = 0, prof_rb = 0, prof_sync = 0;
        int prof_steps = 0;

        while (stats.gen_tokens < params.max_tokens && cur_pos_ + K + 1 <= max_ctx_) {
            auto tp0 = std::chrono::steady_clock::now();
            // Complete remaining K-1 draft steps (drafts[0] already computed from target hidden!)
            int mtp_cur_pos = cur_pos_;
            for (int d = 1; d < K; ++d) {
                int32_t dtok = 0;
                run_mtp_forward_and_draft(&drafts[d - 1], d_last_hid_, 1, mtp_cur_pos + d - 1, dtok);
                drafts[d] = dtok;
                CUDA_CHECK(cudaMemcpyAsync(d_last_hid_, d_mtp_out_,
                                           5120 * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));
            }
            stats.draft_proposed += K;
            auto tp1 = std::chrono::steady_clock::now();

            // Verify batch: [next_tok, drafts[0], ..., drafts[K-1]] (T_ver = K + 1)
            int T_ver = K + 1;
            int32_t ver_toks[5] = {next_tok, drafts[0], drafts[1], drafts[2], drafts[3]};

            CUDA_CHECK(cudaMemcpyAsync(d_tok_ids_, ver_toks,
                                       T_ver * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
            if (T_ver == 5) {
                CUDA_CHECK(cudaMemcpyAsync(d_pos_, &cur_pos_,
                                           sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
                run_target_t5_graph();
            } else {
                launch_embed_lookup_w8(d_tok_ids_, T_ver, w_.embed_tokens.packed, w_.embed_tokens.scale,
                                       d_x_, stream_);
                run_target_layers(T_ver, cur_pos_, /*use_d_pos=*/false, /*record_hist=*/true);
                launch_w8a16_linear(d_last_hid_, w_.lm_head.packed, w_.lm_head.scale,
                                    d_logits_, T_ver, ModelConfig::VOCAB_SIZE, 5120, stream_);
                launch_argmax_bf16(d_logits_, T_ver, ModelConfig::VOCAB_SIZE, d_argmax_out_,
                                   d_argmax_vals_, d_argmax_idxs_, stream_);
            }

            int32_t target_picks[6] = {};
            CUDA_CHECK(cudaMemcpyAsync(target_picks, d_argmax_out_,
                                       T_ver * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            auto tp2 = std::chrono::steady_clock::now();

            int accepted = 0;
            bool stopped = false;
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

            int pos_before = cur_pos_;
            int keep_steps = accepted + 1;
            cur_pos_ += keep_steps;
            if (keep_steps < T_ver) {
                size_t conv_bytes = 10240ULL * 3 * sizeof(__nv_bfloat16);
                size_t ssm_bytes = 48ULL * 128 * 128 * sizeof(float);
                int hist_slot = keep_steps - 1;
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
                if (prof) {
                    prof_draft += std::chrono::duration<double, std::milli>(tp1 - tp0).count();
                    prof_ver += std::chrono::duration<double, std::milli>(tp2 - tp1).count();
                    prof_rb += std::chrono::duration<double, std::milli>(tp3 - tp2).count();
                    ++prof_steps;
                }
                break;
            }

            // Sync MTP KV cache over [pos_before .. pos_before + accepted] using exact target hidden states
            // Paired with shifted tokens: [drafts[0..accepted-1], next_tok]
            int32_t sync_toks[5];
            for (int i = 0; i < accepted; ++i) sync_toks[i] = drafts[i];
            sync_toks[accepted] = next_tok;
            run_mtp_forward_and_draft(sync_toks, d_last_hid_, keep_steps, pos_before, drafts[0]);
            CUDA_CHECK(cudaMemcpyAsync(d_last_hid_, d_mtp_out_ + static_cast<int64_t>(accepted) * 5120,
                                       5120 * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));
            if (prof) {
                CUDA_CHECK(cudaStreamSynchronize(stream_));
                auto tp4 = std::chrono::steady_clock::now();
                prof_draft += std::chrono::duration<double, std::milli>(tp1 - tp0).count();
                prof_ver += std::chrono::duration<double, std::milli>(tp2 - tp1).count();
                prof_rb += std::chrono::duration<double, std::milli>(tp3 - tp2).count();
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
    auto t_end = std::chrono::steady_clock::now();
    stats.decode_ms = std::chrono::duration<double, std::milli>(t_end - t_prefill).count();
    return stats;
}

}  // namespace qwen
