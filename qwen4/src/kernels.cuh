#pragma once

#include "config.hpp"

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace qwen4 {

// ============================================================================
// Core primitives
// ============================================================================

void launch_embed_lookup_w8(
    const int32_t* d_tok_ids, int T,
    const uint32_t* packed, const uint16_t* scale_bf16,
    __nv_bfloat16* out, int hidden, cudaStream_t s);

void launch_gemma_rmsnorm(
    const __nv_bfloat16* x, const uint16_t* weight_bf16,
    __nv_bfloat16* out, int T, int hidden, float eps, cudaStream_t s);

// Grouped Gemma (1 + weight) RMSNorm: treats each row of [T, groups * group_size]
// as `groups` independent RMSNorm vectors of length `group_size`, with per-element
// weights [groups * group_size].
void launch_grouped_gemma_rmsnorm(
    const __nv_bfloat16* x, const uint16_t* weight_bf16,
    __nv_bfloat16* out, int T, int groups, int group_size, float eps, cudaStream_t s);

// W4A16 (INT4 packed 8/u32, offset 8, group_size 128, F16 scales)
// Verification needs decode's reduction order. Tensor-core tiles round
// dequantized weights to BF16 before accumulation and can flip greedy IDs.
void launch_w4a16_linear(
    const __nv_bfloat16* x, const uint32_t* W_packed, const uint16_t* scales_f16,
    __nv_bfloat16* out, int M, int N, int K, cudaStream_t s, bool match_decode = false);

// W8A16 (INT8 packed 4/u32, offset 128, group_size 128, F16 scales)
void launch_w8a16_linear(
    const __nv_bfloat16* x, const uint32_t* W_packed, const uint16_t* scales_f16,
    __nv_bfloat16* out, int M, int N, int K, cudaStream_t s, bool match_decode = false);

// BF16 linear: out[M, N] = x[M, K] @ W[N, K]^T
void launch_bf16_linear(
    const __nv_bfloat16* x, const uint16_t* W_bf16,
    __nv_bfloat16* out, int M, int N, int K, cudaStream_t s);

void launch_swiglu_split(
    const __nv_bfloat16* gate_up,  // [T, 2 * interm]
    __nv_bfloat16* out,            // [T, interm]
    int T, int interm, cudaStream_t s);

void launch_argmax_bf16(
    const __nv_bfloat16* logits, int V, int32_t* out_idx, cudaStream_t s);

// ============================================================================
// Hyper-Connections / Gated Residual (hc_count=4, hc_lowrank=256)
// ============================================================================

// Broadcast-repeat [T, hidden] -> [T, hc_count * hidden]
void launch_hc_expand(
    const __nv_bfloat16* x, __nv_bfloat16* hc_out,
    int T, int hc_count, int hidden, cudaStream_t s);

// Given H_norm [T, hc_count * hidden]:
//   1. mid = silu((H_norm @ W_down^T) / hc_count)                  [T, lowrank]
//   2. mix_w = sigmoid(mid @ W_up^T)                              [T, hc_count, hidden]
//   3. mixed_out[t, d] = mean_s(mix_w[t, s, d] * H_norm[t, s, d]) [T, hidden]
//   4. If W_inject != nullptr:
//      inject_out[t, s] = 2 * sigmoid((H_norm @ W_inject^T)[t, s] / hc_count) [T, hc_count]
// Workspace `d_mid` must hold [T, lowrank] BF16 and `d_up` must hold [T, hc_count * hidden] BF16.
void launch_hc_mix_and_inject_bf16(
    const __nv_bfloat16* H_norm,         // [T, hc_count * hidden]
    const uint16_t* W_down_bf16,         // [lowrank, hc_count * hidden]
    const uint16_t* W_up_bf16,           // [hc_count * hidden, lowrank]
    const uint16_t* W_inject_bf16,       // [hc_count, hc_count * hidden] or nullptr
    __nv_bfloat16* d_mid,                // scratch [T, lowrank]
    __nv_bfloat16* d_up,                 // scratch [T, hc_count * hidden]
    __nv_bfloat16* mixed_out,            // [T, hidden]
    float* inject_out,                   // [T, hc_count] FP32 (nullable if W_inject == nullptr)
    int T, int hc_count, int hidden, int lowrank, cudaStream_t s);

// Same as above when W_down / W_up are W8A16 quantized (W_inject stays BF16, tiny 4x8192).
void launch_hc_mix_and_inject_w8(
    const __nv_bfloat16* H_norm,
    const uint32_t* W_down_packed, const uint16_t* W_down_scale,
    const uint32_t* W_up_packed, const uint16_t* W_up_scale,
    const uint16_t* W_inject_bf16,       // nullable
    __nv_bfloat16* d_mid,
    __nv_bfloat16* d_up,
    __nv_bfloat16* mixed_out,
    float* inject_out,                   // nullable
    int T, int hc_count, int hidden, int lowrank, cudaStream_t s,
    bool match_decode = false);

// H[t, s, d] += inject_w[t, s] * block_out[t, d]
void launch_hc_inject_add(
    __nv_bfloat16* H,                    // [T, hc_count * hidden] in-place
    const __nv_bfloat16* block_out,      // [T, hidden]
    const float* inject_w,               // [T, hc_count]
    int T, int hc_count, int hidden, cudaStream_t s);

// Fused H[t, s, d] += inject_w[t, s] * block_out[t, d] + grouped Gemma RMSNorm -> H_norm_out
void launch_hc_inject_and_gemma_rmsnorm(
    __nv_bfloat16* H,
    const __nv_bfloat16* block_out,
    const float* inject_w,
    const uint16_t* hc_norm_bf16,
    __nv_bfloat16* H_norm_out,
    int T, int hc_count, int hidden, float eps, cudaStream_t s);

// Cooperative-grid single-launch T=1 Hyper-Connection fusion:
// Phase 1: optional H += prev_inject_w * block_out + grouped Gemma RMSNorm -> H_norm
// Phase 2: H_norm @ W_down (W8) + SiLU -> d_mid, optional H_norm @ W_inject -> inject_out
// Phase 3: d_mid @ W_up (W8) + sigmoid-weighted sum over H_norm -> mixed_out
void launch_hc_full_m1_coop(
    __nv_bfloat16* H,
    const __nv_bfloat16* block_out,
    const float* prev_inject_w,
    const uint16_t* hc_norm_bf16,
    __nv_bfloat16* H_norm,
    const uint32_t* W_down_packed,
    const uint16_t* W_down_scale,
    const uint32_t* W_up_packed,
    const uint16_t* W_up_scale,
    const uint16_t* W_inject_bf16,
    __nv_bfloat16* d_mid,
    __nv_bfloat16* d_up_fallback,
    __nv_bfloat16* mixed_out,
    float* inject_out,
    int hc_count, int hidden, int lowrank, float eps, cudaStream_t s,
    const uint16_t* W_router_bf16 = nullptr,
    float* router_logits = nullptr,
    int32_t* router_topk_ids = nullptr,
    float* router_topk_weights = nullptr,
    int router_num_experts = 0,
    int router_top_k = 0,
    int32_t* router_done_counter = nullptr);

// GDN QKV/Z and BF16 A/B. W8 fuses 1-8 exact decode rows with K=2048.
void launch_gdn_in_proj_fused(
    const __nv_bfloat16* x,
    const uint32_t* qkv_packed, const uint16_t* qkv_scale, __nv_bfloat16* out_qkv, int n_qkv,
    const uint32_t* z_packed, const uint16_t* z_scale, __nv_bfloat16* out_z, int n_z,
    const uint16_t* a_bf16, __nv_bfloat16* out_a, int n_a,
    const uint16_t* b_bf16, __nv_bfloat16* out_b, int n_b,
    int T, int K, cudaStream_t s,
    __nv_bfloat16* conv_state = nullptr, const uint16_t* conv_w = nullptr, bool match_decode = false, bool w8 = false);

// QSA Q/K/V and W8 indexer. W8 fuses 1-8 exact decode rows with K=2048.
void launch_qsa_qkv_idx_fused(
    const __nv_bfloat16* x,
    const uint32_t* q_packed, const uint16_t* q_scale, __nv_bfloat16* out_q, int n_q,
    const uint32_t* k_packed, const uint16_t* k_scale, __nv_bfloat16* out_k, int n_k,
    const uint32_t* v_packed, const uint16_t* v_scale, __nv_bfloat16* out_v, int n_v,
    const uint32_t* idx_packed, const uint16_t* idx_scale, __nv_bfloat16* out_idx, int n_idx,
    int T, int K, cudaStream_t s, bool match_decode = false, bool w8 = false);

// ============================================================================
// PLE / N-gram Embeddings (layer 1)
// ============================================================================

// Compute hashed n-gram row IDs [T, ngram_heads] (int64) with EOS boundary reset.
// `ctx_ids` holds the previous `ngram_size - 1` (2) token IDs (initialized to eos_token_id).
// If `commit_ctx` is true, updates `ctx_ids` in-place with the last 2 tokens of this batch.
void launch_ple_hash_ngrams(
    const int32_t* input_ids,            // [T]
    int32_t* ctx_ids,                    // [2] device buffer (prev tokens)
    const int64_t* layer_multipliers,    // [3]
    const int64_t* head_vocab_sizes,     // [16]
    const int64_t* head_offsets,         // [16]
    int64_t* out_row_ids,                // [T, 16]
    int T, int eos_token_id, bool commit_ctx, cudaStream_t s);

// Gather [T, 16] rows of `head_dim=128` from host-UVA (or device) table -> [T, 2048] BF16.
// W8 format: packed uint32 [total_rows, 32] (offset 128), scale FP16 [total_rows] (1 group/row).
void launch_ple_gather_w8(
    const int64_t* row_ids,              // [T, 16]
    const uint32_t* table_packed,        // [total_rows, 32] (UVA or device)
    const uint16_t* table_scale_f16,     // [total_rows] FP16
    __nv_bfloat16* out_embed,            // [T, 2048]
    int T, int ngram_heads, int head_dim, cudaStream_t s);

// W4 format: packed uint32 [total_rows, 16] (offset 8), scale FP16 [total_rows] (1 group/row).
void launch_ple_gather_w4(
    const int64_t* row_ids,              // [T, 16]
    const uint32_t* table_packed,        // [total_rows, 16] (UVA or device)
    const uint16_t* table_scale_f16,     // [total_rows] FP16
    __nv_bfloat16* out_embed,            // [T, 2048]
    int T, int ngram_heads, int head_dim, cudaStream_t s);

// BF16 format (for reference testing).
void launch_ple_gather_bf16(
    const int64_t* row_ids,
    const uint16_t* table_bf16,
    __nv_bfloat16* out_embed,
    int T, int ngram_heads, int head_dim, cudaStream_t s);

// Fused PLE stream gating:
//   K_norm = grouped_rmsnorm(key_proj_out, norm_key_w)     [T, 4, 2048]
//   Q_norm = grouped_rmsnorm(H, norm_query_w)              [T, 4, 2048]
//   g = sum_d(K_norm * Q_norm) / sqrt(2048)                [T, 4]
//   g = sign(g) * sqrt(max(|g|, 1e-6))
//   G[t, s, d] = sigmoid(g[t, s]) * value_proj_out[t, d]   [T, 8192]
//   G_norm = grouped_rmsnorm(G, norm_conv_w)               [T, 8192]
void launch_ple_gate_and_norm(
    const __nv_bfloat16* H,              // [T, 8192]
    const __nv_bfloat16* key_proj_out,   // [T, 8192]
    const __nv_bfloat16* value_proj_out, // [T, 2048]
    const uint16_t* norm_key_w,          // [8192] (+1)
    const uint16_t* norm_query_w,        // [8192] (+1)
    const uint16_t* norm_conv_w,         // [8192] (+1)
    __nv_bfloat16* out_gated,            // [T, 8192]
    __nv_bfloat16* out_gated_norm,       // [T, 8192]
    int T, int hc_count, int hidden, float eps, cudaStream_t s);

// Dilated causal depthwise conv1d (kernel=4, dilation=3, state_len=9) + SiLU + add to H:
//   conv_state: [channels, 9] BF16 (oldest at [0], newest at [8])
//   conv_w:     [channels, 4] BF16
//   H[t, c] += gated[t, c] + silu(conv1d(gated_norm)[t, c])
// If `commit_state` is false, conv_state is NOT mutated (for speculative verification).
void launch_ple_dilated_conv_silu_add(
    __nv_bfloat16* H,                    // [T, 8192] in-place
    const __nv_bfloat16* gated,          // [T, 8192]
    const __nv_bfloat16* gated_norm,     // [T, 8192]
    __nv_bfloat16* conv_state,           // [8192, 9]
    const uint16_t* conv_w,              // [8192, 4]
    int T, int channels, int kernel_size, int dilation,
    bool commit_state, cudaStream_t s);

// ============================================================================
// Gated DeltaNet (16 K heads, 32 V heads, head_dim=128, SIGMOID output gate)
// ============================================================================

void launch_causal_conv1d_silu(
    __nv_bfloat16* qkv,                  // [T, qkv_stride], first 8192 cols updated in-place
    __nv_bfloat16* conv_state,           // [8192, 3]
    const uint16_t* conv_w,              // [8192, 4]
    int T, int channels,
    __nv_bfloat16* conv_raw_in,          // nullable; if non-null, conv_state is NOT mutated
    cudaStream_t s, int qkv_stride = 8192);

void launch_gated_deltanet_recurrent(
    const __nv_bfloat16* qkv_conv,       // [T, qkv_stride]
    const __nv_bfloat16* a,              // [T, 32]
    const __nv_bfloat16* b,              // [T, 32]
    const float* A_log,                  // [32]
    const float* dt_bias,                // [32]
    float* ssm_state,                    // [32, 128, 128] FP32
    __nv_bfloat16* core_out,             // [T, 32, 128]
    int T, int n_k_heads, int n_v_heads, int head_dim,
    float* compact_decay,                // nullable
    float* compact_knorm,                // nullable
    float* compact_delta,                // nullable
    cudaStream_t s, int qkv_stride = 8192);

// Chunkwise parallel WY Tensor Core Gated DeltaNet prefill (chunk size 64, 16K/32V, head_dim=128).
// Uses sub-batches that fit within `workspace_bytes` (~2.25 MiB per 64-token chunk).
void launch_gated_deltanet_chunkwise(
    const __nv_bfloat16* qkv_conv,       // [T, qkv_stride]
    const __nv_bfloat16* a,              // [T, 32]
    const __nv_bfloat16* b,              // [T, 32]
    const float* A_log,                  // [32]
    const float* dt_bias,                // [32]
    float* ssm_state,                    // [32, 128_K, 128_V] FP32
    __nv_bfloat16* core_out,             // [T, 32, 128]
    int T, int qkv_stride,
    void* workspace, size_t workspace_bytes,
    cudaStream_t s);

// Fused T==1 zero-spill GDN recurrence + gated sigmoid RMSNorm (eliminates s_reg[128] spill & norm launch)
void launch_gated_deltanet_recurrent_m1_norm(
    const __nv_bfloat16* qkv_conv,       // [1, qkv_stride]
    const __nv_bfloat16* z_in,           // [1, n_v_heads * 128]
    const __nv_bfloat16* a,              // [1, 32]
    const __nv_bfloat16* b,              // [1, 32]
    const float* A_log,                  // [32]
    const float* dt_bias,                // [32]
    const uint16_t* norm_w,              // [128]
    float* ssm_state,                    // [32, 128, 128] FP32
    __nv_bfloat16* norm_out,             // [1, 32, 128]
    int32_t* completion,                // legacy ABI, one CTA per head needs no counters
    int n_k_heads, int n_v_heads, int head_dim, float rms_eps,
    cudaStream_t s, int qkv_stride = 8192);
// Qwen4 GDN output norm uses SIGMOID(z) (NOT SiLU!), with bare weight (NO +1).
void launch_rmsnorm_gated_sigmoid(
    const __nv_bfloat16* x,              // [T, n_heads, head_dim]
    const __nv_bfloat16* z,              // [T, z_stride]
    const uint16_t* weight_bf16,         // [head_dim] (NO +1!)
    __nv_bfloat16* out,                  // [T, n_heads * head_dim]
    int T, int n_heads, int head_dim, float eps, cudaStream_t s,
    int z_stride = 4096);

// ============================================================================
// QSA Sparse Attention + Indexer (16 Q / 2 KV heads, D=256, 4 idx Q / 1 idx K, D_idx=128)
// ============================================================================

// QK norm + interleaved 3D M-RoPE (64 dims) + split gate + store into KV cache (BF16 / INT8 / WHT4).
void launch_qk_norm_rope_split_gate_bf16(
    const __nv_bfloat16* q_gate_in,      // [T, 8192]
    const __nv_bfloat16* k_in,           // [T, 512]
    const __nv_bfloat16* v_in,           // [T, 512]
    const uint16_t* q_norm_w,            // [256] (+1)
    const uint16_t* k_norm_w,            // [256] (+1)
    const int32_t* d_pos_arr,            // [1] or nullptr -> host_pos_start
    int host_pos_start, int T,
    __nv_bfloat16* q_out,                // [T, 16, 256]
    __nv_bfloat16* gate_out,             // [T, 16, 256]
    __nv_bfloat16* k_cache,              // [max_seq, 2, 256]
    __nv_bfloat16* v_cache,              // [max_seq, 2, 256]
    float rope_theta, float eps, cudaStream_t s,
    const int32_t* block_table = nullptr,
    const int3* positions = nullptr,
    const int32_t* d_rope_delta = nullptr);

void launch_qk_norm_rope_split_gate_kv8(
    const __nv_bfloat16* q_gate_in, const __nv_bfloat16* k_in, const __nv_bfloat16* v_in,
    const uint16_t* q_norm_w, const uint16_t* k_norm_w,
    const int32_t* d_pos_arr, int host_pos_start, int T,
    __nv_bfloat16* q_out, __nv_bfloat16* gate_out,
    int8_t* k_cache_i8, int8_t* v_cache_i8,
    uint16_t* k_scale, uint16_t* v_scale,
    float rope_theta, float eps, cudaStream_t s,
    const int32_t* block_table = nullptr,
    const int3* positions = nullptr,
    const int32_t* d_rope_delta = nullptr);

void launch_qk_norm_rope_split_gate_wht4(
    const __nv_bfloat16* q_gate_in, const __nv_bfloat16* k_in, const __nv_bfloat16* v_in,
    const uint16_t* q_norm_w, const uint16_t* k_norm_w,
    const int32_t* d_pos_arr, int host_pos_start, int T,
    __nv_bfloat16* q_out, __nv_bfloat16* gate_out,
    uint8_t* k_cache, uint8_t* v_cache,
    uint16_t* k_scale, uint16_t* v_scale,
    float rope_theta, float eps, cudaStream_t s,
    const int32_t* block_table = nullptr,
    const int3* positions = nullptr,
    const int32_t* d_rope_delta = nullptr,
    KvCacheMode mode = KvCacheMode::WHT4);

// QSA Indexer Step 1:
//   - Q_idx [T, 4, 128] = rope(q_layernorm(qk_in[:, :512]))
//   - Append K_idx [T, 128] into raw_k_tail [4, 128] + tail_pos [4] (int3).
//   - For every complete 4-token block b = floor((pos_start + t) / 4):
//     k_blk[b] = rope_at_block_start(k_layernorm(mean_fp32(k_group[4])))
//     stored in compressed_k_cache[b, 128] BF16.
//   - Updates tail buffer if `commit_tail` is true.
void launch_qsa_indexer_qk_and_compress(
    const __nv_bfloat16* qk_in,          // [T, 640]
    const uint16_t* q_ln_w,              // [128] (+1)
    const uint16_t* k_ln_w,              // [128] (+1)
    const int32_t* d_pos_arr,            // [1] or nullptr
    int host_pos_start, int T,
    __nv_bfloat16* q_idx_out,            // [T, 4, 128] or null for keys only
    __nv_bfloat16* compressed_k_cache,   // [max_blocks, 128]
    __nv_bfloat16* tail_k_buf,           // [4, 128] (incomplete group buffer)
    int3* tail_pos_buf,                  // [4] (M-RoPE positions of tail tokens)
    float rope_theta, float eps, bool commit_tail, cudaStream_t s,
    const int3* positions = nullptr,
    const int32_t* d_rope_delta = nullptr,
    const int32_t* block_table = nullptr);

// After speculative compression with commit_tail=false, retain the accepted
// prefix of qk [layers, row_stride, 640]. Complete blocks are already in KV.
void launch_commit_qsa_indexer_tail(
    const __nv_bfloat16* qk, __nv_bfloat16* tail_k, int3* tail_pos,
    int layers, int row_stride, int pos_start, int accepted,
    const int32_t* d_rope_delta, cudaStream_t s);

// QSA Indexer Step 2:
//   For each query token t (at causal position pos_t = pos_start + t):
//   - Complete blocks: 0 .. floor((pos_t + 1) / 4) - 1
//   - Score[b] = sum_{h=0..3} relu(dot(q_idx[t, h], compressed_k_cache[b])) / sqrt(128)
//   - Select top `min(num_complete_blocks, budget_blocks)` blocks -> expand to 4 KV indices each.
//   - Append incomplete tail tokens `complete_blocks * 4 .. pos_t`.
//   - Write `out_num_selected[t]` and `out_indices[t, 0 .. out_num_selected[t]-1]` (int32).
void launch_qsa_indexer_score_topk(
    const __nv_bfloat16* q_idx,          // [T, 4, 128]
    const __nv_bfloat16* compressed_k_cache, // [max_blocks, 128]
    const int32_t* d_pos_arr,            // [1] or nullptr
    int host_pos_start, int T,
    int budget_blocks,                   // 512 (2048 tokens)
    float* score_scratch,                // [T, max_blocks_stride] or a bounded workspace
    int32_t* out_indices,                // [T, IDX_MAX_SELECTED]
    int32_t* out_num_selected,           // [T]
    int max_blocks_stride,
    cudaStream_t s, bool radix_qsa = false,
    size_t workspace_floats = 0,         // 0 keeps the full stride for callers inspecting scores
    const int32_t* block_table = nullptr);

// QSA Sparse GQA Attention (16 Q / 2 KV heads, head_dim=256) over `selected_indices`,
// fused with `* sigmoid(gate)`.
void launch_qsa_sparse_gqa_bf16(
    const __nv_bfloat16* q,              // [T, 16, 256]
    const __nv_bfloat16* gate,           // [T, 16, 256]
    const __nv_bfloat16* k_cache,        // [max_seq, 2, 256]
    const __nv_bfloat16* v_cache,        // [max_seq, 2, 256]
    const int32_t* selected_indices,     // [T, max_sel_stride]
    const int32_t* num_selected,         // [T]
    int T, int max_sel_stride,
    __nv_bfloat16* out,                  // [T, 16, 256]
    cudaStream_t s,
    const int32_t* block_table = nullptr,
    float* split_scratch = nullptr);

void launch_qsa_sparse_gqa_kv8(
    const __nv_bfloat16* q, const __nv_bfloat16* gate,
    const int8_t* k_cache_i8, const int8_t* v_cache_i8,
    const uint16_t* k_scale, const uint16_t* v_scale,
    const int32_t* selected_indices, const int32_t* num_selected,
    int T, int max_sel_stride,
    __nv_bfloat16* out, cudaStream_t s,
    const int32_t* block_table = nullptr,
    float* split_scratch = nullptr);

void launch_qsa_sparse_gqa_wht4(
    const __nv_bfloat16* q, const __nv_bfloat16* gate,
    const uint8_t* k_cache, const uint8_t* v_cache,
    const uint16_t* k_scale, const uint16_t* v_scale,
    const int32_t* selected_indices, const int32_t* num_selected,
    int T, int max_sel_stride,
    __nv_bfloat16* out, cudaStream_t s,
    const int32_t* block_table = nullptr,
    float* split_scratch = nullptr,
    KvCacheMode mode = KvCacheMode::WHT4);

// ============================================================================
// Sparse MoE (256 experts, top_k=8, norm_topk_prob=true, interm=512 + shared expert)
// ============================================================================

// Router: logits = x @ W_gate^T [T, 256], FP32 softmax, top-8, renormalize.
void launch_moe_router_topk8(
    const __nv_bfloat16* x,              // [T, hidden]
    const uint16_t* W_gate_bf16,         // [num_experts, hidden]
    int32_t* topk_ids,                   // [T, top_k]
    float* topk_weights,                 // [T, top_k]
    int T, int hidden, int num_experts, int top_k, cudaStream_t s,
    float* logits_scratch = nullptr,     // optional [T, num_experts], enables multi-SM decode
    int32_t* done_counter = nullptr,    // optional zero-initialized counter for the one-warp T=1 router
    bool match_decode = false);        // use the cooperative decode order even when the counter exists

// Routed experts (W4A16 g128):
//   gate_up_packed: [num_experts, 2*interm, hidden/8] uint32
//   gate_up_scale:  [num_experts, 2*interm, hidden/128] FP16
//   down_packed:    [num_experts, hidden, interm/8] uint32
//   down_scale:     [num_experts, hidden, interm/128] FP16
//   d_interm_buf:   scratch [T, top_k, interm] BF16
//   out:            [T, hidden] BF16 (overwritten with weighted sum of top_k experts)
void launch_moe_experts_w4a16(
    const __nv_bfloat16* x,              // [T, hidden]
    const int32_t* topk_ids,             // [T, top_k]
    const float* topk_weights,           // [T, top_k]
    const uint32_t* gate_up_packed,
    const uint16_t* gate_up_scale,
    const uint32_t* down_packed,
    const uint16_t* down_scale,
    __nv_bfloat16* d_interm_buf,         // [T, top_k, interm]
    __nv_bfloat16* out,                  // [T, hidden]
    int T, int hidden, int interm, int top_k, cudaStream_t s,
    int num_experts = 0,
    int32_t* d_exp_offsets = nullptr,    // optional [num_experts + 1]
    int32_t* d_sorted_tk = nullptr,      // optional [T * top_k]
    float* d_down_partial = nullptr,    // optional [T * top_k * hidden] deterministic partial buffer
    bool tensor_prefill = true);

// BF16 routed experts (reference / unquantized).
void launch_moe_experts_bf16(
    const __nv_bfloat16* x,
    const int32_t* topk_ids,
    const float* topk_weights,
    const uint16_t* gate_up_bf16,        // [num_experts, 2*interm, hidden]
    const uint16_t* down_bf16,           // [num_experts, hidden, interm]
    __nv_bfloat16* d_interm_buf,         // [T, top_k, interm]
    __nv_bfloat16* out,                  // [T, hidden]
    int T, int hidden, int interm, int top_k, cudaStream_t s);

// Fused shared expert gate_proj + up_proj + SwiGLU -> out[T, interm]
// d_gu_scratch must hold [T, 2 * interm] BF16 (used on the batched WMMA path for T > 8).
void launch_moe_shared_gate_up_swiglu_w4a16(
    const __nv_bfloat16* x,              // [T, hidden]
    const uint32_t* gate_packed,
    const uint16_t* gate_scale,
    const uint32_t* up_packed,
    const uint16_t* up_scale,
    __nv_bfloat16* d_gu_scratch,         // [T, 2 * interm]
    __nv_bfloat16* out,                  // [T, interm]
    int T, int hidden, int interm, cudaStream_t s,
    const uint16_t* shared_gate_w = nullptr,
    float* d_shared_gate_scalar = nullptr);

void launch_moe_shared_down_gate_add_w4a16(
    __nv_bfloat16* out,
    const __nv_bfloat16* act,
    const uint32_t* down_packed, const uint16_t* down_scale,
    const float* shared_gate_scalar,
    int T, int hidden, int interm, cudaStream_t s);

// Shared expert gate + add: out[t, d] += sigmoid(dot(x[t], shared_gate_w)) * shared_out[t, d]
void launch_moe_shared_gate_add(
    __nv_bfloat16* out,                  // [T, hidden] in-place
    const __nv_bfloat16* shared_out,     // [T, hidden]
    const __nv_bfloat16* x,              // [T, hidden]
    const uint16_t* shared_gate_w,       // [1, hidden] BF16
    int T, int hidden, cudaStream_t s);

// Fused routed and shared expert decode. With shared_w8, pass the concatenated
// gate/up in shared_gate_packed and use hidden=2048, interm=512, top_k=8.
void launch_moe_routed_and_shared_w4a16_m1(
    const __nv_bfloat16* x,              // [rows, hidden]
    const int32_t* topk_ids,             // [rows, top_k]
    const float* topk_weights,           // [rows, top_k]
    const uint32_t* gate_up_packed,
    const uint16_t* gate_up_scale,
    const uint32_t* down_packed,
    const uint16_t* down_scale,
    const uint32_t* shared_gate_packed,
    const uint16_t* shared_gate_scale,
    const uint32_t* shared_up_packed,
    const uint16_t* shared_up_scale,
    const uint32_t* shared_down_packed,
    const uint16_t* shared_down_scale,
    const uint16_t* shared_gate_w,
    __nv_bfloat16* d_interm_buf,         // [rows, top_k, interm]
    __nv_bfloat16* d_sh_act,             // [rows, interm]
    float* d_sh_gate_scalar,             // [rows]
    __nv_bfloat16* out,                  // [rows, hidden]
    int hidden, int interm, int top_k, cudaStream_t s, int rows = 1, bool shared_w8 = false);

// GPU Top-K sampling candidate extraction (12-bit order-preserving radix histogram).
struct GpuSampleCandBuf {
    static constexpr int MAX_CAND = 1024;
    int32_t total_cand;
    int32_t cand_count;
    int32_t ids[MAX_CAND];
    float vals[MAX_CAND];
};

// Device-resident dynamic sampling parameters for CUDA-graphed sampled decode.
struct GpuSampleParams {
    int32_t top_k;
    int32_t use_pen;
    float rep_pen;
    float pres_pen;
};

void launch_sample_candidates_bf16(
    const __nv_bfloat16* d_logits,       // [vocab_size]
    const uint8_t* d_seen_mask,          // optional [vocab_size]
    int vocab_size, int top_k,
    float repetition_penalty, float presence_penalty,
    int32_t* d_hist_4096,                // [4096]
    int32_t* d_meta_4,                   // [4]
    GpuSampleCandBuf* d_out_buf,
    cudaStream_t s);

void launch_sample_candidates_bf16_dyn(
    const __nv_bfloat16* d_logits,       // [vocab_size]
    const uint8_t* d_seen_mask,          // [vocab_size] (gated by d_params->use_pen)
    int vocab_size,
    const GpuSampleParams* d_params,     // device pointer updated per token
    int32_t* d_hist_4096,                // [4096]
    int32_t* d_meta_4,                   // [4]
    GpuSampleCandBuf* d_out_buf,
    cudaStream_t s);
// ============================================================================
// MTP 4-stream HC Input Fusion
// ============================================================================

// e = fc_embedding(pre_fc_norm_embedding(embed))              [T, 2048]
// h = fc_hidden(pre_fc_norm_hidden(H_target).view(T,4,2048))  [T, 4, 2048]
// H_mtp[t, s, d] = e[t, d] + h[t, s, d]                       [T, 8192]
void launch_mtp_hc_fuse_bf16(
    const __nv_bfloat16* embed,          // [T, hidden]
    const __nv_bfloat16* H_target,       // [T, hc_count * hidden]
    const uint16_t* pre_fc_norm_emb_w,   // [hidden] (+1)
    const uint16_t* pre_fc_norm_hid_w,   // [hc_count * hidden] (+1) — single RMSNorm over 8192!
    const uint16_t* fc_emb_w,            // [hidden, hidden] BF16
    const uint16_t* fc_hid_w,            // [hidden, hidden] BF16
    __nv_bfloat16* d_scratch_emb,        // [T, hidden]
    __nv_bfloat16* d_scratch_hid,        // [T, hc_count * hidden]
    __nv_bfloat16* H_mtp_out,            // [T, hc_count * hidden]
    int T, int hc_count, int hidden, float eps, cudaStream_t s);

// ============================================================================
// Speculative Verification Compact Rollback / Commit (GDN + PLE Conv1D)
// ============================================================================

// Restore conv_state from backup and shift in the first `keep_n` frames of `raw_in` [T, channels].
// Works for both GDN (state_len=3) and PLE dilated conv (state_len=9).
// Layers are independent. Captured rows use a fixed stride of max_steps
// even when verification accepts fewer tokens. Single-layer calls need no stride.
void launch_commit_compact_conv(
    const __nv_bfloat16* conv_backup,    // [channels, state_len]
    const __nv_bfloat16* raw_in,         // [T, channels]
    __nv_bfloat16* conv_state,           // [channels, state_len]
    int channels, int state_len, int keep_n, cudaStream_t s,
    int layers = 1, int max_steps = 0);

// Commit the first `keep_n` rank-1 delta updates into ssm_state (ssm_backup may alias ssm_state).
void launch_commit_compact_gdn(
    const float* ssm_backup,             // [n_v_heads, head_dim, head_dim]
    const float* compact_decay,          // [T, n_v_heads]
    const float* compact_knorm,          // [T, n_k_heads, head_dim]
    const float* compact_delta,          // [T, n_v_heads, head_dim]
    float* ssm_state,                    // [n_v_heads, head_dim, head_dim]
    int n_k_heads, int n_v_heads, int head_dim, int keep_n, cudaStream_t s,
    int layers = 1, int max_steps = 0);

}  // namespace qwen4
