#pragma once

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace qwen {

void init_kernel_attributes();

// All kernels operate on stream `s` with BF16 activations unless noted.

void launch_embed_lookup_w8(
    const int32_t* d_tok_ids, int T,
    const uint32_t* packed, const uint16_t* scale_bf16,
    __nv_bfloat16* out, cudaStream_t s);

void launch_gemma_rmsnorm(
    const __nv_bfloat16* x, const uint16_t* weight_bf16,
    __nv_bfloat16* out, int T, int hidden, float eps, cudaStream_t s);

void launch_fused_add_gemma_rmsnorm(
    const __nv_bfloat16* x, __nv_bfloat16* residual,
    const uint16_t* weight_bf16, __nv_bfloat16* out,
    int T, int hidden, float eps, cudaStream_t s);

// W4A16 (INT4 packed 8/u32, offset 8, group_size 128, F16 scales)
void launch_w4a16_linear(
    const __nv_bfloat16* x, const uint32_t* W_packed, const uint16_t* scales_f16,
    __nv_bfloat16* out, int M, int N, int K, cudaStream_t s);

// Both Marlin loaders require 16-byte aligned input rows. Serialize
// projections that reuse the shared split-K buffer on the model stream.
// Optional W4 scratch for 1..8 rows. Provide at least this many
// floats, 16-byte aligned and disjoint from inputs, output and split sums.
inline constexpr int MARLIN_W4_WORKSPACE_FLOATS = 136 * (8 + 4 * 32 * 4);
// For an N slice, pass the full projection width as split_k_parent_n to
// retain the same K partition and reduction order as the unsliced launch.
void launch_w4a16_marlin(
    const __nv_bfloat16* x, const uint32_t* W_marlin, const uint16_t* scales_marlin,
    __nv_bfloat16* out, int M, int N, int K, cudaStream_t s, float* workspace = nullptr,
    int split_k_parent_n = 0);

// For M > 32, reuse a single scaled FP16 copy of each row group across
// all N tiles. Scratch must be disjoint, 16-byte aligned and at least this
// large. K is a multiple of 128 as for the packed weights.
inline constexpr size_t marlin_w4_prefill_bytes(int M, int K) {
    return size_t((M + 63) / 64) * (K / 128) * 64 * (128 * sizeof(uint16_t) + sizeof(float));
}
void launch_w4a16_marlin_prefill(
    const __nv_bfloat16* x, const uint32_t* W_marlin, const uint16_t* scales_marlin,
    __nv_bfloat16* out, int M, int N, int K, cudaStream_t s, void* scratch);

// W8A16 (INT8 packed 4/u32, offset 128, group_size 128, F16 scales)
void launch_w8a16_linear(
    const __nv_bfloat16* x, const uint32_t* W_packed, const uint16_t* scales_f16,
    __nv_bfloat16* out, int M, int N, int K, cudaStream_t s);

// As for W4, retain the full projection width for split-K when slicing N.
void launch_w8a16_marlin(
    const __nv_bfloat16* x, const uint32_t* W_marlin, const uint16_t* scales_marlin,
    __nv_bfloat16* out, int M, int N, int K, cudaStream_t s, int split_k_parent_n = 0);

// BF16 linear (for small projections like in_proj_a, in_proj_b: [48, 5120])
void launch_bf16_linear(
    const __nv_bfloat16* x, const uint16_t* W_bf16,
    __nv_bfloat16* out, int M, int N, int K, cudaStream_t s);

// Linear attention kernels
void launch_causal_conv1d_silu(
    __nv_bfloat16* qkv,          // [T, qkv_stride], updates first 10240 cols in-place
    __nv_bfloat16* conv_state,   // [10240, 3]
    const uint16_t* conv_w,      // [10240, 4] BF16
    int T,
    __nv_bfloat16* conv_raw_in,  // Optional [T, 10240] raw inputs; if non-null, conv_state is NOT mutated
    cudaStream_t s,
    int qkv_stride = 10240);

void launch_conv_commit_compact(
    __nv_bfloat16* conv_state_buf,     // [48, 10240, 3]
    const __nv_bfloat16* conv_raw_in,  // [48, 8, 10240]
    int keep_steps,
    cudaStream_t s);

// Optional workspace for 2..8 rows. Provide 4192 * T floats aligned to
// 8 bytes, disjoint from inputs, state and outputs until the stream has
// consumed them. A null pointer selects the scalar path for these rows.
void launch_gated_deltanet_recurrent(
    const __nv_bfloat16* qkv_conv,  // [T, qkv_stride]
    const __nv_bfloat16* a,         // [T, 48]
    const __nv_bfloat16* b,         // [T, 48]
    const float* A_log,             // [48] FP32
    const float* dt_bias,           // [48] FP32
    float* ssm_state,               // [48, 128, 128] FP32
    __nv_bfloat16* core_out,        // [T, 48, 128]
    int T,
    float* compact_decay,           // Optional [T, 48]; if non-null, ssm_state is NOT mutated
    float* compact_knorm,           // Optional [T, 16, 128]
    float* compact_delta,           // Optional [T, 48, 128]
    cudaStream_t s,
    int qkv_stride = 10240, float* workspace = nullptr);

void launch_gdn_projections(
    const __nv_bfloat16* input, const uint16_t* weight_a, const uint16_t* weight_b,
    __nv_bfloat16* output_a, __nv_bfloat16* output_b, int rows, cudaStream_t stream,
    bool batch_verify = false);

void launch_gdn_commit_compact(
    float* ssm_state_buf,          // [48, 48, 128, 128]
    const float* compact_decay,    // [48, 8, 48]
    const float* compact_knorm,    // [48, 8, 16, 128]
    const float* compact_delta,    // [48, 8, 48, 128]
    int keep_steps,
    cudaStream_t s);

// Chunkwise Tensor-Core Gated DeltaNet prefill (chunk=64, workspace >= 28 MiB for T<=512)
void launch_gated_deltanet_chunkwise(
    const __nv_bfloat16* qkv_conv,  // [T, qkv_stride]
    const __nv_bfloat16* a,         // [T, 48]
    const __nv_bfloat16* b,         // [T, 48]
    const float* A_log,             // [48] FP32
    const float* dt_bias,           // [48] FP32
    float* ssm_state,               // [48, 128, 128] FP32
    __nv_bfloat16* core_out,        // [T, 48, 128]
    int T,
    int qkv_stride,
    void* workspace,
    cudaStream_t s);

void launch_rmsnorm_gated_silu(
    const __nv_bfloat16* x,         // [T, 48, 128]
    const __nv_bfloat16* z,         // [T, z_stride] (first 6144 cols = [48, 128])
    const uint16_t* weight_bf16,    // [128] (NO +1!)
    __nv_bfloat16* out,             // [T, 6144]
    int T, int n_heads, int head_dim, float eps, cudaStream_t s,
    int z_stride = 6144);

// Full attention kernels (optional block_table maps logical block pos>>4 -> physical block, KV_BLOCK_SIZE=16)
// In all three formats, a null q_gate_in writes only the four K/V heads.
void launch_qk_norm_rope_split_gate(
    const __nv_bfloat16* q_gate_in, // [T, qg_stride]
    const __nv_bfloat16* k_in,      // [T, kv_stride]
    const __nv_bfloat16* v_in,      // [T, kv_stride]
    const uint16_t* q_norm_w,       // [256] (+1)
    const uint16_t* k_norm_w,       // [256] (+1)
    const int32_t* d_pos_arr,       // [1] starting position (for CUDA graph!) or host pos if null
    int host_pos_start,
    int T,
    __nv_bfloat16* q_out,           // [T, 24, 256]
    __nv_bfloat16* gate_out,        // [T, 24, 256]
    __nv_bfloat16* k_cache,         // [max_seq, 4, 256]
    __nv_bfloat16* v_cache,         // [max_seq, 4, 256]
    float rope_theta, float eps, cudaStream_t s,
    int qg_stride = 12288, int kv_stride = 1024,
    const int32_t* block_table = nullptr, const int3* positions = nullptr,
    const int32_t* d_rope_delta = nullptr);

void launch_qk_norm_rope_split_gate_kv8(
    const __nv_bfloat16* q_gate_in, // [T, qg_stride]
    const __nv_bfloat16* k_in,      // [T, kv_stride]
    const __nv_bfloat16* v_in,      // [T, kv_stride]
    const uint16_t* q_norm_w,       // [256] (+1)
    const uint16_t* k_norm_w,       // [256] (+1)
    const int32_t* d_pos_arr,       // [1] starting position or null
    int host_pos_start,
    int T,
    __nv_bfloat16* q_out,           // [T, 24, 256]
    __nv_bfloat16* gate_out,        // [T, 24, 256]
    int8_t* k_cache_i8,             // [max_seq, 4, 256]
    int8_t* v_cache_i8,             // [max_seq, 4, 256]
    uint16_t* k_scale,              // [max_seq, 4] FP16
    uint16_t* v_scale,              // [max_seq, 4] FP16
    float rope_theta, float eps, cudaStream_t s,
    int qg_stride = 12288, int kv_stride = 1024,
    const int32_t* block_table = nullptr, const int3* positions = nullptr,
    const int32_t* d_rope_delta = nullptr);

void launch_qk_norm_rope_split_gate_wht4(
    const __nv_bfloat16* q_gate_in, // [T, qg_stride]
    const __nv_bfloat16* k_in,      // [T, kv_stride]
    const __nv_bfloat16* v_in,      // [T, kv_stride]
    const uint16_t* q_norm_w,       // [256] (+1)
    const uint16_t* k_norm_w,       // [256] (+1)
    const int32_t* d_pos_arr,       // [1] starting position or null
    int host_pos_start,
    int T,
    __nv_bfloat16* q_out,           // [T, 24, 256] (WHT-256 rotated)
    __nv_bfloat16* gate_out,        // [T, 24, 256]
    uint8_t* k_cache_wht4,          // [max_seq, 4, 128]
    uint8_t* v_cache_wht4,          // [max_seq, 4, 128]
    uint16_t* k_scale,              // [max_seq, 4] FP16
    uint16_t* v_scale,              // [max_seq, 4] FP16
    float rope_theta, float eps, cudaStream_t s,
    int qg_stride = 12288, int kv_stride = 1024,
    const int32_t* block_table = nullptr, const int3* positions = nullptr,
    const int32_t* d_rope_delta = nullptr);

// Causal GQA attention (24 Q heads, 4 KV heads, head_dim=256) fused with * sigmoid(gate)
void launch_gqa_attention_gated(
    const __nv_bfloat16* q,         // [T, 24, 256]
    const __nv_bfloat16* gate,      // [T, 24, 256]
    const __nv_bfloat16* k_cache,   // [max_seq, 4, 256]
    const __nv_bfloat16* v_cache,   // [max_seq, 4, 256]
    const int32_t* d_pos_arr,       // [1] starting position (nullable -> host_pos_start)
    int host_pos_start,
    int T,
    int kv_len_hint,                // Upper bound on KV length for split-K selection
    float* split_scratch,           // [T, 24, 32, 258] float buffer for split-K
    __nv_bfloat16* out,             // [T, 6144]
    cudaStream_t s,
    const int32_t* block_table = nullptr);

void launch_gqa_attention_gated_kv8(
    const __nv_bfloat16* q,         // [T, 24, 256]
    const __nv_bfloat16* gate,      // [T, 24, 256]
    const int8_t* k_cache_i8,       // [max_seq, 4, 256]
    const int8_t* v_cache_i8,       // [max_seq, 4, 256]
    const uint16_t* k_scale,        // [max_seq, 4] FP16
    const uint16_t* v_scale,        // [max_seq, 4] FP16
    const int32_t* d_pos_arr,
    int host_pos_start,
    int T,
    int kv_len_hint,
    float* split_scratch,
    __nv_bfloat16* out,
    cudaStream_t s,
    const int32_t* block_table = nullptr);

void launch_gqa_attention_gated_wht4(
    const __nv_bfloat16* q,         // [T, 24, 256] (WHT-256 rotated)
    const __nv_bfloat16* gate,      // [T, 24, 256]
    const uint8_t* k_cache_wht4,    // [max_seq, 4, 128]
    const uint8_t* v_cache_wht4,    // [max_seq, 4, 128]
    const uint16_t* k_scale,        // [max_seq, 4] FP16
    const uint16_t* v_scale,        // [max_seq, 4] FP16
    const int32_t* d_pos_arr,
    int host_pos_start,
    int T,
    int kv_len_hint,
    float* split_scratch,
    __nv_bfloat16* out,
    cudaStream_t s,
    const int32_t* block_table = nullptr);

void launch_swiglu(
    const __nv_bfloat16* gate, const __nv_bfloat16* up,
    __nv_bfloat16* out, int numel, cudaStream_t s);

// Fused gate_up layout where gate_up is [N_2, ...] = row-concatenated [gate(17408), up(17408)]
void launch_swiglu_split(
    const __nv_bfloat16* gate_up, __nv_bfloat16* out,
    int T, int interm_size, cudaStream_t s);

void launch_add_residual(
    __nv_bfloat16* residual, const __nv_bfloat16* x, int numel, cudaStream_t s);

void launch_concat_normed_mtp(
    const __nv_bfloat16* emb, const uint16_t* emb_norm_w,
    const __nv_bfloat16* hid, const uint16_t* hid_norm_w,
    __nv_bfloat16* out_concat, int T, int hidden, float eps, cudaStream_t s);

// Argmax over logits [M, V] -> d_out_idx [M]
void launch_argmax_bf16(
    const __nv_bfloat16* logits, int M, int V, int32_t* d_out_idx,
    float* scratch_vals, int32_t* scratch_idxs, cudaStream_t s);

// GPU Sampling & Lossless Speculative Rejection Sampling
struct GpuSampleParams {
    float inv_temp;
    int top_k;
    float top_p;
    float min_p;
};

// Same softmax and filters as below, with the selection made on device
// for CUDA graph replay. Requires M * 16384 scratch floats.
void launch_sampling_probs_bf16(
    const __nv_bfloat16* logits, float* probs_out, int M, int V,
    const GpuSampleParams* d_params, float* d_scratch, cudaStream_t s);

void launch_apply_penalties_bf16(
    __nv_bfloat16* logits, int M, int V,
    const int32_t* d_seen_tokens, int num_seen,
    float rep_penalty, float pres_penalty, cudaStream_t s);

// d_scratch requires >= M * 516 floats
void launch_softmax_probs_bf16(
    const __nv_bfloat16* logits, float* probs_out, int M, int V,
    float inv_temp, float min_p, float* d_scratch, cudaStream_t s);

// Filters M rows [M, V] in-place for top_k and/or top_p, re-normalizing each row to sum=1.
// Top-k ties favor lower token IDs. Top-p includes all remaining ties at its cutoff.
// d_scratch requires >= M * 16384 floats.
void launch_topk_topp_filter_probs(
    float* probs_rows, int M, int V, int top_k, float top_p, float* d_scratch, cudaStream_t s);

// Samples 1 token from probs_row [V] (or fallback_row if sum<=1e-8) in GPU.
// d_chunk_sums requires >= 256 floats. If d_u_rand != nullptr, reads *d_u_rand instead of u_rand.
// If d_fallback_row_idx != nullptr, fallback_row is treated as [*, V] and indexed by *d_fallback_row_idx.
void launch_sample_from_probs(
    const float* probs_row, const float* fallback_row, int V, float u_rand,
    const float* d_u_rand, int32_t* d_out_tok, float* d_out_prob,
    float* d_chunk_sums, cudaStream_t s,
    const int32_t* d_fallback_row_idx = nullptr);

// Fused GPU speculative rejection decision + bonus/residual probability row construction
void launch_spec_accept_decide(
    const float* target_probs, const int32_t* d_draft_toks,
    const float* d_draft_probs, const float* d_u_acc,
    int K, int V, bool is_suffix, int32_t* d_out_accepted, cudaStream_t s);

void launch_spec_build_bonus_row(
    const float* target_probs, const float* d_mtp_probs_f32,
    const int64_t* draft_vocab_ids, const int32_t* d_draft_toks,
    const int32_t* d_accepted, int K, int V, int draft_V,
    bool is_suffix, float* out_residual_row, cudaStream_t s);

void launch_map_draft_id(
    const int32_t* d_sub_id, const int64_t* draft_vocab_ids,
    int32_t* d_out_full_id, cudaStream_t s);

void launch_inc_int32(int32_t* d_val, int delta, cudaStream_t s);

void launch_gather_draft_probs(
    const float* target_probs, const int32_t* d_draft_toks,
    float* d_out_p, int K, int V, cudaStream_t s);

void launch_residual_probs(
    const float* target_prob_row, const float* draft_prob_row,
    const int64_t* draft_vocab_ids, int V, int draft_V,
    float* out_residual_row, cudaStream_t s);

// Lossless residual for point-mass draft distribution q(x) = 1[x == draft_tok]
void launch_residual_point_mass(
    const float* target_prob_row, int32_t draft_tok, int V,
    float* out_residual_row, cudaStream_t s);

// Batched KV page pack/unpack for host-RAM spill (block size = 16, 4 KV heads, dim = 256)
struct KvLayerDevPtrs {
    void* k;
    void* v;
    void* ks;
    void* vs;
};

void launch_transfer_kv_pages_kv8(
    const KvLayerDevPtrs* d_layers, int n_layers,
    const int32_t* d_page_ids, int n_pages,
    uint8_t* d_staging, bool gather_to_staging, cudaStream_t s);

void launch_transfer_kv_pages_wht4(
    const KvLayerDevPtrs* d_layers, int n_layers,
    const int32_t* d_page_ids, int n_pages,
    uint8_t* d_staging, bool gather_to_staging, cudaStream_t s);

void launch_transfer_kv_pages_bf16(
    const KvLayerDevPtrs* d_layers, int n_layers,
    const int32_t* d_page_ids, int n_pages,
    uint8_t* d_staging, bool gather_to_staging, cudaStream_t s);

// Copy logits [M, V] converted to FP32 for CPU sampling/top-logprobs (only used when needed)
void launch_bf16_to_f32(
    const __nv_bfloat16* in, float* out, int numel, cudaStream_t s);

// Row deinterleave for fused qkv/qkvz when M > 1
void launch_deinterleave_2(
    const __nv_bfloat16* src, __nv_bfloat16* dst0, __nv_bfloat16* dst1,
    int M, int dim0, int dim1, cudaStream_t s);

void launch_deinterleave_3(
    const __nv_bfloat16* src, __nv_bfloat16* dst0, __nv_bfloat16* dst1, __nv_bfloat16* dst2,
    int M, int dim0, int dim1, int dim2, cudaStream_t s);

}  // namespace qwen
