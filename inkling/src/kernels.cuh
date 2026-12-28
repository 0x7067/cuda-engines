#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace inkling {

// ============================================================================
// Linear / GEMM / GEMV kernels (SM86 Tensor Core + high-BW decode GEMV)
// ============================================================================

// BF16 Y[M, N] = X[M, K] @ W[N, K]^T (optional FP32 output if out_f32 != nullptr)
void launch_bf16_gemm(const __nv_bfloat16* X, const __nv_bfloat16* W,
                      __nv_bfloat16* Y_bf16, float* Y_f32,
                      int M, int N, int K,
                      int ld_x, int ld_y,
                      cudaStream_t stream);

// Three [rows,H] inputs and packed [8600,H] weights -> [rows,8600].
// The two [32,H] dynamic weights and [rows,32] outputs are all present or all null.
void launch_qkvr(const __nv_bfloat16* x, const __nv_bfloat16* weight, __nv_bfloat16* out,
                 const __nv_bfloat16* k_weight, const __nv_bfloat16* v_weight,
                 __nv_bfloat16* k_out, __nv_bfloat16* v_out, int rows, cudaStream_t stream);

// Batched BF16 GEMM over S streams: Y[s, M, N] = X[s, M, K] @ W[s, N, K]^T
void launch_bf16_bmm(const __nv_bfloat16* X, const __nv_bfloat16* W,
                     __nv_bfloat16* Y_bf16, float* Y_f32,
                     int S, int M, int N, int K,
                     cudaStream_t stream);

// Per-row symmetric INT8 linear: Y[M, N] = X[M, K] @ (W_i8[N, K] * scale[N])^T
// Optional softcap (e.g., 30.0f for Inkling lm_head) and optional bias_f32[N]
void launch_int8_linear(const __nv_bfloat16* X,
                        const int8_t* W_i8, const float* W_scale,
                        const float* bias_f32,
                        __nv_bfloat16* Y_bf16, float* Y_f32,
                        int M, int N, int K,
                        float softcap,
                        cudaStream_t stream);

// ============================================================================
// Embeddings, Norms, Block Attention Residuals, Loop Controllers
// ============================================================================

// UVA embedding lookup + RMSNorm: out[t] = rms_norm(embed_uva[ids[t]], embed_norm_w)
void launch_embed_rms_norm(const int32_t* token_ids,
                           const __nv_bfloat16* embed_uva,
                           const __nv_bfloat16* norm_w,
                           __nv_bfloat16* out,
                           int T, int H, float eps,
                           cudaStream_t stream);

// Standard BF16 RMSNorm (FP32 math)
void launch_rms_norm(const __nv_bfloat16* X, const __nv_bfloat16* W,
                     __nv_bfloat16* Y, int T, int H, float eps,
                     cudaStream_t stream);

// Experimental until both serial and DSpark win in both run orders.
#ifdef INKLING_GROUPED_ATTN_RES
inline constexpr bool grouped_attn_res = true;
#else
inline constexpr bool grouped_attn_res = false;
#endif

// Block Attention Residuals (exact match to vllm/models/inkling2/nvidia/ops/attn_res.py):
//   Sources: stack[0..n_stack-1] (each [T, H] BF16, strided by stack_stride),
//            plus last ([T, H] BF16) + optional addend ([T, H] BF16).
//   Scores: (q . x_n) * rsqrt(mean(x_n^2) + eps)  [queries are pre-scaled by H^-0.5]
//   Output: sum_n softmax_n * (x_n * rsqrt_n)     [normalize_values = true]
//   If norm_w != nullptr: apply RMSNorm with norm_w[q_idx] and write BF16 to out_bf16[q_idx, T, H].
//   Else: write raw FP32 mix to out_f32[q_idx, T, H].
void launch_attn_res(const __nv_bfloat16* stack, size_t stack_stride_elems, int n_stack,
                     const __nv_bfloat16* last, const __nv_bfloat16* addend,
                     const float* queries, int num_queries,
                     const __nv_bfloat16* norm_w,
                     __nv_bfloat16* out_bf16, float* out_f32,
                     int T, int H, float eps,
                     cudaStream_t stream, bool grouped = grouped_attn_res);

// Loop message controller step 1: pair_rms_norm
// dest: [dest_streams, T, H] FP32 (dest_streams == 1 broadcasts across S streams)
// msg:  [S, T, H] FP32
// out:  [S, T, 2*H] BF16 = [rms(dest), rms(msg)] (weightless, eps=1e-6)
void launch_pair_rms_norm(const float* dest, int dest_streams,
                          const float* msg,
                          __nv_bfloat16* out,
                          int S, int T, int H, float eps,
                          cudaStream_t stream);

// Loop message controller step 2: blend_rms_norm
// out[s,t] = rms_norm((1 - tanh(forget)) * dest + tanh(gain) * msg, norm_w[s])
// norm_w_streams == 1 broadcasts across S streams.
void launch_blend_rms_norm(const float* dest, int dest_streams,
                           const float* msg,
                           const float* gain_forget,  // [S, T, 2*H] = [gain, forget]
                           const __nv_bfloat16* norm_w, int norm_w_streams,
                           __nv_bfloat16* out,
                           int S, int T, int H, float eps,
                           cudaStream_t stream);

// ============================================================================
// Short Convolutions (W=4) & Attention Prologue
// ============================================================================

// Hidden-stream static short conv (attn_sconv or mlp_sconv, W=4):
//   y[t] = (sum_{k=0}^{3} w[c, k] * x[t - (3 - k)] + x[t]) * (5^-0.5)
//   if addend != nullptr:   y += addend
//   if residual != nullptr: y += residual
//   Maintains 3-token rolling history state `conv_state [3, H]` per visit (pos-3, pos-2, pos-1).
//   If `verify_hist != nullptr` (sized [11, H], T <= 8), records [h0, h1, h2, x_0..x_{T-1}]
//   for zero-cost exact rollback after speculative verification!
void launch_hidden_sconv(const __nv_bfloat16* x,
                         const __nv_bfloat16* weight,      // [H, 4]
                         __nv_bfloat16* conv_state,        // [3, H] in/out
                         __nv_bfloat16* verify_hist,       // optional [11, H]
                         const __nv_bfloat16* addend,      // optional [T, H]
                         const __nv_bfloat16* residual,    // optional [T, H]
                         __nv_bfloat16* out,               // [T, H]
                         int T, int H, int start_pos,
                         cudaStream_t stream,
                         const int32_t* d_start_pos = nullptr);

// Attention prologue (same optional `kv_verify_hist [2, 11, 1024]` for zero-cost rollback).
// Local layers (`is_local == true`): k_cache/v_cache are BF16 [SWA_CAP, 8, 128]; k_scale/v_scale unused (nullptr).
// Global layers (`is_local == false`): Q is Rademacher-WHT128 rotated in q_out; K/V are rotated and quantized
// to WHT-KV4: k_cache/v_cache are uint8_t [num_pages, PAGE, 8, 64] and k_scale/v_scale are __half [num_pages, PAGE, 8].
void launch_attn_prologue(const __nv_bfloat16* qkvr,      // [T, 8600] (q, r, gate, sink, k, v)
                          const __nv_bfloat16* q_scale,   // [24, 128]
                          const __nv_bfloat16* r_scale,   // [24, 16]
                          const __nv_bfloat16* k_sconv_w,
                          const __nv_bfloat16* v_sconv_w,
                          const __nv_bfloat16* k_dyn,     // [T, 32] or nullptr (local)
                          const __nv_bfloat16* v_dyn,     // [T, 32] or nullptr (local)
                          __nv_bfloat16* kv_conv_state,   // [2, 3, 1024] in/out
                          __nv_bfloat16* kv_verify_hist,  // optional [2, 11, 1024]
                          __nv_bfloat16* q_out,           // [T, 24, 128]
                          __nv_bfloat16* r_out,           // [T, 24, 16]
                          void* k_cache,
                          __half* k_scale,
                          void* v_cache,
                          __half* v_scale,
                          const int32_t* page_table,      // nullptr for linear global storage or local ring
                          int page_size, int swa_cap,
                          bool is_local,
                          int T, int start_pos,
                          cudaStream_t stream,
                          const int32_t* d_start_pos = nullptr);

// Commit exact conv state at `commit_count` (1..8) from recorded verify histories (zero recompute!)
void launch_commit_conv_hist(const __nv_bfloat16* hidden_hist,  // [48, 2, 11, 2304]
                             __nv_bfloat16* hidden_state,       // [48, 2, 3, 2304]
                             const __nv_bfloat16* kv_hist,      // [48, 2, 11, 1024]
                             __nv_bfloat16* kv_state,           // [48, 2, 3, 1024]
                             int num_visits, int commit_count,
                             cudaStream_t stream);

// Relative-bias GQA attention with fused gate * sigmoid(lse - sink) epilogue!
// Local layers (`is_local == true`): k_cache/v_cache are BF16; k_scale/v_scale unused.
// Global layers (`is_local == false`): k_cache/v_cache are WHT-KV4 uint8_t + __half scales, q is WHT-rotated,
// and output is inverse-WHT rotated before gate * sigmoid(lse - sink).
void launch_rel_attention(const __nv_bfloat16* q,
                          const void* k_cache,
                          const __half* k_scale,
                          const void* v_cache,
                          const __half* v_scale,
                          const __nv_bfloat16* rel_bias,
                          const __nv_bfloat16* gate, int ld_gate,
                          const __nv_bfloat16* sink, int ld_sink,
                          const int32_t* page_table,
                          int page_size, int swa_cap,
                          bool is_local,
                          int T, int start_pos,
                          __nv_bfloat16* out,
                          float* split_out_buf,   // workspace for split-K decode
                          float* split_lse_buf,
                          cudaStream_t stream,
                          const int32_t* d_start_pos = nullptr);

// ============================================================================
// MoE Router, NVFP4 / MXFP8 Expert GEMMs, Softcapped SiTU, Weighted Combine
// ============================================================================

// Router top-k selection (exact match to vllm/models/inkling2/nvidia/ops/moe.py):
//   selection_score = sigmoid(logits) + bias, tie-break prefers lower expert index
//   weights = softmax(log_sigmoid(selected_logits)) * route_scale (8.0)
void launch_moe_route(const float* router_logits,  // [T, 128]
                      const float* bias,           // [128]
                      int32_t* topk_ids,           // [T, 8]
                      float* topk_weights,         // [T, 8]
                      int T, float route_scale,
                      cudaStream_t stream);

// W13 builds the grouping consumed by W2. Short batches use packed ranges,
// and prefill (T >= 16) uses CSR. Scratch buffers needed:
//   exp_offsets[129], exp_sorted_ts[T * 8] (int32)
//   w2_slots[T * 8, 2304] (BF16) for T > 1 grouped path
void launch_moe_nvfp4_w13_situ(const __nv_bfloat16* X,
                               const uint8_t* w13_weight,
                               const uint8_t* w13_scale,
                               const float* w13_global_scale,
                               const int32_t* topk_ids,
                               const float* topk_weights,
                               int32_t* exp_offsets,     // [129] workspace
                               int32_t* exp_sorted_ts,   // [T * 8] workspace
                               __nv_bfloat16* inter_out, // [T * 8, 1152]
                               int T,
                               cudaStream_t stream);

void launch_moe_nvfp4_w2_combine(const __nv_bfloat16* inter,
                                 const uint8_t* w2_weight,
                                 const uint8_t* w2_scale,
                                 const float* w2_global_scale,
                                 const int32_t* topk_ids,
                                 const int32_t* exp_offsets,
                                 const int32_t* exp_sorted_ts,
                                 __nv_bfloat16* w2_slots,  // [T * 8, 2304] workspace
                                 __nv_bfloat16* out,       // [T, 2304]
                                 int T,
                                 cudaStream_t stream);

void launch_moe_mxfp8_w13_situ(const __nv_bfloat16* X,
                               const uint8_t* w13_weight,
                               const uint8_t* w13_scale,
                               const int32_t* topk_ids,
                               const float* topk_weights,
                               int32_t* exp_offsets,
                               int32_t* exp_sorted_ts,
                               __nv_bfloat16* inter_out,
                               int T,
                               cudaStream_t stream);

void launch_moe_mxfp8_w2_combine(const __nv_bfloat16* inter,
                                 const uint8_t* w2_weight,
                                 const uint8_t* w2_scale,
                                 const int32_t* topk_ids,
                                 const int32_t* exp_offsets,
                                 const int32_t* exp_sorted_ts,
                                 __nv_bfloat16* w2_slots,
                                 __nv_bfloat16* out,
                                 int T,
                                 cudaStream_t stream);

// ============================================================================
// DSpark Draft & Markov Head Kernels
// ============================================================================

// DFlare feature mixing: out[t] = rms_norm(sum_{tap=0..3} alpha[tap] * taps[tap, t], norm_w)
void launch_dflare_mix(const __nv_bfloat16* const* tap_ptrs,  // 4 pointers to [T, H]
                       const float* alpha_row,                // [4]
                       const __nv_bfloat16* norm_w,           // [H]
                       __nv_bfloat16* out,                    // [T, H]
                       int T, int H, float eps,
                       cudaStream_t stream);

// Draft embed block: row 0 = embed_norm(embed_uva[anchor_id]), rows 1..7 = mask_embed
void launch_draft_embed_block(int32_t anchor_id,
                              const __nv_bfloat16* embed_uva,
                              const __nv_bfloat16* embed_norm_w,
                              const __nv_bfloat16* mask_embed,
                              __nv_bfloat16* out,  // [8, H]
                              int H, float eps,
                              cudaStream_t stream,
                              const int32_t* d_anchor_id = nullptr);

// Fused residual add + RMSNorm: residual += x; out = rms_norm(residual, norm_w)
void launch_add_rms_norm(__nv_bfloat16* residual,
                         const __nv_bfloat16* x,
                         const __nv_bfloat16* norm_w,
                         __nv_bfloat16* out,
                         int T, int H, float eps,
                         cudaStream_t stream);

// Draft Q/K per-head RMSNorm + NeoX RoPE (rope_theta=1e6) in-place on fused qkv [T, 5120]
void launch_draft_qk_norm_rope(__nv_bfloat16* qkv,
                               const __nv_bfloat16* q_norm_w,
                               const __nv_bfloat16* k_norm_w,
                               int T, int start_pos,
                               float rope_theta, float eps,
                               cudaStream_t stream,
                               const int32_t* d_start_pos = nullptr);

// Draft context K/V store: k_norm_ctx + NeoX RoPE on K, then store K,V
// Local (`is_local == true`): BF16 cache; Global (`is_local == false`): FP8 E4M3 cache
void launch_draft_store_kv(const __nv_bfloat16* kv_in,   // [T, 2048] (k[1024], v[1024])
                           const __nv_bfloat16* k_norm_w, // nullptr if already normed (block self KV)
                           void* k_cache,
                           void* v_cache,
                           const int32_t* page_table,
                           int page_size, int swa_cap,
                           bool is_local, bool apply_norm_rope,
                           int T, int start_pos,
                           float rope_theta, float eps,
                           cudaStream_t stream,
                           const int32_t* d_start_pos = nullptr);

// Draft bidirectional block attention (all 8 tokens in block attend to [window_lo..end_pos])
// Local (`is_local == true`): BF16 cache; Global (`is_local == false`): FP8 E4M3 cache
void launch_draft_block_attention(const __nv_bfloat16* q,       // [8, 24, 128]
                                  const void* k_cache,
                                  const void* v_cache,
                                  const int32_t* page_table,
                                  int page_size, int swa_cap,
                                  bool is_local,
                                  int seq_len,  // total visible keys including this 8-token block
                                  __nv_bfloat16* out,           // [8, 3072]
                                  cudaStream_t stream,
                                  const int32_t* d_anchor_pos = nullptr);

// Pre-allocate Markov argmax scratch buffers (must be called before CUDA Graph capture!)
void prealloc_markov_scratch();

// Standard SiLU(gate) * up on split [T, 2*N] -> [T, N]
void launch_silu_mul(const __nv_bfloat16* gate_up, __nv_bfloat16* out,
                     int T, int N, cudaStream_t stream);

// Add 1D FP32 bias[N] to every row of out[M, N] in-place
void launch_add_bias_f32(float* out, const float* bias, int M, int N, cudaStream_t stream);

// Repack the row-major D.rnns matrix into aligned 16-byte groups at load time.
void launch_tile_markov_step(const __nv_bfloat16* rows, __nv_bfloat16* tiles,
                             cudaStream_t stream);

// Markov head step (reads prev_token from device pointer if prev_token_dev != nullptr, avoiding host sync!):
//   raw = ctx[step] + [state, markov_w1_uva[prev_token]] @ D.rnns[768, 512]^T
//   rnn_proj_step_tiles[j / 8][row][j % 8] = D.rnns[row][j] (16-byte aligned)
//   (new_state, latent) = markov_gate(raw, state)
void launch_markov_step(const __nv_bfloat16* state_in,
                        int32_t prev_token_imm,
                        const int32_t* prev_token_dev,
                        const __nv_bfloat16* markov_w1_uva,
                        const float* ctx_step,              // [768] FP32
                        const __nv_bfloat16* rnn_proj_step_tiles, // [64, 768, 8]
                        __nv_bfloat16* state_out,           // [256]
                        __nv_bfloat16* latent_out,          // [256]
                        cudaStream_t stream);

// Add softcap + argmax over unpadded vocab [0..200058):
//   logits[v] = softcap * tanh(bf16(base_logits[v] + bias[v]) / softcap)
void launch_markov_logits_argmax(const float* base_logits,   // [V]
                                 const float* fold_bias,     // [V]
                                 const __nv_bfloat16* latent, // [256]
                                 const int8_t* fold_w_i8,    // [V, 256]
                                 const float* fold_w_scale,  // [V]
                                 float* logits_out,          // optional [V] (or nullptr for argmax-only)
                                 int32_t* argmax_out,        // [1]
                                 int unpadded_vocab,
                                 float softcap,
                                 cudaStream_t stream);

struct LogitCandidate {
    float score;
    int32_t id;
};
struct LogitWorkspace {
    static constexpr int tiles = 256;
    LogitCandidate partials[tiles];
};
struct LogitList {
    static constexpr int capacity = 512;
    int count;
    LogitCandidate items[capacity];
};

// GPU argmax over FP32 logits [T, V] -> out[T]. Lowest ID wins ties.
// Ignore NaNs and -infinity. Return zero if no other value occurs.
// With scratch[T], distribute the scan of each row across the GPU.
void launch_argmax_f32(const float* logits, int32_t* out_ids, int T, int V, int ld,
                       cudaStream_t stream, LogitWorkspace* scratch = nullptr);

// Gather the serial sampler's raw candidates before the CPU sorts and
// normalizes them. count > capacity requests the full row as a fallback.
cudaError_t launch_top_logits_f32(const float* logits, const int32_t* argmax, float temperature,
                                  LogitList* lists, int T, int V, int ld, cudaStream_t stream);

// GPU speculative rejection sampling (top_p=1, top_k=0, min_p in [0,1]).
// Uses FP32 reductions, a finite hash and the serial sampler's 16*T cutoff.
// Near min_p, log/exp rounding can differ from the CPU implementation.
// For each row r in 0..7:
//   - computes target softmax prob p_r(spec_ids[r]) for r < 7 -> out_spec_probs[r]
//   - samples residual token argmax_{i != spec_ids[r]} (lg[i]/T + Gumbel_i) (or full p_7 for r==7)
//     -> out_bonus_ids[r]
// Eliminates the 6.4 MB D2H logits copy and CPU 200K-vocab scan!
void launch_spec_verify_sample_f32(const float* logits,        // [8, ld]
                                   const int32_t* spec_ids,    // [7] (device)
                                   float temperature,
                                   uint64_t rng_seed,
                                   float* out_spec_probs,      // [7] (device)
                                   int32_t* out_bonus_ids,     // [8] (device)
                                   int V, int ld,
                                   cudaStream_t stream,
                                   float min_p = 0.0f);

}  // namespace inkling
