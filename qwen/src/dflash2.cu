#include "dflash2.hpp"
#include "json.hpp"
#include "kernels.cuh"

#include <cuda_bf16.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <fstream>
#include <cuda_fp16.h>

namespace qwen {

namespace {

void check_cuda(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("DFlash2 CUDA: ") + cudaGetErrorString(status));
}

struct PackedTensor {
    uint64_t offset, bytes;
    uint32_t rows, cols, kind, reserved;
};

void linear_w4(const __nv_bfloat16* input, const QuantLinear& weights,
               __nv_bfloat16* output, int count, cudaStream_t stream) {
    launch_w4a16_marlin(input, weights.packed, weights.scale, output,
                       count, weights.N, weights.K, stream);
}

void split_qkv(const __nv_bfloat16* input, __nv_bfloat16* query,
               __nv_bfloat16* key, __nv_bfloat16* value, int count, cudaStream_t stream) {
    check_cuda(cudaMemcpy2DAsync(query, 4096 * 2, input, 6144 * 2, 4096 * 2, count, cudaMemcpyDeviceToDevice, stream));
    check_cuda(cudaMemcpy2DAsync(key, 1024 * 2, input + 4096, 6144 * 2, 1024 * 2, count, cudaMemcpyDeviceToDevice, stream));
    check_cuda(cudaMemcpy2DAsync(value, 1024 * 2, input + 5120, 6144 * 2, 1024 * 2, count, cudaMemcpyDeviceToDevice, stream));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ void warp_max_idx(float& val, int32_t& idx) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, val, off);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, idx, off);
        if (ov > val || (ov == val && oi < idx)) {
            val = ov;
            idx = oi;
        }
    }
}

__global__ void rmsnorm_std_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int T, int D, float eps) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;
    const __nv_bfloat16* xr = x + static_cast<size_t>(t) * D;
    __nv_bfloat16* orow = out + static_cast<size_t>(t) * D;

    float sq = 0.0f;
    int n8 = D >> 3;
    const uint4* xr8 = reinterpret_cast<const uint4*>(xr);
    for (int i = tid; i < n8; i += blockDim.x) {
        uint4 v = xr8[i];
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(b2[j]);
            sq += f.x * f.x + f.y * f.y;
        }
    }
    __shared__ float smem[8];
    sq = warp_sum(sq);
    if ((tid & 31) == 0) smem[tid >> 5] = sq;
    __syncthreads();
    if (tid < 32) {
        int nw = blockDim.x >> 5;
        float s = (tid < nw) ? smem[tid] : 0.0f;
        s = warp_sum(s);
        if (tid == 0) smem[0] = rsqrtf(s / static_cast<float>(D) + eps);
    }
    __syncthreads();
    float inv_rms = smem[0];

    const uint4* w8 = reinterpret_cast<const uint4*>(w);
    uint4* o8 = reinterpret_cast<uint4*>(orow);
    for (int i = tid; i < n8; i += blockDim.x) {
        uint4 vx = xr8[i];
        uint4 vw = w8[i];
        uint4 vo;
        const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&vx);
        const __nv_bfloat162* bw = reinterpret_cast<const __nv_bfloat162*>(&vw);
        __nv_bfloat162* bo = reinterpret_cast<__nv_bfloat162*>(&vo);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fx = __bfloat1622float2(bx[j]);
            float2 fw = __bfloat1622float2(bw[j]);
            bo[j] = __floats2bfloat162_rn(fx.x * inv_rms * fw.x, fx.y * inv_rms * fw.y);
        }
        o8[i] = vo;
    }
}

template <int MAX_M>
__global__ void bf16_linear_smallm_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int M, int N, int K) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 4 + warp_id;
    if (n >= N) return;

    float acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    int k8 = K >> 3;
    const uint4* w8 = reinterpret_cast<const uint4*>(w + static_cast<size_t>(n) * K);

    for (int i = lane; i < k8; i += 32) {
        uint4 wv = w8[i];
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float2 wf0 = __bfloat1622float2(wb[0]);
        float2 wf1 = __bfloat1622float2(wb[1]);
        float2 wf2 = __bfloat1622float2(wb[2]);
        float2 wf3 = __bfloat1622float2(wb[3]);

#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                uint4 xv = reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * K)[i];
                const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
                float2 xf0 = __bfloat1622float2(xb[0]);
                float2 xf1 = __bfloat1622float2(xb[1]);
                float2 xf2 = __bfloat1622float2(xb[2]);
                float2 xf3 = __bfloat1622float2(xb[3]);
                acc[m] += wf0.x * xf0.x + wf0.y * xf0.y
                        + wf1.x * xf1.x + wf1.y * xf1.y
                        + wf2.x * xf2.x + wf2.y * xf2.y
                        + wf3.x * xf3.x + wf3.y * xf3.y;
            }
        }
    }

#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float s = warp_sum(acc[m]);
            if (lane == 0) out[static_cast<size_t>(m) * N + n] = __float2bfloat16(s);
        }
    }
}

void launch_bf16_linear(
    const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* out,
    int M, int N, int K, cudaStream_t s) {
    if (M <= 0) return;
    if (M <= 8) {
        int blocks = (N + 3) / 4;
        if (M == 1) bf16_linear_smallm_kernel<1><<<blocks, 128, 0, s>>>(x, w, out, M, N, K);
        else if (M <= 4) bf16_linear_smallm_kernel<4><<<blocks, 128, 0, s>>>(x, w, out, M, N, K);
        else if (M == 7) bf16_linear_smallm_kernel<7><<<blocks, 128, 0, s>>>(x, w, out, M, N, K);
        else bf16_linear_smallm_kernel<8><<<blocks, 128, 0, s>>>(x, w, out, M, N, K);
    }
}

__global__ void dyn_conv2_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ dyn,
    int ld_dyn,
    int dyn_off,
    const __nv_bfloat16* __restrict__ base,
    int base_off,
    __nv_bfloat16* __restrict__ out,
    int T, int H, int group) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * H) return;
    int t = idx / H;
    int c = idx % H;
    int groups = H / group;
    int g = c / group;
    const __nv_bfloat16* dr = dyn + t * ld_dyn + dyn_off;
    float w0 = __bfloat162float(base[base_off + c]) + __bfloat162float(dr[g]);
    float acc = w0 * __bfloat162float(x[idx]);
    if (t > 0) {
        float w1 = __bfloat162float(base[base_off + H + c]) + __bfloat162float(dr[groups + g]);
        acc += w1 * __bfloat162float(x[idx - H]);
    }
    out[idx] = __float2bfloat16(acc);
}

__global__ void dflash2_qk_rope_ring_kernel(
    __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const __nv_bfloat16* __restrict__ q_norm,
    const __nv_bfloat16* __restrict__ k_norm,
    __nv_bfloat16* __restrict__ k_ring,
    __nv_bfloat16* __restrict__ v_ring,
    int T, int pos_start, const int32_t* __restrict__ d_pos_start, int n_head, int n_kv, int ring_cap,
    float rope_theta, float eps) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    int tid = threadIdx.x;
    int base_pos = d_pos_start ? *d_pos_start : pos_start;
    int pos = base_pos + t;
    float inv_freq = powf(rope_theta, -2.0f * static_cast<float>(tid) / 128.0f);
    float angle = static_cast<float>(pos) * inv_freq;
    float cs, sn;
    sincosf(angle, &sn, &cs);

    bool is_q = (q != nullptr && h < n_head);
    int kvh = is_q ? 0 : (q != nullptr ? (h - n_head) : h);

    const __nv_bfloat16* src = is_q
        ? (q + (static_cast<size_t>(t) * n_head + h) * 128)
        : (k_in + (static_cast<size_t>(t) * n_kv + kvh) * 128);
    const __nv_bfloat16* nw = is_q ? q_norm : k_norm;

    float v0 = __bfloat162float(src[tid]);
    float v1 = __bfloat162float(src[tid + 64]);
    float sq = v0 * v0 + v1 * v1;

    __shared__ float smem[2];
    sq = warp_sum(sq);
    if ((tid & 31) == 0) smem[tid >> 5] = sq;
    __syncthreads();
    float inv_rms = rsqrtf((smem[0] + smem[1]) * (1.0f / 128.0f) + eps);

    float n0 = v0 * inv_rms * __bfloat162float(nw[tid]);
    float n1 = v1 * inv_rms * __bfloat162float(nw[tid + 64]);
    float r0 = n0 * cs - n1 * sn;
    float r1 = n1 * cs + n0 * sn;

    if (is_q) {
        __nv_bfloat16* dst = q + (static_cast<size_t>(t) * n_head + h) * 128;
        dst[tid] = __float2bfloat16(r0);
        dst[tid + 64] = __float2bfloat16(r1);
    } else {
        int slot = pos % ring_cap;
        size_t off = (static_cast<size_t>(slot) * n_kv + kvh) * 128;
        k_ring[off + tid] = __float2bfloat16(r0);
        k_ring[off + tid + 64] = __float2bfloat16(r1);
        const __nv_bfloat16* vs = v_in + (static_cast<size_t>(t) * n_kv + kvh) * 128;
        v_ring[off + tid] = vs[tid];
        v_ring[off + tid + 64] = vs[tid + 64];
    }
}

__global__ void dflash2_gqa_window_attn_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_ring,
    const __nv_bfloat16* __restrict__ v_ring,
    __nv_bfloat16* __restrict__ out,
    int B, int pos0, const int32_t* __restrict__ d_pos0, int window, int ring_cap, int n_head, int n_kv, bool causal) {
    int qh = blockIdx.x;
    int t = blockIdx.y;
    int kvh = qh / (n_head / n_kv);
    int p0 = d_pos0 ? *d_pos0 : pos0;
    int q_pos = p0 + t;
    int hi = causal ? (q_pos + 1) : (p0 + B);
    int lo = q_pos - window + 1;
    if (lo < 0) lo = 0;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    const __nv_bfloat16* q_ptr = q + (static_cast<size_t>(t) * n_head + qh) * 128;
    float q_reg[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        q_reg[i] = __bfloat162float(q_ptr[lane * 4 + i]) * 0.08838834764831845f;
    }

    float m_i = -1e30f;
    float l_i = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int p = lo + warp; p < hi; p += 4) {
        int slot = p % ring_cap;
        size_t kv_off = (static_cast<size_t>(slot) * n_kv + kvh) * 128 + lane * 4;
        const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(k_ring + kv_off);
        const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(v_ring + kv_off);
        float2 kf0 = __bfloat1622float2(k2[0]);
        float2 kf1 = __bfloat1622float2(k2[1]);
        float dot = q_reg[0] * kf0.x + q_reg[1] * kf0.y + q_reg[2] * kf1.x + q_reg[3] * kf1.y;
        dot = warp_sum(dot);

        float2 vf0 = __bfloat1622float2(v2[0]);
        float2 vf1 = __bfloat1622float2(v2[1]);

        float m_new = fmaxf(m_i, dot);
        float alpha = expf(m_i - m_new);
        float beta = expf(dot - m_new);
        l_i = l_i * alpha + beta;
        acc[0] = acc[0] * alpha + beta * vf0.x;
        acc[1] = acc[1] * alpha + beta * vf0.y;
        acc[2] = acc[2] * alpha + beta * vf1.x;
        acc[3] = acc[3] * alpha + beta * vf1.y;
        m_i = m_new;
    }

    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_o[4 * 128];
    if (lane == 0) {
        s_m[warp] = m_i;
        s_l[warp] = l_i;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        s_o[warp * 128 + lane * 4 + i] = acc[i];
    }
    __syncthreads();

    float m_max = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
    float num = 0.0f;
    float den = 0.0f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (s_l[w] > 0.0f) {
            float sc = expf(s_m[w] - m_max);
            num += s_o[w * 128 + tid] * sc;
            den += s_l[w] * sc;
        }
    }
    __nv_bfloat16* o_ptr = out + (static_cast<size_t>(t) * n_head + qh) * 128;
    o_ptr[tid] = __float2bfloat16(den > 0.0f ? (num / den) : 0.0f);
}

__global__ void dflash2_add_bf16_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ addend,
    int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        x[i] = __float2bfloat16(__bfloat162float(x[i]) + __bfloat162float(addend[i]));
    }
}

static constexpr int TOPK_BLOCKS = 64;
static constexpr int TOPK_K = 16;

__global__ void dflash2_topk16_stage1_kernel(
    const __nv_bfloat16* __restrict__ logits,
    int32_t* __restrict__ tmp_ids,
    float* __restrict__ tmp_vals,
    int V) {
    int b = blockIdx.x;
    int row = blockIdx.y;
    int tid = threadIdx.x;
    int start = (V * b) / TOPK_BLOCKS;
    int end = (V * (b + 1)) / TOPK_BLOCKS;
    const __nv_bfloat16* lr = logits + static_cast<size_t>(row) * V;

    float lv[16];
    int32_t li[16];
    int cnt = 0;
    for (int i = start + tid; i < end && cnt < 16; i += blockDim.x) {
        lv[cnt] = __bfloat162float(lr[i]);
        li[cnt] = i;
        ++cnt;
    }

    __shared__ float sm_v[8];
    __shared__ int32_t sm_i[8];
    __shared__ int32_t win_i;

    for (int k = 0; k < TOPK_K; ++k) {
        float best_v = -INFINITY;
        int32_t best_i = -1;
        for (int c = 0; c < cnt; ++c) {
            if (lv[c] > best_v) { best_v = lv[c]; best_i = li[c]; }
        }
        warp_max_idx(best_v, best_i);
        if ((tid & 31) == 0) {
            sm_v[tid >> 5] = best_v;
            sm_i[tid >> 5] = best_i;
        }
        __syncthreads();
        if (tid < 32) {
            int nw = blockDim.x >> 5;
            float v = (tid < nw) ? sm_v[tid] : -INFINITY;
            int32_t idx = (tid < nw) ? sm_i[tid] : -1;
            warp_max_idx(v, idx);
            if (tid == 0) {
                win_i = idx;
                size_t out_off = (static_cast<size_t>(row) * TOPK_BLOCKS + b) * TOPK_K + k;
                tmp_ids[out_off] = idx;
                tmp_vals[out_off] = v;
            }
        }
        __syncthreads();
        int32_t w = win_i;
        for (int c = 0; c < cnt; ++c) {
            if (li[c] == w) lv[c] = -INFINITY;
        }
    }
}

__global__ void dflash2_topk16_stage2_kernel(
    const int32_t* __restrict__ tmp_ids,
    const float* __restrict__ tmp_vals,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_vals) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    constexpr int M = TOPK_BLOCKS * TOPK_K;
    const int32_t* ti = tmp_ids + static_cast<size_t>(row) * M;
    const float* tv = tmp_vals + static_cast<size_t>(row) * M;

    __shared__ int32_t s_id[M];
    __shared__ float s_val[M];
    for (int i = tid; i < M; i += blockDim.x) {
        s_id[i] = ti[i];
        s_val[i] = tv[i];
    }
    __syncthreads();

    __shared__ float sm_v[8];
    __shared__ int32_t sm_pos[8];

    for (int k = 0; k < TOPK_K; ++k) {
        float best_v = -INFINITY;
        int32_t best_pos = -1;
        for (int i = tid; i < M; i += blockDim.x) {
            float v = s_val[i];
            if (v > best_v) { best_v = v; best_pos = i; }
        }
        warp_max_idx(best_v, best_pos);
        if ((tid & 31) == 0) {
            sm_v[tid >> 5] = best_v;
            sm_pos[tid >> 5] = best_pos;
        }
        __syncthreads();
        if (tid < 32) {
            int nw = blockDim.x >> 5;
            float v = (tid < nw) ? sm_v[tid] : -INFINITY;
            int32_t pos = (tid < nw) ? sm_pos[tid] : -1;
            warp_max_idx(v, pos);
            if (tid == 0) {
                // Sparse rejection needs one entry per real token. Padding
                // must not shadow q(0). Reserve token 0 for an empty row.
                out_ids[static_cast<size_t>(row) * TOPK_K + k] =
                    (pos >= 0) ? s_id[pos] : (k == 0 ? 0 : -1);
                out_vals[static_cast<size_t>(row) * TOPK_K + k] = v;
                if (pos >= 0) s_val[pos] = -INFINITY;
            }
        }
        __syncthreads();
    }
}

__global__ void dflash2_candidate_path_kernel(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_vals,
    const __nv_bfloat16* __restrict__ selh,
    const __nv_bfloat16* __restrict__ pred_cb,
    const __nv_bfloat16* __restrict__ succ_cb,
    const int32_t* __restrict__ anchor_tok,
    int num_draft, int top_k, int rank,
    int32_t* __restrict__ out_ids,
    const float* temperature, const float* uniforms, float* candidate_probs) {
    __shared__ float ph[256];
    __shared__ float scores[32];
    __shared__ int32_t prev_s;

    int r = threadIdx.x;
    int lane = r & 31;
    int warp = r >> 5;
    int warps = blockDim.x >> 5;

    if (r == 0) prev_s = *anchor_tok;
    __syncthreads();

    for (int p = 0; p < num_draft; ++p) {
        int32_t prev = prev_s;
        ph[r] = (prev >= 0)
            ? (__bfloat162float(pred_cb[static_cast<size_t>(prev) * rank + r]) *
               __bfloat162float(selh[static_cast<size_t>(p) * rank + r]))
            : 0.0f;
        __syncthreads();

        const int32_t* row_ids = topk_ids + static_cast<size_t>(p) * top_k;
        const float* row_vals = topk_vals + static_cast<size_t>(p) * top_k;

        for (int k = warp; k < top_k; k += warps) {
            int32_t cand = row_ids[k];
            float v = 0.0f;
            if (cand >= 0) {
                for (int i = lane; i < rank; i += 32) {
                    v += ph[i] * __bfloat162float(succ_cb[static_cast<size_t>(cand) * rank + i]);
                }
            }
            v = warp_sum(v);
            if (lane == 0) {
                float score = (cand >= 0) ? row_vals[k] + v : -INFINITY;
                scores[k] = isnan(score) ? -INFINITY : score;
            }
        }
        __syncthreads();

        if (r == 0) {
            int best_k = 0;
            float best_s = scores[0];
            for (int k = 1; k < top_k; ++k) {
                if (scores[k] > best_s) { best_s = scores[k]; best_k = k; }
            }
            int32_t chosen = row_ids[best_k];
            const float temp = *temperature;
            if (temp > 0.0f) {
                float total = 0.0f;
                for (int candidate = 0; candidate < top_k; ++candidate) {
                    // Split mass across positive infinities. If no usable
                    // score survives reranking, take the first head candidate.
                    if (best_s == -INFINITY) scores[candidate] = float(candidate == 0);
                    else if (best_s == INFINITY) scores[candidate] = float(scores[candidate] == best_s);
                    else if (temp == INFINITY) scores[candidate] = float(scores[candidate] > -INFINITY);
                    else scores[candidate] = expf((scores[candidate] - best_s) / temp);
                    total += scores[candidate];
                }
                float cumulative = 0.0f;
                int selected = 0;
                bool found = false;
                for (int candidate = 0; candidate < top_k; ++candidate) {
                    float probability = scores[candidate] / total;
                    candidate_probs[p * top_k + candidate] = probability;
                    cumulative += probability;
                    // Track the last positive mass until the first crossing.
                    // Rounded normalized probabilities can sum to less than u.
                    if (!found && probability > 0.0f) {
                        selected = candidate;
                        found = cumulative >= uniforms[p];
                    }
                }
                chosen = row_ids[selected];
            }
            out_ids[p] = chosen;
            prev_s = chosen;
        }
        __syncthreads();
    }
}

}

__global__ void dflash_accept_kernel(const float* target, const int32_t* drafts,
                                    const int32_t* candidates, const float* probabilities,
                                    const float* uniforms, int count, int32_t* accepted) {
    int keep = 0;
    for (; keep < count; ++keep) {
        float proposal = 0.0f;
        for (int candidate = 0; candidate < 16; ++candidate)
            if (candidates[keep * 16 + candidate] == drafts[keep])
                proposal = probabilities[keep * 16 + candidate];
        float probability = target[size_t(keep) * 248320 + drafts[keep]];
        // Binary64 holds the exact product of two finite binary32 values.
        if (!(static_cast<double>(uniforms[keep]) * static_cast<double>(proposal) <
              static_cast<double>(probability))) break;
    }
    *accepted = keep;
}

__global__ void dflash_residual_kernel(const float* target, const int32_t* candidates,
                                      const float* probabilities, const int32_t* accepted,
                                      int count, float* residual) {
    int token = blockIdx.x * blockDim.x + threadIdx.x;
    if (token >= 248320) return;
    int row = *accepted;
    float proposal = 0.0f;
    if (row < count)
        for (int candidate = 0; candidate < 16; ++candidate)
            if (candidates[row * 16 + candidate] == token)
                proposal = probabilities[row * 16 + candidate];
    residual[token] = fmaxf(0.0f, target[size_t(row) * 248320 + token] - proposal);
}

__global__ void dflash_verify_penalties_kernel(__nv_bfloat16* logits, const int32_t* tokens,
    const int32_t* seen, int seen_count, float repetition, float presence) {
    int row = blockIdx.x;
    int position = threadIdx.x;
    if (position > row) return;
    int token = tokens[position];
    for (int previous = 0; previous < position; ++previous)
        if (tokens[previous] == token) return;
    for (int index = 0; index < seen_count; ++index)
        if (seen[index] == token) return;
    size_t offset = size_t(row) * 248320 + token;
    float value = __bfloat162float(logits[offset]);
    value = value > 0.0f ? value / repetition : value * repetition;
    logits[offset] = __float2bfloat16(value - presence);
}

void DFlash2Drafter::penalize_verify(__nv_bfloat16* logits, const int32_t* tokens, int rows,
                                    const int32_t* seen, int seen_count, float repetition,
                                    float presence, cudaStream_t stream) {
    dflash_verify_penalties_kernel<<<rows, 8, 0, stream>>>(logits, tokens, seen, seen_count, repetition, presence);
}

void DFlash2Drafter::reject(const float* target_probs, int count, const float* uniforms,
                           int32_t* accepted, float* residual, cudaStream_t stream) {
    dflash_accept_kernel<<<1, 1, 0, stream>>>(target_probs, d_out_ids_, d_topk_ids_,
        d_candidate_probs_, uniforms, count, accepted);
    dflash_residual_kernel<<<970, 256, 0, stream>>>(target_probs, d_topk_ids_,
        d_candidate_probs_, accepted, count, residual);
}

bool DFlash2Drafter::pack(const std::string& dir, const std::string& path) {
    std::ifstream config_file(dir + "/config.json");
    std::string config_text((std::istreambuf_iterator<char>(config_file)), {});
    const auto config = parse_json(config_text);
    const auto& draft_config = config.at("dflash_config");
    if (config.at("hidden_size").as_int() != 5120 ||
        config.at("num_hidden_layers").as_int() != 5 ||
        config.at("intermediate_size").as_int() != 17408 ||
        config.at("num_attention_heads").as_int() != 32 ||
        config.at("num_key_value_heads").as_int() != 8 ||
        config.at("head_dim").as_int() != 128 ||
        config.at("sliding_window").as_int() != 2048 ||
        config.at("vocab_size").as_int() != 248320 ||
        config.at("is_causal").as_bool() ||
        draft_config.at("block_size").as_int() != 8 ||
        draft_config.at("conv_group_size").as_int() != 16 ||
        draft_config.at("conv_kernel_size").as_int() != 2 ||
        draft_config.at("selector_rank").as_int() != 256 ||
        draft_config.at("selector_top_k").as_int() != 16 ||
        draft_config.at("mask_token_id").as_int() != 248070)
        throw std::runtime_error("DFlash2: unsupported model geometry");
    const auto& taps = draft_config.at("target_layer_ids").arr_val;
    const int expected_taps[] = {5, 19, 33, 47, 61};
    if (taps.size() != 5) return false;
    for (int slot = 0; slot < 5; ++slot)
        if (taps[slot].as_int() != expected_taps[slot]) return false;
    std::ifstream input(dir + "/model.safetensors", std::ios::binary);
    uint64_t header_size = 0;
    input.read(reinterpret_cast<char*>(&header_size), 8);
    if (!input || header_size > (16ULL << 20)) return false;
    std::string header_text(header_size, '\0');
    input.read(header_text.data(), header_size);
    const auto header = parse_json(header_text);
    auto read = [&](const std::string& name, const std::vector<int64_t>& shape) {
        const auto& meta = header.at(name);
        const auto& actual = meta.at("shape").arr_val;
        if (meta.at("dtype").as_string() != "BF16" || actual.size() != shape.size())
            throw std::runtime_error("DFlash2: invalid tensor " + name);
        size_t elements = 1;
        for (size_t axis = 0; axis < shape.size(); ++axis) {
            if (actual[axis].as_int() != shape[axis])
                throw std::runtime_error("DFlash2: invalid shape " + name);
            elements *= shape[axis];
        }
        const auto& offsets = meta.at("data_offsets").arr_val;
        if (offsets[1].as_int() - offsets[0].as_int() != int64_t(elements * 2))
            throw std::runtime_error("DFlash2: invalid tensor length " + name);
        std::vector<uint16_t> values(elements);
        input.seekg(8 + header_size + offsets[0].as_int());
        input.read(reinterpret_cast<char*>(values.data()), elements * 2);
        if (!input) throw std::runtime_error("DFlash2: truncated tensor " + name);
        return values;
    };
    std::vector<PackedTensor> tensors;
    std::vector<uint8_t> payload;
    auto append = [&](const void* data, size_t bytes, int rows, int cols, int kind) {
        tensors.push_back({payload.size(), bytes, uint32_t(rows), uint32_t(cols), uint32_t(kind), 0});
        size_t offset = payload.size();
        payload.resize((offset + bytes + 255) & ~size_t(255));
        std::memcpy(payload.data() + offset, data, bytes);
    };
    auto raw = [&](const std::string& name, std::vector<int64_t> shape) {
        auto values = read(name, shape);
        append(values.data(), values.size() * 2, values.size(), 1, 0);
    };
    auto linear = [&](const std::vector<std::string>& names, const std::vector<int>& row_counts, int cols) {
        std::vector<uint16_t> values;
        int rows = 0;
        for (size_t index = 0; index < names.size(); ++index) {
            auto part = read(names[index], {row_counts[index], cols});
            values.insert(values.end(), part.begin(), part.end());
            rows += row_counts[index];
        }
        std::vector<uint8_t> packed(size_t(rows) * cols / 2);
        std::vector<uint16_t> scales(size_t(rows) * (cols / 128));
        auto value = [&](size_t index) {
            uint32_t bits = uint32_t(values[index]) << 16;
            float result;
            std::memcpy(&result, &bits, 4);
            return result;
        };
        for (int row = 0; row < rows; ++row) {
            for (int group = 0; group < cols / 128; ++group) {
                size_t base = size_t(row) * cols + group * 128;
                float maximum = 0;
                for (int channel = 0; channel < 128; ++channel) {
                    float weight = value(base + channel);
                    if (!std::isfinite(weight)) throw std::runtime_error("DFlash2: nonfinite weight");
                    maximum = std::max(maximum, std::abs(weight));
                }
                __half scale_half = __float2half(std::max(maximum / 7.0f, 0.000000059604644775390625f));
                float scale = __half2float(scale_half);
                std::memcpy(&scales[size_t(row) * (cols / 128) + group], &scale_half, 2);
                for (int channel = 0; channel < 128; channel += 2) {
                    int low = std::clamp(int(std::nearbyint(value(base + channel) / scale)), -8, 7) + 8;
                    int high = std::clamp(int(std::nearbyint(value(base + channel + 1) / scale)), -8, 7) + 8;
                    packed[(base + channel) / 2] = low | (high << 4);
                }
            }
        }
        auto weights = repack_w4_to_marlin(packed.data(), rows, cols);
        auto reordered_scales = repack_scales_to_marlin(reinterpret_cast<uint8_t*>(scales.data()), rows, cols);
        weights.insert(weights.end(), reordered_scales.begin(), reordered_scales.end());
        append(weights.data(), weights.size(), rows, cols, 4);
        std::fprintf(stderr, "DFlash2: packed %s [%d,%d]\n", names.front().c_str(), rows, cols);
    };
    linear({"fc.weight"}, {5120}, 25600);
    raw("hidden_norm.weight", {5120});
    raw("norm.weight", {5120});
    raw("candidate_selector.hidden_projection.weight", {256, 5120});
    raw("candidate_selector.predecessor_codebook", {248320, 256});
    raw("candidate_selector.successor_codebook", {248320, 256});
    for (int layer = 0; layer < 5; ++layer) {
        std::string prefix = "layers." + std::to_string(layer) + ".";
        raw(prefix + "input_layernorm.weight", {5120});
        raw(prefix + "post_attention_layernorm.weight", {5120});
        raw(prefix + "self_attn.q_norm.weight", {128});
        raw(prefix + "self_attn.k_norm.weight", {128});
        raw(prefix + "attention_conv.base_kernel", {2, 2, 5120});
        raw(prefix + "mlp_conv.base_kernel", {2, 2, 5120});
        linear({prefix + "self_attn.q_proj.weight", prefix + "self_attn.k_proj.weight", prefix + "self_attn.v_proj.weight"}, {4096, 1024, 1024}, 5120);
        linear({prefix + "self_attn.o_proj.weight"}, {5120}, 4096);
        linear({prefix + "mlp.gate_proj.weight", prefix + "mlp.up_proj.weight"}, {17408, 17408}, 5120);
        linear({prefix + "mlp.down_proj.weight"}, {5120}, 17408);
        linear({prefix + "attention_conv.kernel_projection.weight"}, {1280}, 5120);
        linear({prefix + "mlp_conv.kernel_projection.weight"}, {1280}, 5120);
    }
    std::string temporary = path + ".tmp";
    std::ofstream output(temporary, std::ios::binary | std::ios::trunc);
    uint64_t magic = 0x314e494246443851ULL, count = tensors.size();
    output.write(reinterpret_cast<const char*>(&magic), 8);
    output.write(reinterpret_cast<const char*>(&count), 8);
    output.write(reinterpret_cast<const char*>(tensors.data()), tensors.size() * sizeof(PackedTensor));
    output.write(reinterpret_cast<const char*>(payload.data()), payload.size());
    output.close();
    if (!output || std::rename(temporary.c_str(), path.c_str()) != 0) return false;
    std::fprintf(stderr, "DFlash2: wrote %.1f MiB to %s\n", payload.size() / 1048576.0, path.c_str());
    return true;
}

DFlash2Drafter::~DFlash2Drafter() {
    for (int i = 0; i < 8; ++i) {
        if (draft_graph_exec_[i]) cudaGraphExecDestroy(draft_graph_exec_[i]);
        if (draft_graph_[i]) cudaGraphDestroy(draft_graph_[i]);
    }
    if (d_weight_arena_) cudaFree(d_weight_arena_);
    if (d_kv_rings_) cudaFree(d_kv_rings_);
    if (d_scratch_) cudaFree(d_scratch_);
    if (h_draft_ids_) cudaFreeHost(h_draft_ids_);
}

bool DFlash2Drafter::load(const std::string& dir, int max_commit_chunk) {
    if (loaded_ || d_weight_arena_ || max_commit_chunk < 8 || max_commit_chunk > 1024) return false;
    max_commit_chunk_ = max_commit_chunk;
    std::ifstream input(dir, std::ios::binary);
    uint64_t magic = 0, count = 0;
    input.read(reinterpret_cast<char*>(&magic), sizeof(magic));
    input.read(reinterpret_cast<char*>(&count), sizeof(count));
    if (!input || magic != 0x314e494246443851ULL || count != 66) return false;
    std::vector<PackedTensor> tensors(count);
    input.read(reinterpret_cast<char*>(tensors.data()), tensors.size() * sizeof(PackedTensor));
    uint64_t total = 0;
    for (const auto& tensor : tensors) {
        if (tensor.offset != total || tensor.bytes > (1ULL << 30)) return false;
        total = (total + tensor.bytes + 255) & ~uint64_t(255);
    }
    if (total > (2ULL << 30)) return false;
    std::vector<uint8_t> payload(total);
    input.read(reinterpret_cast<char*>(payload.data()), total);
    if (!input) return false;
    weight_arena_bytes_ = total;
    if (cudaMalloc(&d_weight_arena_, total) != cudaSuccess) return false;
    if (cudaMemcpy(d_weight_arena_, payload.data(), total, cudaMemcpyHostToDevice) != cudaSuccess) return false;
    size_t cursor = 0;
    auto raw = [&](int elements) {
        const auto& tensor = tensors.at(cursor++);
        if (tensor.kind != 0 || tensor.bytes != size_t(elements) * 2)
            throw std::runtime_error("DFlash2: invalid BF16 tensor");
        return reinterpret_cast<const __nv_bfloat16*>(static_cast<uint8_t*>(d_weight_arena_) + tensor.offset);
    };
    auto linear = [&](int rows, int cols) {
        const auto& tensor = tensors.at(cursor++);
        size_t weight_size = size_t(rows) * cols / 2;
        if (tensor.kind != 4 || tensor.rows != uint32_t(rows) || tensor.cols != uint32_t(cols) ||
            tensor.bytes != weight_size + size_t(rows) * (cols / 128) * 2)
            throw std::runtime_error("DFlash2: invalid W4 tensor");
        const uint8_t* base = static_cast<uint8_t*>(d_weight_arena_) + tensor.offset;
        return QuantLinear{reinterpret_cast<const uint32_t*>(base),
                           reinterpret_cast<const uint16_t*>(base + weight_size), rows, cols};
    };
    fc_weight_ = linear(5120, 25600);
    hidden_norm_ = raw(5120);
    norm_ = raw(5120);
    sel_hidden_proj_ = raw(256 * 5120);
    sel_pred_cb_ = raw(248320 * 256);
    sel_succ_cb_ = raw(248320 * 256);
    layers_.resize(5);
    for (auto& layer : layers_) {
        layer.input_layernorm = raw(5120);
        layer.post_attention_layernorm = raw(5120);
        layer.q_norm = raw(128);
        layer.k_norm = raw(128);
        layer.attn_conv_base = raw(4 * 5120);
        layer.mlp_conv_base = raw(4 * 5120);
        layer.qkv_proj = linear(6144, 5120);
        layer.o_proj = linear(5120, 4096);
        layer.gate_up_proj = linear(34816, 5120);
        layer.down_proj = linear(5120, 17408);
        layer.attn_conv_proj = linear(1280, 5120);
        layer.mlp_conv_proj = linear(1280, 5120);
    }

    size_t rb = ring_bytes();
    if (cudaMalloc(&d_kv_rings_, rb) != cudaSuccess) return false;
    check_cuda(cudaMemset(d_kv_rings_, 0, rb));

    const int H = cfg_.hidden_size;
    const int KV = cfg_.num_kv_heads * cfg_.head_dim;
    const int B = cfg_.block_size;
    const int D1 = B - 1;
    const int FF = cfg_.intermediate_size;
    const int C = max_commit_chunk_;
    const int groups = H / cfg_.conv_group_size;

    auto align256 = [](size_t x) { return (x + 255) & ~size_t(255); };
    size_t off = 0;
    auto reg = [&](size_t bytes) { size_t o = off; off = align256(off + bytes); return o; };

    size_t o_ctx = reg(static_cast<size_t>(C) * H * 2);
    size_t o_ctxn = reg(static_cast<size_t>(C) * H * 2);
    size_t o_kb = reg(static_cast<size_t>(C) * KV * 2);
    size_t o_vb = reg(static_cast<size_t>(C) * KV * 2);
    size_t o_x = reg(static_cast<size_t>(B) * H * 2);
    size_t o_xn = reg(static_cast<size_t>(B) * H * 2);
    size_t o_dyn = reg(static_cast<size_t>(B) * 4 * groups * 2);
    size_t o_bh = reg(static_cast<size_t>(B) * H * 2);
    size_t o_q = reg(static_cast<size_t>(B) * H * 2);
    size_t o_ao = reg(static_cast<size_t>(B) * H * 2);
    size_t o_tmp = reg(static_cast<size_t>(B) * H * 2);
    size_t o_gate = reg(static_cast<size_t>(B) * FF * 2);
    size_t o_up = reg(static_cast<size_t>(B) * FF * 2);
    size_t o_selh = reg(static_cast<size_t>(D1) * cfg_.selector_rank * 2);
    size_t o_tok = reg(static_cast<size_t>(B) * sizeof(int32_t));
    size_t o_tk_ti = reg(static_cast<size_t>(D1) * TOPK_BLOCKS * TOPK_K * sizeof(int32_t));
    size_t o_tk_tv = reg(static_cast<size_t>(D1) * TOPK_BLOCKS * TOPK_K * sizeof(float));
    size_t o_tk_i = reg(static_cast<size_t>(D1) * TOPK_K * sizeof(int32_t));
    size_t o_tk_v = reg(static_cast<size_t>(D1) * TOPK_K * sizeof(float));
    size_t o_out = reg(static_cast<size_t>(D1) * sizeof(int32_t));
    size_t o_pos = reg(sizeof(int32_t));
    size_t o_qkv = reg(static_cast<size_t>(C) * 6144 * 2);
    size_t o_gu = reg(static_cast<size_t>(B) * 34816 * 2);
    size_t o_temperature = reg(sizeof(float));
    size_t o_uniforms = reg(7 * sizeof(float));
    size_t o_probabilities = reg(7 * 16 * sizeof(float));

    if (cudaMalloc(&d_scratch_, off) != cudaSuccess) return false;
    uint8_t* base = static_cast<uint8_t*>(d_scratch_);
    d_ctx_ = reinterpret_cast<__nv_bfloat16*>(base + o_ctx);
    d_ctx_norm_ = reinterpret_cast<__nv_bfloat16*>(base + o_ctxn);
    d_k_buf_ = reinterpret_cast<__nv_bfloat16*>(base + o_kb);
    d_v_buf_ = reinterpret_cast<__nv_bfloat16*>(base + o_vb);
    d_x_ = reinterpret_cast<__nv_bfloat16*>(base + o_x);
    d_xn_ = reinterpret_cast<__nv_bfloat16*>(base + o_xn);
    d_dyn_ = reinterpret_cast<__nv_bfloat16*>(base + o_dyn);
    d_bh_ = reinterpret_cast<__nv_bfloat16*>(base + o_bh);
    d_q_ = reinterpret_cast<__nv_bfloat16*>(base + o_q);
    d_ao_ = reinterpret_cast<__nv_bfloat16*>(base + o_ao);
    d_tmp_ = reinterpret_cast<__nv_bfloat16*>(base + o_tmp);
    d_gate_ = reinterpret_cast<__nv_bfloat16*>(base + o_gate);
    d_up_ = reinterpret_cast<__nv_bfloat16*>(base + o_up);
    d_selh_ = reinterpret_cast<__nv_bfloat16*>(base + o_selh);
    d_tok_ = reinterpret_cast<int32_t*>(base + o_tok);
    d_topk_tmp_ids_ = reinterpret_cast<int32_t*>(base + o_tk_ti);
    d_topk_tmp_vals_ = reinterpret_cast<float*>(base + o_tk_tv);
    d_topk_ids_ = reinterpret_cast<int32_t*>(base + o_tk_i);
    d_topk_vals_ = reinterpret_cast<float*>(base + o_tk_v);
    d_out_ids_ = reinterpret_cast<int32_t*>(base + o_out);
    d_pos_ = reinterpret_cast<int32_t*>(base + o_pos);
    d_qkv_ = reinterpret_cast<__nv_bfloat16*>(base + o_qkv);
    d_gate_up_ = reinterpret_cast<__nv_bfloat16*>(base + o_gu);
    d_temperature_ = reinterpret_cast<float*>(base + o_temperature);
    d_uniforms_ = reinterpret_cast<float*>(base + o_uniforms);
    d_candidate_probs_ = reinterpret_cast<float*>(base + o_probabilities);

    std::vector<int32_t> init_toks(B, cfg_.mask_token_id);
    check_cuda(cudaMemcpy(d_tok_, init_toks.data(), B * sizeof(int32_t), cudaMemcpyHostToDevice));
    check_cuda(cudaHostAlloc(&h_draft_ids_, D1 * sizeof(int32_t), cudaHostAllocDefault));

    loaded_ = true;
    std::fprintf(stderr, "DFlash2: loaded %s (%.1f MiB weights, %.1f MiB KV rings, %d layers, block=%d, taps=[%d,%d,%d,%d,%d])\n",
                 dir.c_str(), weight_arena_bytes_ / (1024.0 * 1024.0), rb / (1024.0 * 1024.0),
                 cfg_.num_layers, cfg_.block_size,
                 cfg_.target_layer_ids[0], cfg_.target_layer_ids[1], cfg_.target_layer_ids[2],
                 cfg_.target_layer_ids[3], cfg_.target_layer_ids[4]);
    return true;
}

void DFlash2Drafter::reset(cudaStream_t s) {
    if (!loaded_) return;
    check_cuda(cudaMemsetAsync(d_kv_rings_, 0, ring_bytes(), s));
}

void DFlash2Drafter::snapshot_rings(void* dst, cudaMemcpyKind kind, cudaStream_t s) const {
    if (!loaded_) return;
    check_cuda(cudaMemcpyAsync(dst, d_kv_rings_, ring_bytes(), kind, s));
}

void DFlash2Drafter::restore_rings(const void* src, cudaMemcpyKind kind, cudaStream_t s) {
    if (!loaded_) return;
    check_cuda(cudaMemcpyAsync(d_kv_rings_, src, ring_bytes(), kind, s));
}

void DFlash2Drafter::commit_taps(const __nv_bfloat16* d_taps, int n, int pos_start, cudaStream_t s) {
    if (!loaded_ || n <= 0) return;
    if (pos_start < 0) throw std::runtime_error("DFlash2: negative tap position");
    const int H = cfg_.hidden_size;
    const int KV = cfg_.num_kv_heads * cfg_.head_dim;
    const int K_taps = num_taps() * H;
    const size_t layer_ring_elems = static_cast<size_t>(2) * cfg_.ring_cap * KV;
    const size_t kv_ring_elems = static_cast<size_t>(cfg_.ring_cap) * KV;

    int done = 0;
    while (done < n) {
        int chunk = std::min(n - done, max_commit_chunk_);
        const __nv_bfloat16* src = d_taps + static_cast<size_t>(done) * K_taps;
        linear_w4(src, fc_weight_, d_ctx_, chunk, s);
        rmsnorm_std_bf16_kernel<<<chunk, 256, 0, s>>>(d_ctx_, hidden_norm_, d_ctx_norm_, chunk, H, cfg_.rms_eps);
        for (int l = 0; l < cfg_.num_layers; ++l) {
            const auto& L = layers_[l];
            linear_w4(d_ctx_norm_, L.qkv_proj, d_qkv_, chunk, s);
            check_cuda(cudaMemcpy2DAsync(d_k_buf_, KV * 2, d_qkv_ + 4096, 6144 * 2, KV * 2, chunk, cudaMemcpyDeviceToDevice, s));
            check_cuda(cudaMemcpy2DAsync(d_v_buf_, KV * 2, d_qkv_ + 5120, 6144 * 2, KV * 2, chunk, cudaMemcpyDeviceToDevice, s));
            __nv_bfloat16* kr = d_kv_rings_ + static_cast<size_t>(l) * layer_ring_elems;
            __nv_bfloat16* vr = kr + kv_ring_elems;
            dim3 grid(cfg_.num_kv_heads, chunk);
            dflash2_qk_rope_ring_kernel<<<grid, 64, 0, s>>>(
                nullptr, d_k_buf_, d_v_buf_, nullptr, L.k_norm, kr, vr,
                chunk, pos_start + done, nullptr, cfg_.num_heads, cfg_.num_kv_heads, cfg_.ring_cap,
                cfg_.rope_theta, cfg_.rms_eps);
        }
        done += chunk;
    }
}

void DFlash2Drafter::draft(int32_t anchor_tok, int pos, const ModelWeights& target_w,
                           __nv_bfloat16* d_shared_logits, int num_draft,
                           cudaStream_t s, int32_t* out_draft_ids,
                           float temperature, const float* uniforms) {
    if (!loaded_ || num_draft < 1 || num_draft > max_drafts() || pos < 0 ||
        (temperature > 0.0f && !uniforms)) throw std::runtime_error("DFlash2: invalid draft request");
    const int B = cfg_.block_size;
    const int H = cfg_.hidden_size;
    const int KV = cfg_.num_kv_heads * cfg_.head_dim;
    const int FF = cfg_.intermediate_size;
    const int groups = H / cfg_.conv_group_size;
    const int ld_dyn = 4 * groups;
    const size_t layer_ring_elems = static_cast<size_t>(2) * cfg_.ring_cap * KV;
    const size_t kv_ring_elems = static_cast<size_t>(cfg_.ring_cap) * KV;

    check_cuda(cudaMemcpyAsync(d_tok_, &anchor_tok, sizeof(int32_t), cudaMemcpyHostToDevice, s));
    check_cuda(cudaMemcpyAsync(d_pos_, &pos, sizeof(int32_t), cudaMemcpyHostToDevice, s));
    check_cuda(cudaMemcpyAsync(d_temperature_, &temperature, sizeof(float), cudaMemcpyHostToDevice, s));
    if (temperature > 0.0f)
        check_cuda(cudaMemcpyAsync(d_uniforms_, uniforms, num_draft * sizeof(float), cudaMemcpyHostToDevice, s));

    if (!draft_graph_exec_[num_draft] || graph_logits_ptr_[num_draft] != d_shared_logits) {
        if (draft_graph_exec_[num_draft]) { cudaGraphExecDestroy(draft_graph_exec_[num_draft]); draft_graph_exec_[num_draft] = nullptr; }
        if (draft_graph_[num_draft]) { cudaGraphDestroy(draft_graph_[num_draft]); draft_graph_[num_draft] = nullptr; }
        check_cuda(cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed));

        launch_embed_lookup_w8(d_tok_, B, target_w.embed_tokens.packed, target_w.embed_tokens.scale, d_x_, s);
        for (int l = 0; l < cfg_.num_layers; ++l) {
            const auto& L = layers_[l];
            __nv_bfloat16* kr = d_kv_rings_ + static_cast<size_t>(l) * layer_ring_elems;
            __nv_bfloat16* vr = kr + kv_ring_elems;

            rmsnorm_std_bf16_kernel<<<B, 256, 0, s>>>(d_x_, L.input_layernorm, d_xn_, B, H, cfg_.rms_eps);
            linear_w4(d_xn_, L.attn_conv_proj, d_dyn_, B, s);
            dyn_conv2_bf16_kernel<<<(B * H + 255) / 256, 256, 0, s>>>(
                d_xn_, d_dyn_, ld_dyn, 0, L.attn_conv_base, 0, d_bh_, B, H, cfg_.conv_group_size);

            linear_w4(d_bh_, L.qkv_proj, d_qkv_, B, s);
            split_qkv(d_qkv_, d_q_, d_k_buf_, d_v_buf_, B, s);

            dim3 qk_grid(cfg_.num_heads + cfg_.num_kv_heads, B);
            dflash2_qk_rope_ring_kernel<<<qk_grid, 64, 0, s>>>(
                d_q_, d_k_buf_, d_v_buf_, L.q_norm, L.k_norm, kr, vr,
                B, 0, d_pos_, cfg_.num_heads, cfg_.num_kv_heads, cfg_.ring_cap,
                cfg_.rope_theta, cfg_.rms_eps);

            dim3 attn_grid(cfg_.num_heads, B);
            dflash2_gqa_window_attn_kernel<<<attn_grid, 128, 0, s>>>(
                d_q_, kr, vr, d_ao_, B, 0, d_pos_, cfg_.sliding_window, cfg_.ring_cap,
                cfg_.num_heads, cfg_.num_kv_heads, cfg_.is_causal);

            linear_w4(d_ao_, L.o_proj, d_tmp_, B, s);
            dyn_conv2_bf16_kernel<<<(B * H + 255) / 256, 256, 0, s>>>(
                d_tmp_, d_dyn_, ld_dyn, 2 * groups, L.attn_conv_base, 2 * H, d_bh_, B, H, cfg_.conv_group_size);
            dflash2_add_bf16_kernel<<<(B * H + 255) / 256, 256, 0, s>>>(d_x_, d_bh_, B * H);

            rmsnorm_std_bf16_kernel<<<B, 256, 0, s>>>(d_x_, L.post_attention_layernorm, d_xn_, B, H, cfg_.rms_eps);
            linear_w4(d_xn_, L.mlp_conv_proj, d_dyn_, B, s);
            dyn_conv2_bf16_kernel<<<(B * H + 255) / 256, 256, 0, s>>>(
                d_xn_, d_dyn_, ld_dyn, 0, L.mlp_conv_base, 0, d_bh_, B, H, cfg_.conv_group_size);

            linear_w4(d_bh_, L.gate_up_proj, d_gate_up_, B, s);
            launch_swiglu_split(d_gate_up_, d_gate_, B, FF, s);
            linear_w4(d_gate_, L.down_proj, d_tmp_, B, s);

            dyn_conv2_bf16_kernel<<<(B * H + 255) / 256, 256, 0, s>>>(
                d_tmp_, d_dyn_, ld_dyn, 2 * groups, L.mlp_conv_base, 2 * H, d_bh_, B, H, cfg_.conv_group_size);
            dflash2_add_bf16_kernel<<<(B * H + 255) / 256, 256, 0, s>>>(d_x_, d_bh_, B * H);
        }

        rmsnorm_std_bf16_kernel<<<num_draft, 256, 0, s>>>(d_x_ + H, norm_, d_xn_, num_draft, H, cfg_.rms_eps);
        if (target_w.is_marlin)
            launch_w8a16_marlin(d_xn_, target_w.lm_head.packed, target_w.lm_head.scale,
                               d_shared_logits, num_draft, ModelConfig::VOCAB_SIZE, H, s);
        else
            launch_w8a16_linear(d_xn_, target_w.lm_head.packed, target_w.lm_head.scale,
                               d_shared_logits, num_draft, ModelConfig::VOCAB_SIZE, H, s);

        dim3 tk1_grid(TOPK_BLOCKS, num_draft);
        dflash2_topk16_stage1_kernel<<<tk1_grid, 256, 0, s>>>(
            d_shared_logits, d_topk_tmp_ids_, d_topk_tmp_vals_, ModelConfig::VOCAB_SIZE);
        dflash2_topk16_stage2_kernel<<<num_draft, 256, 0, s>>>(
            d_topk_tmp_ids_, d_topk_tmp_vals_, d_topk_ids_, d_topk_vals_);

        launch_bf16_linear(d_xn_, sel_hidden_proj_, d_selh_, num_draft, cfg_.selector_rank, H, s);
        dflash2_candidate_path_kernel<<<1, 256, 0, s>>>(
            d_topk_ids_, d_topk_vals_, d_selh_, sel_pred_cb_, sel_succ_cb_,
            d_tok_, num_draft, cfg_.selector_top_k, cfg_.selector_rank, d_out_ids_,
            d_temperature_, d_uniforms_, d_candidate_probs_);

        check_cuda(cudaStreamEndCapture(s, &draft_graph_[num_draft]));
        check_cuda(cudaGraphInstantiate(&draft_graph_exec_[num_draft], draft_graph_[num_draft], nullptr, nullptr, 0));
        graph_logits_ptr_[num_draft] = d_shared_logits;
    }

    check_cuda(cudaGraphLaunch(draft_graph_exec_[num_draft], s));
    check_cuda(cudaMemcpyAsync(h_draft_ids_, d_out_ids_, num_draft * sizeof(int32_t), cudaMemcpyDeviceToHost, s));
    check_cuda(cudaStreamSynchronize(s));
    std::memcpy(out_draft_ids, h_draft_ids_, num_draft * sizeof(int32_t));
}

}

