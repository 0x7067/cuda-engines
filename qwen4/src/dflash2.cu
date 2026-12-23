#include "dflash2.hpp"
#include "json.hpp"
#include "kernels.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>

namespace qwen4 {

namespace {

using namespace nvcuda;

bool read_exact_at(int fd, void* dst, size_t n, off_t off) {
    uint8_t* p = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < n) {
        ssize_t r = ::pread(fd, p + done, n - done, off + static_cast<off_t>(done));
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            return false;
        }
        done += static_cast<size_t>(r);
    }
    return true;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

// ============================================================================
// 1. Standard RMSNorm (use_gemma_norm = false: out = x * rsqrt(mean(x^2)+eps) * w)
// ============================================================================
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

// ============================================================================
// 2. Fast BF16 Linear: small-M (1..8) warp-per-row & large-M WMMA GEMM
// ============================================================================
template <int MAX_M>
__global__ void bf16_linear_smallm_kernel(
    const __nv_bfloat16* __restrict__ x,  // [M, K]
    const __nv_bfloat16* __restrict__ w,  // [N, K]
    __nv_bfloat16* __restrict__ out,      // [M, N]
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

// WMMA 16x16x16 BF16 GEMM for M > 8 (commit_taps during prefill)
__global__ void bf16_gemm_wmma_kernel(
    const __nv_bfloat16* __restrict__ A,  // [M, K] row-major
    const __nv_bfloat16* __restrict__ B,  // [N, K] row-major (transposed)
    __nv_bfloat16* __restrict__ C,        // [M, N] row-major
    int M, int N, int K) {
    // 4 warps per block: 2x2 warps covering 32x32 output tile
    int warp_id = threadIdx.x >> 5;
    int wm = warp_id >> 1;  // 0 or 1
    int wn = warp_id & 1;   // 0 or 1
    int tile_m = blockIdx.y * 32 + wm * 16;
    int tile_n = blockIdx.x * 32 + wn * 16;
    bool active_warp = (tile_m < M && tile_n < N);

    __shared__ __nv_bfloat16 sA[32 * 16];
    __shared__ __nv_bfloat16 sB[32 * 16];
    __shared__ float sC[4 * 256];

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);

    int tid = threadIdx.x;
    for (int k0 = 0; k0 < K; k0 += 16) {
        // Load 32x16 tile of A and 32x16 tile of B (128 threads -> 4 elems each)
        for (int idx = tid; idx < 32 * 16; idx += 128) {
            int r = idx >> 4;
            int c = idx & 15;
            int gm = blockIdx.y * 32 + r;
            int gn = blockIdx.x * 32 + r;
            sA[idx] = (gm < M && k0 + c < K) ? A[static_cast<size_t>(gm) * K + k0 + c] : __float2bfloat16(0.0f);
            sB[idx] = (gn < N && k0 + c < K) ? B[static_cast<size_t>(gn) * K + k0 + c] : __float2bfloat16(0.0f);
        }
        __syncthreads();

        wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a_frag;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b_frag;
        wmma::load_matrix_sync(a_frag, sA + wm * 16 * 16, 16);
        wmma::load_matrix_sync(b_frag, sB + wn * 16 * 16, 16);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        __syncthreads();
    }

    if (active_warp) {
        float* wc = sC + warp_id * 256;
        wmma::store_matrix_sync(wc, c_frag, 16, wmma::mem_row_major);
        int lane = tid & 31;
        for (int i = lane; i < 256; i += 32) {
            int r = i >> 4;
            int c = i & 15;
            if (tile_m + r < M && tile_n + c < N) {
                C[static_cast<size_t>(tile_m + r) * N + tile_n + c] = __float2bfloat16(wc[i]);
            }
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
    } else {
        dim3 grid((N + 31) / 32, (M + 31) / 32);
        bf16_gemm_wmma_kernel<<<grid, 128, 0, s>>>(x, w, out, M, N, K);
    }
}

// ============================================================================
// 3. 2-tap Grouped Dynamic Convolution (exact match to basalt dyn_conv2)
// ============================================================================
__global__ void dyn_conv2_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,      // [T, H]
    const __nv_bfloat16* __restrict__ dyn,    // [T, ld_dyn] (512)
    int ld_dyn,
    int dyn_off,                               // 0 for pre-sublayer, 2*groups for post-sublayer
    const __nv_bfloat16* __restrict__ base,   // [4, H]
    int base_off,                              // 0 for pre-sublayer, 2*H for post-sublayer
    __nv_bfloat16* __restrict__ out,          // [T, H]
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

// ============================================================================
// 4. Per-head Q/K RMSNorm + NeoX RoPE + Ring KV Write
// ============================================================================
__global__ void dflash2_qk_rope_ring_kernel(
    __nv_bfloat16* __restrict__ q,             // [T, n_head * 128] or nullptr (commit_taps)
    const __nv_bfloat16* __restrict__ k_in,    // [T, n_kv * 128]
    const __nv_bfloat16* __restrict__ v_in,    // [T, n_kv * 128]
    const __nv_bfloat16* __restrict__ q_norm,  // [128] or nullptr
    const __nv_bfloat16* __restrict__ k_norm,  // [128]
    __nv_bfloat16* __restrict__ k_ring,        // [ring_cap, n_kv * 128]
    __nv_bfloat16* __restrict__ v_ring,        // [ring_cap, n_kv * 128]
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

    // 64 threads = 2 warps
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

// ============================================================================
// 5. Sliding-Window Causal GQA Attention (16 Q heads, 2 KV heads, head_dim=128)
// ============================================================================
// Three rows by sixteen heads give only 48 blocks. Use all 32 warps per
// block to keep the sliding-window reduction off the serial critical path.
// This reduction is only used for draft proposals.
constexpr int DRAFT_WARPS = 32;
__global__ void __launch_bounds__(32 * DRAFT_WARPS) dflash2_gqa_window_attn_kernel(
    const __nv_bfloat16* __restrict__ q,       // [B, n_head, 128]
    const __nv_bfloat16* __restrict__ k_ring,  // [ring_cap, n_kv, 128]
    const __nv_bfloat16* __restrict__ v_ring,  // [ring_cap, n_kv, 128]
    __nv_bfloat16* __restrict__ out,           // [B, n_head, 128]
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
        q_reg[i] = __bfloat162float(q_ptr[lane * 4 + i]) * 0.08838834764831845f;  // 1/sqrt(128)
    }

    float m_i = -1e30f;
    float l_i = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    // A window is shorter than the ring, so wrap at most once.
    const int base = lo % ring_cap;
#pragma unroll 4
    for (int p = warp; p < hi - lo; p += DRAFT_WARPS) {
        int slot = base + p;
        if (slot >= ring_cap) slot -= ring_cap;
        size_t kv_off = (static_cast<size_t>(slot) * n_kv + kvh) * 128 + lane * 4;
        uint2 k = *reinterpret_cast<const uint2*>(k_ring + kv_off);
        uint2 v = *reinterpret_cast<const uint2*>(v_ring + kv_off);
        const auto* k2 = reinterpret_cast<const __nv_bfloat162*>(&k);
        const auto* v2 = reinterpret_cast<const __nv_bfloat162*>(&v);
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

    // Merge the independent online softmax accumulators.
    __shared__ float s_m[DRAFT_WARPS];
    __shared__ float s_l[DRAFT_WARPS];
    __shared__ float s_o[DRAFT_WARPS * 128];
    if (lane == 0) {
        s_m[warp] = m_i;
        s_l[warp] = l_i;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        s_o[warp * 128 + lane * 4 + i] = acc[i];
    }
    __syncthreads();

    if (tid >= 128) return;
    // Keep the original ascending order for both sums. Each lane in
    // a warp supplies the factor for a single partial result.
    static_assert(DRAFT_WARPS == 32);
    float highest = s_m[lane];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        highest = fmaxf(highest, __shfl_xor_sync(0xffffffffu, highest, off));
    float total = s_l[lane];
    float factor = total > 0.0f ? expf(s_m[lane] - highest) : 0.0f;
    float num = 0.0f, den = 0.0f;
#pragma unroll
    for (int w = 0; w < DRAFT_WARPS; ++w) {
        float scale = __shfl_sync(0xffffffffu, factor, w);
        num += s_o[w * 128 + tid] * scale;
        den += __shfl_sync(0xffffffffu, total, w) * scale;
    }
    __nv_bfloat16* o_ptr = out + (static_cast<size_t>(t) * n_head + qh) * 128;
    o_ptr[tid] = __float2bfloat16(den > 0.0f ? (num / den) : 0.0f);
}

// ============================================================================
// 6. Elementwise SwiGLU & Residual Add
// ============================================================================
__global__ void dflash2_swiglu_bf16_kernel(
    __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = __bfloat162float(gate[i]);
        float u = __bfloat162float(up[i]);
        float sg = g / (1.0f + expf(-g));
        gate[i] = __float2bfloat16(sg * u);
    }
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

// ============================================================================
// 7. Exact Top-16 over [D1, vocab_size] BF16 logits (2-stage reduction)
// ============================================================================
static constexpr int TOPK_BLOCKS = 64;
static constexpr int TOPK_K = 16;

// Sort by BF16 value, then by increasing offset in this slice. Both
// signed zeroes have the same rank. As before, NaNs and scores at or
// below the padding sentinel cannot win. A zero key denotes padding.
// See proofs/Qwen4DraftKey.lean (candidate). Positive infinity is
// 0x7f80. The last negative BF16 above -1e30f (0xf149f2ca) is 0xf149.
// Unsigned negation wraps and the shift retains only the low 16 bits.
struct DraftKey {
    __device__ unsigned operator()(__nv_bfloat16 value, unsigned offset) const {
        unsigned x = __bfloat16_as_ushort(value);
        unsigned rank = x < 0x8000u ? x ^ 0x8000u : -x;
        return x <= 0x7f80u || (x >= 0x8000u && x <= 0xf149u)
            ? (rank << 16) | (~offset & 0xffffu) : 0;
    }
};

constexpr int TOPK_THREADS = 256;
static_assert(ModelConfig::VOCAB_SIZE <= TOPK_BLOCKS * TOPK_THREADS * 16);
static_assert(TOPK_BLOCKS * TOPK_K == TOPK_THREADS * 4);

// Slices are contiguous and each is already sorted when merged. For
// equal scores the earliest merge slot therefore has the lowest token ID.
template<int Items, bool Merge = false, class Key = DraftKey>
__global__ void dflash2_topk16_kernel(
    const __nv_bfloat16* __restrict__ logits, unsigned* __restrict__ scratch,
    int32_t* __restrict__ ids, float* __restrict__ values, int vocab) {
    const int tid = threadIdx.x;
    const int row = blockIdx.y;
    const int slice = blockIdx.x;
    const int start = slice * vocab / TOPK_BLOCKS;
    const int size = (slice + 1) * vocab / TOPK_BLOCKS - start;
    logits += row * vocab;
    scratch += row * (TOPK_BLOCKS * TOPK_K);
    unsigned keys[Items];
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        int i = tid + TOPK_THREADS * j;
        if constexpr (Merge) {
            unsigned rank = scratch[i] & 0xffff0000u;
            keys[j] = rank ? rank | (0xffffu - i) : 0;
        } else {
            keys[j] = i < size ? Key{}(logits[start + i], i) : 0;
        }
    }
    __shared__ unsigned partial[TOPK_THREADS / 32], winner, selected[TOPK_K];
#pragma unroll 1
    for (int k = 0; k < TOPK_K; ++k) {
        unsigned best = 0;
#pragma unroll
        for (int j = 0; j < Items; ++j) best = max(best, keys[j]);
        best = __reduce_max_sync(0xffffffffu, best);
        if (!(tid & 31)) partial[tid >> 5] = best;
        __syncthreads();
        if (tid < 32) {
            unsigned v = tid < TOPK_THREADS / 32 ? partial[tid] : 0u;
            v = __reduce_max_sync(0xffffffffu, v);
            if (!tid) {
                winner = v;
                if constexpr (Merge) selected[k] = v;
                else scratch[slice * TOPK_K + k] = v;
            }
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < Items; ++j) if (keys[j] == winner) keys[j] = 0;
    }
    if constexpr (Merge) {
        if (tid >= TOPK_K) return;
        unsigned key = selected[tid];
        int id = 0;
        if (key) {
            int i = 0xffffu - (key & 0xffffu);
            id = (i / TOPK_K) * vocab / TOPK_BLOCKS + (0xffffu - (scratch[i] & 0xffffu));
        }
        ids[row * TOPK_K + tid] = id;
        values[row * TOPK_K + tid] = key ? __bfloat162float(logits[id]) : -1e30f;
    }
}

template<class Key = DraftKey>
void draft_top16(const __nv_bfloat16* logits, unsigned* scratch, int32_t* ids, float* values,
                 int rows, int vocab, cudaStream_t stream) {
    dim3 slices(TOPK_BLOCKS, rows);
    if (vocab <= TOPK_BLOCKS * TOPK_THREADS * 6)
        dflash2_topk16_kernel<6, false, Key><<<slices, TOPK_THREADS, 0, stream>>>(logits, scratch, nullptr, nullptr, vocab);
    else
        dflash2_topk16_kernel<16, false, Key><<<slices, TOPK_THREADS, 0, stream>>>(logits, scratch, nullptr, nullptr, vocab);
    dflash2_topk16_kernel<4, true><<<dim3(1, rows), TOPK_THREADS, 0, stream>>>(
        logits, scratch, ids, values, vocab);
}

// ============================================================================
// 8. Bilinear Candidate Path Selector (exact match to basalt candidate_path)
// ============================================================================
__global__ void dflash2_candidate_path_kernel(
    const int32_t* __restrict__ topk_ids,       // [D1, 16]
    const float* __restrict__ topk_vals,        // [D1, 16]
    const __nv_bfloat16* __restrict__ selh,     // [D1, 256]
    const __nv_bfloat16* __restrict__ pred_cb,  // [V, 256]
    const __nv_bfloat16* __restrict__ succ_cb,  // [V, 256]
    const int32_t* __restrict__ anchor_tok,     // [1]
    int num_draft, int top_k, int rank,
    int32_t* __restrict__ out_ids) {            // [num_draft]
    __shared__ float ph[256];
    __shared__ float scores[32];
    __shared__ int32_t prev_s;

    int r = threadIdx.x;  // 0..255 (8 warps)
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
                scores[k] = (cand >= 0) ? (row_vals[k] + v) : -1e30f;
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
            out_ids[p] = chosen;
            prev_s = chosen;
        }
        __syncthreads();
    }
}

}  // namespace

// ============================================================================
// DFlash2Drafter Implementation
// ============================================================================

void DFlash2Drafter::clear_draft_graph(int depth) {
    if (draft_graph_exec_[depth]) cudaGraphExecDestroy(draft_graph_exec_[depth]);
    if (draft_graph_[depth]) cudaGraphDestroy(draft_graph_[depth]);
    draft_graph_exec_[depth] = nullptr;
    draft_graph_[depth] = nullptr;
    graph_logits_ptr_[depth] = nullptr;
}

DFlash2Drafter::~DFlash2Drafter() {
    for (int i = 0; i < 8; ++i) clear_draft_graph(i);
    if (d_kv_rings_) cudaFree(d_kv_rings_);
    if (d_scratch_) cudaFree(d_scratch_);
    if (h_draft_ids_) cudaFreeHost(h_draft_ids_);
}

bool DFlash2Drafter::load(const std::string& dir, int max_commit_chunk, bool shortlist) {
    if (d_weight_arena_ || max_commit_chunk < cfg_.block_size) return false;
    shortlist_ = shortlist;
    max_commit_chunk_ = max_commit_chunk;

    // 1. Parse config.json
    std::string cfg_path = dir + "/config.json";
    int cfd = ::open(cfg_path.c_str(), O_RDONLY);
    if (cfd < 0) {
        std::fprintf(stderr, "DFlash2: cannot open %s\n", cfg_path.c_str());
        return false;
    }
    struct stat cst {};
    ::fstat(cfd, &cst);
    std::string cfg_str(static_cast<size_t>(cst.st_size), '\0');
    bool cok = read_exact_at(cfd, cfg_str.data(), cfg_str.size(), 0);
    ::close(cfd);
    if (!cok) return false;

    JsonValue cfg_j = parse_json(cfg_str);
    if (auto* v = cfg_j.get("num_hidden_layers")) cfg_.num_layers = static_cast<int>(v->as_int());
    if (auto* v = cfg_j.get("hidden_size")) cfg_.hidden_size = static_cast<int>(v->as_int());
    if (auto* v = cfg_j.get("intermediate_size")) cfg_.intermediate_size = static_cast<int>(v->as_int());
    if (auto* v = cfg_j.get("num_attention_heads")) cfg_.num_heads = static_cast<int>(v->as_int());
    if (auto* v = cfg_j.get("num_key_value_heads")) cfg_.num_kv_heads = static_cast<int>(v->as_int());
    if (auto* v = cfg_j.get("head_dim")) cfg_.head_dim = static_cast<int>(v->as_int());
    if (auto* v = cfg_j.get("sliding_window")) cfg_.sliding_window = static_cast<int>(v->as_int());
    if (auto* v = cfg_j.get("vocab_size")) cfg_.vocab_size = static_cast<int>(v->as_int());
    if (auto* v = cfg_j.get("rope_theta")) cfg_.rope_theta = static_cast<float>(v->as_double());
    if (auto* v = cfg_j.get("rms_norm_eps")) cfg_.rms_eps = static_cast<float>(v->as_double());
    if (auto* v = cfg_j.get("is_causal")) cfg_.is_causal = v->as_bool();
    if (auto* dc = cfg_j.get("dflash_config")) {
        if (auto* v = dc->get("block_size")) cfg_.block_size = static_cast<int>(v->as_int());
        if (auto* v = dc->get("mask_token_id")) cfg_.mask_token_id = static_cast<int>(v->as_int());
        if (auto* v = dc->get("conv_group_size")) cfg_.conv_group_size = static_cast<int>(v->as_int());
        if (auto* v = dc->get("selector_rank")) cfg_.selector_rank = static_cast<int>(v->as_int());
        if (auto* v = dc->get("selector_top_k")) cfg_.selector_top_k = static_cast<int>(v->as_int());
        if (auto* v = dc->get("target_layer_ids"); v && v->is_array()) {
            cfg_.target_layer_ids.clear();
            for (const auto& x : v->arr_val) {
                cfg_.target_layer_ids.push_back(static_cast<int>(x.as_int()));
            }
        }
    }
    cfg_.ring_cap = cfg_.sliding_window + 64;

    if (cfg_.hidden_size != 2048 || cfg_.head_dim != 128 || cfg_.block_size != 8 ||
        cfg_.selector_rank != 256 || cfg_.selector_top_k != 16 ||
        cfg_.vocab_size != ModelConfig::VOCAB_SIZE || cfg_.target_layer_ids.size() != 5) {
        std::fprintf(stderr, "DFlash2: unsupported config geometry (H=%d hd=%d B=%d rank=%d topk=%d)\n",
                     cfg_.hidden_size, cfg_.head_dim, cfg_.block_size, cfg_.selector_rank, cfg_.selector_top_k);
        return false;
    }

    // 2. Open model.safetensors and parse header
    std::string st_path = dir + "/model.safetensors";
    int fd = ::open(st_path.c_str(), O_RDONLY);
    if (fd < 0) {
        std::fprintf(stderr, "DFlash2: cannot open %s\n", st_path.c_str());
        return false;
    }
    uint64_t hdr_len = 0;
    if (!read_exact_at(fd, &hdr_len, 8, 0)) { ::close(fd); return false; }
    std::string hdr_str(static_cast<size_t>(hdr_len), '\0');
    if (!read_exact_at(fd, hdr_str.data(), hdr_str.size(), 8)) { ::close(fd); return false; }

    JsonValue hdr_j = parse_json(hdr_str);
    uint64_t data_base = 8 + hdr_len;

    struct Span { uint64_t off; uint64_t bytes; };
    std::unordered_map<std::string, Span> spans;
    uint64_t total_bytes = 0;
    for (const auto& kv : hdr_j.obj_val) {
        if (kv.first == "__metadata__") continue;
        const auto& offs = kv.second.at("data_offsets").arr_val;
        uint64_t s0 = static_cast<uint64_t>(offs[0].as_int());
        uint64_t s1 = static_cast<uint64_t>(offs[1].as_int());
        spans[kv.first] = {s0, s1 - s0};
        if (s1 > total_bytes) total_bytes = s1;
    }

    // Read entire safetensors payload into host buffer, quantize linear layers to W4A16 (g128),
    // then upload the dense weights in one contiguous GPU arena.
    std::vector<uint8_t> host_buf(static_cast<size_t>(total_bytes));
    if (!read_exact_at(fd, host_buf.data(), host_buf.size(), static_cast<off_t>(data_base))) {
        ::close(fd);
        return false;
    }
    ::close(fd);

    auto align256 = [](size_t x) { return (x + 255) & ~size_t(255); };
    std::vector<uint8_t> arena_host;
    arena_host.reserve(144ULL * 1024 * 1024);

    auto append_raw = [&](const void* src, size_t bytes) -> size_t {
        size_t o = align256(arena_host.size());
        arena_host.resize(o + bytes);
        std::memcpy(arena_host.data() + o, src, bytes);
        return o;
    };

    auto get_span = [&](const std::string& name) -> Span {
        auto it = spans.find(name);
        if (it == spans.end()) throw std::runtime_error("DFlash2: missing tensor " + name);
        return it->second;
    };

    auto stage_bf16 = [&](const std::string& name) -> size_t {
        Span sp = get_span(name);
        return append_raw(host_buf.data() + sp.off, static_cast<size_t>(sp.bytes));
    };

    auto bf16_to_f32_cpu = [](uint16_t b) -> float {
        uint32_t u = static_cast<uint32_t>(b) << 16;
        float f;
        std::memcpy(&f, &u, 4);
        return f;
    };

    struct W4Off { size_t p_off; size_t s_off; int N; int K; };
    auto stage_w4 = [&](const std::string& name, int N, int K) -> W4Off {
        Span sp = get_span(name);
        const uint16_t* src = reinterpret_cast<const uint16_t*>(host_buf.data() + sp.off);
        std::vector<uint32_t> packed(static_cast<size_t>(N) * (K / 8));
        std::vector<uint16_t> scales(static_cast<size_t>(N) * (K / 128));
        int nthreads = std::max(1, std::min(16, static_cast<int>(std::thread::hardware_concurrency())));
        auto worker = [&](int tid) {
            int r0 = (N * tid) / nthreads;
            int r1 = (N * (tid + 1)) / nthreads;
            for (int n = r0; n < r1; ++n) {
                const uint16_t* row = src + static_cast<size_t>(n) * K;
                uint32_t* dst_p = packed.data() + static_cast<size_t>(n) * (K / 8);
                uint16_t* dst_s = scales.data() + static_cast<size_t>(n) * (K / 128);
                for (int g = 0; g < K / 128; ++g) {
                    float amax = 0.0f;
                    for (int i = 0; i < 128; ++i) {
                        amax = std::max(amax, std::fabs(bf16_to_f32_cpu(row[g * 128 + i])));
                    }
                    float sc = std::max(amax / 7.0f, 1e-6f);
                    uint16_t sc_h = __half_as_ushort(__float2half(sc));
                    dst_s[g] = sc_h;
                    float inv_sc = 1.0f / __half2float(__ushort_as_half(sc_h));
                    for (int w = 0; w < 16; ++w) {
                        uint32_t pw = 0;
                        for (int b = 0; b < 8; ++b) {
                            float v = bf16_to_f32_cpu(row[g * 128 + w * 8 + b]);
                            int q = std::max(-8, std::min(7, static_cast<int>(std::lround(v * inv_sc))));
                            pw |= static_cast<uint32_t>(q + 8) << (b * 4);
                        }
                        dst_p[g * 16 + w] = pw;
                    }
                }
            }
        };
        std::vector<std::thread> ths;
        for (int t = 0; t < nthreads; ++t) ths.emplace_back(worker, t);
        for (auto& th : ths) th.join();
        size_t po = append_raw(packed.data(), packed.size() * sizeof(uint32_t));
        size_t so = append_raw(scales.data(), scales.size() * sizeof(uint16_t));
        return {po, so, N, K};
    };

    const int H = cfg_.hidden_size;
    const int KV = cfg_.num_kv_heads * cfg_.head_dim;
    const int FF = cfg_.intermediate_size;
    const int ld_dyn = 4 * (H / cfg_.conv_group_size);
    const int K_taps = num_taps() * H;

    W4Off o_fc = stage_w4("fc.weight", H, K_taps);
    size_t o_hnorm = stage_bf16("hidden_norm.weight");
    size_t o_norm = stage_bf16("norm.weight");
    size_t o_selhp = stage_bf16("candidate_selector.hidden_projection.weight");
    const Span pred = get_span("candidate_selector.predecessor_codebook");
    // The anchor can be any target ID, including one outside the shortlist.
    // Only successors are guaranteed to lie in the proposed vocabulary.
    const Span succ = get_span("candidate_selector.successor_codebook");
    const size_t row_bytes = cfg_.selector_rank * sizeof(__nv_bfloat16);
    if (succ.bytes != cfg_.vocab_size * row_bytes || pred.bytes != succ.bytes) return false;
    // Only one predecessor and 16 successors (8.5 KiB total) are read per
    // proposed token. Map the sparse BF16 rows like the target PLE table.
    const size_t selector_bytes = pred.bytes + proposal_vocab() * row_bytes;
    void* host = nullptr;
    void* mapped = nullptr;
    if (cudaHostAlloc(&host, selector_bytes, cudaHostAllocMapped) != cudaSuccess) return false;
    selector_host_.reset(host, cudaFreeHost);
    if (cudaHostGetDevicePointer(&mapped, host, 0) != cudaSuccess) return false;
    std::memcpy(host, host_buf.data() + pred.off, pred.bytes);
    std::memcpy(static_cast<uint8_t*>(host) + pred.bytes, host_buf.data() + succ.off,
                proposal_vocab() * row_bytes);
    sel_pred_cb_ = static_cast<const __nv_bfloat16*>(mapped);
    sel_succ_cb_ = sel_pred_cb_ + pred.bytes / sizeof(__nv_bfloat16);

    struct LayerOffs {
        size_t in_ln, post_ln, qn, kn, ac_base, mc_base;
        W4Off q, k, v, o, gate, up, down, ac_proj, mc_proj;
    };
    std::vector<LayerOffs> loffs(cfg_.num_layers);
    for (int l = 0; l < cfg_.num_layers; ++l) {
        std::string p = "layers." + std::to_string(l) + ".";
        auto& lo = loffs[l];
        lo.in_ln   = stage_bf16(p + "input_layernorm.weight");
        lo.post_ln = stage_bf16(p + "post_attention_layernorm.weight");
        lo.q       = stage_w4(p + "self_attn.q_proj.weight", H, H);
        lo.k       = stage_w4(p + "self_attn.k_proj.weight", KV, H);
        lo.v       = stage_w4(p + "self_attn.v_proj.weight", KV, H);
        lo.o       = stage_w4(p + "self_attn.o_proj.weight", H, H);
        lo.qn      = stage_bf16(p + "self_attn.q_norm.weight");
        lo.kn      = stage_bf16(p + "self_attn.k_norm.weight");
        lo.gate    = stage_w4(p + "mlp.gate_proj.weight", FF, H);
        lo.up      = stage_w4(p + "mlp.up_proj.weight", FF, H);
        lo.down    = stage_w4(p + "mlp.down_proj.weight", H, FF);
        lo.ac_base = stage_bf16(p + "attention_conv.base_kernel");
        lo.ac_proj = stage_w4(p + "attention_conv.kernel_projection.weight", ld_dyn, H);
        lo.mc_base = stage_bf16(p + "mlp_conv.base_kernel");
        lo.mc_proj = stage_w4(p + "mlp_conv.kernel_projection.weight", ld_dyn, H);
    }

    const size_t weight_bytes = arena_host.size();
    void* arena = nullptr;
    if (cudaMalloc(&arena, weight_bytes) != cudaSuccess) {
        std::fprintf(stderr, "DFlash2: cudaMalloc weight arena (%.1f MiB) failed\n",
                     weight_bytes / (1024.0 * 1024.0));
        return false;
    }
    d_weight_arena_.reset(arena, cudaFree);
    if (cudaMemcpy(arena, arena_host.data(), weight_bytes, cudaMemcpyHostToDevice) != cudaSuccess)
        return false;

    const uint8_t* wbase = static_cast<const uint8_t*>(arena);
    auto mk_bf16 = [&](size_t o) -> const __nv_bfloat16* {
        return reinterpret_cast<const __nv_bfloat16*>(wbase + o);
    };
    auto mk_w4 = [&](const W4Off& wo) -> QuantLinear {
        QuantLinear ql;
        ql.packed = reinterpret_cast<const uint32_t*>(wbase + wo.p_off);
        ql.scale  = reinterpret_cast<const uint16_t*>(wbase + wo.s_off);
        ql.N = wo.N;
        ql.K = wo.K;
        return ql;
    };

    fc_weight_ = mk_w4(o_fc);
    hidden_norm_ = mk_bf16(o_hnorm);
    norm_ = mk_bf16(o_norm);
    sel_hidden_proj_ = mk_bf16(o_selhp);

    layers_.resize(cfg_.num_layers);
    for (int l = 0; l < cfg_.num_layers; ++l) {
        auto& L = layers_[l];
        const auto& lo = loffs[l];
        L.input_layernorm = mk_bf16(lo.in_ln);
        L.post_attention_layernorm = mk_bf16(lo.post_ln);
        L.q_proj = mk_w4(lo.q);
        L.k_proj = mk_w4(lo.k);
        L.v_proj = mk_w4(lo.v);
        L.o_proj = mk_w4(lo.o);
        L.q_norm = mk_bf16(lo.qn);
        L.k_norm = mk_bf16(lo.kn);
        L.gate_proj = mk_w4(lo.gate);
        L.up_proj = mk_w4(lo.up);
        L.down_proj = mk_w4(lo.down);
        L.attn_conv_base = mk_bf16(lo.ac_base);
        L.attn_conv_proj = mk_w4(lo.ac_proj);
        L.mlp_conv_base = mk_bf16(lo.mc_base);
        L.mlp_conv_proj = mk_w4(lo.mc_proj);
    }

    if (!init_state()) return false;
    std::fprintf(stderr, "DFlash2: loaded %s (%.1f MiB shared GPU, %.1f MiB mapped host, %.1f MiB KV per worker, %d layers, %d proposal IDs)\n",
                 dir.c_str(), weight_bytes / (1024.0 * 1024.0), selector_bytes / (1024.0 * 1024.0),
                 ring_bytes() / (1024.0 * 1024.0),
                 cfg_.num_layers, proposal_vocab());
    return true;
}

bool DFlash2Drafter::init_worker(const DFlash2Drafter& source) {
    if (!source.loaded() || d_weight_arena_) return false;
    cfg_ = source.cfg_;
    shortlist_ = source.shortlist_;
    max_commit_chunk_ = source.max_commit_chunk_;
    d_weight_arena_ = source.d_weight_arena_;
    selector_host_ = source.selector_host_;
    fc_weight_ = source.fc_weight_;
    hidden_norm_ = source.hidden_norm_;
    norm_ = source.norm_;
    sel_hidden_proj_ = source.sel_hidden_proj_;
    sel_pred_cb_ = source.sel_pred_cb_;
    sel_succ_cb_ = source.sel_succ_cb_;
    layers_ = source.layers_;
    return init_state();
}

bool DFlash2Drafter::init_state() {
    const int H = cfg_.hidden_size;
    const int KV = cfg_.num_kv_heads * cfg_.head_dim;
    const int FF = cfg_.intermediate_size;
    // 3. Allocate KV rings
    size_t rb = ring_bytes();
    if (cudaMalloc(&d_kv_rings_, rb) != cudaSuccess) return false;
    cudaMemset(d_kv_rings_, 0, rb);

    // 4. Allocate scratch arena
    const int B = cfg_.block_size;
    const int D1 = B - 1;
    const int C = max_commit_chunk_;
    const int groups = H / cfg_.conv_group_size;

    size_t off = 0;
    auto align256 = [](size_t x) { return (x + 255) & ~size_t(255); };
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
    size_t o_topk = reg(static_cast<size_t>(D1) * TOPK_BLOCKS * TOPK_K * sizeof(unsigned));
    size_t o_tk_i = reg(static_cast<size_t>(D1) * TOPK_K * sizeof(int32_t));
    size_t o_tk_v = reg(static_cast<size_t>(D1) * TOPK_K * sizeof(float));
    size_t o_out = reg(static_cast<size_t>(D1) * sizeof(int32_t));
    size_t o_pos = reg(sizeof(int32_t));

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
    d_topk_scratch_ = reinterpret_cast<unsigned*>(base + o_topk);
    d_topk_ids_ = reinterpret_cast<int32_t*>(base + o_tk_i);
    d_topk_vals_ = reinterpret_cast<float*>(base + o_tk_v);
    d_out_ids_ = reinterpret_cast<int32_t*>(base + o_out);
    d_pos_ = reinterpret_cast<int32_t*>(base + o_pos);

    // Pre-fill d_tok_[0..7] with MASK_TOKEN_ID (index 0 overwritten per draft with anchor)
    std::vector<int32_t> init_toks(B, cfg_.mask_token_id);
    if (cudaMemcpy(d_tok_, init_toks.data(), B * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaHostAlloc(&h_draft_ids_, D1 * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess)
        return false;
    loaded_ = true;
    return true;
}

void DFlash2Drafter::reset(cudaStream_t s) {
    if (!loaded_) return;
    cudaMemsetAsync(d_kv_rings_, 0, ring_bytes(), s);
}

bool DFlash2Drafter::snapshot_rings(void* dst, cudaMemcpyKind kind, cudaStream_t s) const {
    return loaded_ && cudaMemcpyAsync(dst, d_kv_rings_, ring_bytes(), kind, s) == cudaSuccess;
}

bool DFlash2Drafter::restore_rings(const void* src, cudaMemcpyKind kind, cudaStream_t s) {
    return loaded_ && cudaMemcpyAsync(d_kv_rings_, src, ring_bytes(), kind, s) == cudaSuccess;
}

void DFlash2Drafter::commit_taps(const __nv_bfloat16* d_taps, int n, int pos_start, cudaStream_t s) {
    if (!loaded_ || n <= 0) return;
    const int H = cfg_.hidden_size;
    const int KV = cfg_.num_kv_heads * cfg_.head_dim;
    const int K_taps = num_taps() * H;
    const size_t layer_ring_elems = static_cast<size_t>(2) * cfg_.ring_cap * KV;
    const size_t kv_ring_elems = static_cast<size_t>(cfg_.ring_cap) * KV;

    int done = 0;
    while (done < n) {
        int chunk = std::min(n - done, max_commit_chunk_);
        const __nv_bfloat16* src = d_taps + static_cast<size_t>(done) * K_taps;
        launch_w4a16_linear(src, fc_weight_.packed, fc_weight_.scale, d_ctx_, chunk, H, K_taps, s);
        rmsnorm_std_bf16_kernel<<<chunk, 256, 0, s>>>(d_ctx_, hidden_norm_, d_ctx_norm_, chunk, H, cfg_.rms_eps);
        for (int l = 0; l < cfg_.num_layers; ++l) {
            const auto& L = layers_[l];
            launch_w4a16_linear(d_ctx_norm_, L.k_proj.packed, L.k_proj.scale, d_k_buf_, chunk, KV, H, s);
            launch_w4a16_linear(d_ctx_norm_, L.v_proj.packed, L.v_proj.scale, d_v_buf_, chunk, KV, H, s);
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

const int32_t* DFlash2Drafter::enqueue_draft(
    int32_t anchor_tok, int pos, const ModelWeights& target_w, __nv_bfloat16* d_shared_logits,
    int num_draft, cudaStream_t s, int32_t* d_verify_ids) {
    const int B = cfg_.block_size;
    const int D1 = B - 1;
    if (!loaded_ || num_draft < 1 || num_draft > D1 || !d_shared_logits || !d_verify_ids)
        return nullptr;
    const int H = cfg_.hidden_size;
    const int KV = cfg_.num_kv_heads * cfg_.head_dim;
    const int FF = cfg_.intermediate_size;
    const int groups = H / cfg_.conv_group_size;
    const int ld_dyn = 4 * groups;  // 512
    const size_t layer_ring_elems = static_cast<size_t>(2) * cfg_.ring_cap * KV;
    const size_t kv_ring_elems = static_cast<size_t>(cfg_.ring_cap) * KV;

    // Update dynamic inputs (anchor_tok and pos) before graph launch
    if (cudaMemcpyAsync(d_tok_, &anchor_tok, sizeof(int32_t), cudaMemcpyHostToDevice, s) != cudaSuccess ||
        cudaMemcpyAsync(d_pos_, &pos, sizeof(int32_t), cudaMemcpyHostToDevice, s) != cudaSuccess)
        return nullptr;

    if (!draft_graph_exec_[num_draft] || graph_logits_ptr_[num_draft] != d_shared_logits) {
        clear_draft_graph(num_draft);
        if (cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed) != cudaSuccess) return nullptr;

        const int B_eff = cfg_.is_causal ? (num_draft + 1) : B;
        launch_embed_lookup_w8(d_tok_, B_eff, target_w.embed_tokens.packed, target_w.embed_tokens.scale, d_x_, H, s);
        for (int l = 0; l < cfg_.num_layers; ++l) {
            const auto& L = layers_[l];
            __nv_bfloat16* kr = d_kv_rings_ + static_cast<size_t>(l) * layer_ring_elems;
            __nv_bfloat16* vr = kr + kv_ring_elems;

            rmsnorm_std_bf16_kernel<<<B_eff, 256, 0, s>>>(d_x_, L.input_layernorm, d_xn_, B_eff, H, cfg_.rms_eps);
            launch_w4a16_linear(d_xn_, L.attn_conv_proj.packed, L.attn_conv_proj.scale, d_dyn_, B_eff, ld_dyn, H, s);
            dyn_conv2_bf16_kernel<<<(B_eff * H + 255) / 256, 256, 0, s>>>(
                d_xn_, d_dyn_, ld_dyn, 0, L.attn_conv_base, 0, d_bh_, B_eff, H, cfg_.conv_group_size);

            launch_w4a16_linear(d_bh_, L.q_proj.packed, L.q_proj.scale, d_q_, B_eff, H, H, s);
            launch_w4a16_linear(d_bh_, L.k_proj.packed, L.k_proj.scale, d_k_buf_, B_eff, KV, H, s);
            launch_w4a16_linear(d_bh_, L.v_proj.packed, L.v_proj.scale, d_v_buf_, B_eff, KV, H, s);

            dim3 qk_grid(cfg_.num_heads + cfg_.num_kv_heads, B_eff);
            dflash2_qk_rope_ring_kernel<<<qk_grid, 64, 0, s>>>(
                d_q_, d_k_buf_, d_v_buf_, L.q_norm, L.k_norm, kr, vr,
                B_eff, 0, d_pos_, cfg_.num_heads, cfg_.num_kv_heads, cfg_.ring_cap,
                cfg_.rope_theta, cfg_.rms_eps);

            dim3 attn_grid(cfg_.num_heads, B_eff);
            dflash2_gqa_window_attn_kernel<<<attn_grid, 32 * DRAFT_WARPS, 0, s>>>(
                d_q_, kr, vr, d_ao_, B_eff, 0, d_pos_, cfg_.sliding_window, cfg_.ring_cap,
                cfg_.num_heads, cfg_.num_kv_heads, cfg_.is_causal);

            launch_w4a16_linear(d_ao_, L.o_proj.packed, L.o_proj.scale, d_tmp_, B_eff, H, H, s);
            dyn_conv2_bf16_kernel<<<(B_eff * H + 255) / 256, 256, 0, s>>>(
                d_tmp_, d_dyn_, ld_dyn, 2 * groups, L.attn_conv_base, 2 * H, d_bh_, B_eff, H, cfg_.conv_group_size);
            dflash2_add_bf16_kernel<<<(B_eff * H + 255) / 256, 256, 0, s>>>(d_x_, d_bh_, B_eff * H);

            rmsnorm_std_bf16_kernel<<<B_eff, 256, 0, s>>>(d_x_, L.post_attention_layernorm, d_xn_, B_eff, H, cfg_.rms_eps);
            launch_w4a16_linear(d_xn_, L.mlp_conv_proj.packed, L.mlp_conv_proj.scale, d_dyn_, B_eff, ld_dyn, H, s);
            dyn_conv2_bf16_kernel<<<(B_eff * H + 255) / 256, 256, 0, s>>>(
                d_xn_, d_dyn_, ld_dyn, 0, L.mlp_conv_base, 0, d_bh_, B_eff, H, cfg_.conv_group_size);

            launch_w4a16_linear(d_bh_, L.gate_proj.packed, L.gate_proj.scale, d_gate_, B_eff, FF, H, s);
            launch_w4a16_linear(d_bh_, L.up_proj.packed, L.up_proj.scale, d_up_, B_eff, FF, H, s);
            dflash2_swiglu_bf16_kernel<<<(B_eff * FF + 255) / 256, 256, 0, s>>>(d_gate_, d_up_, B_eff * FF);
            launch_w4a16_linear(d_gate_, L.down_proj.packed, L.down_proj.scale, d_tmp_, B_eff, H, FF, s);

            dyn_conv2_bf16_kernel<<<(B_eff * H + 255) / 256, 256, 0, s>>>(
                d_tmp_, d_dyn_, ld_dyn, 2 * groups, L.mlp_conv_base, 2 * H, d_bh_, B_eff, H, cfg_.conv_group_size);
            dflash2_add_bf16_kernel<<<(B_eff * H + 255) / 256, 256, 0, s>>>(d_x_, d_bh_, B_eff * H);
        }

        rmsnorm_std_bf16_kernel<<<num_draft, 256, 0, s>>>(d_x_ + H, norm_, d_xn_, num_draft, H, cfg_.rms_eps);
        // Only proposals use the prefix. The target still verifies every ID.
        // Both kernels must use the same packed row stride during capture.
        const int draft_vocab = std::min(proposal_vocab(), target_w.vocab_size);
        launch_w8a16_linear(d_xn_, target_w.lm_head.packed, target_w.lm_head.scale,
                            d_shared_logits, num_draft, draft_vocab, H, s);

        draft_top16(d_shared_logits, d_topk_scratch_, d_topk_ids_, d_topk_vals_,
                    num_draft, draft_vocab, s);

        launch_bf16_linear(d_xn_, sel_hidden_proj_, d_selh_, num_draft, cfg_.selector_rank, H, s);
        dflash2_candidate_path_kernel<<<1, 256, 0, s>>>(
            d_topk_ids_, d_topk_vals_, d_selh_, sel_pred_cb_, sel_succ_cb_,
            d_tok_, num_draft, cfg_.selector_top_k, cfg_.selector_rank, d_out_ids_);

        // Always leave capture, including when a kernel submission failed.
        const auto launches = cudaGetLastError();
        if (cudaStreamEndCapture(s, &draft_graph_[num_draft]) != cudaSuccess ||
            launches != cudaSuccess ||
            cudaGraphInstantiate(&draft_graph_exec_[num_draft], draft_graph_[num_draft],
                                 nullptr, nullptr, 0) != cudaSuccess) {
            clear_draft_graph(num_draft);
            return nullptr;
        }
        graph_logits_ptr_[num_draft] = d_shared_logits;
    }

    if (cudaGraphLaunch(draft_graph_exec_[num_draft], s) != cudaSuccess) {
        clear_draft_graph(num_draft);
        return nullptr;
    }
    const size_t bytes = num_draft * sizeof(int32_t);
    if (cudaMemcpyAsync(d_verify_ids, d_out_ids_, bytes, cudaMemcpyDeviceToDevice, s) != cudaSuccess ||
        cudaMemcpyAsync(h_draft_ids_, d_out_ids_, bytes, cudaMemcpyDeviceToHost, s) != cudaSuccess)
        return nullptr;
    return h_draft_ids_;
}

}  // namespace qwen4
