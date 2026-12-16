#include "vision.hpp"
#include "kernels.cuh"
#include "safetensors.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <unordered_map>

#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_FAILURE_STRINGS
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-but-set-variable"
#pragma GCC diagnostic ignored "-Wsign-compare"
#include "../third_party/stb_image.h"
#pragma GCC diagnostic pop

namespace inkling {

namespace {

// ============================================================================
// Base64 decode & image preprocessing
// ============================================================================

bool base64_decode(const char* src, size_t len, std::vector<uint8_t>& out) {
    static const int8_t T[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    };
    out.clear();
    out.reserve((len * 3) / 4 + 4);
    uint32_t val = 0;
    int valb = -8;
    for (size_t i = 0; i < len; ++i) {
        unsigned char c = static_cast<unsigned char>(src[i]);
        if (c == ' ' || c == '\n' || c == '\r' || c == '\t') continue;
        int8_t d = T[c];
        if (d == -2) break;  // '='
        if (d == -1) return false;
        val = (val << 6) | static_cast<uint32_t>(d);
        valb += 6;
        if (valb >= 0) {
            out.push_back(static_cast<uint8_t>((val >> valb) & 0xFF));
            valb -= 8;
        }
    }
    return !out.empty();
}

// ============================================================================
// CUDA Kernels for Inkling2 ViT
// ============================================================================

__global__ void vision_add_pos_cls_kernel(
    const __nv_bfloat16* __restrict__ patch_proj,     // [num_patches, 1024]
    const __nv_bfloat16* __restrict__ pos_embed,      // [1024, 1024]
    const __nv_bfloat16* __restrict__ class_embed,    // [1024]
    const __nv_bfloat16* __restrict__ cls_pos_embed,  // [1024]
    const int32_t* __restrict__ interp_idx,           // [num_patches, 4]
    const float* __restrict__ interp_wt,              // [num_patches, 4]
    __nv_bfloat16* __restrict__ out,                  // [num_patches + 1, 1024]
    int num_patches) {
    int seq_idx = blockIdx.x;  // 0 = CLS, 1..num_patches = patches
    int d = threadIdx.x;       // 0..255, each handles 4 dims
    constexpr int D = VisionConfig::HIDDEN;
    if (seq_idx == 0) {
        for (int i = d; i < D; i += blockDim.x) {
            float v = __bfloat162float(class_embed[i]) + __bfloat162float(cls_pos_embed[i]);
            out[i] = __float2bfloat16_rn(v);
        }
        return;
    }
    int p = seq_idx - 1;
    int i0 = interp_idx[p * 4 + 0];
    int i1 = interp_idx[p * 4 + 1];
    int i2 = interp_idx[p * 4 + 2];
    int i3 = interp_idx[p * 4 + 3];
    float w0 = interp_wt[p * 4 + 0];
    float w1 = interp_wt[p * 4 + 1];
    float w2 = interp_wt[p * 4 + 2];
    float w3 = interp_wt[p * 4 + 3];

    const __nv_bfloat16* pp = patch_proj + static_cast<size_t>(p) * D;
    __nv_bfloat16* dst = out + static_cast<size_t>(seq_idx) * D;
    for (int i = d; i < D; i += blockDim.x) {
        float pos = w0 * __bfloat162float(pos_embed[static_cast<size_t>(i0) * D + i])
                  + w1 * __bfloat162float(pos_embed[static_cast<size_t>(i1) * D + i])
                  + w2 * __bfloat162float(pos_embed[static_cast<size_t>(i2) * D + i])
                  + w3 * __bfloat162float(pos_embed[static_cast<size_t>(i3) * D + i]);
        float val = __bfloat162float(pp[i]) + __bfloat162float(__float2bfloat16_rn(pos));
        dst[i] = __float2bfloat16_rn(val);
    }
}

__global__ void vision_layernorm_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ out,
    int seq_len, int D, float eps) {
    int row = blockIdx.x;
    if (row >= seq_len) return;
    const __nv_bfloat16* xr = x + static_cast<size_t>(row) * D;
    __nv_bfloat16* yr = out + static_cast<size_t>(row) * D;

    float sum = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        sum += __bfloat162float(xr[i]);
    }
    // Block reduce sum
    __shared__ float sm[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xFFFFFFFFu, sum, off);
    if (lane == 0) sm[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        sum = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xFFFFFFFFu, sum, off);
        if (lane == 0) sm[0] = sum / static_cast<float>(D);
    }
    __syncthreads();
    float mean = sm[0];
    __syncthreads();  // Finish all mean reads before warp 0 reuses sm[0] for variance.

    float vsum = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float diff = __bfloat162float(xr[i]) - mean;
        vsum += diff * diff;
    }
    for (int off = 16; off > 0; off >>= 1) vsum += __shfl_down_sync(0xFFFFFFFFu, vsum, off);
    if (lane == 0) sm[warp] = vsum;
    __syncthreads();
    if (warp == 0) {
        vsum = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) vsum += __shfl_down_sync(0xFFFFFFFFu, vsum, off);
        if (lane == 0) sm[0] = rsqrtf(vsum / static_cast<float>(D) + eps);
    }
    __syncthreads();
    float inv_std = sm[0];

    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float norm = (__bfloat162float(xr[i]) - mean) * inv_std;
        float val = norm * __bfloat162float(w[i]) + __bfloat162float(b[i]);
        yr[i] = __float2bfloat16_rn(val);
    }
}

__global__ void vision_add_bias_bf16_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ bias,
    int rows, int D) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(rows) * D;
    if (idx >= total) return;
    int col = static_cast<int>(idx % D);
    x[idx] = __float2bfloat16_rn(__bfloat162float(x[idx]) + __bfloat162float(bias[col]));
}

__global__ void vision_add_bias_rope_kernel(
    __nv_bfloat16* __restrict__ q,        // [S, 1024]
    __nv_bfloat16* __restrict__ k,        // [S, 1024]
    const __nv_bfloat16* __restrict__ qb, // [1024]
    const __nv_bfloat16* __restrict__ kb, // [1024]
    const float* __restrict__ cos_tab,    // [S, 64]
    const float* __restrict__ sin_tab,    // [S, 64]
    int S) {
    // Each thread handles 1 pair (2*j, 2*j+1) for 1 head & 1 token
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int pairs_per_row = VisionConfig::HIDDEN / 2;  // 512
    int total_pairs = S * pairs_per_row;
    if (idx >= total_pairs) return;

    int s = idx / pairs_per_row;
    int p = idx % pairs_per_row;        // 0..511
    int d0 = p * 2;
    int d1 = d0 + 1;
    int hd0 = d0 & (VisionConfig::HEAD_DIM - 1);  // 0..62 even

    float c0 = cos_tab[s * VisionConfig::HEAD_DIM + hd0];
    float s0 = sin_tab[s * VisionConfig::HEAD_DIM + hd0];
    float c1 = cos_tab[s * VisionConfig::HEAD_DIM + hd0 + 1];
    float s1 = sin_tab[s * VisionConfig::HEAD_DIM + hd0 + 1];

    size_t base = static_cast<size_t>(s) * VisionConfig::HIDDEN;
    float q0 = __bfloat162float(q[base + d0]) + __bfloat162float(qb[d0]);
    float q1 = __bfloat162float(q[base + d1]) + __bfloat162float(qb[d1]);
    q[base + d0] = __float2bfloat16_rn(q0 * c0 - q1 * s0);
    q[base + d1] = __float2bfloat16_rn(q1 * c1 + q0 * s1);

    float k0 = __bfloat162float(k[base + d0]) + __bfloat162float(kb[d0]);
    float k1 = __bfloat162float(k[base + d1]) + __bfloat162float(kb[d1]);
    k[base + d0] = __float2bfloat16_rn(k0 * c0 - k1 * s0);
    k[base + d1] = __float2bfloat16_rn(k1 * c1 + k0 * s1);
}

__device__ __forceinline__ void vision_mma_m16n8k16_bf16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Fused SM86 BF16 Tensor Core FlashAttention for Inkling ViT (HEAD_DIM=64, bidirectional):
// BM=64 queries x BN=32 keys, 4 warps (128 threads, 16 queries/warp), online softmax in registers.
__global__ void __launch_bounds__(128, 4) vision_bidir_attn_kernel(
    const __nv_bfloat16* __restrict__ Q,  // [S, 16, 64]
    const __nv_bfloat16* __restrict__ K,  // [S, 16, 64]
    const __nv_bfloat16* __restrict__ V,  // [S, 16, 64]
    __nv_bfloat16* __restrict__ O,        // [S, 16, 64]
    int S) {
    constexpr int D = VisionConfig::HIDDEN;
    constexpr int HD = VisionConfig::HEAD_DIM;  // 64
    constexpr float SCALE = 0.125f;             // 1 / sqrt(64)

    const int q0 = blockIdx.x * 64;
    const int head = blockIdx.y;
    if (q0 >= S || head >= VisionConfig::NUM_HEADS) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tp = lane & 3;
    const int m0 = warp * 16;

    alignas(16) __shared__ __nv_bfloat16 s_Q[64][72];
    alignas(16) __shared__ __nv_bfloat16 s_K[32][72];
    alignas(16) __shared__ __nv_bfloat16 s_VT[64][40];

    // Load Q tile [64, 64] once (512 uint4s -> 4 per thread)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int idx = tid + i * 128;
        int r = idx >> 3;         // 0..63
        int d8 = (idx & 7) * 8;   // 0..56 step 8
        int qr = q0 + r;
        uint4 v = (qr < S)
            ? *reinterpret_cast<const uint4*>(Q + static_cast<size_t>(qr) * D + head * HD + d8)
            : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&s_Q[r][d8]) = v;
    }
    __syncthreads();

    float o_acc[8][4] = {};
    float m_row0 = -INFINITY, m_row1 = -INFINITY;
    float l_row0 = 0.0f, l_row1 = 0.0f;

    for (int k0 = 0; k0 < S; k0 += 32) {
        // Load K [32, 64] and transposed V [64, 32] (256 uint4s -> 2 per thread)
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            int idx = tid + i * 128;
            int r = idx >> 3;        // 0..31
            int d8 = (idx & 7) * 8;  // 0..56 step 8
            int kr = k0 + r;
            uint4 kv = (kr < S)
                ? *reinterpret_cast<const uint4*>(K + static_cast<size_t>(kr) * D + head * HD + d8)
                : make_uint4(0u, 0u, 0u, 0u);
            uint4 vv = (kr < S)
                ? *reinterpret_cast<const uint4*>(V + static_cast<size_t>(kr) * D + head * HD + d8)
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&s_K[r][d8]) = kv;
            const __nv_bfloat16* vb = reinterpret_cast<const __nv_bfloat16*>(&vv);
#pragma unroll
            for (int j = 0; j < 8; ++j) s_VT[d8 + j][r] = vb[j];
        }
        __syncthreads();

        // 1. S = Q @ K^T [16, 32] per warp (D=64 -> 4 K-steps of 16)
        float sc[4][4] = {};
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            int d0 = kt * 16;
            uint32_t qa[4];
            qa[0] = *reinterpret_cast<const uint32_t*>(&s_Q[m0 + gid][d0 + tp * 2]);
            qa[1] = *reinterpret_cast<const uint32_t*>(&s_Q[m0 + gid + 8][d0 + tp * 2]);
            qa[2] = *reinterpret_cast<const uint32_t*>(&s_Q[m0 + gid][d0 + 8 + tp * 2]);
            qa[3] = *reinterpret_cast<const uint32_t*>(&s_Q[m0 + gid + 8][d0 + 8 + tp * 2]);
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                uint32_t kb[2];
                kb[0] = *reinterpret_cast<const uint32_t*>(&s_K[nt * 8 + gid][d0 + tp * 2]);
                kb[1] = *reinterpret_cast<const uint32_t*>(&s_K[nt * 8 + gid][d0 + 8 + tp * 2]);
                vision_mma_m16n8k16_bf16_f32(sc[nt][0], sc[nt][1], sc[nt][2], sc[nt][3],
                                             qa[0], qa[1], qa[2], qa[3], kb[0], kb[1]);
            }
        }

        // 2. Online softmax in registers across 4-lane group (tp = 0..3)
        float rm0 = -INFINITY, rm1 = -INFINITY;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int c0 = k0 + nt * 8 + tp * 2;
            int c1 = c0 + 1;
            sc[nt][0] = (c0 < S) ? (sc[nt][0] * SCALE) : -INFINITY;
            sc[nt][1] = (c1 < S) ? (sc[nt][1] * SCALE) : -INFINITY;
            sc[nt][2] = (c0 < S) ? (sc[nt][2] * SCALE) : -INFINITY;
            sc[nt][3] = (c1 < S) ? (sc[nt][3] * SCALE) : -INFINITY;
            rm0 = fmaxf(rm0, fmaxf(sc[nt][0], sc[nt][1]));
            rm1 = fmaxf(rm1, fmaxf(sc[nt][2], sc[nt][3]));
        }
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 1));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 2));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 1));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 2));

        float m_new0 = fmaxf(m_row0, rm0);
        float m_new1 = fmaxf(m_row1, rm1);
        float alpha0 = (m_row0 == -INFINITY) ? 0.0f : expf(m_row0 - m_new0);
        float alpha1 = (m_row1 == -INFINITY) ? 0.0f : expf(m_row1 - m_new1);
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            o_acc[nt][0] *= alpha0;
            o_acc[nt][1] *= alpha0;
            o_acc[nt][2] *= alpha1;
            o_acc[nt][3] *= alpha1;
        }

        float rs0 = 0.0f, rs1 = 0.0f;
        uint32_t p_lo[4], p_hi[4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int c0 = k0 + nt * 8 + tp * 2;
            int c1 = c0 + 1;
            float p00 = (c0 < S) ? expf(sc[nt][0] - m_new0) : 0.0f;
            float p01 = (c1 < S) ? expf(sc[nt][1] - m_new0) : 0.0f;
            float p10 = (c0 < S) ? expf(sc[nt][2] - m_new1) : 0.0f;
            float p11 = (c1 < S) ? expf(sc[nt][3] - m_new1) : 0.0f;
            rs0 += p00 + p01;
            rs1 += p10 + p11;
            __nv_bfloat162 b0 = __floats2bfloat162_rn(p00, p01);
            __nv_bfloat162 b1 = __floats2bfloat162_rn(p10, p11);
            uint32_t u0 = *reinterpret_cast<const uint32_t*>(&b0);
            uint32_t u1 = *reinterpret_cast<const uint32_t*>(&b1);
            if (nt == 0) { p_lo[0] = u0; p_lo[1] = u1; }
            else if (nt == 1) { p_lo[2] = u0; p_lo[3] = u1; }
            else if (nt == 2) { p_hi[0] = u0; p_hi[1] = u1; }
            else { p_hi[2] = u0; p_hi[3] = u1; }
        }
        rs0 += __shfl_xor_sync(0xFFFFFFFFu, rs0, 1);
        rs0 += __shfl_xor_sync(0xFFFFFFFFu, rs0, 2);
        rs1 += __shfl_xor_sync(0xFFFFFFFFu, rs1, 1);
        rs1 += __shfl_xor_sync(0xFFFFFFFFu, rs1, 2);
        l_row0 = l_row0 * alpha0 + rs0;
        l_row1 = l_row1 * alpha1 + rs1;
        m_row0 = m_new0;
        m_row1 = m_new1;

        // 3. O += P @ V (D=64 -> 8 N-tiles, BN=32 -> 2 K-steps of 16)
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int dr = nt * 8 + gid;
            uint32_t vb0 = *reinterpret_cast<const uint32_t*>(&s_VT[dr][tp * 2]);
            uint32_t vb1 = *reinterpret_cast<const uint32_t*>(&s_VT[dr][8 + tp * 2]);
            vision_mma_m16n8k16_bf16_f32(o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3],
                                         p_lo[0], p_lo[1], p_lo[2], p_lo[3], vb0, vb1);
            uint32_t vb2 = *reinterpret_cast<const uint32_t*>(&s_VT[dr][16 + tp * 2]);
            uint32_t vb3 = *reinterpret_cast<const uint32_t*>(&s_VT[dr][24 + tp * 2]);
            vision_mma_m16n8k16_bf16_f32(o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3],
                                         p_hi[0], p_hi[1], p_hi[2], p_hi[3], vb2, vb3);
        }
        __syncthreads();
    }

    const float inv_l0 = (l_row0 > 0.0f) ? (1.0f / l_row0) : 0.0f;
    const float inv_l1 = (l_row1 > 0.0f) ? (1.0f / l_row1) : 0.0f;
    const int r0 = q0 + m0 + gid;
    const int r1 = r0 + 8;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        int d0 = nt * 8 + tp * 2;
        if (r0 < S) {
            __nv_bfloat162 p0 = __floats2bfloat162_rn(o_acc[nt][0] * inv_l0, o_acc[nt][1] * inv_l0);
            *reinterpret_cast<uint32_t*>(O + static_cast<size_t>(r0) * D + head * HD + d0) =
                *reinterpret_cast<const uint32_t*>(&p0);
        }
        if (r1 < S) {
            __nv_bfloat162 p1 = __floats2bfloat162_rn(o_acc[nt][2] * inv_l1, o_acc[nt][3] * inv_l1);
            *reinterpret_cast<uint32_t*>(O + static_cast<size_t>(r1) * D + head * HD + d0) =
                *reinterpret_cast<const uint32_t*>(&p1);
        }
    }
}

__global__ void vision_bias_layerscale_res_kernel(
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ gamma,
    int rows, int D) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(rows) * D;
    if (idx >= total) return;
    int col = static_cast<int>(idx % D);
    float v = __bfloat162float(x[idx]) + __bfloat162float(bias[col]);
    v = __bfloat162float(__float2bfloat16_rn(v)) * __bfloat162float(gamma[col]);
    residual[idx] = __float2bfloat16_rn(__bfloat162float(residual[idx]) + v);
}

__global__ void vision_gelu_bias_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ bias,  // nullable (null for merger proj_in)
    int rows, int D) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(rows) * D;
    if (idx >= total) return;
    float v = __bfloat162float(x[idx]);
    if (bias) {
        v += __bfloat162float(bias[idx % D]);
    }
    // Exact GELU: 0.5 * x * (1 + erf(x / sqrt(2)))
    float g = 0.5f * v * (1.0f + erff(v * 0.7071067811865475244f));
    x[idx] = __float2bfloat16_rn(g);
}

}  // namespace

// ============================================================================
// Image decoding & preprocessing
// ============================================================================

bool decode_and_preprocess_image_bytes(const uint8_t* data, size_t len,
                                       PreprocessedImage& out, std::string& err) {
    int w = 0, h = 0, comp = 0;
    unsigned char* raw = stbi_load_from_memory(data, static_cast<int>(len), &w, &h, &comp, 0);
    if (!raw || w <= 0 || h <= 0) {
        if (raw) stbi_image_free(raw);
        err = "failed to decode image bytes (supported: PNG, JPEG, BMP, GIF, TGA)";
        return false;
    }

    // Convert to RGB [h, w, 3] with exact Inkling2 8x8 checkerboard alpha compositing
    std::vector<uint8_t> rgb(static_cast<size_t>(h) * w * 3);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            size_t dst = (static_cast<size_t>(y) * w + x) * 3;
            size_t src = (static_cast<size_t>(y) * w + x) * comp;
            if (comp == 3) {
                rgb[dst + 0] = raw[src + 0];
                rgb[dst + 1] = raw[src + 1];
                rgb[dst + 2] = raw[src + 2];
            } else if (comp == 1) {
                rgb[dst + 0] = rgb[dst + 1] = rgb[dst + 2] = raw[src];
            } else {
                int r = raw[src + 0];
                int g = (comp == 4) ? raw[src + 1] : raw[src + 0];
                int b = (comp == 4) ? raw[src + 2] : raw[src + 0];
                int a = (comp == 4) ? raw[src + 3] : raw[src + 1];
                int bg = (((y / 8) + (x / 8)) % 2 == 0) ? 204 : 153;
                rgb[dst + 0] = static_cast<uint8_t>((r * a + bg * (255 - a) + 127) / 255);
                rgb[dst + 1] = static_cast<uint8_t>((g * a + bg * (255 - a) + 127) / 255);
                rgb[dst + 2] = static_cast<uint8_t>((b * a + bg * (255 - a) + 127) / 255);
            }
        }
    }
    stbi_image_free(raw);

    constexpr int TILE = VisionConfig::TILE_SIZE;    // 40
    constexpr int PATCH = VisionConfig::PATCH_SIZE;  // 20
    constexpr int MERGE = VisionConfig::MERGE_SIZE;  // 2
    int rows = (h + TILE - 1) / TILE;
    int cols = (w + TILE - 1) / TILE;
    int num_tokens = rows * cols;
    int num_patches = num_tokens * (MERGE * MERGE);

    out.rows = rows;
    out.cols = cols;
    out.patches_bf16.resize(static_cast<size_t>(num_patches) * VisionConfig::PATCH_DIM);

    constexpr float SCALE = 2.0f / 255.0f;
    const __nv_bfloat16 pad_val = __float2bfloat16_rn(-1.0f * SCALE - 1.0f);

    for (int br = 0; br < rows; ++br) {
        for (int bc = 0; bc < cols; ++bc) {
            for (int ir = 0; ir < MERGE; ++ir) {
                for (int ic = 0; ic < MERGE; ++ic) {
                    int patch_idx = (br * cols + bc) * 4 + (ir * 2 + ic);
                    __nv_bfloat16* dst = out.patches_bf16.data()
                                       + static_cast<size_t>(patch_idx) * VisionConfig::PATCH_DIM;
                    for (int py = 0; py < PATCH; ++py) {
                        int y = br * TILE + ir * PATCH + py;
                        for (int px = 0; px < PATCH; ++px) {
                            int x = bc * TILE + ic * PATCH + px;
                            int off = (py * PATCH + px) * 3;
                            if (y < h && x < w) {
                                size_t s = (static_cast<size_t>(y) * w + x) * 3;
                                dst[off + 0] = __float2bfloat16_rn(rgb[s + 0] * SCALE - 1.0f);
                                dst[off + 1] = __float2bfloat16_rn(rgb[s + 1] * SCALE - 1.0f);
                                dst[off + 2] = __float2bfloat16_rn(rgb[s + 2] * SCALE - 1.0f);
                            } else {
                                dst[off + 0] = pad_val;
                                dst[off + 1] = pad_val;
                                dst[off + 2] = pad_val;
                            }
                        }
                    }
                }
            }
        }
    }

    // Precompute bilinear interpolation taps/weights into 32x32 pos_embed
    int H_p = rows * MERGE;
    int W_p = cols * MERGE;
    constexpr int SIDE = VisionConfig::POSEMB_GRID;
    out.interp_indices.resize(static_cast<size_t>(num_patches) * 4);
    out.interp_weights.resize(static_cast<size_t>(num_patches) * 4);

    // Precompute axial 2D RoPE cos/sin [num_patches + 1, 64]
    int S = num_patches + 1;
    out.rope_cos.assign(static_cast<size_t>(S) * VisionConfig::HEAD_DIM, 1.0f);
    out.rope_sin.assign(static_cast<size_t>(S) * VisionConfig::HEAD_DIM, 0.0f);

    float inv_freq[16];
    for (int k = 0; k < 16; ++k) {
        inv_freq[k] = 1.0f / std::pow(VisionConfig::ROPE_THETA, (2.0f * k) / 32.0f);
    }

    for (int br = 0; br < rows; ++br) {
        for (int bc = 0; bc < cols; ++bc) {
            for (int ir = 0; ir < MERGE; ++ir) {
                for (int ic = 0; ic < MERGE; ++ic) {
                    int p = (br * cols + bc) * 4 + (ir * 2 + ic);
                    int r = br * MERGE + ir;
                    int c = bc * MERGE + ic;

                    float hr = (r + 0.5f) * static_cast<float>(SIDE) / static_cast<float>(H_p) - 0.5f;
                    int hf = static_cast<int>(std::floor(hr));
                    float h_frac = hr - static_cast<float>(hf);
                    int ht0 = std::clamp(hf, 0, SIDE - 1);
                    int ht1 = std::clamp(hf + 1, 0, SIDE - 1);
                    float hw0 = std::max(0.0f, 1.0f - std::fabs(h_frac));
                    float hw1 = std::max(0.0f, 1.0f - std::fabs(h_frac - 1.0f));

                    float wr = (c + 0.5f) * static_cast<float>(SIDE) / static_cast<float>(W_p) - 0.5f;
                    int wf = static_cast<int>(std::floor(wr));
                    float w_frac = wr - static_cast<float>(wf);
                    int wt0 = std::clamp(wf, 0, SIDE - 1);
                    int wt1 = std::clamp(wf + 1, 0, SIDE - 1);
                    float ww0 = std::max(0.0f, 1.0f - std::fabs(w_frac));
                    float ww1 = std::max(0.0f, 1.0f - std::fabs(w_frac - 1.0f));

                    out.interp_indices[p * 4 + 0] = ht0 * SIDE + wt0;
                    out.interp_indices[p * 4 + 1] = ht0 * SIDE + wt1;
                    out.interp_indices[p * 4 + 2] = ht1 * SIDE + wt0;
                    out.interp_indices[p * 4 + 3] = ht1 * SIDE + wt1;
                    out.interp_weights[p * 4 + 0] = hw0 * ww0;
                    out.interp_weights[p * 4 + 1] = hw0 * ww1;
                    out.interp_weights[p * 4 + 2] = hw1 * ww0;
                    out.interp_weights[p * 4 + 3] = hw1 * ww1;

                    // RoPE: 1-indexed (r+1, c+1), concat([freq_w, freq_h]).repeat_interleave(2)
                    float* c_row = out.rope_cos.data() + static_cast<size_t>(p + 1) * VisionConfig::HEAD_DIM;
                    float* s_row = out.rope_sin.data() + static_cast<size_t>(p + 1) * VisionConfig::HEAD_DIM;
                    float pos_w = static_cast<float>(c + 1);
                    float pos_h = static_cast<float>(r + 1);
                    for (int k = 0; k < 16; ++k) {
                        float tw = pos_w * inv_freq[k];
                        float cw = std::cos(tw), sw = std::sin(tw);
                        c_row[2 * k] = c_row[2 * k + 1] = cw;
                        s_row[2 * k] = s_row[2 * k + 1] = sw;

                        float th = pos_h * inv_freq[k];
                        float ch = std::cos(th), sh = std::sin(th);
                        c_row[32 + 2 * k] = c_row[32 + 2 * k + 1] = ch;
                        s_row[32 + 2 * k] = s_row[32 + 2 * k + 1] = sh;
                    }
                }
            }
        }
    }
    return true;
}

bool decode_and_preprocess_image_url(const std::string& url,
                                     PreprocessedImage& out, std::string& err) {
    if (url.rfind("data:", 0) == 0) {
        auto comma = url.find(',');
        if (comma == std::string::npos) {
            err = "malformed data: URL (missing comma)";
            return false;
        }
        std::vector<uint8_t> bytes;
        if (!base64_decode(url.data() + comma + 1, url.size() - comma - 1, bytes)) {
            err = "invalid base64 in data: image URL";
            return false;
        }
        return decode_and_preprocess_image_bytes(bytes.data(), bytes.size(), out, err);
    }
    std::string path = url;
    if (path.rfind("file://", 0) == 0) path = path.substr(7);
    if (!path.empty() && path[0] == '/') {
        std::ifstream f(path, std::ios::binary);
        if (!f) {
            err = "failed to open local image file: " + path;
            return false;
        }
        std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(f)),
                                    std::istreambuf_iterator<char>());
        return decode_and_preprocess_image_bytes(bytes.data(), bytes.size(), out, err);
    }
    err = "unsupported image URL scheme (expected data:image/...;base64,... or local path)";
    return false;
}

// ============================================================================
// VisionEncoder pack / load / encode
// ============================================================================

namespace {

static constexpr char VBIN_MAGIC[8] = {'I','N','K','V','0','0','0','1'};

std::vector<std::string> vision_tensor_names() {
    std::vector<std::string> names = {
        "model.visual.backbone.embeddings.patch_embedding.weight",
        "model.visual.backbone.embeddings.position_embedding",
        "model.visual.backbone.embeddings.class_embedding",
        "model.visual.backbone.embeddings.cls_position_embedding",
        "model.visual.backbone.ln_pre.weight",
        "model.visual.backbone.ln_pre.bias",
        "model.visual.proj_in.weight",
        "model.visual.proj_out.weight",
    };
    for (int l = 0; l < VisionConfig::NUM_LAYERS; ++l) {
        std::string p = "model.visual.backbone.layers." + std::to_string(l) + ".";
        names.push_back(p + "ln_1.weight");
        names.push_back(p + "ln_1.bias");
        names.push_back(p + "self_attn.q_proj.weight");
        names.push_back(p + "self_attn.q_proj.bias");
        names.push_back(p + "self_attn.k_proj.weight");
        names.push_back(p + "self_attn.k_proj.bias");
        names.push_back(p + "self_attn.v_proj.weight");
        names.push_back(p + "self_attn.v_proj.bias");
        names.push_back(p + "self_attn.out_proj.weight");
        names.push_back(p + "self_attn.out_proj.bias");
        names.push_back(p + "ls_1.gamma");
        names.push_back(p + "ln_2.weight");
        names.push_back(p + "ln_2.bias");
        names.push_back(p + "mlp.c_fc.weight");
        names.push_back(p + "mlp.c_fc.bias");
        names.push_back(p + "mlp.c_proj.weight");
        names.push_back(p + "mlp.c_proj.bias");
        names.push_back(p + "ls_2.gamma");
    }
    return names;
}

inline uint64_t align64(uint64_t x) { return (x + 63ull) & ~63ull; }

}  // namespace

VisionEncoder::~VisionEncoder() { free_all(); }

void VisionEncoder::free_all() {
    if (d_pool_) { cudaFree(d_pool_); d_pool_ = nullptr; }
    pool_bytes_ = 0;
}

bool VisionEncoder::pack_from_hf(const std::string& hf_dir, const std::string& out_vbin) {
    SafetensorsLoader repo;
    if (!repo.open_model_dir(hf_dir, /*skip_visual=*/false)) {
        std::fprintf(stderr, "[vision] failed to open HF safetensors dir: %s\n", hf_dir.c_str());
        return false;
    }

    auto names = vision_tensor_names();
    struct Entry {
        std::string name;
        uint64_t offset;
        uint64_t bytes;
        const TensorMeta* ti;
    };
    std::vector<Entry> entries;
    entries.reserve(names.size());
    uint64_t cur = 0;
    for (const auto& name : names) {
        const TensorMeta* ti = repo.find(name);
        if (!ti) {
            std::fprintf(stderr, "[vision] missing tensor: %s\n", name.c_str());
            return false;
        }
        cur = align64(cur);
        entries.push_back({name, cur, ti->byte_size, ti});
        cur += ti->byte_size;
    }
    uint64_t total_payload = align64(cur);

    std::ofstream out(out_vbin, std::ios::binary | std::ios::trunc);
    if (!out) {
        std::fprintf(stderr, "[vision] failed to create %s\n", out_vbin.c_str());
        return false;
    }
    out.write(VBIN_MAGIC, 8);
    uint32_t count = static_cast<uint32_t>(entries.size());
    out.write(reinterpret_cast<const char*>(&count), 4);
    out.write(reinterpret_cast<const char*>(&total_payload), 8);
    for (const auto& e : entries) {
        uint32_t nlen = static_cast<uint32_t>(e.name.size());
        out.write(reinterpret_cast<const char*>(&nlen), 4);
        out.write(e.name.data(), nlen);
        out.write(reinterpret_cast<const char*>(&e.offset), 8);
        out.write(reinterpret_cast<const char*>(&e.bytes), 8);
    }
    uint64_t hdr_end = static_cast<uint64_t>(out.tellp());
    uint64_t data_start = align64(hdr_end);
    if (data_start > hdr_end) {
        std::vector<char> pad(data_start - hdr_end, 0);
        out.write(pad.data(), pad.size());
    }

    std::vector<uint8_t> buf;
    uint64_t written = 0;
    for (const auto& e : entries) {
        if (e.offset > written) {
            std::vector<char> pad(e.offset - written, 0);
            out.write(pad.data(), pad.size());
            written = e.offset;
        }
        buf.resize(e.bytes);
        if (!repo.read_tensor_bytes(*e.ti, buf.data())) {
            std::fprintf(stderr, "[vision] failed reading tensor %s\n", e.name.c_str());
            return false;
        }
        out.write(reinterpret_cast<const char*>(buf.data()), e.bytes);
        written += e.bytes;
    }
    if (total_payload > written) {
        std::vector<char> pad(total_payload - written, 0);
        out.write(pad.data(), pad.size());
    }
    out.close();
    std::fprintf(stderr, "[vision] packed %u tensors (%.2f MB) -> %s\n",
                 count, total_payload / 1e6, out_vbin.c_str());
    return true;
}

bool VisionEncoder::load_vbin(const std::string& vbin_path) {
    free_all();
    int fd = ::open(vbin_path.c_str(), O_RDONLY);
    if (fd < 0) return false;
#ifdef POSIX_FADV_SEQUENTIAL
    ::posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
#endif
    FILE* f = ::fdopen(fd, "rb");
    if (!f) { ::close(fd); return false; }

    char magic[8];
    uint32_t count = 0;
    uint64_t total_payload = 0;
    if (std::fread(magic, 1, 8, f) != 8 || std::memcmp(magic, VBIN_MAGIC, 8) != 0 ||
        std::fread(&count, 4, 1, f) != 1 || std::fread(&total_payload, 8, 1, f) != 1) {
        std::fclose(f);
        return false;
    }
    std::unordered_map<std::string, uint64_t> offsets;
    offsets.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t nlen = 0;
        if (std::fread(&nlen, 4, 1, f) != 1 || nlen > 256) { std::fclose(f); return false; }
        std::string name(nlen, '\0');
        uint64_t off = 0, bytes = 0;
        if (std::fread(name.data(), 1, nlen, f) != nlen ||
            std::fread(&off, 8, 1, f) != 1 || std::fread(&bytes, 8, 1, f) != 1) {
            std::fclose(f);
            return false;
        }
        offsets[std::move(name)] = off;
    }
    uint64_t hdr_end = static_cast<uint64_t>(std::ftell(f));
    uint64_t data_start = align64(hdr_end);
    std::fseek(f, static_cast<long>(data_start), SEEK_SET);

    if (cudaMalloc(&d_pool_, total_payload) != cudaSuccess) {
        std::fclose(f);
        return false;
    }
    pool_bytes_ = total_payload;

    constexpr size_t CHUNK = 32ull * 1024 * 1024;
    void* h_pin = nullptr;
    if (cudaHostAlloc(&h_pin, CHUNK, cudaHostAllocDefault) != cudaSuccess) {
        std::fclose(f);
        free_all();
        return false;
    }
    uint64_t done = 0;
    while (done < total_payload) {
        size_t n = static_cast<size_t>(std::min<uint64_t>(CHUNK, total_payload - done));
        if (std::fread(h_pin, 1, n, f) != n) {
            cudaFreeHost(h_pin);
            std::fclose(f);
            free_all();
            return false;
        }
        cudaMemcpy(static_cast<uint8_t*>(d_pool_) + done, h_pin, n, cudaMemcpyHostToDevice);
        done += n;
    }
    cudaFreeHost(h_pin);
    std::fclose(f);

    auto ptr = [&](const std::string& name) -> const __nv_bfloat16* {
        auto it = offsets.find(name);
        if (it == offsets.end()) return nullptr;
        return reinterpret_cast<const __nv_bfloat16*>(
            static_cast<const uint8_t*>(d_pool_) + it->second);
    };

    patch_embed_w_ = ptr("model.visual.backbone.embeddings.patch_embedding.weight");
    pos_embed_w_   = ptr("model.visual.backbone.embeddings.position_embedding");
    class_embed_   = ptr("model.visual.backbone.embeddings.class_embedding");
    cls_pos_embed_ = ptr("model.visual.backbone.embeddings.cls_position_embedding");
    ln_pre_w_      = ptr("model.visual.backbone.ln_pre.weight");
    ln_pre_b_      = ptr("model.visual.backbone.ln_pre.bias");
    proj_in_w_     = ptr("model.visual.proj_in.weight");
    proj_out_w_    = ptr("model.visual.proj_out.weight");
    if (!patch_embed_w_ || !pos_embed_w_ || !class_embed_ || !cls_pos_embed_ ||
        !ln_pre_w_ || !ln_pre_b_ || !proj_in_w_ || !proj_out_w_) {
        free_all();
        return false;
    }
    for (int l = 0; l < VisionConfig::NUM_LAYERS; ++l) {
        std::string p = "model.visual.backbone.layers." + std::to_string(l) + ".";
        auto& lw = layers_[l];
        lw.ln_1_w = ptr(p + "ln_1.weight");
        lw.ln_1_b = ptr(p + "ln_1.bias");
        lw.q_w    = ptr(p + "self_attn.q_proj.weight");
        lw.q_b    = ptr(p + "self_attn.q_proj.bias");
        lw.k_w    = ptr(p + "self_attn.k_proj.weight");
        lw.k_b    = ptr(p + "self_attn.k_proj.bias");
        lw.v_w    = ptr(p + "self_attn.v_proj.weight");
        lw.v_b    = ptr(p + "self_attn.v_proj.bias");
        lw.o_w    = ptr(p + "self_attn.out_proj.weight");
        lw.o_b    = ptr(p + "self_attn.out_proj.bias");
        lw.ls_1   = ptr(p + "ls_1.gamma");
        lw.ln_2_w = ptr(p + "ln_2.weight");
        lw.ln_2_b = ptr(p + "ln_2.bias");
        lw.fc1_w  = ptr(p + "mlp.c_fc.weight");
        lw.fc1_b  = ptr(p + "mlp.c_fc.bias");
        lw.fc2_w  = ptr(p + "mlp.c_proj.weight");
        lw.fc2_b  = ptr(p + "mlp.c_proj.bias");
        lw.ls_2   = ptr(p + "ls_2.gamma");
        if (!lw.ln_1_w || !lw.q_w || !lw.fc2_w || !lw.ls_2) {
            free_all();
            return false;
        }
    }
    return true;
}

bool VisionEncoder::encode_image(const PreprocessedImage& img,
                                 __nv_bfloat16* d_out_embeds,
                                 cudaStream_t stream) {
    if (!loaded() || img.num_tokens() <= 0) return false;

    const int num_tokens = img.num_tokens();
    const int num_patches = img.num_patches();
    const int S = num_patches + 1;
    constexpr int D = VisionConfig::HIDDEN;
    constexpr int INTER = VisionConfig::INTER;
    constexpr int HD = VisionConfig::HEAD_DIM;

    // Allocate transient GPU scratch for this image (freed before returning so zero idle VRAM)
    size_t sz_patches  = align64(static_cast<size_t>(num_patches) * VisionConfig::PATCH_DIM * 2);
    size_t sz_idx      = align64(static_cast<size_t>(num_patches) * 4 * 4);
    size_t sz_wt       = align64(static_cast<size_t>(num_patches) * 4 * 4);
    size_t sz_rope     = align64(static_cast<size_t>(S) * HD * 4);
    size_t sz_hidden   = align64(static_cast<size_t>(S) * D * 2);
    size_t sz_mlp      = align64(static_cast<size_t>(S) * INTER * 2);
    size_t sz_merger   = align64(static_cast<size_t>(num_tokens) * VisionConfig::MERGER_HIDDEN * 2);

    size_t total_ws = sz_patches + sz_idx + sz_wt + 2 * sz_rope
                    + 6 * sz_hidden + std::max(sz_mlp, sz_merger);
    uint8_t* ws = nullptr;
    if (cudaMalloc(&ws, total_ws) != cudaSuccess) return false;

    size_t off = 0;
    auto take = [&](size_t bytes) -> uint8_t* {
        uint8_t* p = ws + off;
        off += bytes;
        return p;
    };
    auto* d_patches = reinterpret_cast<__nv_bfloat16*>(take(sz_patches));
    auto* d_idx     = reinterpret_cast<int32_t*>(take(sz_idx));
    auto* d_wt      = reinterpret_cast<float*>(take(sz_wt));
    auto* d_cos     = reinterpret_cast<float*>(take(sz_rope));
    auto* d_sin     = reinterpret_cast<float*>(take(sz_rope));
    auto* d_h       = reinterpret_cast<__nv_bfloat16*>(take(sz_hidden));
    auto* d_norm    = reinterpret_cast<__nv_bfloat16*>(take(sz_hidden));
    auto* d_q       = reinterpret_cast<__nv_bfloat16*>(take(sz_hidden));
    auto* d_k       = reinterpret_cast<__nv_bfloat16*>(take(sz_hidden));
    auto* d_v       = reinterpret_cast<__nv_bfloat16*>(take(sz_hidden));
    auto* d_attn    = reinterpret_cast<__nv_bfloat16*>(take(sz_hidden));
    auto* d_mlp     = reinterpret_cast<__nv_bfloat16*>(take(std::max(sz_mlp, sz_merger)));

    cudaMemcpyAsync(d_patches, img.patches_bf16.data(),
                    img.patches_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(d_idx, img.interp_indices.data(),
                    img.interp_indices.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(d_wt, img.interp_weights.data(),
                    img.interp_weights.size() * sizeof(float), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(d_cos, img.rope_cos.data(),
                    img.rope_cos.size() * sizeof(float), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(d_sin, img.rope_sin.data(),
                    img.rope_sin.size() * sizeof(float), cudaMemcpyHostToDevice, stream);

    // 1. Patch embedding: [num_patches, 1200] @ [1024, 1200]^T -> d_norm [num_patches, 1024]
    launch_bf16_gemm(d_patches, patch_embed_w_, d_norm, nullptr,
                     num_patches, D, VisionConfig::PATCH_DIM,
                     VisionConfig::PATCH_DIM, D, stream);

    // 2. Add bilinearly interpolated pos_embed & prepend CLS token -> d_h [S, 1024]
    vision_add_pos_cls_kernel<<<S, 256, 0, stream>>>(
        d_norm, pos_embed_w_, class_embed_, cls_pos_embed_, d_idx, d_wt, d_h, num_patches);

    // 3. Pre-LayerNorm -> d_h (via d_norm then swap, or write into d_norm and copy)
    vision_layernorm_kernel<<<S, 256, 0, stream>>>(
        d_h, ln_pre_w_, ln_pre_b_, d_norm, S, D, VisionConfig::LN_EPS);
    cudaMemcpyAsync(d_h, d_norm, static_cast<size_t>(S) * D * sizeof(__nv_bfloat16),
                    cudaMemcpyDeviceToDevice, stream);

    const int blocks_sd = (S * D + 255) / 256;
    const int blocks_pairs = (S * (D / 2) + 255) / 256;
    const int blocks_sinter = (S * INTER + 255) / 256;

    // 4. 23 ViT encoder layers
    for (int l = 0; l < VisionConfig::NUM_LAYERS; ++l) {
        const auto& lw = layers_[l];
        vision_layernorm_kernel<<<S, 256, 0, stream>>>(
            d_h, lw.ln_1_w, lw.ln_1_b, d_norm, S, D, VisionConfig::LN_EPS);

        launch_bf16_gemm(d_norm, lw.q_w, d_q, nullptr, S, D, D, D, D, stream);
        launch_bf16_gemm(d_norm, lw.k_w, d_k, nullptr, S, D, D, D, D, stream);
        launch_bf16_gemm(d_norm, lw.v_w, d_v, nullptr, S, D, D, D, D, stream);

        vision_add_bias_rope_kernel<<<blocks_pairs, 256, 0, stream>>>(
            d_q, d_k, lw.q_b, lw.k_b, d_cos, d_sin, S);
        vision_add_bias_bf16_kernel<<<blocks_sd, 256, 0, stream>>>(d_v, lw.v_b, S, D);

        dim3 attn_grid((S + 63) / 64, VisionConfig::NUM_HEADS);
        vision_bidir_attn_kernel<<<attn_grid, 128, 0, stream>>>(d_q, d_k, d_v, d_attn, S);

        launch_bf16_gemm(d_attn, lw.o_w, d_norm, nullptr, S, D, D, D, D, stream);
        vision_bias_layerscale_res_kernel<<<blocks_sd, 256, 0, stream>>>(
            d_h, d_norm, lw.o_b, lw.ls_1, S, D);

        // MLP
        vision_layernorm_kernel<<<S, 256, 0, stream>>>(
            d_h, lw.ln_2_w, lw.ln_2_b, d_norm, S, D, VisionConfig::LN_EPS);
        launch_bf16_gemm(d_norm, lw.fc1_w, d_mlp, nullptr, S, INTER, D, D, INTER, stream);
        vision_gelu_bias_kernel<<<blocks_sinter, 256, 0, stream>>>(d_mlp, lw.fc1_b, S, INTER);
        launch_bf16_gemm(d_mlp, lw.fc2_w, d_norm, nullptr, S, D, INTER, INTER, D, stream);
        vision_bias_layerscale_res_kernel<<<blocks_sd, 256, 0, stream>>>(
            d_h, d_norm, lw.fc2_b, lw.ls_2, S, D);
    }

    // 5. Drop CLS token (d_h + D) -> reshape [num_tokens, 4096] -> Merger MLP -> [num_tokens, 2304]
    const __nv_bfloat16* d_patch_out = d_h + D;
    launch_bf16_gemm(d_patch_out, proj_in_w_, d_mlp, nullptr,
                     num_tokens, VisionConfig::MERGER_HIDDEN, VisionConfig::MERGER_IN,
                     VisionConfig::MERGER_IN, VisionConfig::MERGER_HIDDEN, stream);
    int blocks_m = (num_tokens * VisionConfig::MERGER_HIDDEN + 255) / 256;
    vision_gelu_bias_kernel<<<blocks_m, 256, 0, stream>>>(
        d_mlp, nullptr, num_tokens, VisionConfig::MERGER_HIDDEN);
    launch_bf16_gemm(d_mlp, proj_out_w_, d_out_embeds, nullptr,
                     num_tokens, VisionConfig::TEXT_HIDDEN, VisionConfig::MERGER_HIDDEN,
                     VisionConfig::MERGER_HIDDEN, VisionConfig::TEXT_HIDDEN, stream);

    cudaStreamSynchronize(stream);
    cudaFree(ws);
    return true;
}

}  // namespace inkling
