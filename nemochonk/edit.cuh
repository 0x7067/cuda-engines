// nemo-edit.cuh - Runtime Arbitrary-Rank Ablation (Heretic 2.0 ARA) and directional
// ablation projection kernel + writer-output tap for NemoChonk-Nano-95B-A7B.
//
// Binary format ("NEMOEDIT" v1, little-endian):
//   char     magic[8]   = "NEMOEDIT"
//   uint32_t version    = 1
//   uint32_t rank       = 0..NCX_EDIT_MAX_RANK (16)
//   uint32_t active[88] = 0 or 1 per (block * 2 + writer), writer 0=mixer, 1=ffn
//   float    A[88 * rank * 3072]   (row-major per slot: slot -> k -> h)
//   float    B[88 * rank * 3072]   (row-major per slot: slot -> k -> h)
//
// Operator on residual writer output y = y0 + y1 (y1 optional for MoE routed+shared):
//   c[k] = sum_h (y0[h] + y1[h]) * A[slot, k, h]
//   y0[h] <- bf16(y0[h] + sum_k c[k] * B[slot, k, h])
//
// Properties:
// - Strictly row-invariant across T = 1..256 (bit-exact with serial M=1 in packed mode).
// - CUDA-graph-safe: device pointers and grid are fixed; EDIT reload updates device
//   buffers without recapturing graphs.
// - Zero register spills on SM86.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

namespace nemo_edit {

constexpr int SLOTS = 88;      // 44 blocks x 2 residual writers (mixer, ffn)
constexpr int H = 3072;        // residual stream width
constexpr int MAX_RANK = 16;   // supports both rank-3 directional ablation and rank-16 ARA

__global__ void __launch_bounds__(256) k_ncx_edit_apply(
    const uint32_t* __restrict__ d_active,
    const int* __restrict__ d_rank,
    const float* __restrict__ d_A,
    const float* __restrict__ d_B,
    int slot,
    __nv_bfloat16* __restrict__ y0,
    const __nv_bfloat16* __restrict__ y1) {
    if (!d_active[slot]) return;
    const int rank = *d_rank;
    if (rank <= 0 || rank > MAX_RANK) return;

    const int row = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __nv_bfloat16* r0 = y0 + (size_t)row * H;
    const __nv_bfloat16* r1 = y1 ? (y1 + (size_t)row * H) : nullptr;

    float y0_v[12];
    float sum_v[12];
    #pragma unroll
    for (int j = 0; j < 12; ++j) {
        const int h = tid + j * 256;
        const float v0 = __bfloat162float(r0[h]);
        y0_v[j] = v0;
        sum_v[j] = r1 ? (v0 + __bfloat162float(r1[h])) : v0;
    }

    const float* As = d_A + (size_t)slot * MAX_RANK * H;
    const float* Bs = d_B + (size_t)slot * MAX_RANK * H;

    __shared__ float s_w[8];
    __shared__ float s_c[MAX_RANK];

    for (int k = 0; k < rank; ++k) {
        const float* Ak = As + (size_t)k * H;
        float acc = 0.0f;
        #pragma unroll
        for (int j = 0; j < 12; ++j) {
            acc = fmaf(sum_v[j], __ldg(Ak + tid + j * 256), acc);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc += __shfl_xor_sync(0xffffffffu, acc, off);
        }
        if (lane == 0) s_w[warp] = acc;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 8) ? s_w[lane] : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                tot += __shfl_xor_sync(0xffffffffu, tot, off);
            }
            if (lane == 0) s_c[k] = tot;
        }
        __syncthreads();
    }

    #pragma unroll
    for (int j = 0; j < 12; ++j) {
        const int h = tid + j * 256;
        float out = y0_v[j];
        for (int k = 0; k < rank; ++k) {
            out = fmaf(s_c[k], __ldg(Bs + (size_t)k * H + h), out);
        }
        r0[h] = __float2bfloat16_rn(out);
    }
}

__global__ void __launch_bounds__(256) k_tap_writer_row(
    const __nv_bfloat16* __restrict__ y0,
    const __nv_bfloat16* __restrict__ y1,
    int row,
    float* __restrict__ dst) {
    const int tid = (int)threadIdx.x;
    const __nv_bfloat16* r0 = y0 + (size_t)row * H;
    const __nv_bfloat16* r1 = y1 ? (y1 + (size_t)row * H) : nullptr;
    #pragma unroll
    for (int j = 0; j < 12; ++j) {
        const int h = tid + j * 256;
        const float v0 = __bfloat162float(r0[h]);
        dst[h] = r1 ? (v0 + __bfloat162float(r1[h])) : v0;
    }
}

struct State {
    bool enabled = false;
    uint32_t* d_active = nullptr;
    int* d_rank = nullptr;
    float* d_A = nullptr;
    float* d_B = nullptr;

    void alloc() {
        if (d_active) return;
        cudaMalloc(&d_active, (size_t)SLOTS * sizeof(uint32_t));
        cudaMalloc(&d_rank, sizeof(int));
        cudaMalloc(&d_A, (size_t)SLOTS * MAX_RANK * H * sizeof(float));
        cudaMalloc(&d_B, (size_t)SLOTS * MAX_RANK * H * sizeof(float));
        clear();
        enabled = true;
    }

    void clear(cudaStream_t st = nullptr) {
        if (!d_active) return;
        if (st) {
            cudaMemsetAsync(d_active, 0, (size_t)SLOTS * sizeof(uint32_t), st);
            cudaMemsetAsync(d_rank, 0, sizeof(int), st);
            cudaStreamSynchronize(st);
        } else {
            cudaMemset(d_active, 0, (size_t)SLOTS * sizeof(uint32_t));
            cudaMemset(d_rank, 0, sizeof(int));
        }
    }

    bool load_file(const char* path, cudaStream_t st = nullptr) {
        alloc();
        if (!path || !*path || std::strcmp(path, "OFF") == 0) {
            clear(st);
            return true;
        }
        std::ifstream f(path, std::ios::binary);
        if (!f) {
            std::fprintf(stderr, "[ncx] NCX_EDIT open failed: %s\n", path);
            return false;
        }
        char magic[8] = {};
        uint32_t ver = 0, rank = 0;
        f.read(magic, 8);
        f.read(reinterpret_cast<char*>(&ver), 4);
        f.read(reinterpret_cast<char*>(&rank), 4);
        if (!f || std::memcmp(magic, "NEMOEDIT", 8) != 0 || ver != 1 || rank > (uint32_t)MAX_RANK) {
            std::fprintf(stderr, "[ncx] NCX_EDIT bad header in %s (ver=%u rank=%u)\n", path, ver, rank);
            return false;
        }
        uint32_t active[SLOTS] = {};
        f.read(reinterpret_cast<char*>(active), sizeof(active));
        if (!f) return false;
        std::vector<float> hA((size_t)SLOTS * MAX_RANK * H, 0.0f);
        std::vector<float> hB((size_t)SLOTS * MAX_RANK * H, 0.0f);
        if (rank > 0) {
            std::vector<float> rawA((size_t)SLOTS * rank * H);
            std::vector<float> rawB((size_t)SLOTS * rank * H);
            f.read(reinterpret_cast<char*>(rawA.data()), (std::streamsize)(rawA.size() * sizeof(float)));
            f.read(reinterpret_cast<char*>(rawB.data()), (std::streamsize)(rawB.size() * sizeof(float)));
            if (!f) {
                std::fprintf(stderr, "[ncx] NCX_EDIT truncated weights in %s\n", path);
                return false;
            }
            for (int s = 0; s < SLOTS; ++s) {
                std::memcpy(&hA[(size_t)s * MAX_RANK * H], &rawA[(size_t)s * rank * H], (size_t)rank * H * sizeof(float));
                std::memcpy(&hB[(size_t)s * MAX_RANK * H], &rawB[(size_t)s * rank * H], (size_t)rank * H * sizeof(float));
            }
        }
        const int r_i = (int)rank;
        if (st) cudaStreamSynchronize(st);
        cudaMemcpy(d_active, active, sizeof(active), cudaMemcpyHostToDevice);
        cudaMemcpy(d_rank, &r_i, sizeof(int), cudaMemcpyHostToDevice);
        if (rank > 0) {
            cudaMemcpy(d_A, hA.data(), hA.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_B, hB.data(), hB.size() * sizeof(float), cudaMemcpyHostToDevice);
        }
        int n_on = 0;
        for (int s = 0; s < SLOTS; ++s) n_on += active[s] ? 1 : 0;
        std::fprintf(stderr, "[ncx] NCX_EDIT loaded %s (rank=%u active=%d/%d)\n", path, rank, n_on, SLOTS);
        return true;
    }

    void apply(int slot, __nv_bfloat16* y0, const __nv_bfloat16* y1, int T, cudaStream_t st) const {
        if (!enabled || slot < 0 || slot >= SLOTS || T <= 0) return;
        k_ncx_edit_apply<<<T, 256, 0, st>>>(d_active, d_rank, d_A, d_B, slot, y0, y1);
    }
};

inline void launch_tap_writer(const __nv_bfloat16* y0, const __nv_bfloat16* y1, int row, float* dst, cudaStream_t st) {
    k_tap_writer_row<<<1, 256, 0, st>>>(y0, y1, row, dst);
}

}  // namespace nemo_edit
