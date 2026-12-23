// Compare every BF16 output and both guard regions against the original
// vision attention kernel. --bench adds paired CUDA graph timings.
#include "../src/vision_attention.cuh"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
using BF = __nv_bfloat16;
using inkling::VisionConfig;
constexpr int D = VisionConfig::HIDDEN, H = VisionConfig::NUM_HEADS;
constexpr int guard = 64 * D;

#define CHECK(call) do { auto err = (call); if (err != cudaSuccess) { \
    std::fprintf(stderr, "line %d: %s\n", __LINE__, cudaGetErrorString(err)); std::exit(1); \
} } while (0)

// Frozen oracle with the explicit V transpose, scalar shared loads and
// unconditional rescaling. Keep its memory path independent of production.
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
__global__ void __launch_bounds__(128, 4) reference_kernel(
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

struct Buffer {
    BF* data;
    explicit Buffer(int n) { CHECK(cudaMalloc(&data, n * sizeof(BF))); }
    ~Buffer() { cudaFree(data); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

enum Pattern { Random, Sharp, Tied, Rising };

__global__ void initialize(BF* q, BF* k, BF* v, int n, Pattern pattern) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    auto value = [&](unsigned seed, int span) {
        unsigned x = i + seed + pattern * 93131u;
        x = (x ^ (x >> 16)) * 0x7feb352du;
        x = (x ^ (x >> 15)) * 0x846ca68bu;
        x ^= x >> 16;
        return __ushort_as_bfloat16((x & 0x807fu) | ((127 + span - (x >> 19) % 7) << 7));
    };
    // Ties never rescale after the first tile. Rising scores force a new
    // maximum at every tile, including a single-key tail.
    if (pattern == Tied || pattern == Rising) {
        q[i] = __float2bfloat16_rn(1.f);
        k[i] = __float2bfloat16_rn(pattern == Tied ? 1.f : float(i / D / 32) * 0.125f);
    } else {
        q[i] = value(9901, pattern == Sharp ? 3 : 0);
        k[i] = value(457, pattern == Sharp ? 3 : 0);
    }
    v[i] = value(51277, 1);
}

void benchmark(int rows, int calls, cudaGraphExec_t old, cudaGraphExec_t current, cudaStream_t stream) {
    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    auto measure = [&](cudaGraphExec_t graph) {
        CHECK(cudaEventRecord(start, stream));
        CHECK(cudaGraphLaunch(graph, stream));
        CHECK(cudaEventRecord(stop, stream));
        CHECK(cudaEventSynchronize(stop));
        float ms;
        CHECK(cudaEventElapsedTime(&ms, start, stop));
        return ms * 1000.0 / calls;
    };
    // Both graphs have already been replayed and verified. Alternate the
    // order within each pair to reduce sensitivity to clock changes.
    std::array<double, 12> before, after, ratios;
    for (int i = 0; i < 12; ++i) {
        double a = measure(i % 2 ? current : old);
        double b = measure(i % 2 ? old : current);
        if (i % 2) std::swap(a, b);
        before[i] = a;
        after[i] = b;
        ratios[i] = a / b;
    }
    auto median = [](auto v) {
        std::sort(v.begin(), v.end());
        return (v[v.size()/2 - 1] + v[v.size()/2]) * 0.5;
    };
    std::printf("vision attention S=%d old=%.3f us new=%.3f us paired=%.3fx\n",
                rows, median(before), median(after), median(ratios));
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
}

void check(int rows, Pattern pattern, bool bench, cudaStream_t stream) {
    const int n = rows * D, count = n + 2 * guard;
    Buffer q(n), k(n), v(n), output(count);
    initialize<<<(n + 255) / 256, 256, 0, stream>>>(q.data, k.data, v.data, n, pattern);
    CHECK(cudaGetLastError());
    auto launch = [&](bool reference) {
        BF* out = output.data + guard;
        if (reference) {
            reference_kernel<<<dim3((rows + 63) / 64, H), 128, 0, stream>>>(
                q.data, k.data, v.data, out, rows);
        } else {
            inkling::vision_attention::launch(q.data, k.data, v.data, out, rows, stream);
        }
    };
    auto read = [&](bool reference, cudaGraphExec_t graph = nullptr) {
        CHECK(cudaMemsetAsync(output.data, 0xff, count * sizeof(BF), stream));
        if (graph) CHECK(cudaGraphLaunch(graph, stream));
        else launch(reference);
        CHECK(cudaGetLastError());
        std::vector<uint16_t> bits(count);
        CHECK(cudaMemcpyAsync(bits.data(), output.data, count * sizeof(BF), cudaMemcpyDeviceToHost, stream));
        CHECK(cudaStreamSynchronize(stream));
        return bits;
    };
    const auto expected = read(true);
    for (int i = 0; i < count; ++i) {
        const bool valid = i >= guard && i < guard + n;
        if (valid ? (expected[i] & 0x7f80u) == 0x7f80u : expected[i] != 0xffffu) {
            std::fprintf(stderr, "Bad oracle S=%d pattern=%d offset=%d\n", rows, pattern, i - guard);
            std::exit(1);
        }
    }
    auto compare = [&](const char* path, const std::vector<uint16_t>& got) {
        auto diff = std::mismatch(expected.begin(), expected.end(), got.begin());
        if (diff.first == expected.end()) return;
        int i = int(diff.first - expected.begin()) - guard;
        std::fprintf(stderr, "Vision attention %s S=%d pattern=%d offset=%d expected=%04x got=%04x\n",
                     path, rows, pattern, i, *diff.first, *diff.second);
        std::exit(1);
    };
    compare("direct", read(false));

    // 256x256, 640x640 and 1080x1920 include one additional CLS row.
    if (pattern != Random || rows <= 129) return;
    const int calls = !bench ? 2 : rows == 197 ? 64 : rows == 1025 ? 16 : 2;
    auto capture = [&](bool reference) {
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        for (int i = 0; i < calls; ++i) launch(reference);
        CHECK(cudaStreamEndCapture(stream, &graph));
        CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        CHECK(cudaGraphDestroy(graph));
        return exec;
    };
    auto old = capture(true), current = capture(false);
    compare("oracle graph", read(true, old));
    compare("graph", read(false, current));
    if (bench) benchmark(rows, calls, old, current, stream);
    CHECK(cudaGraphExecDestroy(old));
    CHECK(cudaGraphExecDestroy(current));
}
}  // namespace

int main(int argc, char** argv) {
    bool bench = argc == 2 && !std::strcmp(argv[1], "--bench");
    bool racecheck = argc == 2 && !std::strcmp(argv[1], "--racecheck");
    if (argc != 1 && !bench && !racecheck) {
        std::fprintf(stderr, "Usage: test_vision_attention [--bench|--racecheck]\n");
        return 2;
    }
    cudaFuncAttributes attr{};
    CHECK(cudaFuncGetAttributes(&attr, inkling::vision_attention::vision_bidir_attn_kernel));
    if (attr.localSizeBytes != 0) {
        std::fprintf(stderr, "Vision attention uses %zu local bytes per thread\n", attr.localSizeBytes);
        return 1;
    }
    cudaStream_t stream;
    CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    if (racecheck) {
        // Three K/V tiles force the first buffer to be reused.
        check(65, Random, false, stream);
    } else {
        // Cover every residue modulo 16 (warp), 32 (K/V) and 64 (CTA).
        for (int rows = 1; rows <= 129; ++rows) check(rows, Random, false, stream);
        for (int rows : {1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 95, 96, 97, 127, 128, 129,
                         197, 1025, 5185}) {
            if (rows > 129) check(rows, Random, bench, stream);
            for (auto pattern : {Sharp, Tied, Rising}) check(rows, pattern, false, stream);
        }
    }
    CHECK(cudaStreamDestroy(stream));
    std::printf("vision attention all rows and guards EXACT (%d regs, %zu shared bytes)\n",
                attr.numRegs, attr.sharedSizeBytes);
    return 0;
}
