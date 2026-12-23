// The two Qwen vision encoders share one implementation. Use the original
// WMMA, BF16 rounding and 128-thread softmax as an independent oracle.
#include "../../common/qwen_vision_attention.cuh"
#include "../src/vision.hpp"
#include <mma.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
namespace impl = cuda_engines::qwen_vision;
using V = qwen4::VisionConfig;
using BF = __nv_bfloat16;

__device__ void patch_coords(int patch, int cols, int& r, int& c) {
    r = patch / (4 * cols) * 2 + patch % 4 / 2;
    c = patch / 4 % cols * 2 + patch % 2;
}

__global__ void vision_rope(BF* qkv, int cols) {
    int patch = blockIdx.x, r, c;
    patch_coords(patch, cols, r, c);
    int pair = threadIdx.x;
    if (pair >= 36) return;
    float angle = (pair < 18 ? r : c) * powf(10000.f, -(pair % 18) / 18.f);
    float sn, cs;
    sincosf(angle, &sn, &cs);
    BF* x = qkv + patch * 3 * V::HIDDEN + blockIdx.y * 72;
    float a = x[pair], b = x[pair + 36];
    x[pair] = __float2bfloat16(a * cs - b * sn);
    x[pair + 36] = __float2bfloat16(b * cs + a * sn);
}

// Zero-pad head dimension 72 to 80 for 16x16x16 tensor-core tiles.
constexpr int HEAD_STRIDE = 80;
constexpr int QUERY_CHUNK = 128;
namespace wm = nvcuda::wmma;
using AFragment = wm::fragment<wm::matrix_a, 16, 16, 16, BF, wm::row_major>;
using Accumulator = wm::fragment<wm::accumulator, 16, 16, 16, float>;

__global__ void pack_heads(const BF* qkv, BF* heads, int rows, int pitch) {
    int r = blockIdx.x, h = blockIdx.y, part = blockIdx.z;
    int d = threadIdx.x;
    if (d >= HEAD_STRIDE) return;
    BF* dest = heads + ((part * V::NUM_HEADS + h) * size_t(pitch) + r) * HEAD_STRIDE;
    dest[d] = r < rows && d < 72 ? qkv[(3 * r + part) * V::HIDDEN + h * 72 + d] : __float2bfloat16(0.f);
}

// Scores are held only for the current chunk of queries. Reproduce eager
// attention's BF16 matmul and scale before the float softmax.
__global__ void attention_scores(const BF* heads, BF* scores, int start, int pitch) {
    int h = blockIdx.z, q = blockIdx.y * 16, k = blockIdx.x * 16;
    const BF* base = heads + size_t(h) * pitch * HEAD_STRIDE;
    const BF* keys = base + size_t(V::NUM_HEADS) * pitch * HEAD_STRIDE;
    Accumulator acc;
    wm::fill_fragment(acc, 0.f);
    for (int d = 0; d < HEAD_STRIDE; d += 16) {
        AFragment a;
        wm::fragment<wm::matrix_b, 16, 16, 16, BF, wm::col_major> b;
        wm::load_matrix_sync(a, base + (start + q) * HEAD_STRIDE + d, HEAD_STRIDE);
        wm::load_matrix_sync(b, keys + k * HEAD_STRIDE + d, HEAD_STRIDE);
        wm::mma_sync(acc, a, b, acc);
    }
    __shared__ __align__(32) float tile[256];
    wm::store_matrix_sync(tile, acc, 16, wm::mem_row_major);
    __syncwarp();
    for (int i = threadIdx.x; i < 256; i += 32) {
        float dot = float(__float2bfloat16(tile[i]));
        scores[(size_t(h) * QUERY_CHUNK + q + i / 16) * pitch + k + i % 16] =
            __float2bfloat16(dot * rsqrtf(72.f));
    }
}

__global__ void attention_softmax(BF* scores, int rows, int pitch) {
    BF* row = scores + (size_t(blockIdx.y) * QUERY_CHUNK + blockIdx.x) * pitch;
    __shared__ float scratch[128];
    int tid = threadIdx.x;
    float peak = -INFINITY;
    for (int k = tid; k < rows; k += 128)
        peak = fmaxf(peak, float(row[k]));
    scratch[tid] = peak;
    __syncthreads();
    for (int n = 64; n; n /= 2) {
        if (tid < n) scratch[tid] = fmaxf(scratch[tid], scratch[tid + n]);
        __syncthreads();
    }
    peak = scratch[0];
    __syncthreads();
    float sum = 0;
    for (int k = tid; k < rows; k += 128)
        sum += expf(float(row[k]) - peak);
    scratch[tid] = sum;
    __syncthreads();
    for (int n = 64; n; n /= 2) {
        if (tid < n) scratch[tid] += scratch[tid + n];
        __syncthreads();
    }
    for (int k = tid; k < pitch; k += 128)
        row[k] = __float2bfloat16(k < rows ? expf(float(row[k]) - peak) / scratch[0] : 0.f);
}

__global__ void attention_values(const BF* scores, const BF* values, BF* out, int start, int rows, int pitch) {
    int h = blockIdx.z, q = blockIdx.y * 16, d = blockIdx.x * 16;
    scores += (size_t(h) * QUERY_CHUNK + q) * pitch;
    values += size_t(h) * pitch * HEAD_STRIDE + d;
    Accumulator acc;
    wm::fill_fragment(acc, 0.f);
    for (int k = 0; k < pitch; k += 16) {
        AFragment a;
        wm::fragment<wm::matrix_b, 16, 16, 16, BF, wm::row_major> b;
        wm::load_matrix_sync(a, scores + k, pitch);
        wm::load_matrix_sync(b, values + k * HEAD_STRIDE, HEAD_STRIDE);
        wm::mma_sync(acc, a, b, acc);
    }
    __shared__ __align__(32) float tile[256];
    wm::store_matrix_sync(tile, acc, 16, wm::mem_row_major);
    __syncwarp();
    for (int i = threadIdx.x; i < 256; i += 32) {
        int feature = d + i % 16, row = start + q + i / 16;
        if (feature < 72 && row < rows) out[row * V::HIDDEN + h * 72 + feature] = __float2bfloat16(tile[i]);
    }
}

void check(cudaError_t err) {
    if (err == cudaSuccess) return;
    std::fprintf(stderr, "%s\n", cudaGetErrorString(err));
    std::exit(1);
}

struct Buffer {
    BF* p;
    explicit Buffer(size_t count) {
        check(cudaMalloc(&p, count * sizeof(BF)));
        check(cudaMemset(p, 0xff, count * sizeof(BF)));
    }
    Buffer(const Buffer&) = delete;
    ~Buffer() { check(cudaFree(p)); }
};

void compare(int rows, const char* part, const BF* ref, const BF* out, size_t n) {
    std::vector<uint16_t> want(n), got(n);
    check(cudaMemcpy(want.data(), ref, n * 2, cudaMemcpyDeviceToHost));
    check(cudaMemcpy(got.data(), out, n * 2, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < n; ++i) {
        if (want[i] != got[i]) {
            std::fprintf(stderr, "%s rows=%d index=%zu, got %04x expected %04x\n",
                         part, rows, i, got[i], want[i]);
            std::exit(1);
        }
    }
}

__global__ void init(BF* qkv, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        uint32_t bits = i * 0x9e3779b9u + n;
        bits ^= bits >> 16;
        bits *= 0x85ebca77u;
        bits ^= bits >> 13;
        qkv[i] = __ushort_as_bfloat16((bits & 0x807f) | ((120 + (bits >> 16) % 9) << 7));
    }
}

void run(int rows, int cols, bool bench) {
    impl::Workspace layout(rows);
    int pitch = layout.pitch, n = rows * V::HIDDEN;
    int head = V::NUM_HEADS * pitch * HEAD_STRIDE;
    Buffer qkv(n * 3), heads(3 * head), scores(V::NUM_HEADS * QUERY_CHUNK * pitch);
    Buffer expected(n + 32), work(layout.count + 32);
    BF* packed = work.p + 16 + layout.padded * V::HIDDEN;
    BF* output = work.p + 16 + layout.attn_offset;
    BF* scratch = work.p + 16 + layout.scores_offset;
    init<<<256,256>>>(qkv.p, n * 3);
    check(cudaMemcpy(output, qkv.p, n * 6, cudaMemcpyDeviceToDevice));
    Buffer input(n * 3);
    check(cudaMemcpy(input.p, qkv.p, n * 6, cudaMemcpyDeviceToDevice));
    auto control = [&] {
        vision_rope<<<dim3(rows, 2 * V::NUM_HEADS), 64>>>(qkv.p, cols);
        pack_heads<<<dim3(pitch, V::NUM_HEADS, 3), HEAD_STRIDE>>>(qkv.p, heads.p, rows, pitch);
        for (int start = 0; start < rows; start += QUERY_CHUNK) {
            int q = std::min(QUERY_CHUNK, pitch - start);
            attention_scores<<<dim3(pitch / 16, q / 16, V::NUM_HEADS), 32>>>(heads.p, scores.p, start, pitch);
            attention_softmax<<<dim3(q, V::NUM_HEADS), 128>>>(scores.p, rows, pitch);
            attention_values<<<dim3(5, q / 16, V::NUM_HEADS), 32>>>(
                scores.p, heads.p + 2 * head, expected.p + 16, start, rows, pitch);
        }
    };
    control();
    impl::launch(output, packed, scratch, output, cols, rows, pitch, nullptr);
    check(cudaDeviceSynchronize());
    compare(rows, "packed heads", heads.p, packed, 3 * head);
    compare(rows, "attention", expected.p + 16, output, n);
    compare(rows, "left guard", expected.p, work.p, 16);
    compare(rows, "right guard", expected.p, work.p + 16 + layout.count, 16);
    if (!bench) return;
    cudaEvent_t start, end;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&end));
    std::vector<float> times[2];
    for (int t = 0; t < 8; ++t) {
        for (int j = 0; j < 2; ++j) {
            int use_new = (j + t) % 2;
            BF* dest = use_new ? output : qkv.p;
            check(cudaMemcpy(dest, input.p, n * 6, cudaMemcpyDeviceToDevice));
            check(cudaEventRecord(start));
            if (use_new) impl::launch(output, packed, scratch, output, cols, rows, pitch, nullptr);
            else control();
            check(cudaEventRecord(end));
            check(cudaEventSynchronize(end));
            float ms;
            check(cudaEventElapsedTime(&ms, start, end));
            times[use_new].push_back(ms);
        }
    }
    for (auto& v : times) std::sort(v.begin(), v.end());
    auto median = [&](int index) { return 0.5f * (times[index][3] + times[index][4]); };
    std::printf("rows=%d reference=%.3f ms tiled=%.3f ms paired 8 runs EXACT\n", rows, median(0), median(1));
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(end));
}
}  // namespace

int main(int argc, char** argv) {
    bool tiny = argc == 2 && std::strcmp(argv[1], "--racecheck") == 0;
    bool bench = argc == 2 && std::strcmp(argv[1], "--bench") == 0;
    if (argc != 1 && !tiny && !bench) return 2;
    if (tiny) run(36, 3, false);
    else if (bench) {
        run(256, 8, true);
        run(1600, 20, true);
        run(4032, 42, true);
    } else {
        for (int rows : {4, 12, 16, 32, 68, 124, 128, 132, 252, 256, 260, 512, 516, 676,
                         1024, 1028, 1600, 2048, 2052, 3072, 4032, 4096, 4100})
            run(rows, rows % 16 ? 1 : 4, false);
    }
    std::puts("Qwen vision rotary, packed heads and attention EXACT");
}
