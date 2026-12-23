// Check all three encoders against the WMMA schedule used by Qwen at
// ce87479, with separate bias and activation passes where appropriate.
#include "../../common/vision_linear.cuh"

#include <mma.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using BF = __nv_bfloat16;
namespace wm = nvcuda::wmma;
enum class Mode { Qwen, QwenMLP, Inkling, InklingV, InklingMLP };

__global__ void reference_linear(const BF* x, const BF* w, const BF* b, BF* out,
                                 int rows, int cols, int inner) {
    int r = blockIdx.y * 16, c = blockIdx.x * 16;
    wm::fragment<wm::accumulator, 16, 16, 16, float> acc;
    wm::fill_fragment(acc, 0.f);
    for (int k = 0; k < inner; k += 16) {
        wm::fragment<wm::matrix_a, 16, 16, 16, BF, wm::row_major> a;
        wm::fragment<wm::matrix_b, 16, 16, 16, BF, wm::col_major> bt;
        wm::load_matrix_sync(a, x + r * inner + k, inner);
        wm::load_matrix_sync(bt, w + c * inner + k, inner);
        wm::mma_sync(acc, a, bt, acc);
    }
    __shared__ __align__(32) float tile[256];
    wm::store_matrix_sync(tile, acc, 16, wm::mem_row_major);
    __syncwarp();
    for (int j = threadIdx.x; j < 256; j += 32) {
        int i = r + j / 16, col = c + j % 16;
        if (i < rows)
            out[i * cols + col] = __float2bfloat16_rn(b ? tile[j] + float(b[col]) : tile[j]);
    }
}

// Read the actual rounded BF16 result. Inkling adds its bias at this
// point and feeds FP32 to erf, while Qwen already applied its bias.
__global__ void reference_post(BF* y, const BF* b, int size, int cols, Mode mode) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size) return;
    float v = float(y[i]);
    if (mode == Mode::QwenMLP) {
        float g = tanhf(0.7978845608f * (v + 0.044715f * v * v * v));
        v = 0.5f * v * (1.f + g);
    } else {
        v += float(b[i % cols]);
        if (mode == Mode::InklingMLP)
            v = 0.5f * v * (1.f + erff(v * 0.7071067811865475244f));
    }
    y[i] = __float2bfloat16_rn(v);
}

static void check(cudaError_t error) {
    if (error != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(error));
        std::exit(1);
    }
}

struct Device {
    BF* p;
    explicit Device(size_t n) { check(cudaMalloc(&p, 2*n)); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    ~Device() { cudaFree(p); }
    void random(std::mt19937& rng, size_t n) {
        std::vector<BF> host(n);
        std::uniform_real_distribution<float> value(-.5f, .5f);
        for (auto& x : host) x = __float2bfloat16_rn(value(rng));
        check(cudaMemcpy(p, host.data(), 2*n, cudaMemcpyHostToDevice));
    }
};

static bool test(std::mt19937& rng, int m, int n, int k, Mode mode = Mode::Qwen) {
    // WMMA reads a complete 16-row tile. Outputs have a full guard tile
    // at each end, with a distinct poison for unwritten elements.
    const int extent = (m+15) / 16 * 16 * k;
    const int guard = 128 * (n+128), size = m*n + 2*guard;
    Device x(extent), w(n*k), b(n), old(size), tiled(size);
    x.random(rng, extent);
    w.random(rng, n*k);
    b.random(rng, n);
    check(cudaMemset(old.p, 0xff, size*2));
    check(cudaMemset(tiled.p, 0xff, size*2));
    check(cudaMemset(tiled.p + guard, 0x7f, 2*m*n));
    const bool qwen = mode == Mode::Qwen || mode == Mode::QwenMLP;
    const bool gelu = mode == Mode::QwenMLP || mode == Mode::InklingMLP;
    reference_linear<<<dim3(n/16, (m+15)/16), 32>>>(
        x.p, w.p, qwen ? b.p : nullptr, old.p + guard, m, n, k);
    check(cudaGetLastError());
    if (gelu || mode == Mode::InklingV) {
        reference_post<<<(m*n+255)/256, 256>>>(old.p + guard, b.p, m*n, n, mode);
        check(cudaGetLastError());
    }
    if (qwen)
        cuda_engines::vision::linear<true>(x.p, w.p, b.p, tiled.p + guard, m, n, k, nullptr, gelu);
    else
        cuda_engines::vision::linear<false>(x.p, w.p, mode == Mode::Inkling ? nullptr : b.p,
                                            tiled.p + guard, m, n, k, nullptr, gelu);
    check(cudaGetLastError());
    std::vector<BF> a(size), c(size);
    check(cudaMemcpy(a.data(), old.p, size*2, cudaMemcpyDeviceToHost));
    check(cudaMemcpy(c.data(), tiled.p, size*2, cudaMemcpyDeviceToHost));
    for (int i = 0; i < size; ++i) {
        if (std::memcmp(&a[i], &c[i], 2) ||
            (i >= guard && i < size - guard && !std::isfinite(float(c[i])))) {
            std::fprintf(stderr, "WMMA vs tiled mismatch m=%d n=%d k=%d mode=%d offset=%d\n",
                         m, n, k, int(mode), i-guard);
            return false;
        }
    }
    return true;
}

int main() {
    std::mt19937 rng(42);
    size_t count = 0;
    for (int m : {1, 15, 16, 17, 63, 64, 65, 127, 128, 129})
        for (int n : {16, 32, 48, 64, 80, 128})
            for (int k : {16, 32, 48, 64, 80}) {
                if (!test(rng, m, n, k)) return 1;
                ++count;
            }
    for (int k : {1152, 1536, 4304, 4608}) {
        if (!test(rng, 67, 80, k)) return 1;
        ++count;
    }
    for (int n : {1152, 2048, 3456, 4304, 4608, 5120}) {
        if (!test(rng, 67, n, 48)) return 1;
        ++count;
    }
    // Exercise the small, intermediate and large grids with partial tiles,
    // the 1200/4304 K tails, and both orders of rounding and bias addition.
    for (int m : {9, 769}) {
        if (!test(rng, m, 1024, 1024, Mode::InklingV) ||
            !test(rng, m, 1024, 1200, Mode::Inkling) ||
            !test(rng, m, 4096, 1024, Mode::InklingMLP) ||
            !test(rng, m, 1152, 4304) ||
            !test(rng, m, 4304, 1152, Mode::QwenMLP)) return 1;
        count += 5;
    }
    if (!test(rng, 257, 4608, 256)) return 1;
    std::printf("PASS vision WMMA vs tiled, %zu shapes with guards EXACT\n", count + 1);
}
