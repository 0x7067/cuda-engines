// Compare common/qwen_vision_linear.cuh to the WMMA schedule used by both
// Qwen encoders at ce87479. Exercise a ragged M and both 16-wide K tails.
#include "../../common/qwen_vision_linear.cuh"

#include <mma.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using qwen_vision::BF;
namespace wm = nvcuda::wmma;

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
        if (i < rows) out[i * cols + col] = __float2bfloat16_rn(tile[j] + float(b[col]));
    }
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

static bool test(std::mt19937& rng, int m, int n, int k) {
    // WMMA reads a complete 16-row tile. Outputs have a full guard tile
    // at each end, with a distinct poison for unwritten elements.
    const int extent = (m+15) / 16 * 16 * k;
    const int guard = 64 * (n+64), size = m*n + 2*guard;
    Device x(extent), w(n*k), b(n), old(size), tiled(size);
    x.random(rng, extent);
    w.random(rng, n*k);
    b.random(rng, n);
    check(cudaMemset(old.p, 0xff, size*2));
    check(cudaMemset(tiled.p, 0xff, size*2));
    check(cudaMemset(tiled.p + guard, 0x7f, 2*m*n));
    reference_linear<<<dim3(n/16, (m+15)/16), 32>>>(x.p, w.p, b.p, old.p + guard, m, n, k);
    check(cudaGetLastError());
    qwen_vision::vision_linear<<<dim3((n+63)/64, (m+63)/64), 128>>>(
        x.p, w.p, b.p, tiled.p + guard, m, n, k);
    check(cudaGetLastError());
    std::vector<BF> a(size), c(size);
    check(cudaMemcpy(a.data(), old.p, size*2, cudaMemcpyDeviceToHost));
    check(cudaMemcpy(c.data(), tiled.p, size*2, cudaMemcpyDeviceToHost));
    for (int i = 0; i < size; ++i) {
        if (std::memcmp(&a[i], &c[i], 2) ||
            (i >= guard && i < size - guard && !std::isfinite(float(c[i])))) {
            std::fprintf(stderr, "WMMA vs tiled mismatch m=%d n=%d k=%d offset=%d\n",
                         m, n, k, i-guard);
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
    std::printf("PASS Qwen vision WMMA vs tiled, %zu shapes with guards EXACT\n", count);
}
