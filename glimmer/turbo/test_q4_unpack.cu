// Include two copies of the same patched header. Only the lane mapping differs.
// The header uses cp.async on SM86. PDL sync is a no-op on this architecture.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cfloat>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>

#define ggml_cuda_pdl_sync()
#define CP_ASYNC_AVAILABLE
#include "cp-async.cuh"
#include "smallops-fattn-q4.cuh"

namespace baseline {
#include "baseline.cuh"
}
namespace grouped {
#include "smallops-fattn.cuh"
}

static void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

template <int W, bool Q8>
static void run(int rows, int batches) {
    const int chunks = baseline::so_attn_chunks(rows, batches);
    const int cells = batches*64;
    const size_t bytes = size_t(chunks)*rows*32*(128+2)*sizeof(float);
    static_assert(sizeof(baseline::so_query) == sizeof(grouped::so_query));
    baseline::so_query * q;
    int * kp, * qp;
    char * k, * v;
    float * parts[2];
    for (int variant : {0, 1}) {
        check(cudaMallocManaged(&parts[variant], bytes));
        check(cudaMemset(parts[variant], variant ? 0x3c : 0xa5, bytes));
    }
    check(cudaMallocManaged(&k, cells*144));
    check(cudaMallocManaged(&v, cells*144));
    check(cudaMallocManaged(&kp, cells*sizeof(int)));
    check(cudaMallocManaged(&qp, rows*sizeof(int)));
    check(cudaMallocManaged(&q, rows*2*sizeof(*q)));
    std::mt19937 rng(42);
    for (int i = 0; i < cells; ++i) kp[i] = i;
    for (int i = 0; i < rows; ++i) qp[i] = cells-rows+i;
    for (int i = 0; i < rows*2; ++i) {
        for (auto & plane : q[i].q)
            for (auto & block : plane)
                for (auto & x : block) x = make_uint4(rng(), rng(), rng(), rng());
        for (auto & s : q[i].s) s = 1.e-5f;
    }
    for (int i = 0; i < cells*8; ++i) {
        for (auto x : {k, v}) {
            reinterpret_cast<half *>(x+18*i)[0] = __float2half((rng()%256+1)*0.001f);
            for (int j = 2; j < 18; ++j) x[18*i+j] = char(rng());
        }
    }
    const dim3 grid(chunks, (rows+W-1)/W, 2);
    auto call = [&](int variant) {
        float * out = parts[variant];
        auto * meta = reinterpret_cast<float2 *>(out+chunks*rows*32*128);
        if (!variant)
            baseline::smallops_attn_maskfree<W,true,Q8><<<grid,32*W>>>(
                q, k, v, kp, qp, 0, out, meta, rows, batches, 0.125f);
        else
            grouped::smallops_attn_maskfree<W,true,Q8><<<grid,32*W>>>(
                reinterpret_cast<grouped::so_query *>(q), k, v, kp, qp, 0, out, meta, rows, batches, 0.125f);
    };
    auto compare = [&] {
        check(cudaDeviceSynchronize());
        if (std::memcmp(parts[0], parts[1], bytes)) {
            std::fprintf(stderr, "Q4 attention output mismatch W=%d Q=%d rows=%d cells=%d\n",
                         W, Q8 ? 8 : 16, rows, cells);
            std::exit(1);
        }
    };
    call(0);
    call(1);
    compare();
    cudaEvent_t start, end;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&end));
    float us[2][11];
    for (int pair = -2; pair < 11; ++pair) {
        for (int order : {0, 1}) {
            const int variant = (pair+2+order)%2;
            check(cudaEventRecord(start));
            for (int r = 0; r < 8; ++r) call(variant);
            check(cudaEventRecord(end));
            check(cudaEventSynchronize(end));
            float ms;
            check(cudaEventElapsedTime(&ms, start, end));
            if (pair >= 0) us[variant][pair] = ms*1000/8;
        }
    }
    compare();
    for (auto & times : us) std::sort(times, times+11);
    std::printf("EXACT W=%d Q=%d rows=%d ctx=%d us=%.3f -> %.3f ratio=%.3f min_ratio=%.3f\n",
                W, Q8 ? 8 : 16, rows, cells, us[0][5], us[1][5],
                us[0][5]/us[1][5], us[0][0]/us[1][10]);
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(end));
    for (auto x : parts) check(cudaFree(x));
    check(cudaFree(q));
    check(cudaFree(k));
    check(cudaFree(v));
    check(cudaFree(kp));
    check(cudaFree(qp));
}

template <bool Q8>
static void screen() {
    run<4,Q8>(1, 32);
    run<4,Q8>(16, 32);
    run<8,Q8>(16, 256);
    run<8,Q8>(32, 2048);
    run<8,Q8>(512, 256);
}

int main() {
    screen<true>();
    screen<false>();
}
