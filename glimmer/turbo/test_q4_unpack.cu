// Include two copies of the same patched header. Change only the patch under test.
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

enum class Layout { dense, striped, suffix, mixed, empty, split };
#ifdef TEST_KV_SKIP
#include "test_kv_skip.cuh"
#endif

#define ggml_cuda_pdl_sync()
#define CP_ASYNC_AVAILABLE
#include "cp-async.cuh"
#include "smallops-fattn-q4.cuh"

namespace baseline {
#include "baseline.cuh"
}
namespace candidate {
#include "smallops-fattn.cuh"
}

static void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

template <int W, bool Q8, bool Q4 = true>
static void run(int rows, int batches, Layout layout = Layout::dense, int swa = 0) {
    constexpr int stride = Q4 ? 18 : 34;
    const int chunks = baseline::so_attn_chunks(rows, batches);
    const int cells = batches*64;
    const size_t bytes = size_t(chunks)*rows*32*(128+2)*sizeof(float);
    static_assert(sizeof(baseline::so_query) == sizeof(candidate::so_query));
    baseline::so_query * q;
    int * kp, * qp;
    char * k, * v;
    float * parts[2];
    for (int variant : {0, 1}) {
        check(cudaMallocManaged(&parts[variant], bytes));
        check(cudaMemset(parts[variant], variant ? 0x3c : 0xa5, bytes));
    }
    check(cudaMallocManaged(&k, cells*8*stride));
    check(cudaMallocManaged(&v, cells*8*stride));
    check(cudaMallocManaged(&kp, cells*sizeof(int)));
    check(cudaMallocManaged(&qp, rows*sizeof(int)));
    check(cudaMallocManaged(&q, rows*2*sizeof(*q)));
    std::mt19937 rng(42);
    int * compact = kp;
#ifdef TEST_KV_SKIP
    check(cudaMallocManaged(&compact, cells*sizeof(int)));
    positions(kp, compact, cells, layout);
#else
    for (int i = 0; i < cells; ++i) kp[i] = i;
#endif
    for (int i = 0; i < rows; ++i) {
        qp[i] = layout == Layout::split && i%2 == 0 ? 63 : cells-rows+i;
    }
    for (int i = 0; i < rows*2; ++i) {
        for (auto & plane : q[i].q)
            for (auto & block : plane)
                for (auto & x : block) x = make_uint4(rng(), rng(), rng(), rng());
        for (auto & s : q[i].s) s = 1.e-5f;
    }
    for (int i = 0; i < cells*8; ++i) {
        for (auto x : {k, v}) {
            reinterpret_cast<half *>(x+stride*i)[0] = __float2half((rng()%256+1)*0.001f);
            for (int j = 2; j < stride; ++j) x[stride*i+j] = char(rng());
        }
    }
    const dim3 grid(chunks, (rows+W-1)/W, 2);
    auto call = [&](int variant) {
        float * out = parts[variant];
        auto * meta = reinterpret_cast<float2 *>(out+chunks*rows*32*128);
        if (!variant)
            baseline::smallops_attn_maskfree<W,Q4,Q8><<<grid,32*W>>>(
                q, k, v, kp, qp, swa, out, meta, rows, batches, 0.125f);
        else
            candidate::smallops_attn_maskfree<W,Q4,Q8><<<grid,32*W>>>(
                reinterpret_cast<candidate::so_query *>(q), k, v, compact, qp, swa, out, meta, rows, batches, 0.125f);
    };
    auto compare = [&] {
        check(cudaDeviceSynchronize());
        if (std::memcmp(parts[0], parts[1], bytes)) {
            std::fprintf(stderr, "Attention output mismatch W=%d Q=%d rows=%d cells=%d\n",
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
#ifdef TEST_KV_SKIP
    const char * labels[] = {"dense", "striped", "suffix", "mixed", "empty", "split"};
    std::printf("KV%d %-7s swa=%d chunks=%d ", Q4 ? 4 : 8, labels[int(layout)], swa, chunks);
#endif
    std::printf("EXACT W=%d Q=%d rows=%d ctx=%d us=%.3f -> %.3f ratio=%.3f min_ratio=%.3f\n",
                W, Q8 ? 8 : 16, rows, cells, us[0][5], us[1][5],
                us[0][5]/us[1][5], us[0][0]/us[1][10]);
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(end));
    for (auto x : parts) check(cudaFree(x));
    check(cudaFree(q));
    check(cudaFree(k));
    check(cudaFree(v));
    if (compact != kp) check(cudaFree(compact));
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
#ifdef TEST_KV_SKIP
    check_tails();
    run<4,true>(1, 32, Layout::mixed);
    run<4,false>(3, 35, Layout::empty);
    run<8,false>(17, 257, Layout::mixed);
    // Ten chunks of five blocks. Empty runs end exactly at k_end.
    run<8,true>(32, 50, Layout::split);
    run<4,false,false>(32, 50, Layout::split, 65);
    run<8,true>(32, 2048, Layout::suffix);
    run<8,true>(512, 1024);
    run<8,true>(512, 1024, Layout::striped);
    run<8,true>(512, 3072, Layout::striped);
    run<8,true>(512, 3072, Layout::suffix);
    run<4,false,false>(3, 35, Layout::mixed, 65);
    run<8,false,false>(17, 257, Layout::mixed, 2048);
    run<8,false,false>(512, 256, Layout::dense, 2048);
    run<8,false,false>(512, 256, Layout::suffix, 2048);
#else
    screen<true>();
    screen<false>();
#endif
}
