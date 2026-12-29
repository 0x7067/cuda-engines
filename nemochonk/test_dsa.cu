// Compare NCX long-context selection with the original one-CTA path.
#include <algorithm>
#include <cfloat>
#include <cstring>
#include <vector>
#include "nc_kernels.cuh"
#include "ncx_dsa_prefill.cuh"
#include "ncx_topk_par.cuh"

using namespace ncx::dsapp;
using bf16 = __nv_bfloat16;
constexpr int K = 2048, Max = 262144;
#define CHECK(expr) do { cudaError_t e = (expr); if (e != cudaSuccess) { \
    fprintf(stderr, "%s: %s\n", #expr, cudaGetErrorString(e)); exit(1); } } while (0)

template<class T>
T* alloc(size_t count) {
    T* p;
    CHECK(cudaMalloc(&p, count * sizeof(T)));
    return p;
}

__global__ void fill(bf16* data, int count, unsigned seed) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        unsigned v = i + seed;
        v = (v ^ (v >> 16)) * 0x7feb352du;
        v = (v ^ (v >> 15)) * 0x846ca68bu;
        data[i] = __float2bfloat16(float(int(v >> 8) - (1 << 23)) * 0x1p-23f);
    }
}

__global__ void ties(float* scores, int pos, int rows) {
    int col = blockIdx.x * blockDim.x + threadIdx.x, row = blockIdx.y;
    if (col > pos + row) return;
    float value = row % 3 == 0 ? 1.f : row % 3 == 1 ? float(col % 31) :
                  col % 251 == 0 ? 2.f : col % 2 ? -0.f : 0.f;
    scores[size_t(row) * (pos + rows) + col] = value;
}

int main() {
    auto q = alloc<bf16>(64 * 4 * 128), w = alloc<bf16>(64 * 4), k = alloc<bf16>(Max * 128);
    fill<<<128, 256>>>(q, 64 * 4 * 128, 31);
    fill<<<1, 256>>>(w, 64 * 4, 107);
    fill<<<Max / 2, 256>>>(k, Max * 128, 95231);
    auto scratch = alloc<uint32_t>(64 * TKP_ROW_WORDS);
    auto scores = alloc<float>(64 * Max), ref = alloc<float>(64 * Max);
    auto actual = alloc<int32_t>(64 * K), expected = alloc<int32_t>(64 * K);
    for (int rows : {16, 17, 31, 32, 44, 48, 62, 64}) {
        int stride = rows == 64 ? Max : 260259;
        int pos = stride - rows;
        auto original = [&] {
            strata::nemochonk::nc_dsa_indexer_topk(q, w, k, ref, expected,
                pos, rows, 4, 128, K, nullptr, scratch, true, true);
        };
        auto fast = [&] {
            if (rows >= 32) {
                if (!launch_dsa_indexer_scores_fast_impl(q, w, k, scores, pos, rows, 4, 128, 86, nullptr))
                    std::abort();
            } else {
                // Compare partial tiles with the same rows after coalescing.
                k_dsa_indexer_scores_fast<<<dim3((stride + 63) / 64, 1), 128>>>(
                    q, w, k, scores, pos, rows, stride, 4, 1.f / sqrtf(512.f));
            }
        };
        auto serial = [&] { launch_topk_det_fast_impl(scores, stride, expected, pos, rows, K, nullptr); };
        auto parallel = [&] {
            if (!launch_topk_par(scores, stride, actual, pos, rows, K, scratch, rows * TKP_ROW_WORDS, nullptr))
                std::abort();
        };
        if (launch_topk_par(scores, stride, actual, pos, rows, K, scratch, rows * TKP_ROW_WORDS - 1, nullptr)) {
            fprintf(stderr, "top-k accepted undersized scratch for %d rows\n", rows);
            return 1;
        }
        size_t bytes = size_t(rows) * stride * sizeof(float);
        CHECK(cudaMemset(ref, 0xff, bytes));
        CHECK(cudaMemset(scores, 0xff, bytes));
        original();
        fast();
        std::vector<uint32_t> a(rows * stride), b(rows * stride);
        CHECK(cudaMemcpy(a.data(), scores, bytes, cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(b.data(), ref, bytes, cudaMemcpyDeviceToHost));
        if (a != b) {
            auto i = std::mismatch(a.begin(), a.end(), b.begin()).first - a.begin();
            fprintf(stderr, "score mismatch rows=%d index=%td %08x vs %08x\n", rows, i, a[i], b[i]);
            return 1;
        }
#ifdef TIME_DSA
        auto time = [&](auto f) {
            cudaEvent_t start, stop;
            CHECK(cudaEventCreate(&start));
            CHECK(cudaEventCreate(&stop));
            f();
            CHECK(cudaEventRecord(start));
            for (int i = 0; i < 20; ++i) f();
            CHECK(cudaEventRecord(stop));
            CHECK(cudaEventSynchronize(stop));
            float ms;
            CHECK(cudaEventElapsedTime(&ms, start, stop));
            CHECK(cudaEventDestroy(start));
            CHECK(cudaEventDestroy(stop));
            return ms * 1000 / (20 * rows);
        };
        printf("%d rows us/row WMMA %.2f, MMA %.2f, serial %.2f, parallel %.2f\n",
               rows, time(original), time(fast), time(serial), time(parallel));
#endif
        for (bool duplicate : {false, true}) {
            if (duplicate) ties<<<dim3((stride + 255) / 256, rows), 256>>>(scores, pos, rows);
            CHECK(cudaMemset(actual, 0xff, rows * K * sizeof(int32_t)));
            serial();
            parallel();
            bytes = rows * K * sizeof(int32_t);
            CHECK(cudaMemcpy(a.data(), actual, bytes, cudaMemcpyDeviceToHost));
            CHECK(cudaMemcpy(b.data(), expected, bytes, cudaMemcpyDeviceToHost));
            if (memcmp(a.data(), b.data(), bytes)) {
                fprintf(stderr, "top-k mismatch rows=%d ties=%d\n", rows, duplicate);
                return 1;
            }
        }
    }
    for (void* p : std::vector<void*>{q, w, k, scratch, scores, ref, actual, expected}) CHECK(cudaFree(p));
    puts("NCX DSA scores, ordered top-k and ties EXACT");
}
