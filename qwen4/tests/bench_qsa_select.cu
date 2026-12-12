// Standalone SM86 research benchmark. Link with build/kernels.o for the serving baseline.
#include "config.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>

namespace qwen4 {
__global__ void qsa_indexer_topk_select_kernel(const float*, const int*, int, int,
                                               int, int, int*, int*);
}
constexpr int K = qwen4::ModelConfig::IDX_BUDGET_BLOCKS;
constexpr int S = qwen4::ModelConfig::IDX_MAX_SELECTED;
constexpr int stride = 65536;

#define CHECK(call) do { auto err = (call); if (err != cudaSuccess) { \
    fprintf(stderr, "%d: %s\n", __LINE__, cudaGetErrorString(err)); exit(1); } } while (0)

// Only rows above the dense cutoff. Scores are nonnegative ReLU sums.
// Find the Kth largest IEEE-754 key, one byte at a time.
template<bool combine>
__global__ void radix(const float* scores, int pos, int* dst, int* counts) {
    int t = blockIdx.x, tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    int len = pos + t + 1, n = len / 4;
    scores += t * stride;
    dst += t * S;
    __shared__ unsigned hist[8][256], prefix, rank;
    if (!tid) { prefix = 0; rank = K; }
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = 0; i < 8; ++i) hist[i][tid] = 0;
        __syncthreads();
        unsigned mask = ~(0xffffffffu >> (24 - shift));
        for (int i = tid; i < n; i += 256) {
            unsigned key = __float_as_uint(scores[i]);
            if ((key & mask) != prefix) continue;
            unsigned digit = (key >> shift) & 255;
            if constexpr (combine) {
                unsigned peers = __match_any_sync(__activemask(), digit);
                if (lane == __ffs(peers) - 1) atomicAdd(&hist[warp][digit], __popc(peers));
            } else atomicAdd(&hist[warp][digit], 1u);
        }
        __syncthreads();
        if (warp == 0) {
            unsigned left = rank;
            for (int base = 255; base >= 0; base -= 32) {
                int digit = base - lane;
                unsigned sum = 0;
                for (int w = 0; w < 8; ++w) sum += hist[w][digit];
                unsigned inclusive = sum;
                for (int d = 1; d < 32; d *= 2) {
                    unsigned v = __shfl_up_sync(~0u, inclusive, d);
                    if (lane >= d) inclusive += v;
                }
                unsigned total = __shfl_sync(~0u, inclusive, 31);
                if (left <= total) {
                    if (inclusive >= left && inclusive - sum < left) {
                        prefix |= unsigned(digit) << shift;
                        rank = left - (inclusive - sum);
                    }
                    break;
                }
                left -= total;
            }
        }
        __syncthreads();
    }
    // Two ordered lists. Contiguous warp ranges give lower indices priority
    // on ties and fix the accumulation order within each list.
    int span = (n + 255) / 256 * 32;
    int start = warp * span, end = min(n, start + span);
    unsigned threshold = prefix;
    int gt = 0, eq = 0;
    for (int i = start + lane; i < end; i += 32) {
        unsigned key = __float_as_uint(scores[i]);
        gt += key > threshold;
        eq += key == threshold;
    }
    gt = __reduce_add_sync(~0u, gt);
    eq = __reduce_add_sync(~0u, eq);
    if (!lane) { hist[0][warp] = gt; hist[1][warp] = eq; }
    __syncthreads();
    gt = 0;
    eq = K - rank;
    for (int w = 0; w < warp; ++w) { gt += hist[0][w]; eq += hist[1][w]; }
    for (int i = start; i < end; i += 32) {
        int b = i + lane;
        unsigned key = b < end ? __float_as_uint(scores[b]) : 0;
        unsigned high = __ballot_sync(~0u, b < end && key > threshold);
        unsigned ties = __ballot_sync(~0u, b < end && key == threshold);
        unsigned lower = (1u << lane) - 1;
        int slot = key > threshold ? gt + __popc(high & lower) : eq + __popc(ties & lower);
        if (b < end && key >= threshold && slot < K)
            for (int j = 0; j < 4; ++j) dst[4*slot+j] = 4*b+j;
        gt += __popc(high);
        eq += __popc(ties);
    }
    if (!tid) {
        counts[t] = 4*K + len%4;
        for (int j = 0; j < len%4; ++j) dst[4*K+j] = 4*n+j;
    }
}

int main() {
    constexpr int rows = 512;
    float* scores;
    int *dst, *counts;
    CHECK(cudaMalloc(&scores, rows * stride * sizeof(float)));
    CHECK(cudaMalloc(&dst, rows * S * sizeof(int)));
    CHECK(cudaMalloc(&counts, rows * sizeof(int)));
    cudaEvent_t a,b;
    CHECK(cudaEventCreate(&a));
    CHECK(cudaEventCreate(&b));
    std::mt19937 rng(123);
    std::vector<float> input(rows * stride);
    // Synthetic four-head scores, including zero mass from the ReLU.
    std::normal_distribution<float> normal;
    for (auto& x : input) {
        x = 0;
        for (int h=0; h<4; ++h) x += std::max(0.f,normal(rng));
    }
    std::fill_n(input.begin()+stride, stride, 0.f);
    for (int i = 0; i < stride; ++i) input[2*stride+i] = float(i%5);
    CHECK(cudaMemcpy(scores,input.data(),input.size()*sizeof(float),cudaMemcpyHostToDevice));
    for (int batch : {1, rows}) for (int context : {2563,4096,16384,65536,262144}) {
        int pos = context - batch;
        auto measure = [&](auto launch) {
            launch();
            float samples[5];
            for (auto& us : samples) {
                CHECK(cudaEventRecord(a));
                int reps = batch == 1 ? 50 : 5;
                for (int i=0; i<reps; ++i) launch();
                CHECK(cudaEventRecord(b));
                CHECK(cudaEventSynchronize(b));
                float ms;
                CHECK(cudaEventElapsedTime(&ms,a,b));
                us = ms*1000/reps;
            }
            std::sort(samples,samples+5);
            return samples[2];
        };
        float old = measure([&]{ qwen4::qsa_indexer_topk_select_kernel<<<batch,256>>>(
            scores,nullptr,pos,batch,K,stride,dst,counts); });
        std::vector<int> baseline(batch*S), repeat(batch*S);
        CHECK(cudaMemcpy(baseline.data(),dst,baseline.size()*sizeof(int),cudaMemcpyDeviceToHost));
        qwen4::qsa_indexer_topk_select_kernel<<<batch,256>>>(
            scores,nullptr,pos,batch,K,stride,dst,counts);
        CHECK(cudaMemcpy(repeat.data(),dst,repeat.size()*sizeof(int),cudaMemcpyDeviceToHost));
        int changed = 0, changed_set = 0;
        for (int t=0;t<batch;++t) {
            auto a0 = baseline.begin()+t*S, b0 = repeat.begin()+t*S;
            changed += !std::equal(a0,a0+4*K,b0);
            std::sort(a0,a0+4*K);
            std::sort(b0,b0+4*K);
            changed_set += !std::equal(a0,a0+4*K,b0);
        }
        auto validate = [&] {
            std::vector<int> out(batch*S), sizes(batch);
            CHECK(cudaMemcpy(out.data(),dst,out.size()*sizeof(int),cudaMemcpyDeviceToHost));
            CHECK(cudaMemcpy(sizes.data(),counts,batch*sizeof(int),cudaMemcpyDeviceToHost));
            for (int t=0; t<batch; ++t) {
                int len = pos+t+1;
                assert(sizes[t] == 4*K + len%4);
                std::vector<int> ids(len/4);
                std::iota(ids.begin(),ids.end(),0);
                auto score = input.data()+t*stride;
                std::partial_sort(ids.begin(),ids.begin()+K,ids.end(),[&](int i,int j){
                    return score[i]==score[j] ? i<j : score[i]>score[j];
                });
                auto first = out.begin()+t*S;
                float threshold = score[ids[K-1]];
                auto ties = std::find_if(ids.begin(),ids.begin()+K,[&](int i){
                    return score[i] == threshold;
                });
                std::sort(ids.begin(),ties);
                for (int i=0; i<K; ++i)
                    for (int j=0;j<4;++j) assert(first[4*i+j]==4*ids[i]+j);
                for (int j=4*K; j<sizes[t]; ++j) assert(first[j]==len/4*4+j-4*K);
            }
        };
        float plain = measure([&]{radix<false><<<batch,256>>>(scores,pos,dst,counts);});
        validate();
        float combined = measure([&]{radix<true><<<batch,256>>>(scores,pos,dst,counts);});
        validate();
        printf("rows=%d ctx=%d us baseline=%.2f radix=%.2f combined=%.2f CPU exact, baseline changed rows=%d sets=%d\n",
               batch,context,old,plain,combined,changed,changed_set);
    }
    CHECK(cudaEventDestroy(a));
    CHECK(cudaEventDestroy(b));
    CHECK(cudaFree(scores));
    CHECK(cudaFree(dst));
    CHECK(cudaFree(counts));
}
