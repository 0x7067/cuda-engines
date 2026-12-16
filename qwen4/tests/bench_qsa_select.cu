// Standalone SM86 research benchmark. Link with build/kernels.o for the serving baseline.
#include "config.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>

namespace qwen4 {
void launch_qsa_indexer_radix(const float* scores, const int32_t* d_pos,
                              int pos, int T, int budget, int stride,
                              int32_t* dst, int32_t* counts, cudaStream_t s);
__global__ void qsa_indexer_topk_select_kernel(const float*, const int*, int, int,
                                               int, int, int*, int*);
}
constexpr int K = qwen4::ModelConfig::IDX_BUDGET_BLOCKS;
constexpr int S = qwen4::ModelConfig::IDX_MAX_SELECTED;
constexpr int stride = 65536;

#define CHECK(call) do { auto err = (call); if (err != cudaSuccess) { \
    fprintf(stderr, "%d: %s\n", __LINE__, cudaGetErrorString(err)); exit(1); } } while (0)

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
        // CPU partial sort, then the attention order (strict winners
        // in block order, followed by boundary ties in block order).
        std::vector<int> sizes(batch), out(batch*S), expected(batch*S, -1);
        for (int t=0; t<batch; ++t) {
            int len = pos+t+1;
            std::vector<int> ids(len/4);
            std::iota(ids.begin(),ids.end(),0);
            auto score = input.data()+t*stride;
            std::partial_sort(ids.begin(),ids.begin()+K,ids.end(),[&](int i,int j){
                return score[i]==score[j] ? i<j : score[i]>score[j];
            });
            auto first = expected.begin()+t*S;
            float threshold = score[ids[K-1]];
            auto ties = std::find_if(ids.begin(),ids.begin()+K,[&](int i){
                return score[i] == threshold;
            });
            std::sort(ids.begin(),ties);
            for (int i=0; i<K; ++i)
                for (int j=0;j<4;++j) first[4*i+j] = 4*ids[i]+j;
            for (int j=0; j<len%4; ++j) first[4*K+j] = len/4*4+j;
        }
        auto launch = [&](bool radix) {
            if (radix)
                qwen4::launch_qsa_indexer_radix(scores,nullptr,pos,batch,K,stride,dst,counts,nullptr);
            else
                qwen4::qsa_indexer_topk_select_kernel<<<batch,256>>>(
                    scores,nullptr,pos,batch,K,stride,dst,counts);
        };
        const int reps = batch == 1 ? 50 : 5;
        std::array<double,5> samples[2];
        for (int pair=0; pair<=5; ++pair) for (int order=0; order<2; ++order) {
            int radix = (order+pair)%2;
            CHECK(cudaMemset(dst,0xff,out.size()*sizeof(int)));
            CHECK(cudaMemset(counts,0xff,batch*sizeof(int)));
            CHECK(cudaEventRecord(a));
            for (int i=0; i<reps; ++i) launch(radix);
            CHECK(cudaEventRecord(b));
            CHECK(cudaEventSynchronize(b));
            float ms;
            CHECK(cudaEventElapsedTime(&ms,a,b));
            CHECK(cudaMemcpy(out.data(),dst,out.size()*sizeof(int),cudaMemcpyDeviceToHost));
            CHECK(cudaMemcpy(sizes.data(),counts,batch*sizeof(int),cudaMemcpyDeviceToHost));
            for (int t=0;t<batch;++t) {
                auto first = out.begin()+t*S;
                if (sizes[t] != 4*K+(pos+t+1)%4 ||
                    !std::equal(first,first+S,expected.begin()+t*S)) {
                    fprintf(stderr, "QSA mismatch rows=%d ctx=%d row=%d radix=%d\n",
                            batch,context,t,radix);
                    return 1;
                }
            }
            if (pair) {
                double us = samples[radix][pair-1] = double(ms)*1000/reps;
                printf("qsa rows=%d ctx=%d pair=%d order=%d radix=%d calls=%d us=%.6f EXACT\n",
                       batch,context,pair,order,radix,reps,us);
            }
        }
        for (auto& v : samples) std::sort(v.begin(), v.end());
        printf("rows=%d ctx=%d median us binary=%.6f radix=%.6f CPU exact\n",
               batch,context,samples[0][2],samples[1][2]);
    }
    CHECK(cudaEventDestroy(a));
    CHECK(cudaEventDestroy(b));
    CHECK(cudaFree(scores));
    CHECK(cudaFree(dst));
    CHECK(cudaFree(counts));
}
