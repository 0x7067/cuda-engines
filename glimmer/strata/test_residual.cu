// Compare the previous FP32 temporary + BF16 add against the Strata writer.
// Pass the verified edit file. This benchmark never loads model weights.
#include "../project.cuh"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <vector>

using namespace glimmer;
using B = __nv_bfloat16;
#define CU(expr) do { auto status = (expr); if (status != cudaSuccess) { \
    fprintf(stderr, "%s: %s\n", #expr, cudaGetErrorString(status)); exit(1); } } while (0)

__global__ void add_writer(B* res, const float* output) {
    int i = blockIdx.x * 256 + threadIdx.x;
    res[i] = B(float(res[i]) + float(B(output[i])));
}

__global__ void compare(const B* a, const B* b, int* error, int w) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (__bfloat16_as_ushort(a[i]) != __bfloat16_as_ushort(b[i]))
        atomicMin(error, w);
}

template<class T> T* upload(const std::vector<T>& host) {
    T* device;
    CU(cudaMalloc(&device, host.size() * sizeof(T)));
    CU(cudaMemcpy(device, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
    return device;
}

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    std::vector<float> v(writers * width), gain(v.size()), x(128 * width);
    if (!std::ifstream(argv[1], std::ios::binary).read((char*)v.data(), v.size()*sizeof(float))) return 2;
    std::vector<B> initial(x.size());
    std::mt19937 rng(433);
    std::normal_distribution<float> normal;
    for (auto& f : x) f = normal(rng);
    for (auto& f : initial) f = B(normal(rng));
    for (auto& f : gain) f = float(B(1.f + .25f * normal(rng)));
    auto dx = upload(x), tmp = upload(x), dv = upload(v), dg = upload(gain);
    B *res[] = {upload(initial), upload(initial)};
    auto seed = upload(initial);
    auto bad = upload(std::vector<int>{writers});
    cudaStream_t st;
    cudaEvent_t start, end;
    CU(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    CU(cudaEventCreate(&start));
    CU(cudaEventCreate(&end));
    for (int rows : {1, 8, 16, 128}) {
        auto reset = [&](int mode) {
            CU(cudaMemcpyAsync(res[mode], seed, rows * width * sizeof(B), cudaMemcpyDeviceToDevice, st));
        };
        auto run = [&](int mode, int w) {
            if (mode) {
                writer<true,true,true><<<rows,threads,0,st>>>(dx,dv+w*width,dg+w*width,res[1]);
            } else {
                launch(false,rows,st,dx,dv+w*width,dg+w*width,tmp);
                add_writer<<<rows*width/256,256,0,st>>>(res[0],tmp);
            }
        };
        auto check = [&] {
            int first;
            CU(cudaStreamSynchronize(st));
            CU(cudaMemcpy(&first,bad,sizeof(int),cudaMemcpyDeviceToHost));
            if (first != writers) {
                fprintf(stderr, "mismatch rows=%d writer=%d\n", rows, first);
                exit(1);
            }
        };
        reset(0);
        reset(1);
        for (int w = 0; w < writers; ++w) {
            run(0,w);
            run(1,w);
            compare<<<rows*width/256,256,0,st>>>(res[0],res[1],bad,w);
        }
        check();
        cudaGraphExec_t graph[2];
        for (int mode : {0,1}) {
            cudaGraph_t capture;
            CU(cudaStreamBeginCapture(st,cudaStreamCaptureModeThreadLocal));
            for (int w = 0; w < writers; ++w) run(mode,w);
            CU(cudaStreamEndCapture(st,&capture));
            CU(cudaGraphInstantiate(&graph[mode],capture,0));
            CU(cudaGraphDestroy(capture));
        }
        std::vector<float> ms[2];
        for (int rep = 0; rep < 18; ++rep) {
            for (int j : {0,1}) {
                int mode = j ^ (rep & 1);
                reset(mode);
                CU(cudaEventRecord(start,st));
                CU(cudaGraphLaunch(graph[mode],st));
                CU(cudaEventRecord(end,st));
                CU(cudaEventSynchronize(end));
                float elapsed;
                CU(cudaEventElapsedTime(&elapsed,start,end));
                if (rep >= 2) ms[mode].push_back(elapsed);
            }
            compare<<<rows*width/256,256,0,st>>>(res[0],res[1],bad,writers-1);
            check();
        }
        for (auto exec : graph) CU(cudaGraphExecDestroy(exec));
        auto median = [](std::vector<float>& samples) {
            std::sort(samples.begin(), samples.end());
            return .5f * (samples[7]+samples[8]);
        };
        float a = median(ms[0]), b = median(ms[1]);
        printf("rows=%d EXACT old_ms=%.6f fused_ms=%.6f speedup=%.3fx\n", rows, a, b, a/b);
    }
}
