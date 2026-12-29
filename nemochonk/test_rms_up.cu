#include "nc_kernels.cuh"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>

using namespace strata::nemochonk;
using bf16 = __nv_bfloat16;
constexpr int K = 768, N = 3072, L = 28, T = 3;
constexpr float eps = 1e-5f;
#define CK(x) do { auto e = (x); if (e != cudaSuccess) { fprintf(stderr,"%s:%d %s: %s\n",__FILE__,__LINE__,#x,cudaGetErrorString(e)); std::exit(1); } } while(0)

__global__ void initialize(bf16* data, int count, int base) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        unsigned v = i + base;
        v = (v ^ (v >> 16)) * 0x7feb352du;
        v = (v ^ (v >> 15)) * 0x846ca68bu;
        float x = float(int(v >> 8) - (1 << 23)) * 0x1p-23f;
        data[i] = __float2bfloat16(x);
    }
}

bf16* allocate(int count, int base) {
    bf16* p;
    CK(cudaMalloc(&p, sizeof(bf16) * count));
    initialize<<<(count + 255) / 256, 256>>>(p, count, base);
    CK(cudaGetLastError());
    return p;
}

int main() {
    auto x = allocate(L*T*K, 65301), w = allocate(L*K, 1);
    auto up = allocate(L*N*K, 15031), norm = allocate(T*K, 1741);
    auto ref = allocate(L*T*N, 21), got = allocate(L*T*N, 52);
    CK(cudaMemset(x, 0, sizeof(bf16)*K));
    CK(cudaDeviceSynchronize());
    cudaStream_t stream;
    CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    for (int m = 1; m <= T; ++m) {
        auto graph = [&](bool fused) {
            cudaGraph_t captured;
            cudaGraphExec_t executable;
            CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            for (int l = 0; l < L; ++l) {
                auto row = x + l*T*K, weight = w + l*K, mat = up + l*N*K;
                if (fused)
                    nc_rmsnorm_up_fused(row, weight, mat, got + l*m*N, m, N, eps, stream);
                else {
                    nc_rmsnorm_bf16(row, weight, norm, m, K, eps, stream);
                    nc_bf16_linear(nullptr, norm, mat, ref + l*m*N, m, N, K, stream, nullptr);
                }
            }
            CK(cudaStreamEndCapture(stream, &captured));
            CK(cudaGraphInstantiate(&executable, captured, 0));
            CK(cudaGraphDestroy(captured));
            return executable;
        };
        cudaGraphExec_t paths[] = {graph(false), graph(true)};
        for (auto path : paths) CK(cudaGraphLaunch(path, stream));
        CK(cudaStreamSynchronize(stream));
        std::vector<unsigned short> a(L*m*N), b(L*m*N);
        CK(cudaMemcpy(a.data(), ref, a.size()*sizeof(bf16), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(b.data(), got, b.size()*sizeof(bf16), cudaMemcpyDeviceToHost));
        if (a != b) {
            auto i = std::mismatch(a.begin(),a.end(),b.begin()).first - a.begin();
            fprintf(stderr, "m=%d index=%td ref=0x%04x got=0x%04x\n", m, i, a[i], b[i]);
            return 1;
        }
        cudaEvent_t start, end;
        CK(cudaEventCreate(&start));
        CK(cudaEventCreate(&end));
        float total[2] = {};
        const int iterations = 48;
        for (int p : {0,1,1,0,1,0,0,1}) {
            CK(cudaGraphLaunch(paths[p], stream));
            CK(cudaEventRecord(start, stream));
            for (int i = 0; i < iterations; ++i) CK(cudaGraphLaunch(paths[p], stream));
            CK(cudaEventRecord(end, stream));
            CK(cudaEventSynchronize(end));
            float ms;
            CK(cudaEventElapsedTime(&ms, start, end));
            total[p] += ms * 1000 / (4 * iterations);
        }
        printf("M=%d EXACT %zu bf16 outputs, 28 layers (us) original %.2f fused %.2f gain %+.2f%%\n",
               m, a.size(), total[0], total[1], (1.f-total[1]/total[0])*100);
        CK(cudaEventDestroy(start));
        CK(cudaEventDestroy(end));
        for (auto path : paths) CK(cudaGraphExecDestroy(path));
    }
    for (auto p : {x,w,up,norm,ref,got}) CK(cudaFree(p));
    CK(cudaStreamDestroy(stream));
}
