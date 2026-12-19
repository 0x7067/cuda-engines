#include "project.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <vector>

#define CHECK(x) do { auto e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e)); exit(1); } } while (0)

using namespace glimmer;
float * upload(const std::vector<float> & a) {
    float * d;
    CHECK(cudaMalloc(&d, a.size()*sizeof(float)));
    CHECK(cudaMemcpy(d, a.data(), a.size()*sizeof(float), cudaMemcpyHostToDevice));
    return d;
}

int main(int argc, char ** argv) {
    if (argc != 2) return 2;
    std::vector<float> v(width*writers), x(width*512), g(width);
    if (!std::ifstream(argv[1], std::ios::binary).read((char*)v.data(), v.size()*sizeof(float))) return 2;
    std::mt19937 rng(17);
    for (auto & f : x) f = std::normal_distribution<float>()(rng);
    for (auto & f : g) f = std::uniform_real_distribution<float>(0.1f, 2.f)(rng);
    auto dv = upload(v), dx = upload(x), dg = upload(g), out = upload(x);
    cudaEvent_t start, end;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&end));
    for (int rows : {1, 8, 512}) {
        std::vector<float> a(width*rows), b(width*rows);
        for (int w = 0; w < (rows == 1 ? writers : 2); ++w) {
            for (bool split : {false,true}) {
                launch(split, rows, nullptr, dx, dv+w*width, dg, out);
                CHECK(cudaMemcpy((split ? a : b).data(), out, a.size()*sizeof(float), cudaMemcpyDeviceToHost));
            }
            if (memcmp(a.data(), b.data(), a.size()*sizeof(float))) return 3;
            for (int r = 0; r < rows; ++r) {
                double dot = 0, ss = 0;
                for (int i=0;i<width;++i) dot += double(x[r*width+i])*v[w*width+i];
                auto y = [&](int i){ return x[r*width+i]-dot*v[w*width+i]; };
                for (int i=0;i<width;++i) ss += y(i)*y(i);
                for (int i=0;i<width;++i)
                    if (!(std::abs(y(i)*g[i]/std::sqrt(ss/width+1e-8)-a[r*width+i]) < 1e-5)) return 4;
            }
        }
        std::vector<float> times[2];
        for (int j=0;j<18;++j) {
            bool split = j%2;
            CHECK(cudaEventRecord(start));
            for (int w=0;w<writers;++w) launch(split, rows, nullptr, dx, dv+w*width, dg, out);
            CHECK(cudaEventRecord(end));
            CHECK(cudaEventSynchronize(end));
            float ms;
            CHECK(cudaEventElapsedTime(&ms, start, end));
            if (j>=4) times[split].push_back(ms);
        }
        for (auto & t : times) std::sort(t.begin(), t.end());
        printf("%d rows EXACT, 104 writers split %.4f ms fused %.4f ms %.2fx\n",
               rows, times[1][3], times[0][3], times[1][3]/times[0][3]);
    }
}
