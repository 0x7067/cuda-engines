#include "select.cuh"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
#include <cstdlib>

#define CK(x) do {auto status=(x); if(status!=cudaSuccess) {fprintf(stderr,"%s: %s\n",#x,cudaGetErrorString(status)); std::exit(1);}}while(0)
int main() {
    constexpr int n=202048, maxrows=24;
    float *x,*h;
    glimmer_peak *parts;
    int *ids;
    CK(cudaMalloc(&x,size_t(n)*maxrows*sizeof(float)));
    CK(cudaHostAlloc(&h,size_t(n)*maxrows*sizeof(float),cudaHostAllocDefault));
    CK(cudaMalloc(&parts,64*maxrows*sizeof(glimmer_peak)));
    CK(cudaMalloc(&ids,maxrows*sizeof(int)));
    int answer[maxrows], ref[maxrows];
    std::mt19937 rng(42);
    std::normal_distribution<float> d;
    for(int rep=0;rep<8;rep++) {
        for(int i=0;i<maxrows;i++) {
            float *p=h+i*n;
            std::generate_n(p,n,[&]{return d(rng);});
            const int r=rng()%n;
            switch((rep+i)%13){
            case 1:p[r]=INFINITY;break;
            case 2:p[r]=-INFINITY;break;
            case 3:p[r]=NAN;break;
            case 4:p[0]=p[n-1]=1.e30f;break;
            case 5:p[0]=p[256]=1.e30f;break;
            case 6:p[0]=p[1]=1.e30f;break;
            case 7:p[0]=p[1]=1.e20f;p[n-1]=2.e20f;break;
            case 8:std::fill_n(p,n,-0.f);p[0]=0.f;break;
            case 9:std::fill_n(p,n,-2.f);p[n-1]=-1.f;break;
            case 10:std::fill_n(p,n,1.f);p[4095]=2.f;break;
            case 11:std::fill_n(p,n,1.f);p[4096]=2.f;break;
            }
            const bool finite=std::all_of(p,p+n,[](float v){return std::isfinite(v);});
            auto *best=std::max_element(p,p+n);
            ref[i]=finite && std::count(p,p+n,*best)==1 ? int(best-p):-1;
        }
        CK(cudaMemcpy(x,h,size_t(n)*maxrows*sizeof(float),cudaMemcpyHostToDevice));
        glimmer_launch(nullptr,x,n,maxrows,parts,ids);
        CK(cudaMemcpy(answer,ids,sizeof(answer),cudaMemcpyDeviceToHost));
        for(int i=0;i<maxrows;i++) if(ref[i]!=answer[i]){
            fprintf(stderr,"case %d row %d: GPU %d CPU %d\n",rep,i,answer[i],ref[i]);return 1;
        }
    }
    puts("192 rows CPU/GPU exact");
    for(int rows:{1,4,8,12,16,20,24}){
        for(int mode=0;mode<2;mode++){
            const auto t=std::chrono::steady_clock::now();
            for(int i=0;i<60;i++){
                if(mode) {
                    glimmer_launch(nullptr,x,n,rows,parts,ids);
                    CK(cudaMemcpyAsync(answer,ids,rows*sizeof(int),cudaMemcpyDeviceToHost,nullptr));
                }else{
                    CK(cudaMemcpyAsync(h,x,size_t(n)*rows*sizeof(float),cudaMemcpyDeviceToHost,nullptr));
                }
                CK(cudaStreamSynchronize(nullptr));
            }
            const double us=std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count()*1e6/60;
            printf("%d %s %.2f us\n",rows,mode?"compact":"dense",us);
        }
    }
    CK(cudaFree(ids)); CK(cudaFree(parts)); CK(cudaFree(x)); CK(cudaFreeHost(h));
}
