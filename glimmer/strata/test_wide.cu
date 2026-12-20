// Compare the two global attention paths after cache preparation, including A8 outputs.
#include "glimmer/kernels/attn_prep.cuh"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace glimmer::target {
void wide_attention(Cache,const B*,const B*,B*,Partial*,Quant,cudaStream_t);
}
using namespace glimmer::target;
#define CU(expr) do { auto e=(expr); if(e!=cudaSuccess){fprintf(stderr,"%d: %s\n",__LINE__,cudaGetErrorString(e));exit(1);} } while(0)
template<class T> T* alloc(size_t n){
    T* p;
    CU(cudaMalloc(&p,n*sizeof(T)));
    return p;
}
__device__ unsigned mix(unsigned v){
    v ^= v >> 16; v *= 0x7feb352d; v ^= v >> 15; v *= 0x846ca68b; return v ^ (v >> 16);
}
__global__ void fill(KV32* k,KV32* v,int n,B* q,B* gate){
    int i=blockIdx.x*256+threadIdx.x;
    if(i<n){
        for(auto a:{k+i,v+i}){
            unsigned seed=2*i+(a==k+i);
            for(int j=0;j<16;++j)a->bits[j]=mix(seed*16+j);
            a->scale=__float2half((1+mix(seed)%32)*.012f);
            a->offset=__float2half(-8.f+(int(mix(seed+1)%128)-64)*.01f);
        }
    }
    if(i<128*4096){
        q[i]=B((int(mix(i)%1024)-512)*.004f);
        gate[i]=B((int(mix(i+3)%1024)-512)*.008f);
    }
}
__global__ void check_guard(const unsigned char* data,int* bad){
    if(data[blockIdx.x*256+threadIdx.x]!=0xa5)atomicExch(bad,1);
}
int main(int argc,char**argv){
    const int cap=argc>1?atoi(argv[1]):1048576;
    if(cap<65536 || cap>1048576 || (cap&(cap-1)))return 2;
    auto k=alloc<KV32>(cap*8),v=alloc<KV32>(cap*8);
    auto q=alloc<B>(128*4096),gate=alloc<B>(128*4096);
    auto p=alloc<Partial>(size_t(128)*32*(cap/1024));
    auto pos=alloc<int>(1);
    struct Result{
        B out[128*4096];
        signed char a[128*4096];
        half scale[128];
        int sum[128*16];
        float amax[128];
    };
    auto result=alloc<Result>(2);
    CU(cudaMemset(result,0,sizeof(Result)*2));
    fill<<<cap/32,256>>>(k,v,cap*8,q,gate);
    CU(cudaDeviceSynchronize());
    cudaEvent_t begin,end;
    CU(cudaEventCreate(&begin)); CU(cudaEventCreate(&end));
    for(int bucket=65536;bucket<=cap;bucket*=2){
        Cache c{k,v,pos,bucket,32,true};
        auto run=[&](int mode){
            auto r=result+mode;
            Quant z{r->a,r->scale,r->sum,r->amax,0};
            if(mode)wide_attention(c,q,gate,r->out,p,z,nullptr);
            else attention(c,128,1024,q,gate,r->out,p,z,nullptr);
            CU(cudaGetLastError());
        };
        for(int at:{0,bucket/2+7,bucket-128}){
            CU(cudaMemcpy(pos,&at,sizeof(at),cudaMemcpyHostToDevice));
            run(0);
            const size_t used=size_t(96)*32*(bucket/1024);
            const size_t extra=size_t(32)*32*(bucket/1024);
            CU(cudaMemset(p+used,0xa5,extra*sizeof(Partial)));
            run(1);
            // The reference has 128 rows of scratch. The new worker only
            // allocates 96. Check the entire unused suffix on the device.
            int* bad=alloc<int>(1);
            CU(cudaMemset(bad,0,sizeof(int)));
            check_guard<<<extra*sizeof(Partial)/256,256>>>((unsigned char*)(p+used),bad);
            int changed;
            CU(cudaMemcpy(&changed,bad,sizeof(int),cudaMemcpyDeviceToHost));
            CU(cudaFree(bad));
            if(changed){fprintf(stderr,"scratch overflow\n");return 1;}
            std::vector<unsigned char> data(2*sizeof(Result));
            CU(cudaMemcpy(data.data(),result,data.size(),cudaMemcpyDeviceToHost));
            for(size_t i=0;i<sizeof(Result);i++)if(data[i]!=data[sizeof(Result)+i]){
                fprintf(stderr,"bucket %d pos %d mismatch at byte %zu\n",bucket,at,i);return 1;
            }
            if(!at)continue; // Empty prefix is a correctness check only.
            std::vector<float> times[2];
            for(int rep=0;rep<8;rep++)for(int j=0;j<2;j++){
                int mode=j^(rep&1);
                CU(cudaEventRecord(begin));run(mode);CU(cudaEventRecord(end));
                CU(cudaEventSynchronize(end));
                float ms;
                CU(cudaEventElapsedTime(&ms,begin,end));
                times[mode].push_back(ms);
            }
            for(auto& t:times)std::sort(t.begin(),t.end());
            float a=(times[0][3]+times[0][4])/2,b=(times[1][3]+times[1][4])/2;
            printf("%d %d EXACT %.4f %.4f %.3fx\n",bucket,at,a,b,a/b);
            fflush(stdout);
        }
    }
}
