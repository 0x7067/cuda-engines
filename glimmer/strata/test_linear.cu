// Synthetic resident SM86 verifier jobs. No model files required.
// --save FILE writes the six auto-dispatch outputs. Link a second build
// against the candidate linear.o and use --check FILE to check that path too.
#include "glimmer/kernels/linear.cuh"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <vector>

using namespace glimmer;
using namespace glimmer::linear;
#define CU(expr) do { auto rc=(expr); if (rc!=cudaSuccess) { \
    fprintf(stderr,"%s: %s\n",#expr,cudaGetErrorString(rc)); exit(2); } } while (0)

struct Arena {
    std::vector<void*> buffers;
    template<class T> T* alloc(size_t n) {
        T* p;
        CU(cudaMalloc(&p,n*sizeof(T)));
        buffers.push_back(p);
        return p;
    }
    template<class T> T* upload(const std::vector<T>& x) {
        T* p=alloc<T>(x.size());
        CU(cudaMemcpy(p,x.data(),x.size()*sizeof(T),cudaMemcpyHostToDevice));
        return p;
    }
    ~Arena() { for(auto p:buffers) CU(cudaFree(p)); }
};

constexpr int H=6656, I=19968, M=16;
struct Shape {
    const char* name;
    int k,count,n[4];
};
constexpr Shape shapes[]={
    {"gate_up",H,2,{I,I}},
    {"qkvg",H,4,{4096,256,256,4096}},
    {"down",I,1,{H}},
    {"o",4096,1,{H}},
};

bool bench(const Shape& shape,bool edited,std::ofstream& save,std::ifstream& check) {
    Arena arena;
    std::mt19937 rng(20261220);
    Job j;
    j.count=shape.count;
    j.swiglu=j.single_silu=j.count==2;
    j.split=j.swiglu?1:4;
    j.compact=j.split>1;
    j.quarters=j.count==1;
    j.half_sums=arena.alloc<int>(4*M);
    int width=0;
    for(int w=0;w<j.count;w++) {
        Layout l{shape.n[w],shape.k,0};
        std::vector<uint32_t> codes(l.bytes()/4);
        for(auto& x:codes) x=rng();
        std::vector<Params> params(l.entries());
        for(auto& x:params) {
            x.scale=__half_as_ushort(__float2half((32+int(rng()%96))/16384.f));
            x.offset=__half_as_ushort(__float2half(-6.f-(rng()%256)/64.f));
        }
        j.w[w]={l,reinterpret_cast<uint8_t*>(arena.upload(codes)),arena.upload(params)};
        if(!j.swiglu||w==0) width+=l.n;
    }
    std::vector<bf> x(M*shape.k);
    for(auto& a:x) a=bf((int(rng()%4095)-2047)/1024.f);
    j.a={arena.alloc<int8_t>(x.size()),arena.alloc<half>(M),arena.alloc<int>(x.size()/256)};
    CU(quantize(arena.upload(x),M,shape.k,0,j.a));
    const size_t bytes=M*width*(edited?sizeof(float):sizeof(bf));
    auto output=arena.alloc<uint8_t>(bytes);
    if(edited) j.out=reinterpret_cast<float*>(output);
    else if(j.count==4) {
        bf* ptr=reinterpret_cast<bf*>(output);
        for(int w=0;w<4;w++) {
            j.direct[w]=ptr;
            ptr+=M*shape.n[w];
        }
    } else j.rounded=reinterpret_cast<bf*>(output);

    constexpr int tiles[]={0,16,32,64};
    constexpr int batch=16;
    size_t scratch_bytes=1;
    for(int tile:tiles) {
        j.tile=tile;
        scratch_bytes=std::max(scratch_bytes,workspace(j));
    }
    auto scratch=arena.alloc<uint8_t>(scratch_bytes);
    std::vector<uint8_t> expected(bytes),actual(bytes);
    cudaStream_t stream;
    CU(cudaDeviceSynchronize());
    CU(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    cudaEvent_t start,end;
    CU(cudaEventCreate(&start));
    CU(cudaEventCreate(&end));
    cudaGraphExec_t exec[4];
    for(int i=0;i<4;i++) {
        j.tile=tiles[i];
        cudaGraph_t graph;
        CU(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
        for(int b=0;b<batch;b++) CU(launch(j,scratch,scratch_bytes,stream));
        CU(cudaStreamEndCapture(stream,&graph));
        CU(cudaGraphInstantiate(&exec[i],graph,0));
        CU(cudaGraphDestroy(graph));
    }
    std::vector<float> us[4];
    bool exact[4]={true,true,true,true};
    for(int rep=0;rep<13;rep++) {
        for(int z=0;z<4;z++) {
            int i=(z+rep)%4;
            if(rep<=1) CU(cudaMemsetAsync(output,rep?0xaa:0x55,bytes,stream));
            CU(cudaEventRecord(start,stream));
            CU(cudaGraphLaunch(exec[i],stream));
            CU(cudaEventRecord(end,stream));
            CU(cudaEventSynchronize(end));
            float ms;
            CU(cudaEventElapsedTime(&ms,start,end));
            if(rep) us[i].push_back(ms*1000/batch);
            if(rep<=1||rep==12) {
                CU(cudaMemcpy(actual.data(),output,bytes,cudaMemcpyDeviceToHost));
                if(!rep&&!i) {
                    if(check.is_open()) {
                        if(!check.read(reinterpret_cast<char*>(expected.data()),bytes)) exit(2);
                    } else expected=actual;
                    if(save.is_open()&&!save.write(reinterpret_cast<char*>(expected.data()),bytes)) exit(2);
                }
                exact[i]&=actual==expected;
            }
        }
    }
    bool valid=true;
    for(int i=0;i<4;i++) {
        CU(cudaGraphExecDestroy(exec[i]));
        std::sort(us[i].begin(),us[i].end());
        printf("%s %s tile=%d %s us=%.3f\n",shape.name,edited?"fp32":"bf16",tiles[i],
               exact[i]?"EXACT":"DIFF",(us[i][5]+us[i][6])/2);
        valid&=exact[i];
    }
    fflush(stdout);
    CU(cudaStreamDestroy(stream));
    CU(cudaEventDestroy(start));
    CU(cudaEventDestroy(end));
    return valid;
}

int main(int argc,char** argv) {
    std::ofstream save;
    std::ifstream check;
    if(argc==3&&!strcmp(argv[1],"--save")) {
        save.open(argv[2],std::ios::binary);
        if(!save) return 2;
    } else if(argc==3&&!strcmp(argv[1],"--check")) {
        check.open(argv[2],std::ios::binary);
        if(!check) return 2;
    } else if(argc!=1) return 2;
    bool valid=true;
    for(auto& shape:shapes) {
        valid&=bench(shape,false,save,check);
        if(shape.count==1) valid&=bench(shape,true,save,check);
    }
    if(check.is_open()&&check.peek()!=EOF) return 2;
    if(save.is_open()&&!save.flush()) return 2;
    return valid?0:1;
}
