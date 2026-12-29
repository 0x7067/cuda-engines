#pragma once

// One plan per MoE layer. All selected rows share the same expert table.
// A step can stage at most nscratch distinct misses. Beyond that the
// descriptor points directly at the same immutable, mapped host weights.
struct NemoSource { const uint8_t* ptr; int vectors; };
struct NemoPlan {
    int count;
    int2 miss[HIST_SLOTS * TOPK];
    int used[HIST_SLOTS * TOPK];
};
__global__ void nemo_plan(const ncx::ExpDesc* hot, const NemoSource* cold, const int* ids,
                          int n, ncx::ExpDesc* table, NemoPlan* plan, int* next,
                          uint8_t* scratch, size_t stride, int capacity) {
    const int i = threadIdx.x;
    __shared__ int misses;
    __shared__ int key[HIST_SLOTS * TOPK];
    if (!i) misses = 0;
    if (i < n) key[i] = ids[i];
    __syncthreads();
    if (i < n) {
        const int e = key[i];
        bool first = true;
        for (int j = 0; j < i; ++j) first &= key[j] != e;
        auto d = hot[e];
        plan->used[i] = (first && d.base) ? e : -1;
        if (first) {
            if (!d.base) {
                const int slot = atomicAdd(next, 1);
                plan->miss[atomicAdd(&misses, 1)] = make_int2(e, slot);
                d.base = slot < capacity ? scratch + slot * stride : cold[e].ptr;
            }
            table[e] = d;
        }
    }
    __syncthreads();
    if (!i) plan->count = misses;
}
__global__ void nemo_stage(const NemoSource* cold, const NemoPlan* plan,
                           uint8_t* scratch, size_t stride, int capacity) {
    for (int j = 0; j < plan->count; ++j) {
        const int2 m = plan->miss[j];
        if (m.y >= capacity) continue;
        auto src = cold[m.x];
        auto dst = reinterpret_cast<uint4*>(scratch + m.y * stride);
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < src.vectors; i += blockDim.x * gridDim.x)
            dst[i] = reinterpret_cast<const uint4*>(src.ptr)[i];
    }
}
