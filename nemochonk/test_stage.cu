#include "ncx_kernels.hpp"
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>

constexpr int HIST_SLOTS = 8, TOPK = 10;
#include "stage.cuh"

#define CHECK(call) do { auto err = (call); if (err != cudaSuccess) { \
    std::fprintf(stderr, "%s:%d %s failed: %s\n", __FILE__, __LINE__, #call, cudaGetErrorString(err)); \
    std::exit(2); } } while (0)

template<class T> T* shared_array(int n) {
    T* p;
    CHECK(cudaMallocManaged(&p, sizeof(T) * n));
    return p;
}

int main() {
    constexpr int N = HIST_SLOTS * TOPK, stride = 768, slots = 4;
    uint8_t *pin, *mapped;
    CHECK(cudaHostAlloc(&pin, N * stride, cudaHostAllocMapped));
    CHECK(cudaHostGetDevicePointer(&mapped, pin, 0));
    auto cold = shared_array<NemoSource>(N);
    auto hot = shared_array<ncx::ExpDesc>(N);
    auto tab = shared_array<ncx::ExpDesc>(N);
    auto ids = shared_array<int>(N);
    auto next = shared_array<int>(1);
    auto plan = shared_array<NemoPlan>(1);
    auto buf = shared_array<uint8_t>(slots * stride);
    auto resident = shared_array<uint8_t>(N * stride);
    for (int e = 0; e < N; ++e) {
        std::memset(pin + e * stride, e + 1, stride);
        cold[e] = {mapped + e * stride, stride / 16 - e % 5};
    }
    for (int n = TOPK; n <= N; n += TOPK) for (int period : {1, 3, 91}) {
        std::memset(buf, 0xff, slots * stride);
        *next = 1;  // preserve a miss from a previous layer
        int expected = 0;
        for (int i = 0; i < n; ++i) {
            ids[i] = i % 37;
            bool miss = (i + 1) % period == 0;
            hot[i] = {miss ? nullptr : resident + i * stride, uint32_t(i + 7), 2, 3, 1};
            if (miss && ids[i] == i) ++expected;
        }
        nemo_plan<<<1,128>>>(hot, cold, ids, n, tab, plan, next, buf, stride, slots);
        nemo_stage<<<128,256>>>(cold, plan, buf, stride, slots);
        CHECK(cudaDeviceSynchronize());
        assert(plan->count == expected && *next == expected + 1);
        for (int i = 0; i < stride; ++i) assert(buf[i] == 0xff);
        for (int i = 0; i < n; ++i) {
            const int e = ids[i];
            assert(plan->used[i] == (i == e && hot[e].base ? e : -1));
            assert(tab[e].w2off == e + 7 && tab[e].flags == 1);
            if (hot[e].base) assert(tab[e].base == hot[e].base);
        }
        bool seen[N] = {};
        for (int i = 0; i < expected; ++i) {
            const auto [e, s] = plan->miss[i];
            assert(e >= 0 && e < n && !seen[e] && !hot[e].base);
            seen[e] = true;
            assert(s > 0 && s <= expected);
            if (s >= slots) assert(tab[e].base == cold[e].ptr);
            else {
                assert(tab[e].base == buf + s * stride);
                for (int b = 0; b < stride; ++b)
                    assert(tab[e].base[b] == (b < cold[e].vectors * 16 ? e + 1 : 0xff));
            }
        }
    }
    CHECK(cudaFreeHost(pin));
    for (void* ptr : {(void*)cold, (void*)hot, (void*)tab, (void*)ids, (void*)next,
                      (void*)plan, (void*)buf, (void*)resident}) CHECK(cudaFree(ptr));
    std::puts("NCX expert staging: 24 hit, miss, duplicate and overflow cases EXACT");
}
