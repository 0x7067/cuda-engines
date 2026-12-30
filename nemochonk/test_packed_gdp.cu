// A packed round must produce the exact single-client activations, tails
// and SSM state, even when the middle client is absent.
#include "nc_kernels.cuh"
#include "ncx_kernels.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace strata::nemochonk;
using bf16 = __nv_bfloat16;
constexpr int heads = 24, q = heads*128, k = 3*q, v = heads*3*64, gate = heads*64;
constexpr int channels = q+k+v, fused = channels+gate+4*heads, state = heads*64*128;
#define CK(x) do { auto err = (x); if (err != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(err)); std::exit(1); } } while (0)

std::mt19937 rng(4242);
template<class T> T* buffer(int count) {
    std::vector<T> values(count);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    for (auto& x : values) x = T(dist(rng));
    T* d;
    CK(cudaMalloc(&d, count*sizeof(T)));
    CK(cudaMemcpy(d, values.data(), count*sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

template<class T> void compare(T* a, T* b, int count, const char* name) {
    std::vector<T> ref(count), got(count);
    CK(cudaMemcpy(ref.data(), a, count*sizeof(T), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(got.data(), b, count*sizeof(T), cudaMemcpyDeviceToHost));
    if (std::memcmp(ref.data(), got.data(), count*sizeof(T))) {
        std::fprintf(stderr, "packed GDP mismatch in %s\n", name);
        std::exit(1);
    }
}

int main() {
    constexpr int rows = 12;
    auto x = buffer<bf16>(rows*fused), conv = buffer<bf16>(4*channels), norm = buffer<bf16>(gate);
    auto a = buffer<float>(heads), bias = buffer<float>(heads);
    auto tails = buffer<bf16>(9*channels), got = buffer<bf16>(9*channels);
    auto ssm = buffer<float>(3*state), packed = buffer<float>(3*state);
    auto out = buffer<bf16>(rows*gate), result = buffer<bf16>(rows*gate);
    CK(cudaMemcpy(got, tails, 9*channels*sizeof(bf16), cudaMemcpyDeviceToDevice));
    CK(cudaMemcpy(packed, ssm, 3*state*sizeof(float), cudaMemcpyDeviceToDevice));
    auto step = [&](int n, int i) {
        auto input = x + n*fused, t = tails + i*3*channels;
        nc_gdp_t1_fused(input, t, conv, input+q, t+3*q, conv+4*q,
                        input+q+k, t+3*(q+k), conv+4*(q+k), input+channels+gate,
                        input+channels+gate+heads, a, bias, ssm+i*state, input+channels,
                        norm, out+n*gate, heads, -1e30f, 1e-5f, nullptr);
    };
    for (int mask : {7, 5, 2, 3, 6, 1, 4, 7}) {
        NcGdpBatch batch{};
        int n = 0;
        for (int i = 0; i < 3; ++i) {
            if (!(mask & (1<<i))) continue;
            step(n, i);
            batch.q[n] = got + i*3*channels;
            batch.k[n] = batch.q[n] + 3*q;
            batch.v[n] = batch.k[n] + 3*k;
            batch.ssm[n++] = packed + i*state;
        }
        nc_gdp_batch(batch, x, conv, a, bias, norm, result, n, heads, -1e30f, 1e-5f, nullptr);
        CK(cudaGetLastError());
        compare(out, result, n*gate, "output");
        compare(tails, got, 9*channels, "convolution");
        compare(ssm, packed, 3*state, "recurrence");
    }
    std::puts("Packed GDP all active masks, outputs, tails and SSM EXACT");

    // The read-only verifier must match committed single-token steps even
    // with different history buffers and window lengths in the same grid.
    auto raw = buffer<bf16>(rows*gate);
    auto prior = buffer<bf16>(9*channels);
    auto initial = buffer<float>(3*state);
    for (int width = 1; width <= 8; ++width) {
        CK(cudaMemcpy(got, tails, 9*channels*sizeof(bf16), cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(packed, ssm, 3*state*sizeof(float), cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(prior, tails, 9*channels*sizeof(bf16), cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(initial, ssm, 3*state*sizeof(float), cudaMemcpyDeviceToDevice));
        ncx::GdpVerifyBatch batch{};
        int n = 0;
        for (int i = 0; i < 3; ++i) {
            auto t = got + i*3*channels;
            batch.start[i] = n;
            batch.count[i] = i == 0 ? width : (i == 1 ? 3 : 1);
            batch.desc[i] = {x+n*fused, t, t+3*q, t+3*(q+k), conv, a, bias, packed+i*state};
            for (int j = 0; j < batch.count[i]; ++j) step(n++, i);
        }
        ncx::launch_gdp_verify_ro(batch.desc[0], norm, raw, result, width, heads, -1e30f, 1e-5f, nullptr);
        compare(out, result, width*gate, "single verify");
        CK(cudaMemset(result, 0, n*gate*sizeof(bf16)));
        ncx::launch_gdp_verify_ro_batch(batch, 3, x, norm, raw, result, n, heads, -1e30f, 1e-5f, nullptr);
        compare(out, result, n*gate, "packed verify");
        compare(prior, got, 9*channels, "verify modified convolution");
        compare(initial, packed, 3*state, "verify modified SSM");
    }
    std::puts("GDP verification widths 1..8, single and packed EXACT");
}
