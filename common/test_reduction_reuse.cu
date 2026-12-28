// Run real call sites with one block apiece under Compute Sanitizer. Small
// launch sizes keep racecheck practical even for recurrent attention.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#ifdef TEST_QWEN
#include "../qwen/src/kernels.cu"
#else
#include "../inkling/src/kernels.cu"
#endif

namespace {
using B = __nv_bfloat16;

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "CUDA error %s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

template<class T>
struct Device {
    T* ptr = nullptr;
    Device(size_t n, float value = 0) {
        check(cudaMalloc(&ptr, n*sizeof(T)));
        std::vector<T> data(n, static_cast<T>(value));
        check(cudaMemcpy(ptr, data.data(), n*sizeof(T), cudaMemcpyHostToDevice));
    }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    ~Device() { check(cudaFree(ptr)); }
    void expect(int start, int count, float expected, float eps = 0) const {
        std::vector<T> data(count);
        check(cudaMemcpy(data.data(), ptr+start, count*sizeof(T), cudaMemcpyDeviceToHost));
        for (int i = 0; i < count; ++i) {
            float value = static_cast<float>(data[i]);
            if (!(std::fabs(value-expected) <= eps)) {
                std::fprintf(stderr, "At %d expected %g, observed %g\n", start+i, expected, value);
                std::exit(1);
            }
        }
    }
};

#ifdef TEST_QWEN
// The fallback sampler reduces a sum, count and maximum many times.
// Exercise a second reduction before all warps have consumed the first.
__global__ void repeated_stats(float* output) {
    int i = threadIdx.x;
    int count = 1;
    float mx = float(i);
    float sum = qwen::block_reduce_sum_1024(1.0f, count, mx);
    int other_count = 2;
    float other_mx = float(2*i);
    float other = qwen::block_reduce_sum_1024(3.0f, other_count, other_mx);
    output[i] = sum == 1024 && count == 1024 && mx == 1023 &&
                other == 3072 && other_count == 2048 && other_mx == 2046;
}

void exercise() {
    constexpr int rows = 3;
    Device<B> qkv(rows*10240, 1), gates(rows*48), bias(rows*48), y(rows*6144);
    Device<float> decay(48), dt(48), state(48*128*128), workspace(4192*rows);
    qwen::gated_deltanet_recurrent_kernel<<<1,128>>>(
        qkv.ptr, gates.ptr, bias.ptr, decay.ptr, dt.ptr, state.ptr, y.ptr,
        rows, 10240, nullptr, nullptr, nullptr);
    check(cudaDeviceSynchronize());
    qwen::gdn_prepare_decode_kernel<<<1,128>>>(
        qkv.ptr, gates.ptr, bias.ptr, decay.ptr, dt.ptr, 10240, workspace.ptr);
    workspace.expect(0, 128, 1.f/128, 1e-6f);
    workspace.expect(2048, 128, 1.f/std::sqrt(128.f), 1e-6f);
    Device<B> emb(5120, 2), hid(5120, -4);
    Device<uint16_t> we(5120), wh(5120);
    qwen::concat_normed_mtp_kernel<<<1,256>>>(emb.ptr, we.ptr, hid.ptr, wh.ptr, y.ptr, 5120, 1e-6f);
    y.expect(0, 5120, 1);
    y.expect(5120, 5120, -1);
    repeated_stats<<<1,1024>>>(workspace.ptr);
    workspace.expect(0, 1024, 1);
    Device<float> uniform(1025, 1.f / 1025), scratch(16384);
    qwen::launch_topk_topp_filter_probs(uniform.ptr, 1, 1025, 65, 0.95f, scratch.ptr, nullptr);
    uniform.expect(0, 65, 1.f / 65, 1e-7f);
    uniform.expect(65, 960, 0);
}
#else
// Compare the register-resident controller with its dynamic-width path.
// Three streams exercise broadcasting destinations and per-stream weights.
void controller() {
    constexpr int h = 2304, n = 3*h;
    Device<float> dest(h), msg(n), gates(2*n);
    Device<B> weight(n), cached(2*n), dynamic(2*n);
    auto fill = [](auto& device, int count, int offset) {
        using T = std::remove_pointer_t<decltype(device.ptr)>;
        std::vector<T> data(count);
        for (int i = 0; i < count; ++i)
            data[i] = T(((i*7919 + offset) % 1009 - 504) * (1.f/128));
        check(cudaMemcpy(device.ptr, data.data(), sizeof(T)*count, cudaMemcpyHostToDevice));
    };
    fill(dest, h, 13);
    fill(msg, n, 79);
    fill(gates, 2*n, 97);
    fill(weight, n, 103);
    auto compare = [&](int count) {
        std::vector<B> a(count), b(count);
        check(cudaMemcpy(a.data(), cached.ptr, count*sizeof(B), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(b.data(), dynamic.ptr, count*sizeof(B), cudaMemcpyDeviceToHost));
        if (std::memcmp(a.data(), b.data(), count*sizeof(B))) {
            std::fprintf(stderr, "Cached controller differs at width %d, %d elements\n", h, count);
            std::exit(1);
        }
    };
    inkling::launch_pair_rms_norm(dest.ptr, 1, msg.ptr, cached.ptr, 3, 1, h, 1e-6f, nullptr);
    inkling::pair_rms_norm_kernel<false><<<3,256>>>(dest.ptr, 1, msg.ptr, dynamic.ptr, 1, h, 1e-6f);
    compare(2*n);
    inkling::launch_blend_rms_norm(dest.ptr, 1, msg.ptr, gates.ptr, weight.ptr, 3,
                                   cached.ptr, 3, 1, h, 1e-6f, nullptr);
    inkling::blend_rms_norm_kernel<false><<<3,256>>>(dest.ptr, 1, msg.ptr, gates.ptr, weight.ptr, 3,
                                                     dynamic.ptr, 1, h, 1e-6f);
    compare(n);
}

void exercise() {
    constexpr int h = 2304;
    Device<float> dest(h, 2), msg(h, -4), queries(h, 0.125f), mixed(h);
    Device<B> out(2*h), stack(2*h, 1), last(h, 2);
    controller();
    inkling::launch_pair_rms_norm(dest.ptr, 1, msg.ptr, out.ptr, 1, 1, h, 1e-6f, nullptr);
    out.expect(0, h, 1);
    out.expect(h, h, -1);
    // Exercise grouped reductions and the generic path that reuses scratch.
    for (int width : {h, h - 1}) {
        inkling::launch_attn_res(stack.ptr, h, 2, last.ptr, nullptr, queries.ptr, 1,
                                 nullptr, nullptr, mixed.ptr, 1, width, 1e-6f, nullptr);
        mixed.expect(0, width, 1, 2e-5f);
    }
    // K/V convolution reuses the norm scratch for each time step.
    constexpr int rows = 8;
    using C = inkling::InklingConfig;
    Device<B> qkvr(C::QKVR_DIM*rows, 2), v(C::KV_DIM*rows, -1), kw(4096), vw(4096);
    check(cudaMemcpy2D(qkvr.ptr + C::Q_SIDE_DIM + C::KV_DIM, C::QKVR_DIM*sizeof(B),
                       v.ptr, C::KV_DIM*sizeof(B), C::KV_DIM*sizeof(B), rows, cudaMemcpyDeviceToDevice));
    Device<B> state(2*3*1024), kc(1024*rows), vc(1024*rows);
    inkling::kv_sconv_store_local_bf16_kernel<<<dim3(1,2),128>>>(
        qkvr.ptr, kw.ptr, vw.ptr, state.ptr, nullptr,
        kc.ptr, vc.ptr, rows, rows, 0, nullptr);
    for (int t = 0; t < rows; ++t) vc.expect(1024*t, 128, -1);
}
#endif
}  // namespace

int main() {
    exercise();
    check(cudaDeviceSynchronize());
    std::puts("Repeated block reductions PASS");
}
