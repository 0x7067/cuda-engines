// Exercise both radix collectors and the full-vocabulary CPU fallback
// without allocating a model. Check RNG consumption as well as IDs.
#include "model.hpp"
#include "kernels.cuh"

#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace qwen4 {
constexpr auto thinking = chat_sampling_defaults(true);
constexpr auto direct = chat_sampling_defaults(false);
static_assert(thinking.temperature == 1.f && thinking.top_p == .95f && thinking.top_k == 20 &&
              thinking.min_p == 0.f && thinking.presence_penalty == 0.f && thinking.repetition_penalty == 1.f);
static_assert(direct.temperature == .7f && direct.top_p == .8f && direct.top_k == 20 &&
              direct.min_p == 0.f && direct.presence_penalty == 1.5f && direct.repetition_penalty == 1.f);

static void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

struct VerifierTest {
    static int run() {
        ModelWeights weights;
        Qwen4Model m;
        m.w_ = &weights;
        check(cudaStreamCreateWithFlags(&m.stream_, cudaStreamNonBlocking));
        constexpr int size = 2048;
        auto alloc = [&]<class T>(T*& p, int n) {
            check(cudaMalloc(&p, sizeof(T) * n));
            m.scratch_allocs_.push_back(p);
        };
        alloc(m.d_logits_, size);
        alloc(m.d_sample_hist_, 4096);
        alloc(m.d_sample_meta_, 4);
        alloc(m.d_sample_params_, 1);
        alloc(m.d_sample_buf_, 1);
        check(cudaMallocHost(&m.h_sample_buf_, sizeof(GpuSampleCandBuf)));

        int failures = 0;
        auto test = [&](const char* name, const std::vector<float>& row, int k, int winner, int32_t ban = -1) {
            const int n = weights.vocab_size = int(row.size());
            SamplingParams p;
            p.temperature = k > 0 ? 1.0f : 0.0f;
            p.top_k = k > 0 ? k : 1;
            p.top_p = 1.0f;
            p.ban_token = ban;
            auto input = row;
            uint64_t after = 42;
            int cpu = sample_logits_cpu(input, p, {}, after);
            if ((k == 0) != (after == 42)) throw std::runtime_error("CPU RNG consumption");
            std::vector<__nv_bfloat16> data;
            for (float x : row) data.push_back(__float2bfloat16(x));
            check(cudaMemcpyAsync(m.d_logits_, data.data(), n * sizeof(data[0]),
                                  cudaMemcpyHostToDevice, m.stream_));
            uint64_t seed = 42;
            int fixed = m.sample_last_logits_gpu(p, {}, seed);
            const int k_fetch = (ban >= 0 && p.top_k < n) ? (p.top_k + 1) : p.top_k;
            GpuSampleParams params{k_fetch, 0, 1.f, 0.f};
            check(cudaMemcpyAsync(m.d_sample_params_, &params, sizeof(params),
                                  cudaMemcpyHostToDevice, m.stream_));
            launch_sample_candidates_bf16_dyn(m.d_logits_, nullptr, n, m.d_sample_params_,
                m.d_sample_hist_, m.d_sample_meta_, m.d_sample_buf_, m.stream_);
            check(cudaMemcpyAsync(m.h_sample_buf_, m.d_sample_buf_, sizeof(GpuSampleCandBuf),
                                  cudaMemcpyDeviceToHost, m.stream_));
            check(cudaStreamSynchronize(m.stream_));
            if (n == size && m.h_sample_buf_->total_cand <= GpuSampleCandBuf::MAX_CAND)
                throw std::runtime_error("Expected candidate overflow");
            uint64_t dynamic_seed = 42;
            int dyn = m.finish_sample_from_host_buf(p, p.top_k, {}, dynamic_seed, 0);
            if (cpu != winner || fixed != winner || dyn != winner || seed != after || dynamic_seed != after) {
                std::fprintf(stderr, "%s expected %d, CPU %d, fixed %d, dynamic %d\n",
                             name, winner, cpu, fixed, dyn);
                ++failures;
            }
        };
        test("NaN first", {NAN, -3.f, -3.f}, 0, 1);
        test("non-finite", {NAN, -INFINITY, NAN}, 0, 0);
        test("infinities", {-1.f, INFINITY, INFINITY}, 0, 1);
        test("signed zeros", {-0.f, +0.f, -1.f}, 0, 0);
        test("signed zeros top-1", {-0.f, +0.f, -1.f}, 1, 0);
        test("single valid", {NAN, -1.f, -INFINITY}, 2, 1);
        test("tied top-1 fallback", std::vector<float>(size, 1.f), 1, 0);
        // The first xorshift64* draw for 42 is 0.33908526..., in bin 1 of 4.
        test("tied top-4 fallback", std::vector<float>(size, 1.f), 4, 1);
        test("tied top-4 candidates", std::vector<float>(64, 1.f), 4, 1);
        test("infinite tie", std::vector<float>(64, INFINITY), 4, 1);
        test("ban top-1 greedy", {5.f, 3.f, 1.f}, 0, 1, 0);
        test("ban top-1 sampled k=1", {5.f, 3.f, 1.f}, 1, 1, 0);
        test("ban tied top-4", std::vector<float>(64, 1.f), 4, 2, 1);
        test("ban top-1 fallback", std::vector<float>(size, 1.f), 4, 2, 0);
        std::printf("Qwen4 host sampling, fixed and dynamic candidates, fallback: %d failures\n", failures);
        return failures != 0;
    }
};
}  // namespace qwen4

int main() try {
    return qwen4::VerifierTest::run();
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
