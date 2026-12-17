// Check both final BF16 outputs and intermediate FP32 split sums against
// the original Marlin kernel, which is still used without scratch.
#include "../src/kernels.cu"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

void check(cudaError_t status) {
    if (status == cudaSuccess) return;
    std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
    std::exit(1);
}

template<class T> struct Device {
    T* data;
    explicit Device(size_t n) { check(cudaMalloc(&data, n * sizeof(T))); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    ~Device() { cudaFree(data); }
};

template<class T> std::vector<T> read(const T* p, size_t n) {
    std::vector<T> buf(n);
    if (n) check(cudaMemcpy(buf.data(), p, sizeof(T) * n, cudaMemcpyDeviceToHost));
    return buf;
}

// Generate packed words without a large host copy. Each nibble is an
// independent valid four-bit code. Scales use positive finite binary16.
__global__ void initialize(uint32_t* w, uint16_t* s, __nv_bfloat16* x, int N, int K, int salt) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N * K / 8;
         i += blockDim.x * gridDim.x) {
        unsigned v = i * 0x9e3779b9u + salt;
        v ^= v >> 15;
        v *= 0x27d4eb2du;
        v ^= v >> 14;
        w[i] = v;
        if (i < N * K / 128) s[i] = 0x1000 + v % 0x2400;
        if (i < 9 * K) {
            uint16_t bits = (v & 0x8000) | (0x3800 + (v & 0x07ff));
            if (i % 33 == 0) bits &= 0x8001; // signed zero and subnormals
            x[i] = __ushort_as_bfloat16(bits);
        }
    }
}

struct Projection {
    int n, k, split;
    Device<__nv_bfloat16> x, y;
    Device<uint32_t> weights;
    Device<uint16_t> scales;

    Projection(int n, int k, int split)
        : n(n), k(k), split(split), x(9 * k), y(9 * n),
          weights(n * k / 8), scales(n * k / 128) {
        initialize<<<1024, 256>>>(weights.data, scales.data, x.data, n, k, n + k);
        check(cudaGetLastError());
    }

    void launch(int rows, float* scratch, cudaStream_t stream) const {
        qwen::launch_w4a16_marlin(x.data, weights.data, scales.data, y.data,
                                  rows, n, k, stream, scratch);
    }

    void compare(int rows, float* scratch, cudaStream_t stream, bool optimized = true) const {
        auto fail = [&](const char* label) {
            std::fprintf(stderr, "W4 M=%d N=%d K=%d split=%d %s\n", rows, n, k, split, label);
            std::exit(1);
        };
        if (qwen::compute_marlin_split_k(rows, n, k) != split) fail("split changed");
        int outputs = rows * n;
        int partials = split > 1 ? split * outputs : 0;
        float* buf = qwen::get_marlin_split_buf();
        if (!buf) fail("missing split workspace");
        // Both sides use the same allocation. Poison every result between
        // launches so that a missing write cannot inherit the old result.
        launch(rows, nullptr, stream);
        check(cudaStreamSynchronize(stream));
        auto old = read(y.data, outputs);
        auto sums = read(buf, partials);
        check(cudaMemsetAsync(y.data, 0xcd, 2 * outputs, stream));
        check(cudaMemsetAsync(buf, 0xcd, 4 * partials, stream));
        constexpr size_t words = qwen::MARLIN_W4_WORKSPACE_FLOATS;
        check(cudaMemsetAsync(scratch - 4, 0xcd, (words + 8) * sizeof(float), stream));
        launch(rows, scratch, stream);
        check(cudaStreamSynchronize(stream));
        auto actual = read(y.data, outputs);
        if (std::memcmp(old.data(), actual.data(), outputs * 2)) fail("output bits changed");
        if (partials && std::memcmp(sums.data(), read(buf, partials).data(), partials * 4))
            fail("FP32 split bits changed");
        auto raw = read(scratch - 4, words + 8);
        auto untouched = [](const float* begin, int count) {
            auto* bytes = reinterpret_cast<const unsigned char*>(begin);
            return std::all_of(bytes, bytes + count * 4, [](unsigned char x) { return x == 0xcd; });
        };
        if (!untouched(raw.data(), 4) || !untouched(raw.data() + words + 4, 4))
            fail("workspace guard changed");
        if (optimized == untouched(raw.data() + 4, words)) fail("unexpected dispatch");
        if (!optimized) return;
        // Check each pair before any MMA rounding, including all zero
        // padding lanes. The expected pairs use the old shared-memory reads.
        auto pairs = read(reinterpret_cast<const uint32_t*>(x.data), rows * k / 2);
        const float* frag = raw.data() + 4 + 136 * 8;
        for (int g = 0; g < k / 128; ++g) {
            for (int i = 0; i < 4; ++i) {
                for (int lane = 0; lane < 32; ++lane) {
                    int row = lane / 4;
                    for (int word = 0; word < 4; ++word) {
                        int col = i * 32 + word / 2 * 16 + word % 2 * 8 + lane % 4 * 2;
                        uint32_t bits = row < rows ? pairs[(row * k + g * 128 + col) / 2] : 0;
                        if (std::memcmp(frag++, &bits, sizeof(bits))) fail("A fragment bits changed");
                    }
                }
            }
        }
    }
};

struct Schedule {
    Projection qkvz{16384, 5120, 2}, qkv{14336, 5120, 2}, out{5120, 6144, 6};
    Projection gate_up{34816, 5120, 1}, down{5120, 17408, 8};
    Device<float> storage{qwen::MARLIN_W4_WORKSPACE_FLOATS + 9};
    float* scratch = storage.data + 4;

    void validate(cudaStream_t stream) {
        for (auto* p : {&qkvz, &qkv, &out, &gate_up, &down}) {
            for (int m = 1; m <= 8; ++m) p->compare(m, scratch, stream);
            p->compare(5, scratch + 1, stream, false);
            p->compare(9, scratch, stream, false);
        }
        Projection other{768, 512, 1};
        check(cudaDeviceSynchronize());
        other.compare(4, scratch, stream, false);
        std::puts("Marlin W4 inputs 1..8, 5 projections, split FP32 and final BF16, 11 fallbacks EXACT");
    }

    // Each matrix exceeds the 3090 L2. Reuse one matrix per shape in
    // production order, including preparation and all split reductions.
    // No other layers, graph setup or host copies are timed.
    void measure(int rows, cudaStream_t stream) {
        cudaGraphExec_t graph[2]{};
        std::vector<uint16_t> reference;
        for (int tuned : {0, 1}) {
            float* work = tuned ? scratch : nullptr;
            check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            for (int i = 0; i < 64; ++i) {
                (i % 4 == 3 ? qkv : qkvz).launch(rows, work, stream);
                out.launch(rows, work, stream);
                gate_up.launch(rows, work, stream);
                down.launch(rows, work, stream);
            }
            cudaGraph_t g;
            check(cudaStreamEndCapture(stream, &g));
            check(cudaGraphInstantiate(&graph[tuned], g, nullptr, nullptr, 0));
            check(cudaGraphDestroy(g));
            for (auto* p : {&qkvz, &qkv, &out, &gate_up, &down})
                check(cudaMemsetAsync(p->y.data, tuned ? 0xcd : 0xab, rows * p->n * 2, stream));
            check(cudaGraphLaunch(graph[tuned], stream));
            check(cudaStreamSynchronize(stream));
            std::vector<uint16_t> observed;
            for (auto* p : {&qkvz, &qkv, &out, &gate_up, &down}) {
                auto bits = read(reinterpret_cast<const uint16_t*>(p->y.data), rows * p->n);
                observed.insert(observed.end(), bits.begin(), bits.end());
            }
            if (tuned == 0) reference = observed;
            else if (reference != observed) {
                std::fprintf(stderr, "Marlin W4 graph mismatch at M=%d\n", rows);
                std::exit(1);
            }
        }
        cudaEvent_t start, stop;
        check(cudaEventCreate(&start));
        check(cudaEventCreate(&stop));
        for (int pair = -2; pair < 10; ++pair) {
            for (int order : {0, 1}) {
                int tuned = (pair & 1) ^ order;
                check(cudaEventRecord(start, stream));
                check(cudaGraphLaunch(graph[tuned], stream));
                check(cudaEventRecord(stop, stream));
                check(cudaEventSynchronize(stop));
                float ms;
                check(cudaEventElapsedTime(&ms, start, stop));
                if (pair >= 0)
                    std::printf("marlin_w4 rows=%d pair=%d order=%d tuned=%d calls=256 us=%.6f\n",
                                rows, pair, order, tuned, ms * 1000.0);
            }
        }
        check(cudaEventDestroy(start));
        check(cudaEventDestroy(stop));
        for (auto exec : graph) check(cudaGraphExecDestroy(exec));
    }
};

} // namespace

int main(int argc, char** argv) {
    const bool bench = argc == 2 && !std::strcmp(argv[1], "--bench");
    const bool short_run = argc == 2 && !std::strcmp(argv[1], "--racecheck");
    if (argc != 1 && !bench && !short_run) {
        std::fprintf(stderr, "Usage: test_marlin_w4 [--bench|--racecheck]\n");
        return 2;
    }
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    Schedule schedule;
    check(cudaDeviceSynchronize());
    if (short_run) {
        schedule.out.compare(5, schedule.scratch, stream);
        schedule.gate_up.compare(1, schedule.scratch, stream);
    } else {
        schedule.validate(stream);
        if (bench)
            for (int m : {1, 5, 8}) schedule.measure(m, stream);
    }
    check(cudaStreamDestroy(stream));
}
