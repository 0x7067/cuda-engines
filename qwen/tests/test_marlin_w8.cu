// Compare the public W8 launch with the previous 16-row staging path.
// Reuse the MMA body so the only difference is how each CTA stages A.
#include "../src/kernels.cu"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {
using BF = __nv_bfloat16;

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

template<class T>
T* upload(const std::vector<T>& host, cudaStream_t stream) {
    T* device;
    check(cudaMalloc(&device, host.size() * sizeof(T)));
    check(cudaMemcpyAsync(device, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice, stream));
    return device;
}

// MTP prefill and retirement only need the last 2,048 columns of QKV.
// Slicing without the parent's split policy would use eight sums instead
// of two for short rows, changing the BF16 rounding at some coordinates.
void check_mtp_kv_slice(cudaStream_t stream) {
    constexpr int Q = 12288, KV = 2048, N = Q + KV, K = 5120, max_rows = 127;
    std::mt19937 rng(9014);
    std::vector<uint16_t> input(max_rows * K), scales(N * (K / 128));
    std::vector<uint32_t> packed(N * (K / 4));
    for (auto& v : input) v = (rng() & 0x83ffu) | 0x3c00u;
    for (auto& v : scales) v = 0x2000 + rng() % 0x1000;
    for (auto& v : packed) v = rng();
    auto* x = reinterpret_cast<BF*>(upload(input, stream));
    auto* w = upload(packed, stream);
    auto* sc = upload(scales, stream);
    BF *full, *slice;
    check(cudaMalloc(&full, max_rows * N * sizeof(BF)));
    check(cudaMalloc(&slice, max_rows * KV * sizeof(BF)));
    for (int rows : {1, 5, 8, 9, 16, 17, 32, 33, 64, max_rows}) {
        qwen::launch_w8a16_marlin(x, w, sc, full, rows, N, K, stream);
        qwen::launch_w8a16_marlin(x, w + Q * (K / 4), sc + Q * (K / 128),
                                  slice, rows, KV, K, stream, N);
        check(cudaGetLastError());
        check(cudaStreamSynchronize(stream));
        std::vector<uint16_t> expected(rows * KV), actual(rows * KV);
        const size_t pitch = KV * sizeof(BF);
        check(cudaMemcpy2D(expected.data(), pitch, full + Q, N * sizeof(BF),
                           pitch, rows, cudaMemcpyDeviceToHost));
        check(cudaMemcpy(actual.data(), slice, rows * pitch, cudaMemcpyDeviceToHost));
        if (expected != actual) {
            auto it = std::mismatch(expected.begin(), expected.end(), actual.begin());
            std::fprintf(stderr, "MTP W8 KV slice M=%d index=%td %04x vs %04x\n",
                         rows, it.first - expected.begin(), *it.first, *it.second);
            std::exit(1);
        }
    }
    check(cudaFree(x));
    check(cudaFree(w));
    check(cudaFree(sc));
    check(cudaFree(full));
    check(cudaFree(slice));
    std::puts("MTP W8 Marlin KV slice vs fused QKV, 10 sizes from M=1 to 127 EXACT");
}

void run(int M, int N, int K, cudaStream_t stream, bool bench = false, bool race = false) {
    std::mt19937 rng(6592);
    std::vector<uint16_t> input(4 * M * K), scales(K / 128 * N);
    for (auto& v : input) v = (rng() & 0x83ffu) | 0x3c00u;
    if (!bench) {
        const uint16_t edge[] = {0, 0x8000, 1, 0x807f, 0x7f80, 0xff80, 0x7fc1};
        std::copy(std::begin(edge), std::end(edge), input.begin());
    }
    for (auto& v : scales) v = 0x2000 + rng() % 0x1000;
    auto* x = reinterpret_cast<BF*>(upload(input, stream));
    auto* sc = upload(scales, stream);
    uint32_t* weights;
    {
        std::vector<uint32_t> packed(size_t(N) * K / 4);
        for (auto& v : packed) v = rng();
        weights = upload(packed, stream);
        // Keep the host staging alive and order the copies before the
        // kernels, which run on a nonblocking stream.
        check(cudaStreamSynchronize(stream));
    }
    BF* y[2];
    const size_t bytes = size_t(M) * N * sizeof(BF);
    for (int i = 0; i < 2; ++i) {
        check(cudaMalloc(&y[i], bytes));
        check(cudaMemsetAsync(y[i], i ? 0x5a : 0xa5, bytes, stream));
    }
    const int split = qwen::compute_marlin_split_k(M, N, K);
    auto launch = [&](int tuned, int frame) {
        auto* p = x + frame * M * K;
        dim3 grid((N + 63) / 64, split);
        if (tuned) {
            qwen::launch_w8a16_marlin(p, weights, sc, y[1], M, N, K, stream);
        } else if (split > 1) {
            float* sb = qwen::get_marlin_split_buf();
            qwen::w8a16_marlin_kernel<16, true, true><<<grid, 128, 0, stream>>>(
                p, weights, sc, y[0], sb, M, N, K, split);
            qwen::split_k_reduce_bf16_kernel<<<dim3((N / 2 + 255) / 256, M), 256, 0, stream>>>(
                sb, y[0], M, N, split);
        } else {
            qwen::w8a16_marlin_kernel<16, true, false><<<grid, 128, 0, stream>>>(
                p, weights, sc, y[0], nullptr, M, N, K, 1);
        }
        check(cudaGetLastError());
    };
    auto compare = [&] {
        check(cudaStreamSynchronize(stream));
        std::vector<uint16_t> old(M * N), current(M * N);
        check(cudaMemcpy(old.data(), y[0], bytes, cudaMemcpyDeviceToHost));
        check(cudaMemcpy(current.data(), y[1], bytes, cudaMemcpyDeviceToHost));
        if (old != current) {
            auto mismatch = std::mismatch(old.begin(), old.end(), current.begin());
            std::fprintf(stderr, "W8 M=%d N=%d K=%d index=%td %04x vs %04x\n",
                         M, N, K, mismatch.first - old.begin(), *mismatch.first, *mismatch.second);
            std::exit(1);
        }
    };
    if (race) {
        launch(1, 0);
    } else {
        for (int frame : {0, 1}) {
            launch(0, frame);
            launch(1, frame);
            compare();
        }
    }
    if (bench) {
        // Keep the streamed weight matrix much larger than L2. Alternate
        // order, change activation frames, exclude graph construction.
        const int calls = 4;
        cudaGraphExec_t graphs[2];
        cudaEvent_t begin, end;
        check(cudaEventCreate(&begin));
        check(cudaEventCreate(&end));
        for (int i = 0; i < 2; ++i) {
            check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            for (int j = 0; j < calls; ++j) launch(i, j);
            cudaGraph_t graph;
            check(cudaStreamEndCapture(stream, &graph));
            check(cudaGraphInstantiate(&graphs[i], graph, 0));
            check(cudaGraphDestroy(graph));
            check(cudaGraphLaunch(graphs[i], stream));
        }
        compare();
        for (int pair = 0; pair < 10; ++pair) {
            for (int order = 0; order < 2; ++order) {
                int tuned = order ^ (pair & 1);
                check(cudaEventRecord(begin, stream));
                check(cudaGraphLaunch(graphs[tuned], stream));
                check(cudaEventRecord(end, stream));
                check(cudaEventSynchronize(end));
                float ms;
                check(cudaEventElapsedTime(&ms, begin, end));
                std::printf("marlin_w8 M=%d N=%d K=%d pair=%d order=%d tuned=%d calls=%d us=%.6f\n",
                            M, N, K, pair, order, tuned, calls, ms * 1000.0 / calls);
            }
        }
        compare();
        for (auto g : graphs) check(cudaGraphExecDestroy(g));
        check(cudaEventDestroy(begin));
        check(cudaEventDestroy(end));
    }
    check(cudaStreamSynchronize(stream));
    check(cudaFree(x));
    check(cudaFree(sc));
    check(cudaFree(weights));
    for (auto p : y) check(cudaFree(p));
}
}  // namespace

int main(int argc, char** argv) {
    bool bench = argc == 2 && !std::strcmp(argv[1], "--bench");
    bool race = argc == 2 && !std::strcmp(argv[1], "--racecheck");
    if (argc != 1 && !bench && !race) return 2;
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    if (race) {
        run(3, 48, 512, stream, false, true);
    } else {
        check_mtp_kv_slice(stream);
        for (int rows = 1; rows <= 8; ++rows) {
            run(rows, 16 * rows, 128 * rows, stream);
            run(rows, 1024, 5120, stream);
        }
        if (bench) {
            // Scale only the 248,320-row head to stay below 450 MiB.
            for (int rows : {1, 5, 8}) {
                run(rows, 81920, 5120, stream, true);
                run(rows, 34816, 5120, stream, true);
            }
            run(1, 40960, 5120, stream, true);
        }
        std::puts("W8 Marlin staging, tails and split fallback M=1..8 EXACT");
    }
    check(cudaStreamDestroy(stream));
    if (qwen::g_marlin_split_buf) check(cudaFree(qwen::g_marlin_split_buf));
}
