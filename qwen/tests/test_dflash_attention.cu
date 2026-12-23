// Build against either revision of dflash2.cu and diff the digest lines.
#include "../src/dflash2.cu"
#include <cstdlib>

namespace {
using qwen::check_cuda;
using BF = __nv_bfloat16;
constexpr int B = 8, heads = 32, kv = 8, dim = 128, cap = 2112, layers = 5;
constexpr int ring = cap * kv * dim, queries = B * heads * dim, count = layers * queries;

void measure(cudaGraphExec_t graph, cudaStream_t stream, bool causal, int window, int pos) {
    constexpr int repeats = 4;
    cudaEvent_t start, stop;
    check_cuda(cudaEventCreate(&start));
    check_cuda(cudaEventCreate(&stop));
    check_cuda(cudaGraphLaunch(graph, stream));
    std::vector<float> times(7);
    for (auto& us : times) {
        check_cuda(cudaEventRecord(start, stream));
        for (int i = 0; i < repeats; ++i) check_cuda(cudaGraphLaunch(graph, stream));
        check_cuda(cudaEventRecord(stop, stream));
        check_cuda(cudaEventSynchronize(stop));
        check_cuda(cudaEventElapsedTime(&us, start, stop));
        us *= 1000.0f / (repeats * layers);
    }
    std::sort(times.begin(), times.end());
    std::printf("bench dflash_attn B=%d causal=%d window=%d pos=%d layers=%d calls=%d median_us=%.5f\n",
                B, causal, window, pos, layers, repeats * layers, times[times.size() / 2]);
    check_cuda(cudaEventDestroy(start));
    check_cuda(cudaEventDestroy(stop));
}

void run(bool bench) {
    // Nonzero BF16 values with random signs and magnitudes in [1/8, 2).
    std::vector<uint16_t> data(count + 2 * layers * ring), eager(count), replay(count), wrapped;
    uint32_t seed = 0x8574b302u;
    for (auto& bits : data) {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        bits = 0x3e00u | (seed & 0x81ffu);
    }
    BF *input, *out;
    int32_t* d_pos;
    cudaStream_t stream;
    check_cuda(cudaStreamCreate(&stream));
    check_cuda(cudaMalloc(&input, data.size() * sizeof(BF)));
    check_cuda(cudaMalloc(&out, count * sizeof(BF)));
    check_cuda(cudaMalloc(&d_pos, sizeof(*d_pos)));
    check_cuda(cudaMemcpy(input, data.data(), data.size() * sizeof(BF), cudaMemcpyHostToDevice));

    for (bool causal : {false, true}) for (int window : {1, 31, 257, 2048}) {
        // Match the production layer stride. Each replay visits five independent
        // K/V ring pairs, one pair per layer, with separate queries and outputs.
        auto launch = [&](int pos, const int32_t* position) {
            for (int l = 0; l < layers; ++l) {
                const BF* k = input + count + 2 * l * ring;
                qwen::dflash2_gqa_window_attn_kernel<<<dim3(heads, B), 128, 0, stream>>>(
                    input + l * queries, k, k + ring, out + l * queries,
                    B, pos, position, window, cap, heads, kv, causal);
            }
        };
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        launch(0, d_pos);
        check_cuda(cudaStreamEndCapture(stream, &graph));
        check_cuda(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        check_cuda(cudaGraphDestroy(graph));

        for (int32_t pos : {0, 1, 128, 2047, cap - 3, cap + 1, 131071, 101 * cap - 3}) {
            check_cuda(cudaMemsetAsync(out, 0xff, count * sizeof(BF), stream));
            launch(pos, nullptr);
            check_cuda(cudaGetLastError());
            check_cuda(cudaMemcpyAsync(eager.data(), out, count * sizeof(BF), cudaMemcpyDeviceToHost, stream));
            check_cuda(cudaMemsetAsync(out, 0xff, count * sizeof(BF), stream));
            check_cuda(cudaMemcpyAsync(d_pos, &pos, sizeof(pos), cudaMemcpyHostToDevice, stream));
            check_cuda(cudaGraphLaunch(exec, stream));
            check_cuda(cudaMemcpyAsync(replay.data(), out, count * sizeof(BF), cudaMemcpyDeviceToHost, stream));
            check_cuda(cudaStreamSynchronize(stream));

            uint64_t digest = 14695981039346656037ull;
            bool nonzero = false;
            for (int i = 0; i < count; ++i) {
                auto fail = [&](const char* reason) {
                    std::fprintf(stderr, "dflash_attn causal=%d window=%d pos=%d i=%d %s\n",
                                 causal, window, pos, i, reason);
                    std::exit(1);
                };
                uint16_t bits = replay[i];
                if (bits != eager[i]) fail("static/replay mismatch");
                if ((bits & 0x7fff) > 0x4000) fail("nonfinite, unwritten or outside V bounds");
                nonzero |= (bits & 0x7fff) != 0;
                if (i % dim == dim - 1) {
                    if (!nonzero) fail("empty head");
                    nonzero = false;
                }
                // One visible token must reproduce its value exactly.
                int t = (i / (heads * dim)) % B;
                if ((window == 1 && (causal || t == B - 1)) || (causal && pos + t == 0)) {
                    int h = ((i / dim) % heads) / (heads / kv);
                    int v = count + (2 * (i / queries) + 1) * ring;
                    if (bits != data[v + (((pos + t) % cap) * kv + h) * dim + i % dim])
                        fail("singleton differs from V");
                }
                if (pos == 101 * cap - 3 && bits != wrapped[i]) fail("whole-ring shift mismatch");
                digest = (digest ^ (bits & 255)) * 1099511628211ull;
                digest = (digest ^ (bits >> 8)) * 1099511628211ull;
            }
            if (pos == cap - 3) wrapped = replay;
            std::printf("dflash_attn B=%d causal=%d window=%d pos=%d digest=%016llx EXACT\n",
                        B, causal, window, pos, static_cast<unsigned long long>(digest));
            if (bench && ((window == 2048 && pos == 128) ||
                          ((window == 257 || window == 2048) && pos == 131071)))
                measure(exec, stream, causal, window, pos);
        }
        check_cuda(cudaGraphExecDestroy(exec));
    }
    check_cuda(cudaFree(input));
    check_cuda(cudaFree(out));
    check_cuda(cudaFree(d_pos));
    check_cuda(cudaStreamDestroy(stream));
}
} // namespace

int main(int argc, char** argv) {
    bool bench = argc == 2 && !std::strcmp(argv[1], "--bench");
    if (argc != 1 && !bench) return 2;
    run(bench);
}
