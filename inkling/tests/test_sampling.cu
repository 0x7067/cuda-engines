// Exercise the production Inkling verifier without model weights.
// Also run with compute-sanitizer --tool racecheck.
#include "kernels.cuh"
#include "gumbel.cuh"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <vector>

namespace {
void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "test_sampling: %s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

// A partial last warp, a second iteration in lanes 0..2, and poisoned padding.
constexpr int V = 259, LD = 272;
using Scores = std::array<float, 8 * LD>;
using Picks = std::array<int32_t, 8>;

void clear(Scores& scores, float fill) {
    scores.fill(INFINITY);
    for (int r = 0; r < 8; ++r) std::fill_n(&scores[r * LD], V, fill);
}

int check_picks(const char* test, const Picks& actual, const Picks& expected) {
    int errors = 0;
    for (int r = 0; r < 8; ++r) {
        if (actual[r] != expected[r]) {
            std::fprintf(stderr, "%s row %d expected %d got %d\n", test, r, expected[r], actual[r]);
            ++errors;
        }
    }
    return errors;
}

// CPU control for the two-stage argmax and the raw, unordered candidate list.
// Leave the previous counts in device memory between graph replays.
template<int T>
void check_filter(int v, int ld, float temperature) {
    using List = inkling::LogitList;
    struct Buffers {
        inkling::LogitWorkspace scratch[T + 2];
        List lists[T + 2];
        int32_t ids[T + 2], single_block[T + 2];
    } host, *device;
    std::vector<float> scores(T * ld, INFINITY);  // padding must never win
    float* logits;
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    check(cudaMalloc(&device, sizeof(host)));
    check(cudaMalloc(&logits, scores.size() * sizeof(float)));
    check(cudaMemsetAsync(device, 0xa5, sizeof(host), stream));
    auto launch = [&] {
        inkling::launch_argmax_f32(logits, device->single_block + 1, T, v, ld, stream);
        inkling::launch_argmax_f32(logits, device->ids + 1, T, v, ld, stream, device->scratch + 1);
        check(inkling::launch_top_logits_f32(logits, device->ids + 1, temperature,
                                             device->lists + 1, T, v, ld, stream));
    };
    cudaGraph_t graph;
    cudaGraphExec_t replay;
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    launch();
    check(cudaStreamEndCapture(stream, &graph));
    check(cudaGraphInstantiate(&replay, graph, nullptr, nullptr, 0));
    check(cudaGraphDestroy(graph));

    for (int pass = 0; pass < (T == 1 ? 12 : 3); ++pass) {
        for (int r = 0; r < T; ++r) {
            float* x = scores.data() + r * ld;
            std::fill_n(x, v, NAN);
            switch ((pass * T + r) % 12) {
                case 0: std::fill_n(x + 1, List::capacity + 1, 1.f); break;
                case 1: {
                    x[v - 1] = 0.015625f;
                    float cut = x[v - 1] - 16.f * temperature;
                    x[31] = cut;
                    x[32] = std::nextafter(cut, -INFINITY);
                    x[256] = std::nextafter(cut, INFINITY);
                    break;
                }
                case 2: break;  // all NaN
                case 3: x[255] = x[512] = x[v - 1] = INFINITY; break;
                case 4: std::fill_n(x, v, -INFINITY); break;
                case 5: x[v - 1] = -1e35f; break;  // finite winner below the sampler floor
                case 6: x[65] = -0.f; x[v - 2] = 0.f; break;
                case 7:
                    for (int i = 0; i < List::capacity; ++i)
                        x[i * (v - 1) / (List::capacity - 1)] = float(i % 9);
                    break;
                case 8: std::fill_n(x, v, -2.f); break;  // dense overflow
                case 9: x[v - 1] = -1e30f; x[1] = std::nextafter(-1e30f, -INFINITY); break;
                case 10: x[255] = x[512] = x[v - 1] = 1.f; break;
                case 11: std::fill_n(x + v - List::capacity, List::capacity, 3.f); break;
            }
        }
        check(cudaMemcpyAsync(logits, scores.data(), scores.size() * sizeof(float),
                              cudaMemcpyHostToDevice, stream));
        if (pass == 0) launch();
        else check(cudaGraphLaunch(replay, stream));
        check(cudaGetLastError());
        check(cudaMemcpyAsync(&host, device, sizeof(host), cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
        auto guard = [](const auto& obj) {
            auto* bytes = reinterpret_cast<const uint8_t*>(&obj);
            return std::all_of(bytes, bytes + sizeof(obj), [](uint8_t b) { return b == 0xa5; });
        };
        for (int i : {0, T + 1}) {
            if (!guard(host.ids[i]) || !guard(host.single_block[i]) ||
                !guard(host.scratch[i]) || !guard(host.lists[i])) {
                std::fprintf(stderr, "filter T=%d pass=%d guard %d overwritten\n", T, pass, i);
                std::exit(1);
            }
        }
        for (int r = 0; r < T; ++r) {
            auto fail = [&](const char* field) {
                std::fprintf(stderr, "filter T=%d V=%d pass=%d row=%d %s mismatch\n", T, v, pass, r, field);
                std::exit(1);
            };
            const float* x = scores.data() + r * ld;
            float best = -INFINITY;
            int id = 0;
            for (int i = 0; i < v; ++i) {
                if (x[i] > best) { best = x[i]; id = i; }
            }
            if (host.single_block[r + 1] != id) fail("single-block argmax");
            if (host.ids[r + 1] != id) fail("parallel argmax");
            const float cut = std::max(-1e30f, best) - 16.f * temperature;
            auto& list = host.lists[r + 1];
            int count = std::count_if(x, x + v, [&](float a) { return a >= cut; });
            if (count > List::capacity) {
                if (list.count <= List::capacity) fail("overflow flag");
                continue;
            }
            if (list.count != count) fail("count");
            std::sort(list.items, list.items + count, [](auto a, auto b) { return a.id < b.id; });
            int j = 0;
            for (int i = 0; i < v; ++i) {
                if (!(x[i] >= cut)) continue;
                const auto& item = list.items[j++];
                if (item.id != i || std::bit_cast<uint32_t>(item.score) != std::bit_cast<uint32_t>(x[i]))
                    fail("candidate ID or score bits");
            }
        }
    }
    check(cudaGraphExecDestroy(replay));
    check(cudaFree(logits));
    check(cudaFree(device));
    check(cudaStreamDestroy(stream));
    std::printf("Inkling parallel argmax and sparse filter T=%d V=%d ld=%d direct + replay EXACT\n", T, v, ld);
}

__global__ void all_draws(float* values, uint32_t base) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    values[i] = inkling::gumbel_from_bucket(base + i);
}

// Compare the device logarithms to a double reference at the *rounded*
// binary32 input. This checks the transform independently of hash collisions,
// the reduction tree and the proof of the open interval.
int check_draws() {
    constexpr uint32_t batch = 1u << 20;
    std::vector<float> values(batch);
    float* device;
    check(cudaMalloc(&device, batch * sizeof(float)));
    double worst = 0;
    for (uint32_t base = 0; base < (1u << 24); base += batch) {
        all_draws<<<batch / 256, 256>>>(device, base);
        check(cudaGetLastError());
        check(cudaMemcpy(values.data(), device, batch * sizeof(float), cudaMemcpyDeviceToHost));
        for (uint32_t i = 0; i < batch; ++i) {
            const float u = std::min(static_cast<float>((base + i + 0.5) * 0x1p-24), 0x1.fffffep-1f);
            const double ref = -std::log(-std::log(static_cast<double>(u)));
            const double error = std::abs(values[i] - ref);
            if (!(error <= 2e-6)) {
                std::fprintf(stderr, "Gumbel bucket %u expected %.10g got %.10g\n", base + i, ref, values[i]);
                check(cudaFree(device));
                return 1;
            }
            worst = std::max(worst, error);
        }
    }
    check(cudaFree(device));
    std::printf("Gumbel 16777216 buckets PASS (max abs error %.9g)\n", worst);
    return 0;
}
}  // namespace

int main(int argc, char** argv) {
    const bool racecheck = argc == 2 && std::strcmp(argv[1], "--racecheck") == 0;
    if (argc != 1 && !racecheck) return 2;
    const int width = racecheck ? 773 : 200058, stride = racecheck ? 784 : 201024;
    check_filter<1>(width, stride, 0.6f);
    check_filter<8>(width, stride, 1.f);
    Scores scores;
    Picks picks;
    int32_t draft[7] = {2, 256, 32, 251, 42, 5, 225};
    float prob[7];
    float *d_scores, *d_prob;
    int32_t *d_draft, *d_picks;
    check(cudaMalloc(&d_scores, sizeof(scores)));
    check(cudaMalloc(&d_prob, sizeof(prob)));
    check(cudaMalloc(&d_draft, sizeof(draft)));
    check(cudaMalloc(&d_picks, sizeof(picks)));

    clear(scores, NAN);
    scores[0] = 0;
    scores[1] = scores[2] = 1;
    scores[LD + 1] = scores[LD + 256] = INFINITY;
    scores[2 * LD + 33] = scores[2 * LD + 256] = -1;
    scores[3 * LD + 258] = -1e35f;
    scores[4 * LD + 65] = -0.0f;
    scores[4 * LD + 128] = 0.0f;
    std::fill_n(&scores[5 * LD], V, -INFINITY);
    scores[7 * LD + 258] = -INFINITY;
    scores[7 * LD + 257] = -3.0f;
    check(cudaMemcpy(d_scores, scores.data(), sizeof(scores), cudaMemcpyHostToDevice));
    inkling::launch_argmax_f32(d_scores, d_picks, 8, V, LD, nullptr);
    check(cudaGetLastError());
    check(cudaMemcpy(picks.data(), d_picks, sizeof(picks), cudaMemcpyDeviceToHost));
    int errors = check_picks("greedy", picks, {1, 1, 33, 258, 65, 0, 0, 257});

    check(cudaMemcpy(d_draft, draft, sizeof(draft), cudaMemcpyHostToDevice));
    auto sample = [&](uint64_t seed, float min_p) {
        check(cudaMemcpy(d_scores, scores.data(), sizeof(scores), cudaMemcpyHostToDevice));
        inkling::launch_spec_verify_sample_f32(d_scores, d_draft, 1.0f, seed,
                                               d_prob, d_picks, V, LD, nullptr, min_p);
        check(cudaGetLastError());
        check(cudaMemcpy(picks.data(), d_picks, sizeof(picks), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(prob, d_prob, sizeof(prob), cudaMemcpyDeviceToHost));
    };

    clear(scores, -100);
    // This seed hashes row 0 token 0 to 0xffffff0000000000. An unclamped
    // binary32 midpoint yields +infinity instead of 1.63553 vs ID 1's 1.80702.
    constexpr uint64_t endpoint = 0xaf989bf3a65da049ULL;
    scores[0] = -15;
    scores[1] = scores[2] = 0;
    constexpr int other[7] = {1, 33, 225, 32, 1, 257, 2};
    constexpr float relative[6] = {0, -17, -1, 1, -4, -3};
    for (int r = 1; r < 6; ++r) {
        scores[r * LD + draft[r]] = std::min(0.0f, relative[r]);
        scores[r * LD + other[r]] = std::min(0.0f, -relative[r]);
    }
    // ID 2 is one binary32 step outside the serial cutoff. Subtracting
    // the row maximum first rounds the difference back to exactly -16.
    scores[6 * LD + draft[6]] = 0.015625f;
    scores[6 * LD + other[6]] = std::nextafter(-15.984375f, -INFINITY);
    scores[7 * LD + 258] = 0;
    for (float min_p : {0.0f, 1e-10f, 0.02f, 1.0f}) {
        sample(endpoint, min_p);
        Picks expected = {};
        expected[7] = 258;
        for (int r = 0; r < 7; ++r) {
            const float* row = scores.data() + r * LD;
            const float mx = *std::max_element(row, row + V);
            auto mass = [=](float logit) {
                const float e = std::exp(logit - mx);
                return logit >= mx - 16 && e >= min_p ? e : 0.0f;
            };
            const float a = mass(row[draft[r]]);
            const float b = mass(row[other[r]]);
            const float ref = a / (a + b + (r == 0 ? mass(scores[0]) : 0.0f));
            expected[r] = b == 0 ? draft[r] : other[r];
            const float tolerance = ref == 0 || ref == 1 ? 0.0f : 1e-6f;
            if (!(std::abs(prob[r] - ref) <= tolerance)) {
                std::fprintf(stderr, "min_p=%g row %d expected p=%g got %g\n", min_p, r, ref, prob[r]);
                ++errors;
            }
        }
        errors += check_picks("Gumbel", picks, expected);
    }

    // Exact high-24-bit hash collisions, within one warp and across warps.
    auto tie = [&](uint64_t seed, int i, int j) {
        std::fill_n(&scores[7 * LD], V, -100.0f);
        scores[7 * LD + i] = scores[7 * LD + j] = 0;
        sample(seed, 0.02f);
        if (picks[7] != i) {
            std::fprintf(stderr, "Gumbel tie (%d,%d) got %d\n", i, j, picks[7]);
            ++errors;
        }
    };
    tie(23067805, 1, 2);    // 0x81c166
    tie(1266262, 33, 256);  // 0x2c0b12

    check(cudaFree(d_scores));
    check(cudaFree(d_prob));
    check(cudaFree(d_draft));
    check(cudaFree(d_picks));
    if (!racecheck) errors += check_draws();
    if (errors) return 1;
    std::puts("Inkling greedy and Gumbel ties, finite endpoint and min_p support PASS");
    return 0;
}
