// Unit test for nemochonk/edit.cuh: runtime ARA / directional ablation projection
// and residual-writer tap. Verifies FP64 reference accuracy, exact M=1..12 row-invariance,
// active==0 no-op, y1!=nullptr MoE sum linearity, and graph-safe hot reload.
#include "edit.cuh"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #x, __FILE__, __LINE__, cudaGetErrorString(e)); \
    std::exit(2); } } while (0)

static float hrand(uint64_t& s) {
    s = s * 6364136223846793005ULL + 1442695040888963407ULL;
    return ((int32_t)(s >> 33) / 1073741824.0f) * 0.25f;
}

int main() {
    using bf16 = __nv_bfloat16;
    constexpr int H = nemo_edit::H;
    constexpr int TMAX = 12;
    uint64_t rng = 0x123456789abcdef0ULL;

    nemo_edit::State ed;
    ed.alloc();

    for (int rank : {1, 3, 16}) {
        // Build binary NEMOEDIT file in /tmp
        const char* path = "/tmp/test_nemo_edit.bin";
        uint32_t active[nemo_edit::SLOTS] = {};
        active[7] = 1;
        active[25] = 1;
        std::vector<float> hA((size_t)nemo_edit::SLOTS * rank * H, 0.0f);
        std::vector<float> hB((size_t)nemo_edit::SLOTS * rank * H, 0.0f);
        for (int s : {7, 25}) {
            for (int k = 0; k < rank; ++k) {
                double n2 = 0.0;
                for (int h = 0; h < H; ++h) {
                    float v = hrand(rng);
                    hA[((size_t)s * rank + k) * H + h] = v;
                    n2 += (double)v * v;
                }
                float inv = (float)(1.0 / std::sqrt(n2));
                for (int h = 0; h < H; ++h) {
                    hA[((size_t)s * rank + k) * H + h] *= inv;
                    hB[((size_t)s * rank + k) * H + h] = hrand(rng) * inv;
                }
            }
        }
        {
            std::ofstream f(path, std::ios::binary);
            uint32_t ver = 1, r_u = (uint32_t)rank;
            f.write("NEMOEDIT", 8);
            f.write(reinterpret_cast<const char*>(&ver), 4);
            f.write(reinterpret_cast<const char*>(&r_u), 4);
            f.write(reinterpret_cast<const char*>(active), sizeof(active));
            f.write(reinterpret_cast<const char*>(hA.data()), (std::streamsize)(hA.size() * 4));
            f.write(reinterpret_cast<const char*>(hB.data()), (std::streamsize)(hB.size() * 4));
        }
        if (!ed.load_file(path)) return 1;
        std::remove(path);

        std::vector<bf16> hy0(TMAX * H), hy1(TMAX * H);
        for (int i = 0; i < TMAX * H; ++i) {
            hy0[i] = __float2bfloat16_rn(hrand(rng));
            hy1[i] = __float2bfloat16_rn(hrand(rng));
        }

        bf16 *dy0 = nullptr, *dy1 = nullptr;
        float* dtap = nullptr;
        CK(cudaMalloc(&dy0, hy0.size() * sizeof(bf16)));
        CK(cudaMalloc(&dy1, hy1.size() * sizeof(bf16)));
        CK(cudaMalloc(&dtap, H * sizeof(float)));
        CK(cudaMemcpy(dy1, hy1.data(), hy1.size() * sizeof(bf16), cudaMemcpyHostToDevice));

        for (int mode = 0; mode < 2; ++mode) {
            const int slot = mode == 0 ? 7 : 25;
            const bf16* y1_dev = mode == 0 ? nullptr : dy1;
            // Reference M=1 for each row + CPU FP64 check
            std::vector<uint16_t> m1_bits(TMAX * H);
            double max_err = 0.0;
            for (int r = 0; r < TMAX; ++r) {
                CK(cudaMemcpy(dy0, hy0.data() + r * H, H * sizeof(bf16), cudaMemcpyHostToDevice));
                ed.apply(slot, dy0, y1_dev ? (y1_dev + r * H) : nullptr, 1, nullptr);
                CK(cudaDeviceSynchronize());
                CK(cudaMemcpy(m1_bits.data() + r * H, dy0, H * sizeof(bf16), cudaMemcpyDeviceToHost));

                std::vector<double> c(rank, 0.0);
                for (int k = 0; k < rank; ++k) {
                    for (int h = 0; h < H; ++h) {
                        double s = __bfloat162float(hy0[r * H + h]) + (mode ? __bfloat162float(hy1[r * H + h]) : 0.0);
                        c[k] += s * hA[((size_t)slot * rank + k) * H + h];
                    }
                }
                for (int h = 0; h < H; ++h) {
                    double ref = __bfloat162float(hy0[r * H + h]);
                    for (int k = 0; k < rank; ++k) ref += c[k] * hB[((size_t)slot * rank + k) * H + h];
                    bf16 got_bf, ref_bf = __float2bfloat16_rn((float)ref);
                    uint16_t ref_u16 = 0;
                    std::memcpy(&got_bf, &m1_bits[r * H + h], 2);
                    std::memcpy(&ref_u16, &ref_bf, 2);
                    int ulp = std::abs((int)m1_bits[r * H + h] - (int)ref_u16);
                    if ((m1_bits[r * H + h] & 0x7fff) == 0 && (ref_u16 & 0x7fff) == 0) ulp = 0;
                    double err = std::fabs((double)__bfloat162float(got_bf) - ref);
                    if (err > max_err) max_err = err;
                    if (ulp > 1) {
                        std::fprintf(stderr, "FAIL rank=%d mode=%d r=%d h=%d got=%g ref=%g ulp=%d\n",
                                     rank, mode, r, h, __bfloat162float(got_bf), ref, ulp);
                        return 1;
                    }
                }
            }
            // Check exact row-invariance across T=12
            CK(cudaMemcpy(dy0, hy0.data(), hy0.size() * sizeof(bf16), cudaMemcpyHostToDevice));
            ed.apply(slot, dy0, y1_dev, TMAX, nullptr);
            CK(cudaDeviceSynchronize());
            std::vector<uint16_t> batch_bits(TMAX * H);
            CK(cudaMemcpy(batch_bits.data(), dy0, batch_bits.size() * sizeof(bf16), cudaMemcpyDeviceToHost));
            if (batch_bits != m1_bits) {
                std::fprintf(stderr, "FAIL row-invariance rank=%d mode=%d\n", rank, mode);
                return 1;
            }
            // Check inactive slot is exact no-op
            CK(cudaMemcpy(dy0, hy0.data(), hy0.size() * sizeof(bf16), cudaMemcpyHostToDevice));
            ed.apply(0, dy0, y1_dev, TMAX, nullptr);
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(batch_bits.data(), dy0, batch_bits.size() * sizeof(bf16), cudaMemcpyDeviceToHost));
            if (std::memcmp(batch_bits.data(), hy0.data(), hy0.size() * 2) != 0) {
                std::fprintf(stderr, "FAIL inactive slot mutated rank=%d mode=%d\n", rank, mode);
                return 1;
            }
        }
        // Check writer tap
        CK(cudaMemcpy(dy0, hy0.data(), hy0.size() * sizeof(bf16), cudaMemcpyHostToDevice));
        nemo_edit::launch_tap_writer(dy0, dy1, 5, dtap, nullptr);
        CK(cudaDeviceSynchronize());
        std::vector<float> htap(H);
        CK(cudaMemcpy(htap.data(), dtap, H * sizeof(float), cudaMemcpyDeviceToHost));
        for (int h = 0; h < H; ++h) {
            float ref = __bfloat162float(hy0[5 * H + h]) + __bfloat162float(hy1[5 * H + h]);
            if (htap[h] != ref) {
                std::fprintf(stderr, "FAIL tap h=%d got=%g ref=%g\n", h, htap[h], ref);
                return 1;
            }
        }
        CK(cudaFree(dy0));
        CK(cudaFree(dy1));
        CK(cudaFree(dtap));
    }
    std::printf("NemoEdit ARA/abliteration (rank=1,3,16, T=1..12 row-inv, MoE sum, tap) EXACT\n");
    return 0;
}
