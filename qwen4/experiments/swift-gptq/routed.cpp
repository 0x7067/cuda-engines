// CPU-only, group-local GPTQ. Tile output rows so each error update can
// vectorize across rows. Inputs are BF16 bits, outputs match QBN4 v1.
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>

extern "C" void routed(const uint16_t* weights, const float* factors,
                       uint8_t* packed, _Float16* scales, int rows, int groups) {
    constexpr int G = 128, R = 32;
    #pragma omp parallel for schedule(static)
    for (int base = 0; base < rows; base += R) {
        for (int g = 0; g < groups; ++g) {
            alignas(64) float w[G][R], scale[R], error[R];
            uint8_t codes[G][R];
            const float* u = factors + g * G * G;
            for (int r = 0; r < R; ++r) {
                const int offset = (base + r) * groups + g;
                float peak = 0;
                for (int j = 0; j < G; ++j) {
                    float v = std::bit_cast<float>(uint32_t(weights[offset * G + j]) << 16);
                    w[j][r] = v;
                    peak = std::max(peak, std::abs(v));
                }
                scales[offset] = static_cast<_Float16>(std::max(peak / 7.f, 1.e-6f));
                scale[r] = static_cast<float>(scales[offset]);
            }
            for (int j = 0; j < G; ++j) {
                for (int r = 0; r < R; ++r) {
                    float q = std::clamp(std::nearbyint(w[j][r] / scale[r]), -8.f, 7.f);
                    codes[j][r] = static_cast<uint8_t>(q + 8);
                    error[r] = (w[j][r] - q * scale[r]) / u[j * G + j];
                }
                for (int k = j + 1; k < G; ++k) {
                    for (int r = 0; r < R; ++r)
                        w[k][r] -= u[j * G + k] * error[r];
                }
            }
            for (int r = 0; r < R; ++r) {
                auto* dst = packed + ((base + r) * groups + g) * (G / 2);
                for (int j = 0; j < G; j += 2)
                    dst[j / 2] = codes[j][r] | (codes[j + 1][r] << 4);
            }
        }
    }
}
