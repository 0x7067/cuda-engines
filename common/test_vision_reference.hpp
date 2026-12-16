#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

// Test-only comparison of full BF16 encodings. The threshold is the
// existing Qwen test's worst-row cosine requirement.
template <int Channels, class Scalar>
bool check_vision_reference(const std::vector<Scalar>& output, const char* fixture) {
    static_assert(sizeof(Scalar) == 2);
    if (output.empty() || output.size() % Channels) return false;
    std::vector<Scalar> ref(output.size());
    std::ifstream f(fixture, std::ios::binary);
    if (!f.read(reinterpret_cast<char*>(ref.data()), ref.size() * 2) || f.peek() != EOF) return false;
    double min_cos = 1, sq_error = 0;
    const size_t rows = output.size() / Channels;
    size_t identical = 0;
    for (size_t row = 0; row < rows; ++row) {
        const auto* a = output.data() + row * Channels;
        const auto* b = ref.data() + row * Channels;
        if (!std::memcmp(a, b, Channels * sizeof(Scalar))) ++identical;
        double xx = 0, yy = 0, xy = 0;
        for (int d = 0; d < Channels; ++d) {
            double x = float(a[d]), y = float(b[d]);
            if (!std::isfinite(x) || !std::isfinite(y)) return false;
            xx += x * x;
            yy += y * y;
            xy += x * y;
            sq_error += (x - y) * (x - y);
        }
        if (!(xy > 0)) return false;
        min_cos = std::min(min_cos, xy / std::sqrt(xx * yy));
    }
    std::printf("reference min row cosine=%.7f RMSE=%.7f identical=%zu/%zu\n", min_cos,
                std::sqrt(sq_error / output.size()), identical, rows);
    return min_cos >= 0.995;
}
