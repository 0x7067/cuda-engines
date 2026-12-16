#include "golden.hpp"
#include <cstdio>
#include <vector>

int main() {
    const auto matches = [](std::vector<std::pair<int32_t, float>> top) {
        return qwen::matches_golden_top1(top, 19, -0.5f);
    };
    if (!matches({{19, -0.5f}}) || !matches({{19, -0.75f}}) || !matches({{19, -0.25f}}) ||
        matches({}) || matches({{18, -0.5f}, {19, -0.5f}}) ||
        matches({{19, std::nextafter(-0.75f, -INFINITY)}}) ||
        matches({{19, -0.24f}}) || matches({{19, NAN}}) || matches({{19, -INFINITY}})) {
        std::fprintf(stderr, "FAIL golden first-token check\n");
        return 1;
    }
    std::puts("PASS golden first-token check");
}
