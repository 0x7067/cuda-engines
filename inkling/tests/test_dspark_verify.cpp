#include "dspark_verify.hpp"

#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <vector>

using namespace inkling::dspark;

int main() {
    // Simulate one acceptance draw and an extra residual draw only on
    // rejection. The host must stop asking for draws as soon as the emitted
    // prefix hits a policy boundary, even when every proposal is correct.
    for (int first_error = 0; first_error <= 7; ++first_error) {
        for (int budget = 1; budget <= 8; ++budget) {
            int rows = 0, draws = 0, emitted = 0;
            auto result = verify([&](int row) -> Decision {
                if (row != rows++ || emitted != row)
                    throw std::runtime_error("Speculative RNG ran ahead of the callback");
                ++draws;
                if (row < first_error) return {row, true};
                if (row < 7) ++draws;
                return {100 + row, false};
            }, [&](int id, int count) {
                int expected = emitted < first_error ? emitted : 100 + emitted;
                if (count != ++emitted || id != expected)
                    throw std::runtime_error("Unexpected callback order");
                return count < budget;
            });
            const int count = std::min(first_error + 1, budget);
            const bool reached_error = count > first_error && first_error < 7;
            if (rows != count || emitted != count || draws != count + int(reached_error) ||
                result.count != count || result.matches != std::min(first_error, budget) ||
                result.pending != (count > first_error ? 100 : 0) + count - 1)
                throw std::runtime_error("Incorrect draws or committed state");
        }
    }
    std::vector<Candidate> ties;
    for (int i = 127; i >= 0; --i) ties.emplace_back(i % 2 ? -0.0f : 0.0f, i);
    std::sort(ties.begin(), ties.end(), ranked);
    for (int i = 0; i < 128; ++i)
        if (ties[i].second != i) throw std::runtime_error("Unstable top-k tie");
    puts("DSpark rejection, prefix RNG consumption and host ties PASS (64 boundaries)");
}
