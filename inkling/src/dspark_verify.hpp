#pragma once

#include <cstdint>
#include <utility>

namespace inkling::dspark {

struct Decision {
    int32_t token;
    bool accepted;
};

struct Prefix {
    int count;
    int matches;
    int32_t pending;
};

// Verify at most seven draft tokens plus the bonus. A single seed may
// prepare all the GPU rows, but host draws for an unused row must never
// advance the stream past a stop, cancellation or reasoning transition.
template<class Choose, class Publish>
Prefix verify(Choose choose, Publish publish) {
    for (int row = 0; row < 7; ++row) {
        const Decision pick = choose(row);
        if (!publish(pick.token, row + 1) || !pick.accepted)
            return {row + 1, row + int(pick.accepted), pick.token};
    }
    const int32_t bonus = choose(7).token;
    publish(bonus, 8);
    return {8, 7, bonus};
}

// Both the serial sampler and sampled verification truncate the same
// sorted candidates. Top-k may split a tie at the cutoff.
using Candidate = std::pair<float, int32_t>;
inline bool ranked(const Candidate& a, const Candidate& b) {
    return a.first > b.first || (a.first == b.first && a.second < b.second);
}

}  // namespace inkling::dspark
