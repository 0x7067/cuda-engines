#pragma once
#include <algorithm>
#include <array>
#include <vector>

namespace resident {
// A direct-mapped index of previous 16-token spans. A collision only
// displaces an opportunity: always compare the full span before proposing.
class Suffix {
    static constexpr int span = 16;
    static constexpr unsigned mask = 65535;
    std::vector<int> ids;
    std::vector<int> end;
    unsigned hash = 0;
    int previous = 0;
    int retry = 0;
    void add(int token) {
        ids.push_back(token);
        const int n = int(ids.size());
        // Rolling base-31 hash modulo 2^16. Remove the outgoing digit.
        hash = hash * 31u + unsigned(token);
        if (n < span) return;
        if (n > span) {
            constexpr unsigned power = [] {
                unsigned p = 1;
                for (int i = 0; i < span; ++i) p *= 31u;
                return p;
            }();
            hash -= power * unsigned(ids[n-span-1]);
        }
        auto& slot = end[hash & mask];
        previous = slot;
        slot = n;
    }
public:
    std::array<int, span> proposal{};
    void start(const std::vector<int>& prompt, int limit) {
        ids.clear();
        ids.reserve(prompt.size() + limit);
        end.assign(mask+1, 0);
        hash = previous = retry = 0;
        for (int token : prompt) add(token);
    }
    void accept(const int* tokens, int count, bool copied) {
        for (int i = 0; i < count; ++i) add(tokens[i]);
        if (copied && count < span) retry = int(ids.size()) + span;
    }
    bool predict() {
        const int n = int(ids.size());
        if (!previous || n < retry ||
            !std::equal(ids.end()-span, ids.end(), ids.begin()+previous-span))
            return false;
        proposal[0] = ids.back();
        // Overlapping matches can continue a periodic sequence.
        for (int i = 1; i < span; ++i)
            proposal[i] = ids[previous + (i-1) % (n-previous)];
        return true;
    }
};
}
