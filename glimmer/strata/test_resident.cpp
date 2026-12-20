// Compile against the exact header applied to the pinned runner by build.sh.
#include "resident_input.hpp"
#include <cassert>

int main() {
    auto valid = [](size_t count, int limit) {
        std::string line = "1 {\"ids\":[28";
        for (size_t i = 1; i < count; ++i) line += ",202047";
        line += "],\"max_tokens\":" + std::to_string(limit) + "}";
        resident::Request req;
        bool ok = req.parse(line, 202048);
        if (ok) assert(req.lane == 1 && req.ids.size() == count && req.limit == limit);
        return ok;
    };
    assert(valid(65537, 1));
    assert(valid(1048559, 1));
    assert(!valid(1048560, 1));
    assert(valid(1, 1048559));
    assert(!valid(1, 1048560));
    assert(!valid(65536, 983025));
}
