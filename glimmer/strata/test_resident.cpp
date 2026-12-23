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
        if (ok) assert(req.temperature == 0 && req.lane == 1 && req.ids.size() == count && req.limit == limit);
        return ok;
    };
    const std::string prefix = R"(2 {"ids":[28],"max_tokens":1,"temperature":)";
    const std::string suffix = R"(,"top_p":1.0,"min_p":0.0,"top_k":0,"seed":)";
    resident::Request sampled;
    assert(sampled.parse(prefix + "0.7" + suffix + "-1}", 202048));
    assert(sampled.lane == 2 && sampled.temperature == 0.7f && sampled.top_p == 1 &&
           sampled.min_p == 0 && sampled.top_k == 0 && sampled.seed == -1);
    for (auto seed : {"-9223372036854775808", "9223372036854775807"})
        assert(resident::Request{}.parse(prefix + "1e-3" + suffix + seed + "}", 202048));
    for (auto seed : {"-9223372036854775809", "9223372036854775808", "1.5"})
        assert(!resident::Request{}.parse(prefix + "1" + suffix + seed + "}", 202048));
    for (auto temp : {"nan", "inf", "0", "-1"})
        assert(!resident::Request{}.parse(prefix + temp + suffix + "0}", 202048));
    assert(!resident::Request{}.parse(prefix + "0.7}", 202048));
    assert(valid(65537, 1));
    assert(valid(1048559, 1));
    assert(!valid(1048560, 1));
    assert(valid(1, 1048559));
    assert(!valid(1, 1048560));
    assert(!valid(65536, 983025));
}
