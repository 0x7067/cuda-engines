// CPU only. Both paths verify the same immutable Strata release.
#include "load_pair.hpp"
#include <chrono>
#include <cstdio>
int main(int argc, char** argv) {
    if (argc != 2) return 2;
    const std::string root = argv[1];
    using Clock = std::chrono::steady_clock;
    for (bool parallel : {false, true, true, false}) {
        auto start = Clock::now();
        auto models = parallel ? resident::Models::load(root) : resident::Models{
            glimmer::Weights(root+"/packed-int4", false),
            glimmer::Weights(root+"/packed-int4-assistant", true)};
        double seconds = std::chrono::duration<double>(Clock::now()-start).count();
        std::printf("%s %.3f s target=%zu assistant=%zu\n", parallel ? "parallel" : "serial",
                    seconds, models.target.views().size(), models.assistant.views().size());
        std::fflush(stdout);
    }
}
