#include "uniform.h"

#include <array>
#include <cassert>

int main() {
    std::array<uint8_t, 144 * 2> packed{};
    for (int m = 0; m < 64; ++m) {
        for (int block : {0, 144}) {
            auto * sc = packed.data() + block + 4;
            for (int i = 0; i < 4; ++i) {
                sc[i] = 1;
                sc[i+4] = m + 64 * (m / 16);
                sc[i+8] = 1 + 16 * (m % 16);
            }
        }
        assert(glimmer_uniform_q4_k(packed.data(), packed.size()));
        assert(!glimmer_uniform_q4_k(packed.data(), packed.size()-1));
        // Flip each individual scale/min bit, including both split fields.
        for (int i = 144 + 4; i < 144 + 16; ++i) {
            for (int bit = 0; bit < 8; ++bit) {
                packed[i] ^= 1 << bit;
                assert(!glimmer_uniform_q4_k(packed.data(), packed.size()));
                packed[i] ^= 1 << bit;
            }
        }
    }
}
