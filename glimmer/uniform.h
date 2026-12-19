#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

// The specialized dot product omits Q4_K's eight scale multiplies and
// reads the minimum index just once. Validate the packed headers before
// uploading the tensor. The two fp16 factors (d, dmin) can still vary.
inline bool glimmer_uniform_q4_k(const uint8_t * data, size_t size) {
    constexpr size_t block = 144;
    if (size % block) return false;
    for (size_t offset = 0; offset < size; offset += block) {
        uint32_t scales[3];
        std::memcpy(scales, data + offset + 4, sizeof(scales));
        const unsigned m = data[offset + 8] & 63u;
        constexpr unsigned four = 0x01010101u;
        if (scales[0] != four ||
            scales[1] != (m | ((m >> 4) << 6)) * four ||
            scales[2] != (1 | ((m & 15) << 4)) * four) {
            return false;
        }
    }
    return true;
}
