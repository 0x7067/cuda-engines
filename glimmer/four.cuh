#pragma once

#include <cstdlib>

// The statically linked server submits the target graph on this thread.
// Only its generated rows use the multi-column kernels. Draft inference
// and prompt processing keep their normal dispatch. The tensor variant
// uses its own reduction order even for one generated row.
inline bool glimmer_four_enabled() {
    static const bool enabled = std::getenv("GLIMMER_FOUR") != nullptr;
    return enabled;
}

inline thread_local bool glimmer_decoding = false;

inline bool glimmer_four() {
    return glimmer_decoding && glimmer_four_enabled();
}

struct glimmer_decode_scope {
    const bool previous = glimmer_decoding;
    explicit glimmer_decode_scope(bool decoding) { glimmer_decoding = decoding; }
    ~glimmer_decode_scope() { glimmer_decoding = previous; }
};
