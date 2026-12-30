#pragma once

#include "json.hpp"

#include <limits>

namespace engines {

// Prefer the current Chat Completions field. Clients may send either
// option as null. Clamp before narrowing to the engines' int counters.
inline int requested_tokens(const JsonValue& request, int fallback) {
    for (const char* key : {"max_completion_tokens", "max_tokens"}) {
        const auto* value = request.get(key);
        if (!value || !value->is_number()) continue;
        const double n = value->as_double();
        if (!(n >= 1)) return 1;
        constexpr int limit = std::numeric_limits<int>::max();
        return n >= limit ? limit : static_cast<int>(n);
    }
    return fallback;
}

}  // namespace engines
