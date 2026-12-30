#pragma once

#include <string>
#include <string_view>

namespace engines {

// Token boundaries can split a Unicode scalar anywhere. Keep only a valid
// partial sequence and replace each ill-formed maximal subpart once.
class Utf8Stream {
public:
    std::string push(std::string_view bytes) {
        std::string out;
        out.reserve(pending_.size() + bytes.size());
        for (unsigned char b : bytes) {
            if (!pending_.empty()) {
                const unsigned char lead = pending_.front();
                const bool second = pending_.size() == 1;
                if (b >= 0x80 && b <= 0xbf &&
                    !(second && ((lead == 0xe0 && b < 0xa0) || (lead == 0xed && b >= 0xa0) ||
                                 (lead == 0xf0 && b < 0x90) || (lead == 0xf4 && b >= 0x90)))) {
                    pending_ += static_cast<char>(b);
                    if (pending_.size() == (lead < 0xe0 ? 2u : lead < 0xf0 ? 3u : 4u)) {
                        out += pending_;
                        pending_.clear();
                    }
                    continue;
                }
                out += replacement;
                pending_.clear();
                // An unexpected byte may itself start a character.
            }
            if (b < 0x80) out += static_cast<char>(b);
            else if (b >= 0xc2 && b <= 0xf4) pending_ += static_cast<char>(b);
            else out += replacement;
        }
        return out;
    }

    std::string flush() {
        if (pending_.empty()) return {};
        reset();
        return replacement;
    }

    void reset() { pending_.clear(); }

private:
    static constexpr const char* replacement = "\xef\xbf\xbd";
    std::string pending_;
};

}  // namespace engines
