#include "suffix.hpp"
#include <cassert>
#include <numeric>

int main() {
    resident::Suffix suffix;
    std::vector<int> prompt(47);
    std::iota(prompt.begin(), prompt.end(), 0);
    suffix.start(prompt, 128);
    assert(!suffix.predict());
    suffix.accept(prompt.data(), 16, false);
    assert(suffix.predict());
    for (int i=0; i<16; ++i) assert(suffix.proposal[i] == 15+i);
    suffix.accept(prompt.data()+16, 16, true);
    assert(suffix.predict());
    assert(suffix.proposal.back() == 46);
    suffix.start({1, 2}, 128);
    assert(!suffix.predict());
    prompt.assign(17, 42);
    suffix.start(prompt, 128);
    assert(suffix.predict());
    for (int token : suffix.proposal) assert(token == 42);
    suffix.accept(prompt.data(), 1, true);
    assert(!suffix.predict());
    suffix.accept(prompt.data(), 16, false);
    assert(suffix.predict());
    prompt.back() += 65536; // same hash, different token
    suffix.start(prompt, 128);
    assert(!suffix.predict());

    // A period that does not divide a verifier block exercises wraparound.
    prompt.resize(24);
    for (int i=0; i<24; ++i) prompt[i]=i%7;
    suffix.start(prompt, 128);
    assert(suffix.predict());
    for (int i=0; i<16; ++i) assert(suffix.proposal[i] == (23+i)%7);

    // Compare a whole continuation against the original prompt, including
    // tokens that encoded to zero and spans near the context limit.
    prompt.resize(1048000);
    for (int i=0; i<int(prompt.size()); ++i) prompt[i]=i%31;
    suffix.start(prompt, 512);
    assert(suffix.predict());
    for (int i=0; i<16; ++i) assert(suffix.proposal[i] == (1047999+i)%31);
}
