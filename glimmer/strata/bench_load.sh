#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
out=$root/glimmer/build/strata-serving
c++ -std=c++20 -O3 -Wall -Wextra -Werror -pthread -I"$out/src" \
    "$root/glimmer/strata/test_load.cpp" "$out/obj/libglimmer_weights.a" -lcrypto \
    -o "$out/bin/test_load"
"$out/bin/test_load" "${1:?expected path to Strata weights}"
