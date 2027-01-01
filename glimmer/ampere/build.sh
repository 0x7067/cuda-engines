#!/bin/bash
# Build only the HTTP server against the matching Linux x86-64 release.
# Arguments: source, runtime directory, fresh output directory.
set -euo pipefail
root=$(realpath "$(dirname "$0")")
runtime=$(realpath "$2")
mkdir "$3"
out=$(realpath "$3")
cd "$1"
grep -q '^346ccb588e52620ac14975abb83277d360adaebe ' "$runtime/COMMIT"
patch --fuzz=0 -p1 < "$root/greedy.patch"
sed '/^#cmakedefine/d;s/@N_ASSETS@/0/g' ui/apps/chat/ui.h.in > "$out/ui.h"
export out
export CXX=${CXX:-clang++}
export CC=${CC:-clang}
flags=(-fPIC -O2 -fno-math-errno -DNDEBUG -pthread)
includes=(-I. -Iinclude -Isrc -Iggml/src -Iggml/include -Icommon -Itools/server -Itools/mtmd
          -Ivendor -Ivendor/hash -Ivendor/cpp-httplib -I"$out")
"$CC" "${flags[@]}" -Ivendor/hash -c vendor/hash/sha256/sha256.c -o "$out/sha256.o"
"$CC" "${flags[@]}" -Ivendor/hash -c vendor/hash/xxhash/xxhash.c -o "$out/xxhash.o"
printf '%s\n' tools/server/server*.cpp vendor/hash/hash.cpp vendor/hash/sha1/sha1.c vendor/cpp-httplib/httplib.cpp |
    xargs -P "${JOBS:-3}" -n1 bash -ec '
        source=${!#}
        echo "$source"
        "$CXX" -std=c++17 -x c++ -DCPPHTTPLIB_FORM_URL_ENCODED_PAYLOAD_MAX_LENGTH=1048576 \
            -DCPPHTTPLIB_LISTEN_BACKLOG=512 -DCPPHTTPLIB_REQUEST_URI_MAX_LENGTH=32768 \
            -DCPPHTTPLIB_TCP_NODELAY=1 "${@:1:$#-1}" -c "$source" -o "$out/${source##*/}.o"
    ' _ "${flags[@]}" "${includes[@]}"
sed 's/@N_ASSETS@/0/g;s/@USE_GZIP@/false/g;/^@ASSET_/d' ui/apps/chat/ui.cpp.in > "$out/ui.cpp"
"$CXX" -std=c++17 "${flags[@]}" -c "$out/ui.cpp" -o "$out/ui.o"
# shellcheck disable=SC2016  # $ORIGIN is expanded by the dynamic loader.
"$CXX" -shared -s -pthread -Wl,-z,defs,-soname,libllama-server-impl.so,-rpath,'$ORIGIN' \
    "$out"/*.o -L"$runtime" -lllama-common -lmtmd -lllama -lggml -lggml-base -ldl \
    -o "$out/libllama-server-impl.so"
