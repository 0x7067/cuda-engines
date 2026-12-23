#!/usr/bin/env bash
# Build the native single-card resident worker. No GPU or model files needed.
set -euo pipefail
cd "$(dirname "$0")/.."
rev=163bf75776e12d299bf431912d9e7c6986203733
upstream=$PWD/build/strata-src
out=$PWD/build/strata-serving
cuda=${CUDA_ROOT:-$(awk '/^CUDA_ROOT *:=/{print $3;exit}' ../qwen/Makefile)}
export PATH="$cuda/bin:$PATH"
export NVCC_PREPEND_FLAGS="-cudart=static -Xcompiler=-fno-math-errno"
mkdir -p "$out"/{src,obj,bin}
exec 9>"$out/build.lock"
flock 9

# Materialize only the pinned Git tree, never the experimental working copy.
if [[ ! -d $upstream/.git ]]; then
    git init -q "$upstream"
fi
if ! git -C "$upstream" cat-file -e "$rev^{commit}" 2>/dev/null; then
    git -C "$upstream" fetch --depth=1 https://github.com/alesha-pro/Strata.git "$rev"
fi
tree=$(mktemp -d "$out/tree.XXXXXXXX")
trap 'rm -rf -- "$tree"' EXIT
git -C "$upstream" archive "$rev" engine/src/glimmer15 | tar -x -C "$tree"
patch --batch --fuzz=0 -d "$tree" -p1 < strata/projection.patch
patch --batch --fuzz=0 -d "$tree" -p1 < strata/resident.patch
patch --batch --fuzz=0 -d "$tree" -p1 < strata/prefix.patch
patch --batch --fuzz=0 -d "$tree" -p1 < strata/wide.patch
patch --batch --fuzz=0 -d "$tree" -p1 < strata/suffix.patch
patch --batch --fuzz=0 -d "$tree" -p1 < strata/gate.patch
patch --batch --fuzz=0 -d "$tree" -p1 < strata/load.patch
src=$tree/engine/src/glimmer15
cp project.cuh "$src/runner/glimmer-project.cuh"
cp strata/sampling.cuh strata/suffix.hpp strata/load_pair.hpp "$src/runner/"

# Use the upstream kernel recipes and dependencies. Skip GPU probes and
# benchmark binaries. Compile only the patched runner with the serving flags.
cat >> "$src/CMakeLists.txt" <<'CMAKE'

file(GLOB runner_headers CONFIGURE_DEPENDS runner/*.hpp runner/*.h runner/*.cuh)
add_custom_command(OUTPUT resident.o
  COMMAND ${NVCC} ${flags} --ptxas-options=-v -O3 -Xcompiler=-fopenmp -c
          ${CMAKE_CURRENT_SOURCE_DIR}/runner/glimmer_runner.cu -o resident.o
  DEPENDS runner/glimmer_runner.cu ${runner_headers} ${de_headers} ${pp_headers}
          glimmer/kernels/linear.cuh glimmer/weights/weights.hpp glimmer/target/target_engine.hpp)
set(resident_objects resident.o linear.o ${c_objects} ${inference_objects})
add_custom_target(resident_objects DEPENDS ${resident_objects} glimmer_weights glimmer_host)
string(JOIN " " object_list ${resident_objects})
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/resident.rsp" "${object_list}\n")
CMAKE
# Preserve timestamps for identical files so runner edits only rebuild the runner.
rsync -rc --delete "$src/" "$out/src/"
cmake -S "$out/src" -B "$out/obj" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_FLAGS="-O3 -fno-math-errno" -DNVCC="$cuda/bin/nvcc"
cmake --build "$out/obj" -j "${JOBS:-8}" --target resident_objects check_layout test_requests
ctest --test-dir "$out/obj" --output-on-failure
c++ -std=c++20 -O2 -Wall -Wextra -Werror -I"$src/runner" strata/test_resident.cpp -o "$tree/test_resident"
"$tree/test_resident"
c++ -std=c++20 -O2 -Wall -Wextra -Werror -I"$src/runner" strata/test_prefix.cpp -o "$tree/test_prefix"
"$tree/test_prefix"
c++ -std=c++20 -O2 -Wall -Wextra -Werror strata/test_suffix.cpp -o "$tree/test_suffix"
"$tree/test_suffix"

# Ubuntu 26.04's static libcrypto also uses the jitterentropy archive.
# Supply its dev package locally when missing, without touching the host.
read -ra crypto <<< "$(pkg-config --static --libs libcrypto)"
if [[ " ${crypto[*]} " == *" -l:libjitterentropy.a "* && $(c++ -print-file-name=libjitterentropy.a) == libjitterentropy.a ]]; then
    deb=$out/libjitterentropy3-dev.deb
    if [[ ! -f $deb ]]; then
        curl -fLsS --retry 3 -o "$tree/jitter.deb" \
            https://archive.ubuntu.com/ubuntu/pool/universe/j/jitterentropy-library/libjitterentropy3-dev_3.6.3-1_amd64.deb
        mv "$tree/jitter.deb" "$deb"
    fi
    echo "fa70d1a557fbe9f2a2977b332e1c654c29f3b79bc947f24b385873f63c320d18  $deb" | sha256sum -c -
    dpkg-deb -x "$deb" "$tree/jitter"
    crypto=("-L$tree/jitter/usr/lib/x86_64-linux-gnu" "${crypto[@]}")
fi
cd "$out/obj"
bin=$tree/glimmer-resident
c++ -fno-math-errno -O3 -static-libgcc -static-libstdc++ -L"$cuda/lib64" \
    @resident.rsp libglimmer_weights.a libglimmer_host.a \
    -Wl,-Bstatic -lgomp -lcudart_static "${crypto[@]}" -Wl,-Bdynamic -lm -lrt -lpthread -ldl -o "$bin"

# Check direct dependencies and the Ubuntu 24.04 glibc ceiling before publishing.
needed=$(readelf -d "$bin" | awk -F '[][]' '/NEEDED/{print $2}')
printf 'Shared libraries:\n%s\n' "$needed"
if grep -Ev '^(lib[cm]\.so\.6|ld-linux-x86-64\.so\.2)$' <<< "$needed"; then
    echo "Unexpected runtime dependency" >&2
    exit 1
fi
max=$(readelf -V "$bin" | grep -oE 'GLIBC_[0-9.]+' | sort -Vu | tail -1)
printf 'Maximum required glibc version %s\n' "$max"
printf '%s\n' "$max" GLIBC_2.39 | sort -VC || { echo "Requires newer glibc" >&2; exit 1; }
ldd -r "$bin" 2>&1 | tee "$out/abi.log"
if grep -Eq 'not found|undefined symbol' "$out/abi.log"; then exit 1; fi
chmod 0755 "$bin"
mv -f "$bin" "$out/bin/glimmer-resident"
sha256sum "$out/bin/glimmer-resident"
