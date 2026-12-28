#!/usr/bin/env bash
# Build both variants from one local copy of the turbo kernel headers.
# With --kv-skip, compare compact positions with/without empty-block jumps.
set -euo pipefail
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
patch=glimmer-q4-unpack.patch
flags=()
if [[ ${1:-} == --kv-skip ]]; then
    shift
    patch=glimmer-kv-skip.patch
fi
src=${1:-../build/llama-turbo/ggml/src/ggml-cuda}
headers=$tmp/ggml/src/ggml-cuda
mkdir -p "$headers"
cp "$src"/{smallops-fattn{,-q4},cp-async}.cuh "$headers/"
# The test defines the two SM86-specific ggml helpers itself.
touch "$headers/common.cuh"
if [[ $patch == glimmer-kv-skip.patch ]]; then
    root=$src/../../..
    mkdir "$tmp/src"
    cp "$root"/src/{llama-kv-cells.h,llama-kv-cache.cpp} "$tmp/src/"
    flags=(-DTEST_KV_SKIP -I"$tmp/src" -I"$root/src" -I"$root/include" -I"$root/ggml/include")
    if ! git -C "$tmp" apply -R --check "$PWD/glimmer-q4-unpack.patch" 2>/dev/null; then
        git -C "$tmp" apply "$PWD/glimmer-q4-unpack.patch"
    fi
fi
if git -C "$tmp" apply -R --check "$PWD/$patch" 2>/dev/null; then
    git -C "$tmp" apply -R "$PWD/$patch"
fi
cp "$headers/smallops-fattn.cuh" "$headers/baseline.cuh"
git -C "$tmp" apply "$PWD/$patch"
"${CUDA_ROOT:?set CUDA_ROOT}/bin/nvcc" -arch=sm_86 -std=c++20 -O3 -use_fast_math \
    -Xcompiler=-fno-math-errno -cudart static -Xptxas=-v -I"$headers" "${flags[@]}" test_q4_unpack.cu -o "$tmp/check"
"$tmp/check"
