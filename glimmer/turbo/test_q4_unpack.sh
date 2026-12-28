#!/usr/bin/env bash
# Build both variants from one local copy of the turbo kernel headers.
set -euo pipefail
cd "$(dirname "$0")"
src=${1:-../build/llama-turbo/ggml/src/ggml-cuda}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cp "$src"/{smallops-fattn{,-q4},cp-async}.cuh "$tmp/"
# The test defines the two SM86-specific ggml helpers itself.
touch "$tmp/common.cuh"
if git -C "$tmp" apply --check -p4 "$PWD/glimmer-q4-unpack.patch" 2>/dev/null; then
    cp "$tmp/smallops-fattn.cuh" "$tmp/baseline.cuh"
    git -C "$tmp" apply -p4 "$PWD/glimmer-q4-unpack.patch"
else
    cp "$tmp/smallops-fattn.cuh" "$tmp/candidate.cuh"
    git -C "$tmp" apply -R -p4 "$PWD/glimmer-q4-unpack.patch"
    mv "$tmp/smallops-fattn.cuh" "$tmp/baseline.cuh"
    mv "$tmp/candidate.cuh" "$tmp/smallops-fattn.cuh"
fi
"${CUDA_ROOT:?set CUDA_ROOT}/bin/nvcc" -arch=sm_86 -std=c++20 -O3 -use_fast_math \
    -Xcompiler=-fno-math-errno -cudart static -Xptxas=-v -I"$tmp" test_q4_unpack.cu -o "$tmp/check"
"$tmp/check"
