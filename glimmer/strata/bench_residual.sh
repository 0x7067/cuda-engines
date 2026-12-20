#!/usr/bin/env bash
# Pass the same verified OpenUncensored direction file used for serving.
set -euo pipefail
edit=$(realpath "${1:?expected path to edit-3dad515a57dd.f32}")
cd "$(dirname "$0")/.."
cuda=${CUDA_ROOT:-$(awk '/^CUDA_ROOT *:=/{print $3;exit}' ../qwen/Makefile)}
out=build/strata-serving/bin
mkdir -p "$out"
"$cuda/bin/nvcc" -arch=sm_86 -std=c++20 -O3 -cudart static -Xcompiler=-fno-math-errno \
    -Xptxas=-v strata/test_residual.cu -o "$out/test_residual"
"$out/test_residual" "$edit"
