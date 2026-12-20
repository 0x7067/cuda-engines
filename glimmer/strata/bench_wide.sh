#!/usr/bin/env bash
# Build after make glimmer. Optional argument caps the largest test bucket.
set -euo pipefail
cd "$(dirname "$0")/.."
cuda=${CUDA_ROOT:-$(awk '/^CUDA_ROOT *:=/{print $3;exit}' ../qwen/Makefile)}
out=build/strata-serving
"$cuda/bin/nvcc" -arch=sm_86 -std=c++20 -O3 -cudart static -Xcompiler=-fno-math-errno \
    -I"$out/src" strata/test_wide.cu "$out"/obj/{attention,attn_prep,attn_sm86,norm_quant_sm86}.o \
    -o "$out/bin/test_wide"
"$out/bin/test_wide" "$@"
