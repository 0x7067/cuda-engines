#!/usr/bin/env bash
# Run after make glimmer. Paths in --save and --check are relative to cwd.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
cuda=${CUDA_ROOT:-$(awk '/^CUDA_ROOT *:=/{print $3;exit}' "$root/qwen/Makefile")}
out=$root/glimmer/build/strata-serving
"$cuda/bin/nvcc" -arch=sm_86 -std=c++20 -O3 -cudart static -Xcompiler=-fno-math-errno \
    -I"$out/src" "$root/glimmer/strata/test_linear.cu" "$out/obj/linear.o" \
    -o "$out/bin/test_linear"
"$out/bin/test_linear" "$@"
