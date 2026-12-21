#!/usr/bin/env bash
# Build the standalone checks against the same CUDA sources as the server.
set -euo pipefail
cd "$(dirname "$0")/.."
CUDA_ROOT=${CUDA_ROOT:-$(awk '/^CUDA_ROOT *:=/{print $3;exit}' qwen/Makefile)}
for name in tensor mmvq select conv; do
    "$CUDA_ROOT/bin/nvcc" -arch=sm_86 -std=c++20 -O3 -DNDEBUG -use_fast_math -extended-lambda \
      -Xcompiler=-fno-math-errno,-ffunction-sections -Xlinker --gc-sections -cudart static \
      -DGGML_CUDA_USE_GRAPHS -DGGML_SCHED_MAX_COPIES=4 --ptxas-options=-v \
      -Iglimmer/build/llama-active/ggml/src -Iglimmer/build/llama-active/ggml/include \
      -Iglimmer/build/nvml/usr/local/cuda-13.2/targets/x86_64-linux/include \
      "glimmer/test_four_$name.cu" -o "glimmer/build/test_four_$name"
done
