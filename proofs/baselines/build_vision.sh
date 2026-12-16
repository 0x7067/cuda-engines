#!/usr/bin/env bash
# Both revisions must export the same VisionEncoder interface for this probe.
set -euo pipefail
src=$(cd "${1:?expected engine source tree}" && pwd)
dest=${2:?expected empty output directory}
script=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$dest"
for engine in qwen qwen4 inkling; do
    dir=$src/$engine
    targets=(build/vision.o build/safetensors.o)
    if [[ $engine == inkling ]]; then targets+=(build/kernels.o); fi
    make -C "$dir" "${targets[@]}"
    nvcc=$(awk '/^CUDA_ROOT :=/{print $3}' "$dir/Makefile")/bin/nvcc
    [[ ! -e "$dest/$engine" ]] || { echo "Refusing to overwrite $dest/$engine"; exit 1; }
    "$nvcc" -O3 -std=c++20 -arch=sm_86 -cudart static -Xcompiler "-O3 -fno-math-errno -pthread" \
        -DENGINE="$engine" -I"$dir/src" "$script/vision_probe.cu" "${targets[@]/#/$dir/}" \
        -o "$dest/$engine" -ldl -lpthread -lrt
done
