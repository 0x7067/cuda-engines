#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
rev=075e6c75d97b12089026c8cfa78256ae3ba183da
src=build/llama
if [[ ! -d $src/.git ]]; then
    git init "$src"
    git -C "$src" fetch --depth=1 https://github.com/ggml-org/llama.cpp "$rev"
    git -C "$src" checkout --detach FETCH_HEAD
fi
[[ $(git -C "$src" rev-parse HEAD) == "$rev" ]] || exit 1
if git -C "$src" apply --check ../../writer.patch 2>/dev/null; then
    git -C "$src" apply ../../writer.patch
else
    git -C "$src" apply --reverse --check ../../writer.patch
fi
# Keep experimental dispatch and token logging out of serving builds.
for patch in ../../trace.patch ../../dispatch.patch; do
    mode=()
    if [[ ${GLIMMER_DIAGNOSTICS:-0} != 1 ]]; then
        mode=(--reverse)
    fi
    if git -C "$src" apply "${mode[@]}" --check "$patch" 2>/dev/null; then
        git -C "$src" apply "${mode[@]}" "$patch"
    elif [[ ${GLIMMER_DIAGNOSTICS:-0} == 1 ]]; then
        git -C "$src" apply --reverse --check "$patch"
    else
        git -C "$src" apply --check "$patch"
    fi
done
cmp -s project.cuh "$src/ggml/src/ggml-cuda/glimmer-project.cuh" || cp project.cuh "$src/ggml/src/ggml-cuda/glimmer-project.cuh"
export CUDA_HOME=${CUDA_ROOT:-$(awk '/^CUDA_ROOT *:=/{print $3;exit}' ../qwen/Makefile)}
# Some runtime images ship nvcc without the NVIDIA management headers.
if [[ ! -f $CUDA_HOME/include/nvml.h ]]; then
    if [[ ! -f build/nvml.deb ]]; then
        curl -fLsS https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-nvml-dev-13-2_13.2.86-1_amd64.deb -o build/nvml.deb.tmp
        mv build/nvml.deb.tmp build/nvml.deb
    fi
    echo 'd452ef6a6fedbe2c8a8ea3a1a57924b7d10c1a74127961c15ac0258e4ef80225  build/nvml.deb' | sha256sum -c -
    dpkg-deb -x build/nvml.deb build/nvml
    export CPLUS_INCLUDE_PATH="$PWD/build/nvml/usr/local/cuda-13.2/targets/x86_64-linux/include${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"
fi
export PATH="$CUDA_HOME/bin:$PATH"
cc -O3 -fno-math-errno -c libm_compat.c -o build/libm_compat.o
cmake -S "$src" -B build/sm86 -DCMAKE_BUILD_TYPE=Release \
  "-DCMAKE_EXE_LINKER_FLAGS=$PWD/build/libm_compat.o -Wl,--wrap=sqrtf,--wrap=atan2f -lm" \
  -DCMAKE_CUDA_ARCHITECTURES=86-real -DCUDAToolkit_ROOT="$CUDA_HOME" \
  -DCMAKE_CXX_FLAGS=-fno-math-errno -DCMAKE_CUDA_FLAGS=-Xcompiler=-fno-math-errno \
  -DGGML_CUDA=ON -DGGML_STATIC=ON -DBUILD_SHARED_LIBS=OFF -DGGML_OPENMP=OFF \
  -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
cmake --build build/sm86 --target llama-server -j "${JOBS:-9}"
