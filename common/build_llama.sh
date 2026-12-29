#!/usr/bin/env bash
# Build a patched llama-server from an engine directory with its own build/.
set -euo pipefail
src=$1 out=$2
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
cc -O3 -fno-math-errno -c ../common/libm_compat.c -o build/libm_compat.o
cmake -S "$src" -B "$out" -DCMAKE_BUILD_TYPE=Release \
  "-DCMAKE_EXE_LINKER_FLAGS=$PWD/build/libm_compat.o -Wl,--wrap=sqrtf,--wrap=atan2f -lm" \
  -DCMAKE_CUDA_ARCHITECTURES=86-real -DCUDAToolkit_ROOT="$CUDA_HOME" \
  -DCMAKE_CXX_FLAGS=-fno-math-errno -DCMAKE_CUDA_FLAGS=-Xcompiler=-fno-math-errno \
  -DGGML_CUDA=ON -DGGML_STATIC=ON -DBUILD_SHARED_LIBS=OFF -DGGML_OPENMP=OFF \
  -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
cmake --build "$out" --target llama-server -j "${JOBS:-9}"
