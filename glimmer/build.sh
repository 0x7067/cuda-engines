#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
rev=7eac9b583139229f67dffd2c5d50f007d6ced695
# The diagnostic kernels depend on the earlier ggml internals. Do not
# repatch a cached checkout or reuse its CMake cache across revisions.
if [[ ${GLIMMER_DIAGNOSTICS:-0} == 1 ]]; then
    rev=075e6c75d97b12089026c8cfa78256ae3ba183da
fi
src=build/llama
out=build/sm86
suffix=
if [[ ${GLIMMER_TURBO:-0} == 1 ]]; then
    if [[ ${GLIMMER_DIAGNOSTICS:-0} == 1 ]]; then
        echo 'GLIMMER_TURBO and GLIMMER_DIAGNOSTICS are mutually exclusive' >&2
        exit 1
    fi
    rev=e922afc6eaafefa3aafe1ef5a806643171b46841
    suffix=-turbo
    src=build/llama-turbo
    out=build/sm86-turbo
elif [[ -d $src/.git && $(git -C "$src" rev-parse HEAD) != "$rev" ]]; then
    src=build/llama-${rev:0:8}
    out=build/sm86-${rev:0:8}
fi
if [[ $suffix == -turbo && ! -d $src/.git ]] &&
    [[ $(git -C build/glimmer-turbo/llama.cpp rev-parse HEAD 2>/dev/null) == "$rev" ]]; then
    git clone --no-checkout build/glimmer-turbo/llama.cpp "$src"
    git -C "$src" checkout --detach "$rev"
fi
if [[ ! -d $src/.git ]]; then
    git init "$src"
    git -C "$src" fetch --depth=1 https://github.com/ggml-org/llama.cpp "$rev"
    git -C "$src" checkout --detach FETCH_HEAD
fi
[[ $(git -C "$src" rev-parse HEAD) == "$rev" ]] || exit 1
if [[ $suffix == -turbo ]]; then
    patches=(../../turbo/glimmer-{turbo,w8-attn,mask-free-attn,turbo-plus,q4-attn,u4-prefill}.patch ../../prefix.patch ../../writer.patch ../../turbo/glimmer-serving.patch)
    # Patches added after the series was first built, oldest first.
    later=(../../turbo/glimmer-{lora,load,conc,muse-parser,prefill-fast,q4-unpack,kv-skip}.patch)
    # Later patches overlap earlier hunks. Compose the series in a private
    # index, then check or apply its net diff atomically.
    (
        temp=$(mktemp -d)
        trap 'rm -f "$temp"/index "$temp"/*.patch; rmdir "$temp"' EXIT
        export GIT_INDEX_FILE="$temp/index"
        git -C "$src" read-tree HEAD
        for patch in "${patches[@]}"; do
            git -C "$src" apply --cached "$patch"
        done
        net() { git -C "$src" diff --cached --binary --no-renames HEAD > "$temp/$1.patch"; }
        net 0
        for i in "${!later[@]}"; do
            git -C "$src" apply --cached "${later[i]}"
            net $((i + 1))
        done
        # A cached tree may already have the series up to some later patch.
        have=${#later[@]}
        while ((have >= 0)) && ! git -C "$src" apply --reverse --check "$temp/$have.patch" 2>/dev/null; do
            have=$((have - 1))
        done
        if ((have < 0)); then
            git -C "$src" apply "$temp/${#later[@]}.patch"
        else
            for patch in "${later[@]:have}"; do
                git -C "$src" apply "$patch"
            done
        fi
    )
else
    if [[ ${GLIMMER_DIAGNOSTICS:-0} != 1 ]]; then
        if ! git -C "$src" apply --reverse --check ../../prefix.patch 2>/dev/null; then
            git -C "$src" apply ../../prefix.patch
        fi
    fi
    # Keep experimental dispatch and token logging out of serving builds.
    # four.patch extends both the writer and diagnostic patches. Remove it
    # first when switching back so the earlier hunks have the right context.
    apply_src() { git -C "$src" apply "$@"; }
    four_applied=0
    if apply_src --reverse --check ../../four.patch 2>/dev/null; then
        if [[ ${GLIMMER_DIAGNOSTICS:-0} == 1 ]]; then
            four_applied=1
        else
            apply_src --reverse ../../four.patch
        fi
    fi
    if [[ $four_applied == 0 ]]; then
        if apply_src --check ../../writer.patch 2>/dev/null; then
            apply_src ../../writer.patch
        else
            apply_src --reverse --check ../../writer.patch
        fi
    fi
    if [[ ${GLIMMER_DIAGNOSTICS:-0} == 1 ]]; then
        for header in four.cuh legacy.cuh tensor.cuh conv.cuh select.h select.cuh; do
            file="$src/ggml/src/ggml-cuda/glimmer-$header"
            cmp -s "$header" "$file" || cp "$header" "$file"
        done
        cmp -s uniform.h "$src/src/glimmer-uniform.h" || cp uniform.h "$src/src/glimmer-uniform.h"
        cmp -s mask.h "$src/src/glimmer-mask.h" || cp mask.h "$src/src/glimmer-mask.h"
        cmp -s greedy.h "$src/common/glimmer-greedy.h" || cp greedy.h "$src/common/glimmer-greedy.h"
        if [[ $four_applied == 0 ]]; then
            for patch in ../../trace.patch ../../dispatch.patch; do
                if ! apply_src --reverse --check "$patch" 2>/dev/null; then
                    apply_src "$patch"
                fi
            done
            apply_src ../../four.patch
        fi
    else
        for patch in ../../dispatch.patch ../../trace.patch; do
            if ! apply_src --check "$patch" 2>/dev/null; then
                apply_src --reverse "$patch"
            fi
        done
    fi
fi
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
cmake -S "$src" -B "$out" -DCMAKE_BUILD_TYPE=Release \
  "-DCMAKE_EXE_LINKER_FLAGS=$PWD/build/libm_compat.o -Wl,--wrap=sqrtf,--wrap=atan2f -lm" \
  -DCMAKE_CUDA_ARCHITECTURES=86-real -DCUDAToolkit_ROOT="$CUDA_HOME" \
  -DCMAKE_CXX_FLAGS=-fno-math-errno -DCMAKE_CUDA_FLAGS=-Xcompiler=-fno-math-errno \
  -DGGML_CUDA=ON -DGGML_STATIC=ON -DBUILD_SHARED_LIBS=OFF -DGGML_OPENMP=OFF \
  -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
cmake --build "$out" --target llama-server -j "${JOBS:-9}"
ln -sfn "${out#build/}/bin/llama-server" "build/llama-server$suffix"
ln -sfn "${src#build/}" "build/llama-active$suffix"
