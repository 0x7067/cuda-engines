#!/usr/bin/env bash
# NCX is the Strata engine for native packs and GSQ-RCO GGUF.
set -euo pipefail
cd "$(dirname "$0")"
rev=464a7bde8c67caf98a65a971fa8bc9856720941c
src=$PWD/build/strata-src out=$PWD/build/strata-86
cuda=${CUDA_ROOT:-$(awk '/^CUDA_ROOT *:=/{print $3;exit}' ../qwen/Makefile)}
export PATH="$cuda/bin:$PATH"
if [[ ! -d $src/.git ]]; then
    git init -q "$src"
    git -C "$src" fetch --depth=1 https://github.com/Niko1221/Strata "$rev"
    git -C "$src" checkout --detach "$rev"
fi
[[ $(git -C "$src" rev-parse HEAD) == "$rev" ]] || { echo 'Unexpected Strata revision' >&2; exit 1; }
# Validate earlier patches without the packed overlay, whose hunks overlap
# slots and SM86. Work on copies so a no-op build keeps Ninja timestamps.
patches=(strata-r4 strata-serial strata-load strata-sm86-iq strata-slots strata-dsa strata-verify strata-packed strata-tc-trunk strata-packed-fast strata-packed-batch-mtp strata-edit strata-round strata-draft-fuse strata-mixer strata-proxy)
(
    tmp=$(mktemp -d)
    trap 'find "$tmp" -depth -delete' EXIT
    mapfile -t paths < <(awk '/^--- [ai]\// {print substr($2,3)}' "${patches[@]/%/.patch}" | sort -u)
    for path in "${paths[@]}"; do
        mkdir -p "$tmp/$(dirname "$path")"
        git -C "$src" show "HEAD:$path" > "$tmp/$path"
    done
    git init -q "$tmp"
    for patch in "${patches[@]}"; do
        git -C "$tmp" apply "$PWD/$patch.patch"
    done
    for path in "${paths[@]}"; do
        cmp -s "$tmp/$path" "$src/$path" || cp "$tmp/$path" "$src/$path"
    done
)
for part in draft-slot packed-gdp packed-rows packed-logits packed-serve; do
    target=$src/engine/src/nemochonk/ncx/$part.inc
    cmp -s "$part.inc" "$target" || cp "$part.inc" "$target"
done
target=$src/engine/src/nemochonk/ncx/nemo-r4.cuh
cmp -s r4.cuh "$target" || cp r4.cuh "$target"
target=$src/engine/src/nemochonk/ncx/nemo-trunk-tc.cuh
cmp -s trunk-tc.cuh "$target" || cp trunk-tc.cuh "$target"
target=$src/engine/src/nemochonk/ncx/nemo-stage.cuh
cmp -s stage.cuh "$target" || cp stage.cuh "$target"
target=$src/engine/src/nemochonk/ncx/nemo-slots.hpp
cmp -s slots.hpp "$target" || cp slots.hpp "$target"
target=$src/engine/src/nemochonk/ncx/nemo-edit.cuh
cmp -s edit.cuh "$target" || cp edit.cuh "$target"
mkdir -p "$out"
# The linker tracks this object. Preserve its timestamp on an unchanged build.
obj=$(mktemp "$out/libm_compat.XXXXXXXX")
trap 'unlink "$obj"' EXIT
cc -O3 -fno-math-errno -c ../common/libm_compat.c -o "$obj"
cmp -s "$obj" "$out/libm_compat.o" || cp "$obj" "$out/libm_compat.o"
config=engine/src/nemochonk/CMakeLists.txt
git -C "$src" show "HEAD:$config" | sed 's/CUDA::cublas\>/CUDA::cublas_static/g;s/CUDA::cudart\>/CUDA::cudart_static/g' > "$out/CMakeLists.static"
if ! cmp -s "$src/$config" "$out/CMakeLists.static"; then
    git -C "$src" diff --quiet HEAD -- "$config" || { echo "Modified $src/$config" >&2; exit 1; }
    cp "$out/CMakeLists.static" "$src/$config"
fi
cmake -S "$src/engine/src/nemochonk" -B "$out" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=86-real -DCUDAToolkit_ROOT="$cuda" -DCMAKE_CUDA_RUNTIME_LIBRARY=Static \
  -DNCX_FLEET_RPATH=OFF -DNEMOCHONK_PTXAS_VERBOSE=ON \
  -DCMAKE_CXX_FLAGS=-fno-math-errno -DCMAKE_CUDA_FLAGS=-Xcompiler=-fno-math-errno \
  "-DCMAKE_EXE_LINKER_FLAGS=$out/libm_compat.o -Wl,--wrap=sqrtf,--wrap=atan2f -lm -static-libgcc -static-libstdc++"
# Parallelize the large ncx_kernels.cu optimization passes on CUDA 13.2.
export NVCC_APPEND_FLAGS="${NVCC_APPEND_FLAGS:---split-compile=8}"
cmake --build "$out" -j "${JOBS:-3}" --target ncx
