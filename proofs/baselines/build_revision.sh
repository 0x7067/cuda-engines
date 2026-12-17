#!/usr/bin/env bash
# Build an engine revision with an external test driver. All modified
# controls carry a marker which excludes them from the historical gate.
# Requires Git history and the local CUDA 13.2 toolchain, no GPU access.
set -euo pipefail
cd "$(dirname "$0")/../.."
commit=$(git rev-parse --verify --end-of-options "${1:?expected a revision}^{commit}")
out=$(realpath -m "${2:?expected a fresh build directory}")
engine=${3:-qwen4}
option=${4:-}
if [[ $option == --target-control ]]; then
    if [[ $commit != 3f00280367a337a1f7e8911f803ee4f42333d3d0 || $engine != qwen ]]; then
        echo "The single-token dispatch control applies only to Qwen 3f00280" >&2
        exit 2
    fi
elif [[ -n $option ]]; then
    if [[ $option != --isolate-result || $engine != qwen ]] ||
            ! head -n 4 proofs/baselines/revisions.list | grep -Fxq "qwen $commit"; then
        echo "The isolated reduction control only applies to the first four Qwen snapshots" >&2
        exit 2
    fi
fi
case "$engine" in
    qwen4|qwen|inkling) ;;
    *) echo "Expected qwen4, qwen or inkling" >&2; exit 2 ;;
esac
mkdir "$out"
if git cat-file -e "$commit:$engine/src/model.hpp" 2>/dev/null; then
    paths=("$engine/src" "$engine/Makefile")
    for path in common qwen/third_party/stb_image.h inkling/third_party; do
        if git cat-file -e "$commit:$path" 2>/dev/null; then paths+=("$path"); fi
    done
    git archive "$commit" "${paths[@]}" | tar -x -C "$out"
else
    # The pre-import repositories had their own root Makefile.
    mkdir "$out/$engine"
    paths=(Makefile src)
    if git cat-file -e "$commit:third_party" 2>/dev/null; then paths+=(third_party); fi
    git archive "$commit" "${paths[@]}" | tar -x -C "$out/$engine"
fi
printf '%s\n' "$commit" > "$out/commit"
if [[ $option == --isolate-result ]]; then
    patch -d "$out/qwen" -p1 -F0 < proofs/baselines/isolated.patch
elif [[ $option == --target-control ]]; then
    patch -d "$out/qwen" -p1 -F0 < proofs/baselines/target-control.patch
fi
if [[ -n $option ]]; then
    sha256sum "$out/qwen/src/kernels.cu" > "$out/modified.sha256"
fi
driver=revision.cpp
options=
if [[ $engine != qwen4 ]]; then
    driver=panel.cpp
    options=-fno-access-control
    if [[ $engine == qwen ]]; then
        options+=" -DPANEL_QWEN"
        if [[ $option == --target-control ]]; then driver=target_control.cpp; fi
        if grep -q 'constexpr uint32_t QBIN_VERSION = 1;' "$out/qwen/src/weights.cu"; then
            options+=" -DORIGINAL_LAYOUT"
        fi
    elif grep -q ' local_k_fp8_\[' "$out/inkling/src/model.hpp"; then
        options+=" -DORIGINAL_LAYOUT"
    fi
fi
cat > "$out/driver.mk" <<'MAKE'
OBJECTS = model weights kernels
ifneq ($(wildcard src/marlin_layout.cpp),)
OBJECTS += marlin_layout
endif
ifneq ($(wildcard src/vision.cu),)
OBJECTS += vision
endif
OBJECTS += safetensors tokenizer
ifneq ($(wildcard src/dflash2.cu),)
OBJECTS += dflash2
endif
build/revision.o: $(DRIVER) | build
	$(CXX) $(CXXFLAGS) -fno-math-errno $(DRIVER_FLAGS) -Isrc -I$(CUDA_ROOT)/targets/x86_64-linux/include -c "$<" -o "$@"
build/revision: build/revision.o $(addprefix build/,$(addsuffix .o,$(OBJECTS)))
	$(NVCC) -arch=sm_86 -cudart static $^ -o "$@" $(LDFLAGS)
MAKE
# Old snapshots predating the ABI guard also need the host math flags.
make -C "$out/$engine" -j"${JOBS:-2}" -f Makefile -f ../driver.mk \
    DRIVER="$PWD/proofs/baselines/$driver" DRIVER_FLAGS="$options" \
    NVCCFLAGS="-O3 -std=c++20 -arch=sm_86 -cudart static -Xcompiler=-O3,-fno-math-errno,-Wall,-Wextra,-Wno-unused-function,-pthread" \
    CXXFLAGS="-O3 -fno-math-errno -std=c++20 -Wall -Wextra -Wno-unused-function -pthread" \
    build/revision
sha256sum "$out/$engine/build/revision"
