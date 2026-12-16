#!/usr/bin/env bash
# Keep the observer at one revision while changing just the short prefill paths.
set -euo pipefail
cd "$(dirname "$0")/../.."
tag=${1:?expected a Swift build tag}
out=$(realpath -m "${2:?expected a new build directory}")
observer=92f52f2c8a30a9dceeadebb083b3563c92305554
case "$tag" in
    ad3ce4f) rev=ad3ce4f28063a46e1aef8b6fe05bf5b10e175248 ;;
    ce87479|recurrent|routes|both) rev=ce8747985c13575587c59a45b8e12eebfc55e91b ;;
    latest) rev=$observer ;;
    *) echo "Unrecognized Swift control" >&2; exit 2 ;;
esac
mkdir "$out"
git archive "$rev" common qwen/third_party/stb_image.h qwen4/Makefile qwen4/src \
    qwen4/experiments/swift-gptq/swift_dense.hpp | tar -x -C "$out"
git archive "$observer" qwen4/experiments/swift-gptq/sweep.cpp | tar -x -C "$out"
if [[ $tag == recurrent || $tag == both ]]; then
    patch -F0 -d "$out/qwen4" -p1 < proofs/baselines/recurrent.patch
fi
if [[ $tag == routes || $tag == both ]]; then
    patch -F0 -d "$out/qwen4" -p1 < proofs/baselines/routes.patch
fi
printf '%s\n' "$rev" > "$out/commit"
make -C "$out/qwen4" -j"${JOBS:-2}" build/sweep_swift
sha256sum "$out/qwen4/build/sweep_swift"
