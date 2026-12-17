#!/usr/bin/env bash
# Compile the Lean checker for full-size logits, sparse attention or image embeddings.
set -euo pipefail
modules=(Reference Trace Binary32 FastScores baselines/CheckRows)
if [[ ${1:-} == --self-test ]]; then
    args=()
elif [[ ${1:-} == --speedups ]]; then
    root=$(realpath -e -- "${2:?expected score capture root}")
elif [[ ${1:-} == --vision ]]; then
    root=$(realpath -e -- "${2:?expected vision root}")
    modules=(Algebra Reference Trace Vision baselines/CheckVision)
    args=(baselines "$root/cpu" "$root/cuda" "$root/pair")
elif [[ ${1:-} == --sparse ]]; then
    root=$(realpath -e -- "${2:?expected sparse capture root}")
    modules=(Selection Sparse baselines/CheckSparse)
    args=()
else
    root=$(realpath -e -- "${1:?expected logit root}")
    index=$(realpath "${2:?expected TSV index}")
    args=("$root" "$index" "${@:3}")
fi
cd "$(dirname "$0")/.."
build=$(mktemp -d)
trap 'rm -rf "$build"' EXIT
export LEAN_PATH="$build"
lean=${LEAN:-lean}
leanc=${LEANC:-$(dirname "$(command -v "$lean")")/leanc}
for name in "${modules[@]}"; do
    module=${name##*/}
    "$lean" -DwarningAsError=true -o "$build/$module.olean" -c "$build/$module.c" "$name.lean"
done
# On the score path Lean proves the bounds of every machine-indexed
# load. Compile without redundant C runtime assertions for those scans.
flags=(-O3)
if [[ -f "$build/FastScores.c" ]]; then flags+=(-DNDEBUG); fi
"$leanc" "${flags[@]}" -o "$build/check-rows" "$build/"*.c
if [[ $1 == --self-test ]]; then
    "${PYTHON:-python3}" -B baselines/check_stream.py "$build/check-rows"
elif [[ $1 == --speedups ]]; then
    "${PYTHON:-python3}" -B baselines/speedups.py --scores "$root" "$build/check-rows"
elif [[ $1 == --sparse ]]; then
    for name in repeat code portuguese json; do
        echo "Sparse replay for $name"
        "$build/check-rows" "$root/$name" | tee "$build/summary"
        # Match the CPU observer's counters to the independently decoded
        # captures. max_abs is a floating metric computed only in C++.
        for side in before after; do
            awk -v want="case=$name" -v side="$side" '
                /^case=/ {active = ($1 == want)}
                active && /^QSA / {
                    sub(/^QSA /, "QSA " side " ")
                    sub(/ max_abs=[^ ]+/, "")
                    print
                }' "baselines/sparse/$side.txt"
        done > "$build/expected"
        grep '^QSA ' "$build/summary" | diff -u "$build/expected" -
    done
else
    "$build/check-rows" "${args[@]}"
fi
