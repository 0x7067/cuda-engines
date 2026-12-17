#!/usr/bin/env bash
# Check recorded disagreements with closed proof terms. Compile
# the byte reader for speed. It only supplies natural number literals.
set -euo pipefail
if [[ ${1:-} == --first ]]; then
    export FIRST_DIR CONTINUATION_FIRST_DIR FAST_DIR
    FIRST_DIR=$(realpath -e -- "${2:?expected Qwen first differences}")
    CONTINUATION_FIRST_DIR=$(realpath -e -- "${3:?expected MoE first differences}")
    FAST_DIR=$(realpath -e -- "${4:?expected fast verifier differences}")
    proof=CheckFirst
else
    export SCORE_PAIRS_DIR
    SCORE_PAIRS_DIR=$(realpath -e -- "${1:?expected strict score directory}")
    proof=CheckPairs
fi
lean=${LEAN:-lean}
leanc=${LEANC:-$(dirname "$(command -v "$lean")")/leanc}
cd "$(dirname "$0")/.."
build=$(mktemp -d)
trap 'rm -rf "$build"' EXIT
export LEAN_PATH="$build"
for file in Reference Binary32 WordCap StrictPair FirstChoice; do
    "$lean" -DwarningAsError=true -o "$build/$file.olean" "$file.lean"
done
(
    cd baselines
    "$lean" -DwarningAsError=true -o "$build/RowLiteral.olean" -c "$build/RowLiteral.c" RowLiteral.lean
)
"$leanc" -O3 -DLEAN_EXPORTING -fPIC -shared "$build/RowLiteral.c" -o "$build/libRowLiteral.so"
"$lean" -DwarningAsError=true --plugin="$build/libRowLiteral.so" "baselines/$proof.lean"
