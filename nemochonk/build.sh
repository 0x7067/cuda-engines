#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
rev=e922afc6eaafefa3aafe1ef5a806643171b46841
src=build/llama
if [[ ! -d $src/.git ]]; then
    git init "$src"
    git -C "$src" fetch --depth=1 https://github.com/ggml-org/llama.cpp "$rev"
    git -C "$src" checkout --detach FETCH_HEAD
fi
[[ $(git -C "$src" rev-parse HEAD) == "$rev" ]] || { echo 'Unexpected llama.cpp revision' >&2; exit 1; }
for patch in mapped gather hc prefill accounting; do
    if ! git -C "$src" apply --reverse --check "../../$patch.patch" 2>/dev/null; then
        git -C "$src" apply "../../$patch.patch"
    fi
done
for header in gather hc prefill; do
    target=$src/ggml/src/ggml-cuda/nemo-$header.cuh
    cmp -s "$header.cuh" "$target" || cp "$header.cuh" "$target"
done
bash ../common/build_llama.sh "$src" build/sm86
ln -sfn sm86/bin/llama-server build/nemochonk-cuda
