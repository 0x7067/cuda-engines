#!/usr/bin/env bash
# Live text-parity smoke test; requires exclusive access to a model-sized GPU.
set -euo pipefail
if (( $# < 2 || $# > 3 )); then
    echo "Usage: bash $0 MODEL.qbin tokenizer.json [prompt]" >&2
    exit 2
fi
engine=$(dirname "$0")/../build/qwen4-cuda
prompt=${3:-Explain in two sentences why MoE transformers are fast at inference.}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
for depth in 0 1 2 3; do
    echo "Testing --mtp $depth" >&2
    "$engine" --qbin "$1" --tokenizer "$2" --prompt "$prompt" --ctx 1024 \
        --max-tokens 128 --mtp "$depth" > "$tmp/$depth.out"
    # The loader reports timing and footprint on stdout before generation.
    head -n 1 "$tmp/$depth.out" >&2
    sed '1{/^Loaded Qwen4 qbin /d;}' "$tmp/$depth.out" > "$tmp/$depth.text"
    test -s "$tmp/$depth.text"
    if ((depth != 0)); then
        diff -u "$tmp/0.text" "$tmp/$depth.text"
    fi
done
echo 'MTP depths 0 through 3 generated identical text.'
