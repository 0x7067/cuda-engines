#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC_BIN="${SRC_BIN:-$ROOT_DIR/build/qwen-cuda}"
DEST_DIR="${DEST_DIR:-/data/development/llama-serving/qwen-cuda}"

if [ ! -x "$SRC_BIN" ]; then
    echo "ERROR: $SRC_BIN not found or not executable; run 'make all' first." >&2
    exit 1
fi

mkdir -p "$DEST_DIR"

stage_file() {
    local src="$1"
    local dst_name="$2"
    local mode="$3"
    local dst="$DEST_DIR/$dst_name"
    local tmp="$DEST_DIR/.tmp.${dst_name}.$$"
    trap 'rm -f "$tmp"' RETURN
    cp -f "$src" "$tmp"
    chmod "$mode" "$tmp"
    mv -f "$tmp" "$dst"
    trap - RETURN
}

promote_in_dest() {
    local new_file="$1"
    local dst_name="$2"
    local mode="$3"
    local dst="$DEST_DIR/$dst_name"
    if [ -f "$new_file" ]; then
        chmod "$mode" "$new_file"
        mv -f "$new_file" "$dst"
    fi
}

# Atomically stage binary
stage_file "$SRC_BIN" "qwen-cuda" 755

# Either stage explicit .qbin paths passed as CLI args, or promote *.qbin.new in DEST_DIR
if [ "$#" -gt 0 ]; then
    for q in "$@"; do
        [ -f "$q" ] || { echo "ERROR: qbin not found: $q" >&2; exit 1; }
        base="$(basename "$q")"
        base="${base%.new}"
        src_dir="$(cd "$(dirname "$q")" && pwd)"
        if [ "$src_dir" = "$DEST_DIR" ] && [ "$q" = "$DEST_DIR/${base}.new" ]; then
            promote_in_dest "$q" "$base" 644
        elif [ "$src_dir/$base" != "$DEST_DIR/$base" ] || [ -f "${q}" ]; then
            if [ "$(realpath "$q")" = "$(realpath "$DEST_DIR/$base" 2>/dev/null || true)" ]; then
                chmod 644 "$DEST_DIR/$base"
            else
                stage_file "$q" "$base" 644
            fi
        fi
    done
else
    for name in qwen3.8-pi.qbin qwen3.8-27b-cyber.qbin; do
        if [ -f "$DEST_DIR/${name}.new" ]; then
            promote_in_dest "$DEST_DIR/${name}.new" "$name" 644
        elif [ -f "$DEST_DIR/${name}" ]; then
            chmod 644 "$DEST_DIR/${name}"
        fi
    done
fi

echo "=== Staged artifacts in $DEST_DIR ==="
ls -lh "$DEST_DIR"
(
    cd "$DEST_DIR"
    files=("qwen-cuda")
    for f in *.qbin; do
        [ -f "$f" ] && files+=("$f")
    done
    sha256sum "${files[@]}"
)
