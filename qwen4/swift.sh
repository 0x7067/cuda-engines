#!/usr/bin/env bash
# Single-GPU Swift Qwen4 profile for denguinho-server.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
engine=$root/qwen4/build/qwen4-cuda
cache=/data/development/model-cache
source_dir=$cache/swift-qwen4
model=ukisai/Swift-Qwen4-35B-A3B
revision=b4be5d497ee6c2ac6312aa32f88fdfead364422e
pack=$cache/qwen4/swift-qwen4-35b-a3b-w4-ple-w8.qbin
tokenizer=$source_dir/tokenizer-compat/tokenizer.json

case ${1:-} in
    prepare)
        # Serialize the space check and the temporary pack on this volume.
        exec 9<"$cache"
        flock -n 9 || { echo "Model cache is busy." >&2; exit 1; }
        if [[ -s $pack && -s $tokenizer ]]; then exit 0; fi
        export HF_HOME=$cache/swift-hf HF_XET_CHUNK_CACHE_SIZE_BYTES=0
        if [[ -s $pack ]]; then
            hf download "$model" tokenizer-compat/tokenizer.json --revision "$revision" --local-dir "$source_dir"
            test -s "$tokenizer"
            exit 0
        fi
        # k3s stores its container images on this volume. Leave 20% free
        # in addition to the pinned source (106 GiB) and W8 pack (38 GiB).
        read -r size free < <(df -B1 --output=size,avail "$cache" | awk 'NR==2 {print $1, $2}')
        if (( free < 145 * 1024**3 + size / 5 )); then
            echo "Insufficient space on $cache for Swift plus the k3s disk reserve." >&2
            exit 1
        fi
        mkdir -p "$cache/qwen4"
        hf download "$model" --revision "$revision" --local-dir "$source_dir" \
            --include '*.safetensors' --include '*.json' --max-workers 5
        test -s "$tokenizer"
        "$engine" --model "$source_dir" --ple-quant w8 --pack "$pack.tmp"
        mv "$pack.tmp" "$pack"
        ;;
    serve|bench|generate)
        if [[ $1 == generate && -z ${2:-} ]]; then
            echo 'Usage: swift.sh generate "prompt" [options]' >&2
            exit 2
        fi
        used=$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)
        if (( used > 1024 )); then
            echo "GPU 0 has $used MiB in use. Swift needs exclusive model access." >&2
            exit 1
        fi
        args=(--qbin "$pack" --tokenizer "$tokenizer" --mtp 0 --effort xhigh --radix-qsa)
        if [[ ${SWIFT_QUALITY:-0} == 1 ]]; then
            [[ $1 != bench ]] || { echo "Quality mode supports serve and generate." >&2; exit 2; }
            overlay=$cache/swift-eval/dense.w8
            [[ -s $overlay ]] || { echo "Missing Swift overlay $overlay" >&2; exit 1; }
            args+=(--swift-dense-w8 "$overlay" --kv-cache int8 --ctx 131072)
        else
            args+=(--kv-cache wht4 --ctx 262144)
        fi
        if [[ $1 == serve ]]; then
            args+=(--serve --host 127.0.0.1 --served-model-name "$model"
                   --parallel-text --reuse-prefix)
            if [[ ${SWIFT_QUALITY:-0} != 1 ]]; then args+=(--spec-suffix); fi
        elif [[ $1 == generate ]]; then
            args+=(--prompt "$2")
            shift
        else
            args+=(--bench-suite)
        fi
        shift
        exec "$engine" "${args[@]}" "$@"
        ;;
    *) echo "Usage: $0 prepare | bench | generate PROMPT [options] | serve [--port PORT]" >&2; exit 2 ;;
esac
