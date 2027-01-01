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
dense=$root/qwen4/experiments/swift-gptq/dense.py
overlay=$cache/swift-eval/dense.w8
draft=$cache/qwen4-dflash2
draft_revision=cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7

profile=swift
if [[ ${1:-} == heretic || ${1:-} == swift || ${1:-} == both ]]; then
    profile=$1
    shift
fi
if [[ $profile == both && ${1:-} != serve ]]; then
    echo 'For two resident profiles use swift.sh both serve.' >&2
    exit 2
fi
builder=$dense
served=$model
if [[ $profile == heretic ]]; then
    builder=${dense%/*}/heretic.py
    overlay=${overlay%/*}/heretic.w8
    served=OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic
fi

verify_shared() {
    sha256sum --check --quiet <<SHA256
acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e  $tokenizer
29409d5f6ebd3ed41deb757cb2d5d0d23abda7086306eeaa6eef21c67a0d0d4d  $pack
SHA256
}

case ${1:-} in
    prepare)
        # Serialize the space check and the temporary pack on this volume.
        exec 9<"$cache"
        flock -n 9 || { echo "Model cache is busy." >&2; exit 1; }
        export HF_HOME=$cache/swift-hf HF_XET_CHUNK_CACHE_SIZE_BYTES=0
        # Include the W8 overlay and preserve the k3s disk reserve.
        check_space() {
            local size free
            read -r size free < <(df -B1 --output=size,avail "$cache" | awk 'NR==2 {print $1, $2}')
            if (( free < $1 * 1024**3 + size / 5 )); then
                echo "Insufficient space on $cache for Swift plus the k3s disk reserve." >&2
                exit 1
            fi
        }
        if [[ ! -s $pack ]]; then
            check_space 148
            mkdir -p "$cache/qwen4"
            hf download "$model" --revision "$revision" --local-dir "$source_dir" \
                --include '*.safetensors' --include '*.json' --max-workers 5
            "$engine" --model "$source_dir" --ple-quant w8 --pack "$pack.tmp"
            mv "$pack.tmp" "$pack"
        elif [[ ! -s $tokenizer ]]; then
            hf download "$model" tokenizer-compat/tokenizer.json --revision "$revision" --local-dir "$source_dir"
        fi
        verify_shared
        if ! python3 "$dense" "${overlay%/*}" --check; then
            shards=(model.safetensors.index.json model-000{19,20,27,28,31,32,33}-of-00033.safetensors)
            for file in "${shards[@]}"; do
                if [[ ! -s $source_dir/$file ]]; then
                    check_space 32
                    hf download "$model" "${shards[@]}" --revision "$revision" --local-dir "$source_dir"
                    break
                fi
            done
            check_space 2
            uv run --no-project --with numpy python "$dense" "${overlay%/*}"
        fi
        if [[ $profile == heretic ]] && ! python3 "$builder" "${overlay%/*}" --check; then
            uv run --no-project --with numpy python "$builder" "${overlay%/*}"
        fi
        if [[ ! -s $draft/config.json || ! -s $draft/model.safetensors ]]; then
            check_space 1
            hf download RadixArk/Qwen4-35B-A3B-Dflash2 config.json model.safetensors \
                --revision "$draft_revision" --local-dir "$draft"
        fi
        (cd "$draft" && sha256sum --check <<'SHA256'
62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f  config.json
50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d  model.safetensors
SHA256
        )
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
        python3 "$builder" "${overlay%/*}" --check ||
            { echo "Missing or incorrect overlay. Run swift.sh $profile prepare." >&2; exit 1; }
        [[ -s $draft/config.json && -s $draft/model.safetensors ]] ||
            { echo "Missing DFlash 2. Run swift.sh prepare." >&2; exit 1; }
        python3 "$root/qwen4/swift_memory.py" "--$1" "--$profile"
        ctx=262144
        if [[ $profile == both ]]; then ctx=307200; fi
        args=(--qbin "$pack" --tokenizer "$tokenizer" --swift-dense-w8 "$overlay"
              --dflash2 "$draft" --dflash2-drafts 5 --dflash2-shortlist
              --kv-cache k8v5 --ctx "$ctx" --mtp 0 --effort xhigh --radix-qsa)
        if [[ $1 == serve ]]; then
            args+=(--serve --host 127.0.0.1
                   --vision-host /data/development/llama-serving/qwen4-cuda/qwen4-35b-a3b-vision.vbin
                   --reuse-prefix)
            if [[ $profile == both ]]; then
                python3 "${dense%/*}/heretic.py" "${overlay%/*}" --check ||
                    { echo 'Missing or incorrect peer. Run swift.sh heretic prepare.' >&2; exit 1; }
                args+=(--served-model-name swift-qwen4-35b-a3b
                       --peer-model-name swift-qwen4-35b-a3b-heretic
                       --swift-peer-w8 "${overlay%/*}/heretic.w8"
                       --parallel-workers 6 --paged-kv-tokens 327680 --prefill-chunk 1024
                       --prefix-cache-mb 6144)
            else
                args+=(--served-model-name "$served" --parallel-text)
            fi
        elif [[ $1 == generate ]]; then
            args+=(--prompt "$2" --sample --max-tokens 32768)
            shift
        else
            args+=(--bench 128)
        fi
        shift
        for option in "$@"; do
            case $option in
                --qbin|--model|--tokenizer|--swift-dense-w8|--served-model-name|--swift-peer-w8|--peer-model-name)
                    echo "Use the raw engine to override profile assets ($option)." >&2
                    exit 2 ;;
            esac
        done
        exec "$engine" "${args[@]}" "$@"
        ;;
    *) echo "Usage: $0 [swift|heretic] prepare | bench | generate PROMPT [options] | serve [--port PORT] | both serve" >&2; exit 2 ;;
esac
