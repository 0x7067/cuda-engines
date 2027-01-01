#!/usr/bin/env bash
# Exercise the real launcher with stubbed GPU, cache checks and engine.
set -euo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$tmp/qwen4/build" "$tmp/cache/qwen4-dflash2"
sed "s|^cache=.*|cache=$tmp/cache|" swift.sh > "$tmp/qwen4/swift.sh"
for file in config.json model.safetensors; do
    echo stub > "$tmp/cache/qwen4-dflash2/$file"
done
printf '#!/bin/sh\necho 0\n' > "$tmp/nvidia-smi"
cat > "$tmp/python3" <<'STUB'
#!/bin/sh
case "$1" in
    */swift_memory.py) exit 0 ;;
    */dense.py|*/heretic.py)
        [ "$3" = --check ] && [ -z "${CORRUPT:-}" ] || exit 1
        if [ "$EXPECTED" = both ]; then
            echo "$1" >> "$CHECK_LOG"
            [ "$1" != "${BAD_PEER:-}" ]
        else
            case "$1" in */"$EXPECTED".py) exit 0 ;; *) exit 1 ;; esac
        fi ;;
    *) exit 1 ;;
esac
STUB
printf '#!/bin/sh\necho "$@"\n' > "$tmp/qwen4/build/qwen4-cuda"
chmod +x "$tmp"/{python3,nvidia-smi,qwen4/build/qwen4-cuda}
export PATH="$tmp:$PATH" EXPECTED=dense
launcher=$tmp/qwen4/swift.sh
original=$(bash "$launcher" serve)
[[ $original == *'/dense.w8 '* && $original == *'--served-model-name ukisai/Swift-Qwen4-35B-A3B '* ]]
[[ $original == "$(bash "$launcher" swift serve)" ]]
export EXPECTED=heretic
edited=$(bash "$launcher" heretic serve)
[[ $edited == *'/heretic.w8 '* && $edited == *'--served-model-name OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic '* ]]
args=$(bash "$launcher" heretic generate 'test prompt' --effort off --seed 42)
[[ $args == *'--effort xhigh '*'--prompt test prompt --sample --max-tokens 32768 --effort off --seed 42' ]]
bench=$(bash "$launcher" heretic bench)
[[ $bench == *'--bench 128' && $bench != *--sample* ]]
if CORRUPT=1 bash "$launcher" heretic serve 2>/dev/null; then exit 1; fi
if bash "$launcher" heretic serve --swift-dense-w8 other 2>/dev/null; then exit 1; fi
export EXPECTED=both CHECK_LOG=$tmp/checks
dual=$(bash "$launcher" both serve)
[[ $dual == *'/dense.w8 '*'--served-model-name swift-qwen4-35b-a3b --peer-model-name swift-qwen4-35b-a3b-heretic --swift-peer-w8 '*'/heretic.w8 '* ]]
[[ $dual == *'--ctx 307200 '*'--parallel-workers 6 --paged-kv-tokens 327680 --prefill-chunk 1024 --prefix-cache-mb 6144' ]]
mapfile -t verified < "$CHECK_LOG"
[[ ${#verified[@]} == 2 && ${verified[0]} == */dense.py && ${verified[1]} == */heretic.py ]]
if BAD_PEER="${verified[1]}" bash "$launcher" both serve 2>/dev/null; then exit 1; fi
if bash "$launcher" both generate test 2>/dev/null; then exit 1; fi
if bash "$launcher" both serve --peer-model-name other 2>/dev/null; then exit 1; fi
echo 'Swift launcher profiles PASS'
