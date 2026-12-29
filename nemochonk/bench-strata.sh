#!/usr/bin/env bash
# Inside scripts/with-gpu. Use identical chat token IDs for both policies.
set -euo pipefail
paired=false
options=()
if [[ ${!#} == --packed || ${!#} == --logits ]]; then
    export NCX_PACKED=3
    options=("${!#}")
    if [[ ${!#} == --logits ]]; then export NCX_CHECK_LOGITS=1; fi
    paired=true
    set -- "${@:1:$#-1}"
    [[ ${1:-} == gsq ]] || { echo "Packed comparison requires gsq" >&2; exit 2; }
elif [[ ${!#} == --paired ]]; then
    paired=true
    set -- "${@:1:$#-1}"
fi
prompts=
if [[ $# == 2 && -s $2 ]]; then
    prompts=$(realpath "$2")
elif [[ $# != 1 ]]; then
    echo "Usage: $0 gsq|compact [prompts.json] [--paired|--packed|--logits]" >&2; exit 2
fi
cd "$(dirname "$0")"
# shellcheck source=nemochonk/ncx-profile.sh
source ncx-profile.sh
args=("${ncx_args[@]}" --dmtp5 "$draft" --ram-gib "$ram")
if [[ -z $prompts ]]; then
    terminal=$PWD/build/strata-src/terminal
    prompts=build/ncx-prompts.json
    PYTHONPATH="$terminal:$terminal/tools" build/strata-venv/bin/python -B - "$cache/tokenizer" "$prompts" <<'PY'
import json
import sys
from bench import PROMPTS
from nemochonk_tokenizer import ChatCodec

codec = ChatCodec.from_dir(sys.argv[1])
rows = []
for name, prompt in PROMPTS:
    rendered = codec.render([dict(role="user", content=prompt)], reasoning_effort="high")
    rows.append(dict(id=name, ids=codec.encode(rendered)))
with open(sys.argv[2], "w") as out:
    json.dump(rows, out)
PY
fi
if $paired; then
    if [[ ${options[0]:-} == --logits ]]; then
        log=$(mktemp)
        trap 'unlink "$log"' EXIT
        python3 -B paired.py --logits "$prompts" build/strata-86/ncx serve "${args[@]}" --spec 1 --prefix-cache 0 2>&1 | tee "$log"
        grep -Fxq '[ncx] LOGITS EXACT rows=768,768,768 vocab=262144' "$log"
        exit
    fi
    exec python3 -B paired.py "${options[@]}" "$prompts" build/strata-86/ncx serve "${args[@]}" --spec 1 --prefix-cache 0
fi
exec build/strata-86/ncx spec2 "${args[@]}" --prompts "$prompts" --no-pred --no-look --gen 64
