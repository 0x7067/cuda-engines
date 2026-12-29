#!/usr/bin/env bash
# Run inside scripts/with-gpu on the serving host.
set -euo pipefail
cd "$(dirname "$0")"
profile=${1:-unsloth}
# shellcheck source=nemochonk/model.sh
source model.sh "$profile"
[[ $file == *.gguf ]] || { echo 'Use ncx for Strata packs' >&2; exit 2; }
[[ -f $model && $(stat -c %s "$model") == "$bytes" ]] || { echo "Run nemochonk/fetch.sh $profile first" >&2; exit 1; }
placement=()
# The bundled Atomic template does not identify reasoning spans to the parser.
if [[ $profile == atomic ]]; then placement+=(--chat-template-file build/llama/models/templates/mistralai-NemoChonk.jinja); fi
if [[ -n $banks ]]; then
    placement=(-ot "^blk\\.($banks)\\.ffn_(up|down)_exps\\.weight$=${NEMO_BUFFER:-CUDAMapped0}")
    if [[ ${NEMO_BUFFER:-} == CPU ]]; then placement+=(--no-op-offload); fi
fi
export GGML_CUDA_NEMO_HC=${GGML_CUDA_NEMO_HC:-1}
exec build/nemochonk-cuda -m "$model" --alias "nemochonk-$profile" --no-mmproj \
    -ngl 99 -fit off "${placement[@]}" -np 1 -c 8192 -b 128 -ub 128 -fa on \
    -ctk f16 -ctv f16 --cache-ram 0 --ctx-checkpoints 0 --jinja --threads 8 -lv 4 \
    --temp 1 --top-p 1 --top-k 0 --min-p 0.005 --reasoning-effort high \
    --host 127.0.0.1 --port 18999 "${@:2}"
