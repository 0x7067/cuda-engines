#!/bin/bash
set -euo pipefail
here=$(dirname "$(realpath "$0")")
base=/opt/glimmer-cuda
case "$1" in
  muse-glimmer-1.5-30b) unset GLIMMER_EDIT ;;
  muse-glimmer-1.5-30b-uncensored) [[ ${GLIMMER_EDIT:-} == "$base/edit-3dad515a57dd.f32" ]] ;;
  *) exit 2 ;;
esac
unset VIRTUAL_ENV PYTHONPATH PYTHONUSERBASE
export PYTHONHOME="$here" PATH="$here/bin:$PATH" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export LD_LIBRARY_PATH="$here/lib:${LD_LIBRARY_PATH:-}"
export PYTORCH_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 OMP_NUM_THREADS=3
export XDG_CACHE_HOME=/cache/muse-vllm/"${here##*/}"/"$1"
export VLLM_CACHE_ROOT="$XDG_CACHE_HOME/vllm" TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/inductor" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
exec "$here/bin/python3" "$here/local/bin/vllm" serve "$base/target-746ae417" \
  --host 127.0.0.1 --port 5902 --served-model-name "$1" --dtype bfloat16 \
  --max-num-seqs 3 --max-model-len "$2" --max-num-batched-tokens 2048 \
  --enable-prefix-caching --enable-prompt-tokens-details \
  --tool-call-parser muse_glimmer --reasoning-parser muse_glimmer --enable-auto-tool-choice \
  --structured-outputs-config '{"enable_in_reasoning":true}' \
  --override-generation-config '{"temperature":1,"top_p":0.95,"top_k":64}' \
  --disable-extensible-kv-cache --gpu-memory-utilization 0.93 \
  --kv-cache-dtype fp8 --kv-cache-dtype-skip-layers sliding_window \
  --limit-mm-per-prompt '{"image":0,"video":0}' \
  --speculative-config '{"method":"dflash","model":"/opt/glimmer-cuda/assistant-a1902fe6","num_speculative_tokens":7}' "${@:3}"
