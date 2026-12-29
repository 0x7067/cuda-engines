# shellcheck shell=bash disable=SC2034
# Shared by the native benchmark and the HTTP launcher.
profile=${1:-gsq}
[[ $profile == gsq || $profile == compact ]] || { echo "Choose gsq or compact" >&2; exit 2; }
# shellcheck source=nemochonk/model.sh
source model.sh dmtp
draft=$model
[[ -s $model && $(stat -c %s "$model") == "$bytes" ]] || { echo "Fetch dmtp first" >&2; exit 1; }
# shellcheck source=nemochonk/model.sh
source model.sh "$profile"
[[ -s $model && $(stat -c %s "$model") == "$bytes" ]] || { echo "Fetch $profile first" >&2; exit 1; }

export NCX_SPEC_CPU=0
if [[ $profile == gsq ]]; then
    # Borrow prefill scratch from the expert pool only while a long prompt runs.
    # Let NCX fit pinned RAM to MemAvailable, leaving space for the host.
    export NCX_RAM_KEEP_GIB=8
    ctx=262144
    tmax=256
    ram=-1
else
    export NCX_RAM_KEEP_GIB=5
    ctx=8192
    tmax=2048
    ram=8
fi
ncx_args=(--model "$model" --ctx "$ctx" --tmax "$tmax" --kv bf16 --cpu-experts 0)
