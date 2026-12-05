#!/bin/sh
# Validate a host-built engine in the serving image without loading a model.
set -eu
test "$#" -eq 1 || { echo "usage: $0 /path/to/strata" >&2; exit 2; }
kubectl exec -i -n apps deploy/llama -c llama-swap -- sh -c '
set -eu
target=$(mktemp /tmp/strata-abi.XXXXXX)
trap "rm -f $target" EXIT
cat > "$target"
chmod +x "$target"
output=$(LD_LIBRARY_PATH=/opt/qwen4-cuda-libs ldd -r "$target" 2>&1)
echo "$output"
if echo "$output" | grep -Eq "not found|undefined symbol"; then
    exit 1
fi
' < "$1"
