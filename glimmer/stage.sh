#!/usr/bin/env bash
# Publish one immutable Muse llama-server on the existing read-only pod mount.
set -euo pipefail
cd "$(dirname "$0")"
base=/data/development/llama-serving/glimmer-cuda
runner=build/llama-server
if [[ ${GLIMMER_TURBO:-0} == 1 ]]; then
    runner=build/llama-server-turbo
fi
test -x "$runner"
test -r "$base/edit-3dad515a57dd.f32"
test -r "$base/muse-base-ded20b3bb3e9.gguf"
test -r "$base/fable-lora-88e595b7f7a0.gguf"
test -r "$base/dflash-f60ab6dee108.gguf"
grep -aq GLIMMER_EDIT "$runner"
if grep -aq GLIMMER_TRACE "$runner"; then
    echo 'Refusing to stage diagnostic kernels' >&2
    exit 1
fi
digest=$(sha256sum "$runner" | cut -d' ' -f1)
release="$base/glimmer-cuda-${digest:0:12}"
if [[ ! -e $release ]]; then
    tmp=$(sudo -n mktemp "$base/.glimmer.XXXXXXXX")
    sudo -n install -m 0755 "$runner" "$tmp"
    echo "$digest  $tmp" | sha256sum --quiet -c -
    sudo -n mv -T "$tmp" "$release"
fi
echo "$digest  $release" | sha256sum --quiet -c -
echo "/opt/glimmer-cuda/${release##*/}"
