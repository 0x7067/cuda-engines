#!/usr/bin/env bash
# Prepare immutable release paths on the existing read-only Glimmer mount.
set -euo pipefail
cd "$(dirname "$0")"
base=/data/development/llama-serving/glimmer-cuda
cache=/data/development/model-cache/glimmer/strata-1e3cad12
weights="$base/${cache##*/}"
runner=../build/strata-serving/bin/glimmer-resident
test -x "$runner"
test -x "$base/glimmer-cuda-b16ba4329bc6"
test -r "$base/target-ded20b3bb3e9.gguf"
test -r "$base/edit-3dad515a57dd.f32"
manifest=$PWD/weights.sha256
if [[ ! -e $weights ]]; then
    tmp=$(sudo -n mktemp -d "$base/.weights.XXXXXXXX")
    sudo -n chmod 0755 "$tmp"
    sudo -n install -d -m 0755 "$tmp"/packed-int4{,-assistant}
    while read -r sum path; do
        test -f "$cache/$path" && test ! -L "$cache/$path" || exit 1
        if [[ $path == *.safetensors ]]; then
            # The two trees share a filesystem. Link only the pinned, immutable
            # shards, so ordinary cache eviction cannot remove a serving file.
            sudo -n ln "$cache/$path" "$tmp/$path"
        else
            sudo -n install -m 0644 "$cache/$path" "$tmp/$path"
        fi
    done < "$manifest"
    (cd "$tmp" && sha256sum --quiet -c "$manifest")
    sudo -n install -m 0644 "$manifest" "$tmp/SHA256SUMS"
    sudo -n mv -T "$tmp" "$weights"
fi
cmp "$weights/SHA256SUMS" "$manifest"

files=(serve.py messages.py workers.py ../build/strata-serving/src/LICENSE "$runner")
checksums=$(sha256sum "${files[@]}" | sed 's#  .*/#  #')
digest=$(printf '%s\n' "$checksums" | sha256sum | cut -c1-16)
release="$base/strata-$digest"
if [[ ! -d $release ]]; then
    tmp=$(sudo -n mktemp -d "$base/.strata.XXXXXXXX")
    sudo -n chmod 0755 "$tmp"
    sudo -n install -m 0644 "${files[@]:0:4}" "$tmp/"
    sudo -n install -m 0755 "$runner" "$tmp/glimmer-resident"
    printf '%s\n' "$checksums" | sudo -n tee "$tmp/SHA256SUMS" >/dev/null
    (cd "$tmp" && sha256sum --quiet -c SHA256SUMS)
    sudo -n mv -T "$tmp" "$release"
fi
printf '%s\n' "$checksums" | (cd "$release" && sha256sum --quiet -c -)
printf '%s\n' "$release"
