#!/bin/bash
# Publish the verified ATX files and the guarded server on the existing pod mount.
# Usage: bash stage.sh CACHE_ROOT RELEASE_DIR GUARDED_SO
set -euo pipefail
cache=$(realpath "$1")
runtime=$(realpath "$2")
impl=$(realpath "$3")
dest=/data/development/llama-serving/glimmer-cuda
test "$(hostname)" = denguinho-server
test "$(stat -c %d "$cache")" = "$(stat -c %d "$dest")"
test "$(stat -c %d "$runtime")" = "$(stat -c %d "$dest")"
df --output=pcent "$dest" | awk 'NR==2 {exit int($1)>80}'
(
    cd "$runtime"
    echo '972a90a001618ff77f16370da81ff116b5269ce1ce08647339ebbd7330e6df45  SHA256SUMS' | sha256sum --check --quiet
    sha256sum --check --quiet SHA256SUMS
)
verify_link() {
    local source="$cache/$1" sha=$2 target="$dest/$3-${2:0:12}.gguf"
    echo "$sha  $source" | sha256sum --check --quiet
    if [[ ! -e $target ]]; then sudo -n ln -T "$source" "$target"; fi
    test "$source" -ef "$target"
    echo "$target"
}
verify_link atx/Muse-Glimmer-1.5-30B-ATX-AI5-5.0bpw.gguf 10fae0d0d9e3a86ad912e6616556e7c8a6f036eb3111cef157a114ede3d140a9 muse-atx
verify_link atx/dflash-Muse-Glimmer-1.5-30B-ATX-2.0bpw.gguf 4482be585f16ff52828080a4944d2e566273108755f222e8b297e88fc07d6080 muse-atx-dflash
verify_link Muse-Glimmer-1.5-30B-Uncensored-LoRA.gguf 1afe795017403bdf4c4477d555c5334e3a68da3682043f3b2a2dce2d677ef6b1 atomicchat-lora
hash=$(sha256sum "$impl" | cut -d' ' -f1)
release="$dest/llamampere-${hash:0:12}"
if [[ ! -e "$release" ]]; then
    tmp=$(sudo -n mktemp -d "$dest/.ampere.XXXXXXXX")
    sudo -n cp -al "$runtime/." "$tmp/"
    sudo -n install -m 0755 "$impl" "$tmp/guarded.tmp"
    sudo -n mv -T "$tmp/guarded.tmp" "$tmp/libllama-server-impl.so"
    sed "s/^.*  libllama-server-impl.so$/$hash  libllama-server-impl.so/" "$runtime/SHA256SUMS" |
        sudo -n tee "$tmp/sums.tmp" >/dev/null
    sudo -n mv -T "$tmp/sums.tmp" "$tmp/SHA256SUMS"
    (cd "$tmp"; sha256sum --check --quiet SHA256SUMS)
    sudo -n mv -T "$tmp" "$release"
fi
(cd "$release"; sha256sum --check --quiet SHA256SUMS)
echo "$hash  $release/libllama-server-impl.so" | sha256sum --check --quiet
echo "$release/llama-server"
