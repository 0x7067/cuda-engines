#!/usr/bin/env bash
# Exercise resume and checksum handling without downloading weights.
set -euo pipefail
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cp "$(dirname "$0")/fetch.sh" "$tmp/"
cd "$tmp"
cat > model.sh <<'MODEL'
cache=$PWD
model=$cache/fixture
bytes=4
sha=$(printf good | sha256sum | cut -d ' ' -f1)
repo=test rev=test file=fixture
curl() {
    # Mimic a server resuming the file at the current size.
    local data=good part=${!#} offset=0
    [[ ! -e $part ]] || offset=$(stat -c %s "$part")
    printf '%s' "${data:offset}" >> "$part"
}
MODEL
for corrupt in fail oversized; do
    printf '%s' "$corrupt" > fixture.part
    if bash fetch.sh >log 2>&1; then exit 1; fi
    [[ ! -e fixture && ! -e fixture.part ]]
    grep -qx "$corrupt" fixture.part.bad.*
done
bash fetch.sh
[[ $(cat fixture) == good ]]
mv fixture fixture.part
printf go > fixture.part
bash fetch.sh
[[ $(cat fixture) == good ]]
