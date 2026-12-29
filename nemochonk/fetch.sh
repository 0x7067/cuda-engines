#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
# shellcheck source=nemochonk/model.sh
source model.sh
mkdir -p "$cache"
exec 9>"$model.lock"
flock -n 9 || { echo 'Download already running' >&2; exit 1; }
verify() { echo "$sha  $1" | sha256sum -c -; }
if [[ -f $model ]]; then
    verify "$model"
    exit
fi
if [[ ! -e $model.part || $(stat -c %s "$model.part") != "$bytes" ]]; then
    curl -fLsS --retry 4 -C - "https://huggingface.co/$repo/resolve/$rev/$file" -o "$model.part"
fi
verify "$model.part"
mv "$model.part" "$model"
