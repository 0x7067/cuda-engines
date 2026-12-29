#!/usr/bin/env bash
# Install the pinned Strata HTTP frontend and prepare its Tekken tokenizer.
set -euo pipefail
cd "$(dirname "$0")"
terminal=$PWD/build/strata-src/terminal
export UV_CACHE_DIR=$PWD/build/uv-cache
venv=$PWD/build/strata-venv
[[ -f $terminal/requirements.txt ]] || { echo "Run make nemochonk-strata first" >&2; exit 1; }
[[ -x $venv/bin/python ]] || uv venv --python 3.12 "$venv"
uv pip install --python "$venv/bin/python" -r "$terminal/requirements.txt"
./fetch.sh tekken
# shellcheck source=nemochonk/model.sh
source model.sh tekken
PYTHONPATH="$terminal:$terminal/tools" "$venv/bin/python" -B -c '
import sys, nemochonk_tokenizer as nt
nt.convert_tekken(sys.argv[1], sys.argv[2])
' "$model" "$cache/tokenizer"
