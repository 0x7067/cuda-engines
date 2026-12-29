#!/usr/bin/env bash
# Run inside scripts/with-gpu. Keep all frontend state outside the home directory.
set -euo pipefail
cd "$(dirname "$0")"
# shellcheck source=nemochonk/ncx-profile.sh
source ncx-profile.sh
if [[ ${NCX_PACKED:-0} != 0 ]]; then
    [[ $profile == gsq && $NCX_PACKED =~ ^[123]$ ]] || { echo "NCX_PACKED requires gsq and width 1, 2 or 3" >&2; exit 2; }
    ncx_args+=(--prefix-cache 0)
fi
terminal=$PWD/build/strata-src/terminal
python=$PWD/build/strata-venv/bin/python
[[ -x $python && -s $cache/tokenizer/tokenizer.json ]] || { echo "Run nemochonk/setup-strata.sh first" >&2; exit 1; }
export STRATA_DATA_DIR="$PWD/build/strata-data"
export PYTHONPATH="$terminal" PYTHONDONTWRITEBYTECODE=1
config=$PWD/build/ncx-$profile.json
"$python" - "$config" "$PWD/build/strata-86/ncx" "$cache/tokenizer" "$profile" "$draft" "$ram" "${ncx_args[@]}" <<'PY'
import json
from pathlib import Path
import sys

config, exe, tokenizer, profile, draft, ram, *args = sys.argv[1:]
args.extend(["--spec", "1"])
log = str(Path(config).with_suffix(".log")) if "--prefix-cache" in args else None
with open(config, "w") as f:
    json.dump(dict(exe=exe, log=log, arch="nemochonk", tokenizer=tokenizer, nemochonk_dmtp5=draft,
                   model_name="nemochonk-" + profile, args=args, user_args=["--ram-gib", ram],
                   host="127.0.0.1", port=18999, open_browser=False), f)
PY
exec "$python" "$terminal/serve/server.py" --engine strata --config "$config" --host 127.0.0.1 --port 18999 --no-api-key
