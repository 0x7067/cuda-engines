#!/usr/bin/env bash
# Run inside scripts/with-gpu from the repository root.
# serve.sh SERVER TARGET DRAFT_OR_NONE FIXTURES OUTPUT [measure.py options...]
set -euo pipefail
[[ $# -ge 5 ]] || { head -3 "$0" >&2; exit 64; }
server=$1 target=$2 draft=$3 inputs=$4 out=$5
shift 5
[[ -x $server && -e $target && ( $draft == none || -f $draft ) ]]
mkdir -p "$(dirname "$out")"
mkdir "$out" # Do not mix measurements with stale logs or answers.
export XDG_CACHE_HOME=${GLIMMER_CACHE:-/data/development/model-cache/glimmer/quality-cache}
export HF_HOME="$XDG_CACHE_HOME/hf" TMPDIR="$XDG_CACHE_HOME/tmp"
mkdir -p "$TMPDIR"
ulimit -c 0
slots=${SLOTS:-1}
port=${PORT:-18986}
ctx=${CTX:-307200}
url=http://127.0.0.1:$port
python3 -c 'import socket, sys
s = socket.socket()
s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
s.bind(("127.0.0.1", int(sys.argv[1])))' "$port"

cmd=("$server")
case "$server" in
    *llama-server-turbo)
        export GLIMMER_MASK_FREE=1 GLIMMER_HYBRID_KV=1 SPEC_TREE_N=32
        spec="draft-dflash2"
        cmd+=(--fit off -ctk q8_0 -ctv q8_0 -b 1536 -ub 512 --spec-draft-n-max 15)
        if ((slots == 1)); then cmd+=(--kv-unified); fi
        ;;
    *)
        spec="draft-dflash"
        cmd+=(--no-spec-mb-mtp --cache-ram "${CACHE_MIB:-0}" --cache-disk-limit 0)
        if [[ $draft != none ]]; then cmd+=(--spec-tree); fi
        if [[ ${MUSE_SERVING:-0} == 1 ]]; then
            export LLAMA_CKPT_TAIL=1 LLAMA_CKPT_TAIL_TOKENS=32 LLAMA_SPEC_XTREE_MU=1
            export LLAMA_ARG_CHAT_TEMPLATE_KWARGS='{"current_date":""}'
            cmd+=(--fit off --no-context-shift --cont-batching --temp 1 --top-p 0.95
                  --top-k 64 --min-p 0 --jinja --sse-ping-interval 10)
        fi
        ;;
esac
cmd+=(-m "$target")
if [[ -n ${GLIMMER_ADAPTER:-} ]]; then cmd+=(--lora "$GLIMMER_ADAPTER"); fi
if [[ $draft == none ]]; then
    cmd+=(--spec-type none)
else
    cmd+=(--model-draft "$draft" --spec-type "$spec" -ngld 999)
fi
if ((slots > 1)); then cmd+=(--kv-unified --threads-http 12); fi
cmd+=(-ngl 999 -np "$slots" -c "$ctx" --host 127.0.0.1 --port "$port" -a glimmer --no-ui -fa on --timeout 1800)
printf '%q ' "${cmd[@]}" > "$out/command"
"${cmd[@]}" > "$out/server.log" 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true; wait "$pid" || true' EXIT
for ((i=0;i<300;i++)); do
    kill -0 "$pid" || { tail -14 "$out/server.log"; exit 1; }
    if curl -sf --max-time 2 "$url/health" -o "$out/health" && grep -q ok "$out/health"; then break; fi
    sleep 1
done
if ((i == 300)); then echo "Server startup timed out" >&2; exit 1; fi
curl -fsS "$url/v1/models" > "$out/models.json"
if [[ -n ${GLIMMER_ADAPTER:-} ]]; then
    curl -fsS "$url/lora-adapters" > "$out/adapters.json"
    python3 -c 'import json, os, sys
adapter, = json.load(sys.stdin)
if adapter["scale"] != 1 or not os.path.samefile(adapter["path"], sys.argv[1]):
    sys.exit("Adapter is not active")' "$GLIMMER_ADAPTER" < "$out/adapters.json"
fi
python3 -c 'import json, sys
if json.load(sys.stdin)["data"][0]["meta"]["n_ctx"] != int(sys.argv[1]):
    sys.exit("Unexpected context size")' "$ctx" < "$out/models.json"
nvidia-smi --query-gpu=memory.used,power.limit --format=csv | tee "$out/loaded.csv"
status=0
if [[ -n ${MIXED_CONTROL:-} && $draft != none ]]; then
    python3 -B glimmer/ampere/mixed.py "$inputs/speed.json" "$MIXED_CONTROL" --port "$port" |
        tee "$out/mixed.jsonl" || status=1
fi
if [[ ( " $* " == *" --speed "* || " $* " == *" --parallel "* ) && $draft != none ]]; then
    python3 -B glimmer/check_live.py "$url" glimmer --require-draft | tee "$out/live.jsonl" || status=1
fi
python3 -B glimmer/quality/measure.py "$inputs" "$out" --context "$ctx" --slots "$slots" --port "$port" "$@" | tee "$out/result.jsonl"
nvidia-smi --query-gpu=memory.used,power.limit --format=csv | tee "$out/finished.csv"
exit "$status"
