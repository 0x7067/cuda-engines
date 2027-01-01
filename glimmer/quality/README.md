# Muse Glimmer 1.5 30B on a single RTX 3090

January 1, 2027. These are isolated experiments on denguinho-server at 300 W.
The stock arm has no adapter. The uncensored arm uses the AtomicChat
rank-1 edit. Neither uses Fable. The deployed Muse profiles use different
adapters, so these numbers describe candidates for a future decision.

## Recommendation for these workloads

Use **one ATX AI5 5.0 bpw base** for both profiles. Load the standalone
AtomicChat LoRA for Uncensored and omit it for Stock. Both were the
closest to their respective BF16 references here. Stock ATX reduced
mean KL by a factor of 11.5 relative to Meta INT4. Meta INT4 on Turbo
still wins for short, single-client sampled throughput and the changed
question cache test.

Start with **307,200 tokens total**. Admit up to **four active clients**
for short interactive work, or one request using the full window.
Six clients gained only 3–5% in median aggregate throughput over four
and increased the slowest first-token wait by 39–51%. These are limits
per loaded model on one GPU. No run served both profiles simultaneously.
Keep DFlash 2 for sampling only. The [greedy mismatch](#greedy-control)
needs a verified guard before a rollout that promises deterministic replies.

## Fidelity to BF16

| Profile | Target | Top-1 changes / 1,536 | Mean KL, nats |
|---|---|---:|---:|
| Stock | ATX AI5 5.0 bpw | 16 | 0.002874 |
| Stock | Unsloth UD-Q5_K_L | 25 | 0.003279 |
| Stock | EXL3-KFC 4.35 bpw | 32 | 0.006757 |
| Stock | Meta INT4 Q4_K | 74 | 0.032927 |
| Stock | GSQ-RCO IQ3_S | 91 | 0.055553 |
| Uncensored | ATX AI5 + AtomicChat LoRA | 22 | 0.003282 |
| Uncensored | AtomicChat Q5_K_M with edit baked in | 51 | 0.012025 |

Each comparison uses the same six histories (code, prose, Python, design,
edit and copy) with 256 decisions apiece. The histories use the first 255
tokens of the [archived stock serial outputs](../results/strata/stock.jsonl).
Those continuations came from INT4. Positions within a history are correlated.
Small gaps, particularly between the two leading stock targets, need more
prompts to establish a general advantage.

[score.c](score.c) uses F16 KV and a 768-token context. It compares the
argmax and computes KL(BF16 ‖ candidate) over all 202,048 logits at each
position. Stock uses the Unsloth BF16 GGUF. Uncensored uses the same BF16
with the standalone adapter at runtime scale 1.0. ATX uses that same adapter
and the server verifies its path and scale. The baked GGUF runs alone.
The latter comparison includes any difference between the baked and
runtime edits. These scores measure how closely the models reproduce their
respective teachers. Refusal frequency and overall task accuracy require
separate evaluation.

Both teachers used 21 GPU layers and the remaining layers on CPU.
All GGUF fidelity comparisons used llamAmpere. Its native safetensors loader
rejected the Muse Glimmer EXL3 architecture, so [exl.py](exl.py) used
ExLlamaV3 1.7.6 and PyTorch 2.10.0+cu128 with the same teacher logits.
That result includes a runtime difference and has no serving speed entry.

## Short prompts with a 307,200-token allocation

| Profile | Quant | Sampled tok/s | Greedy tok/s | Python | API |
|---|---|---:|---:|---:|---:|
| Stock | ATX AI5 | 94.2 | 103.5 | 3/3 | 4/4 |
| Stock | UD-Q5_K_L | 76.6 | 36.2 | 3/3 | 4/4 |
| Stock | Meta INT4 | 133.2 | 59.8 | 3/3 | 4/4 |
| Stock | GSQ-RCO IQ3_S | 75.2 | 46.3 | 3/3 | 4/4 |
| Uncensored | ATX AI5 + LoRA | 92.4 | 98.5 | 3/3 | 4/4 |
| Uncensored | AtomicChat Q5_K_M | 79.8 | 35.9 | 3/3 | 4/4 |

The table compares server decode after a 64-token warm-up, excluding
prefill and the first token. Each seed pools four prompts of 201–262 tokens for Python, Rust, editing and
reasoning prompts with frozen IDs and zero reported cache hits. Sampled
rates are medians of three runs (seeds 42–44, 256 tokens each, temperature 1,
top-p 0.95, top-k 64 and min-p 0). Greedy uses seed 0 and 128 tokens per
prompt. Turbo skips drafting at temperature zero. ATX drafts even then.
The AtomicChat Q4_0 draft tripped Turbo's BF16 assertion in
`ggml_dflash2_lattice`. The successful run paired the same baked target
with the Unsloth Q4_K_M draft. Across 3,072 sampled output tokens per
profile, ATX accepted 1,937 of 5,249 proposals for stock and 1,925 of
4,727 for uncensored.

The separate greedy Python tasks used natural stops and a 1,536-token
limit. All 18 answers passed [the AX tests](grade.py) for interval merging,
path normalization and Roman numeral parsing. [API checks](../check_live.py)
covered streaming with accepted drafts, a follow-up question, strict schema
and automatic tool calling. These are small functional checks. They do not
establish a general coding ranking.

### Greedy control

**ATX failed greedy parity on both profiles.** Without the drafter each
profile produced 41.7 tokens/s. With drafting, two of four 128-token
sequences matched on each. Stock differed on Python and edit. Uncensored
differed on edit and reasoning. Disabling mode bias in the server did
not guarantee identical IDs. Use target-only decoding for deterministic
requests. The drafted greedy rates above are diagnostic. The other
targets did not receive separate target-only controls in this sweep.

### Concurrent clients

Six slots shared 307,200 tokens on ATX. The entries are median end-to-end
tokens/s across the batch and the median time to the **last client's first
token** in seconds. The two statistics use the same three seeds.

| Active clients | Stock tok/s | First, s | Uncensored tok/s | First, s |
|---:|---:|---:|---:|---:|
| 1 | 74.9 | 0.25 | 57.5 | 0.26 |
| 2 | 110.8 | 0.48 | 114.1 | 0.49 |
| 3 | 138.0 | 0.76 | 134.4 | 0.78 |
| 4 | 182.4 | 1.03 | 160.7 | 1.02 |
| 6 | 191.9 | 1.44 | 166.1 | 1.55 |

The [client](concurrent_trials.py) pins each stream to a distinct slot,
synchronizes launches and divides all returned tokens by the interval
from first launch through last completion. Each stream generated 256
sampled tokens. Prompt processing and streaming count toward this time.
The order was ascending, descending, ascending. Every batch had positive
overlap across all streams and each stream accepted drafts. The prompt
mix rotates and varies with width. The two widest runs have overlapping
ranges. For example, uncensored generated 147–186 tok/s at four and
161–168 at six. Four trades a little throughput for lower latency.

With the 4 GiB RAM cache on both six-slot servers, the 1,712-token
follow-up in the API test still reported zero cached tokens. The first
changed word preceded the 1,710-token checkpoint. All four Turbo
configurations reused 1,679 tokens. A conversation that appends messages
could behave differently from this changed final question.

## Cold long-context retrieval

A single client sent 306,688 frozen prompt IDs into a 307,200-token window,
leaving 512 for the answer. Each run returned exactly the three requested
codes from the beginning, middle and end. All used the same sampled settings
as the speed runs, seed 42, zero cached tokens and active drafting.

| Profile and quant | Wall seconds | Prefill tok/s | Decode tok/s | Generated | Accepted / proposed |
|---|---:|---:|---:|---:|---:|
| Stock Meta INT4 | 289.7 | 1,071 | 37.2 | 89 | 78 / 310 |
| Stock ATX AI5 | 250.9 | 1,228 | 85.3 | 92 | 68 / 131 |
| Uncensored ATX AI5 | 255.8 | 1,204 | 91.3 | 97 | 72 / 124 |
| Uncensored ATX AI5 repeat | 257.1 | 1,198 | 90.5 | 93 | 69 / 121 |

Each model was already loaded. The first three runs took place during model
downloads on the host. The repeated uncensored run used an immutable
launcher after downloads completed. The first uncensored launcher had
failed after recording the response. The repeat confirmed successful
retrieval through process exit. This single synthetic ledger tests recall
and practical capacity. It says little about reasoning across a large
repository. For 8,192 output tokens budget at most 299,008 input tokens,
including chat formatting and any tool definitions.

### Two 300K prompts on Uncensored

With four configured slots and a 614,400-token shared pool, four short
streams reached a median 173.2 tok/s combined with 1.03 s to the last
first token. The long test then sent two different 306,176-token ledgers
together. Both returned all three codes correctly without truncation.
Time to first token was 321.0 and 617.2 seconds. The first reply decoded
at 2.4 tok/s while the other prompt was processing. The second decoded
at 85.3 tok/s. The pair took **618.3 seconds**.

The [two streams](../results/quality/parallel-open-4-614400.jsonl) never
overlapped during generation. The first finished 262 seconds before the
second began returning tokens. Only 145 MiB remained free at the lowest
two-second sample. The [server log](../results/quality/eviction.log)
shows that the server ran out of room for more KV records and purged
the finished slot's 306,259 tokens. The run demonstrates successful
cold retrieval with queueing. It cannot support a claim of two resident
300K conversations.

## Artifacts

| Source and revision | Target | DFlash 2 |
|---|---|---|
| [Meta](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/916bf4e6737f6e99751310a7d4c569f21da516aa) | INT4 Q4_K | INT4 Q4_K |
| [JakeATX](https://huggingface.co/jakeatx/Muse-Glimmer-1.5-30B-ATX-24GB-5.0bpw-GGUF/tree/aab2a7d4135c4385e8ff879c4531305f9c5c7a8a) | ATX-AI5-5.0bpw | ATX-2.0bpw |
| [Unsloth](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/tree/3fd47b689ebdc2e160b537717cae869a85e1811a) | BF16 reference and UD-Q5_K_L | Q4_K_M |
| [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF/tree/910b6e20c9764098ef08b708df2e2be98a3c8394) | GSQ-RCO IQ3_S | Q4_K |
| [AtomicChat](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF/tree/c4b679d3abdb77d18bfb3c8bab7cf8848471c458) | Uncensored Q5_K_M or standalone LoRA | Unsloth Q4_K_M for baked |
| [spiritbuun](https://huggingface.co/spiritbuun/Muse-Glimmer-1.5-30B-EXL3-KFC-4.35bpw/tree/328edf111a5c48dc873c7eb5d76c1ff29c90d0d0) | EXL3-KFC 4.35 bpw | — |

ATX used [llamAmpere v0.9.6.6](https://github.com/JakeATX/llamAmpere/releases/tag/v0.9.6.6)
(Linux CUDA 12 server), SJ-KVaRN 4/4 on the 13 global layers, F16 on
sliding layers, tree drafting enabled and mode bias disabled. The other GGUF
serving trials used [Turbo](../turbo/README.md) build b98407d5d5cf
(CUDA 13.2), Q4_0 global and Q8_0 sliding KV, 15 drafts and 32-node trees.
Speed compares complete configurations. The servers count draft proposals
differently, so comparing acceptance percentages across engines is misleading.

## Reproduction

**Check disk space before downloading.** This host shares the development
volume with the Kubernetes image store. Staging all candidates and BF16
together during this experiment caused disk pressure and pod evictions.
The node needs 15% available to clear the storage threshold once triggered
(5% hard threshold plus 10% minimum reclaim). Keep at least 20% free
throughout the run, including temporary downloads and runtime caches.
Check `df -h /data/development` and the node's DiskPressure condition
before reserving the GPU and after releasing it.

Stage the BF16 file first, collect and validate both teachers, then
release the temporary BF16 copy. Keep the two reference tensors and
their JSON sidecars. Fetch, test and release one candidate at a time.
The commands below show the paths and pairings for each stage.

Start at the repository root after the AX GPU build and `make check`. The
commands below use absolute paths. Set `Q` to the directory with the test
GGUFs under `/data/development/model-cache/`, `LIB` to the extracted
llamAmpere directory, `SRC` to its v0.9.6.6 source and `OUT` to a fresh
scratch directory. Keep the 1.16 GiB reference tensors in the model cache.
Run one server at a time on the 3090. Each output directory must be new.

```bash
mkdir -p "$OUT"
runner=glimmer/quality/serve.sh
meta=/data/development/model-cache/glimmer
target=Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
scripts/with-gpu bash "$runner" glimmer/build/llama-server-turbo \
    "$meta/$target" "$meta/dflash-$target" "$OUT/inputs" "$OUT/freeze" --freeze

# Build on AX using the release headers, then copy the probe to $OUT.
cc -O2 -fPIC -shared -I"$SRC/include" -I"$SRC/ggml/include" \
    glimmer/quality/score.c -o "$OUT/score.so" -lm

atx="$Q/atx/Muse-Glimmer-1.5-30B-ATX-AI5-5.0bpw.gguf"
draft="$Q/atx/dflash-Muse-Glimmer-1.5-30B-ATX-2.0bpw.gguf"
edit="$Q/Muse-Glimmer-1.5-30B-Uncensored-LoRA.gguf"
probe=(scripts/with-gpu env LD_LIBRARY_PATH="$LIB" python3 glimmer/quality/fidelity.py)
args=("$OUT/inputs/histories.txt" --probe "$OUT/score.so")
for profile in stock open; do
    adapter=()
    if [[ $profile == open ]]; then adapter=(--adapter "$edit"); fi
    teacher="$Q/teacher-$profile.f32"
    "${probe[@]}" "$Q/ud/Muse-Glimmer-1.5-30B-BF16.gguf" "${args[@]}" \
        --teacher "$teacher" --collect --layers 21 "${adapter[@]}"
done

# After validating both references, release the temporary BF16 download.
# Score the baked candidate separately without a second edit.
"${probe[@]}" "$Q/atomic/Muse-Glimmer-1.5-30B-Uncensored-Q5_K_M.gguf" \
    "${args[@]}" --teacher "$Q/teacher-open.f32" --baked > "$OUT/open-atomic.csv"

# With the ATX target and draft staged, compare both profiles.
"${probe[@]}" "$atx" "${args[@]}" --teacher "$Q/teacher-stock.f32" > "$OUT/stock-atx.csv"
"${probe[@]}" "$atx" "${args[@]}" --teacher "$Q/teacher-open.f32" \
    --adapter "$edit" > "$OUT/open-atx.csv"
scripts/with-gpu bash "$runner" "$LIB/llama-server" "$atx" "$draft" \
    "$OUT/inputs" "$OUT/stock" --speed --coding --long
GLIMMER_ADAPTER="$edit" scripts/with-gpu bash "$runner" "$LIB/llama-server" \
    "$atx" "$draft" "$OUT/inputs" "$OUT/open" --speed --coding --long
scripts/with-gpu bash "$runner" "$LIB/llama-server" "$atx" none \
    "$OUT/inputs" "$OUT/control" --control
```

For the other stock comparisons substitute the target and use the stock
teacher. For EXL3 run `scripts/with-gpu python3 glimmer/quality/exl.py
"$Q/exl" "$OUT/inputs/histories.txt" "$Q/teacher-stock.f32"` with the native
runtime. Compare the four seed-zero digests in each speed file against
the same profile with draft `none` and `--control`. Grade each of
`intervals`, `paths` and `roman` with `timeout 6 python3 -I glimmer/quality/grade.py
"$task" < "$task.txt"` **inside a disposable AX sandbox only**. Generated
Python executes during grading.

Frozen input SHA-256 fingerprints for this run follow. The long prompt
includes the server's rendered date. Reuse one frozen directory across
the entire comparison.

```text
9ce2c7759f1e73ddc3fdbdebf2f02bbfb6024e37df68d91464eed7d3c2612f3a  histories.txt
a0e1dcd261c01b2c60415b33372e05394339bb8ff053f94b941a48d0a5779b97  speed.json
8bf7bdb5b44c195cbe27dc55acf4de9b5a9031e68d49d006c9d7218c32680ecc  ledger.json
```

Run the concurrent sweep on ATX with each profile. Omit the adapter
environment variable for stock. The larger-pool test uses two concurrent
cold ledgers after the four-slot sweep.

```bash
GLIMMER_ADAPTER="$edit" CACHE_MIB=4096 SLOTS=6 CTX=307200 \
    scripts/with-gpu bash "$runner" "$LIB/llama-server" "$atx" "$draft" \
    "$OUT/inputs" "$OUT/six" --parallel
GLIMMER_ADAPTER="$edit" CACHE_MIB=4096 SLOTS=4 CTX=614400 \
    scripts/with-gpu bash "$runner" "$LIB/llama-server" "$atx" "$draft" \
    "$OUT/inputs" "$OUT/four" --parallel --ledgers 2
```

[Recorded data](../results/quality/) includes one CSV per comparison
(history, position, reference argmax, target argmax, KL), timing rows,
token digests, greedy controls, API checks and retrieval outcomes. To
recompute the tables from the repository root use

```bash
python3 glimmer/quality/report.py glimmer/results/quality/{*.csv,speed-*.jsonl,control-*.jsonl,parallel-*.jsonl}
jq -c '[.arm,.passed,.seconds,.timings]' glimmer/results/quality/ledger.jsonl
jq -c '[.arm,.case,.passed,.cached]' glimmer/results/quality/live.jsonl
```
