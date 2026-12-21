# Muse Glimmer 1.5 on vLLM

This is the previous backend. See [current llama.cpp serving](../README.md#384k-serving) and the [experimental INT4 KV results](INT4.md).

This text-only RTX 3090 release pairs the INT4 Marlin target with the matched
seven-token DFlash assistant. The launch flags follow the
[Muse 3090 recipe](https://github.com/bgeneto/muse-glimmer-3090/tree/f5a684243e0855d3a1fb245ac469b869a85fe4ba).
The installer verifies and applies the
[per-group offset correction](https://github.com/guilhermedemelocabral/muse-glimmer-1.5-int4-vllm-ampere/tree/35a21d21068d78f30a558e729ac46283c4f59247/vllm-patch)
required by the checkpoint. Strict schema requests constrain generation
during reasoning as well. Global KV uses FP8 and sliding layers use BF16.

On denguinho-server run `python3 glimmer/vllm/fetch.py` and then
`glimmer/vllm/stage.sh`. Keep both weight directories immutable because
the serving mount shares their inodes. The installer extracts Python and
the packages from a pinned image. Only Muse uses this interpreter.

After stopping llama and running `make all && make check`, launch one
profile at a time in the serving environment. Invoke the printed script
with the model ID and `auto` for profiling. For the ID ending in
`-uncensored`, set `GLIMMER_EDIT=/opt/glimmer-cuda/edit-3dad515a57dd.f32`.
The edit projects 104 branch outputs in FP32 before normalization.
Marlin has already rounded those outputs to BF16, so expect numeric
differences from Strata. Each profile has its own compilation cache.

Run these commands on the worker's loopback interface with MODEL set to
the active alias. The second test fills the advertised window with
synthetic token IDs and verifies usage. It measures capacity only.

```sh
python3 check.py http://127.0.0.1:5902 "$MODEL" --require-cache
python3 capacity.py "$MODEL"
```

Pin verified limits in both the launch command and llama-swap metadata.
Concurrent requests share one pool. Restore llama and Flux reconciliation
after testing.

## RTX 3090 verification on 2026-12-20

Release `vllm-40c460a7d0c04018` uses vLLM 0.36.0rc1.dev265+g07131eeac,
93% GPU utilization target, expandable PyTorch segments, three sequences
and 2,048-token prefill chunks. The 96% stock trial ran out of VRAM
at its estimated 790,016 tokens. The table shows completed requests
with zero cached input, greedy decoding and one generated token.

| Profile | Prompt tokens | Total tokens | Elapsed |
| --- | ---: | ---: | ---: |
| Stock | 734,207 | 734,208 | 1,094.45 s |
| OpenUncensored | 733,695 | 733,696 | 1,096.22 s |

Both workers passed sampled streaming at temperature 1, top-p 0.95,
top-k 64, strict JSON schema, automatic tool selection and changed-prefix
follow-up checks. Both reused 1,536 of 1,712 prompt tokens. The compiled
graphs contained 104 distinct projection reads for OpenUncensored and
none for stock. These checks do not measure retrieval quality at maximum
length or establish speculative token parity.

## DFlash-2 coding sweep, 2026-12-21

One active request on denguinho-server's RTX 3090, three configured
sequences, 262,144 context, FP8 global and BF16 sliding KV. Each cell
reports aggregate sampled decode tokens/s. The last column counts
128-token greedy output hashes identical to the same profile without
drafting.

| Profile | Draft length | Coding | Reasoning | Combined | Greedy matches |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stock | Off | 46.3 | 46.0 | 46.2 | — |
| Stock | 7 | 110.9 | 99.7 | 106.9 | 0/4 |
| Stock | 11 | 122.8 | 93.5 | 111.2 | 0/4 |
| Stock | 15 | 117.2 | 84.5 | 103.8 | 1/4 |
| OpenUncensored | Off | 45.7 | 45.4 | 45.6 | — |
| OpenUncensored | 7 | 111.1 | 102.0 | 107.9 | 1/4 |
| OpenUncensored | 11 | 107.5 | 109.7 | 108.2 | 1/4 |
| OpenUncensored | 15 | 113.6 | 92.8 | 105.7 | 1/4 |

Each setting used one warmup followed by four greedy probes and two
sampled passes (seeds 42 and 43, temperature 1, top-p 0.95, top-k 64).
Coding covers Python asyncio, Rust streaming CSV and a React patch at
low reasoning effort, capped at 512 tokens each. The database queue
prompt used high reasoning effort and a 768-token cap. Rates include
reasoning tokens. Divide total generated tokens after the first token
of each response by summed vLLM request decode time. Model loading,
prompt processing and transport are excluded. Short synthetic tasks
measure generation throughput. No code was executed or graded.

To reproduce in an isolated worker, use the launcher's flags with
262144 as the second argument. Set num_speculative_tokens to the
tested length in the speculative config or omit that entire option
for zero. Run `python3 bench.py LENGTH` once per profile and setting
on the idle worker. Combine the JSON lines for like KV settings.
Run `python3 report.py ../results/vllm/draft-fp8.jsonl` from this
directory to summarize the [96 measurements](../results/vllm/draft-fp8.jsonl).

No speculative setting passed exact greedy parity. The hash check
detects divergence but does not diagnose its cause. Production remains
on seven drafts. Adaptive verification with FP8 selected Triton attention,
which rejected SM86 because that backend requires SM89+ for FP8.

### Adaptive verification diagnostic

On stock Muse only, forcing `--attention-backend TRITON_ATTN` and
`--kv-cache-dtype bfloat16` together allowed variable query lengths.
BF16 alone failed because a FlashAttention layer required fixed lengths.
Use the same sweep with 15 draft tokens. For the adaptive run add
`"enable_adaptive_verification":true` inside the speculative config
and pass `--adaptive` to bench.py. The drafter still proposes 15
tokens. The verifier varies how many it checks.

| BF16 KV, stock | Coding | Reasoning | Combined | Mean verified per draft |
| --- | ---: | ---: | ---: | ---: |
| Fixed 15 | 105.4 | 98.9 | 103.2 | 15.00 |
| Adaptive 15 | 118.0 | 92.3 | 108.0 | 7.06 |

Summarize the [24 separate measurements](../results/vllm/draft-bf16.jsonl)
with `python3 report.py ../results/vllm/draft-bf16.jsonl`. This diagnostic
has no BF16 no-draft baseline, so exact parity remains untested. The
production context limits were only verified with the original KV settings.

## SM86 adaptive FP8 trial at 512K

On 2026-12-21 both Muse profiles started at 524,288 positions and passed
sampled streaming, prefix reuse, strict JSON and automatic tool selection
with adaptive DFlash-2. The prompts were short. This trial did not establish
full-window capacity or retrieval accuracy. Production retains seven drafts
and the original verified limits.

| Profile | Drafts | Coding tok/s | Reasoning tok/s | Combined tok/s | Exact greedy |
| --- | --- | ---: | ---: | ---: | ---: |
| Stock | Off | 47.7 | 47.7 | 47.7 | — |
| Stock | Fixed 7 | 109.5 | 97.7 | 105.3 | 2/4 |
| Stock | Adaptive 15 | 112.8 | 99.9 | 108.1 | 1/4 |
| OpenUncensored | Off | 47.1 | 47.1 | 47.1 | — |
| OpenUncensored | Fixed 7 | 110.8 | 102.0 | 107.7 | 0/4 |
| OpenUncensored | Adaptive 15 | 113.0 | 95.4 | 106.4 | 1/4 |

Same hardware, prompts, sampling and scoring as the fixed sweep above.
Fixed 7 used the production FlashAttention 2 backend. Adaptive 15 and
the no-draft reference used patched Triton. The fixed comparison
includes the cost of switching backends. Across the two sampled seeds
adaptive verification checked 6.97 and 7.00 tokens per proposal on
stock and OpenUncensored respectively. Small gains may reflect run
variation. Neither adaptive profile passed the greedy parity gate.

### Reproduction

Use an isolated serving environment on the idle RTX 3090 after the project
preflight. Use the pinned vLLM package from the staged Muse release.
The [overlay builder](overlay.py) checks the three source digests and
copies those files before applying [the patch](sm86.patch). The other
modules link to the original installation. The adapter stores E4M3FN
bytes using round-to-nearest-even with finite saturation. It reconstructs
the values through FP16 and applies the layer scale before BF16 attention.

```sh
cd glimmer/vllm
runtime=/opt/glimmer-cuda/vllm-40c460a7d0c04018
overlay=$(mktemp -d)
python3 overlay.py "$runtime/local/lib/python3.14/dist-packages/vllm" "$overlay"
PYTHONPATH="$overlay" PYTHONHOME="$runtime" PYTHONDONTWRITEBYTECODE=1 \
    "$runtime/bin/python3" test_sm86.py
python3 report.py ../results/vllm/adaptive-512k.jsonl
```

For the model runs, use a temporary copy of run.sh with here set to the
original runtime. Export PYTHONPATH to the overlay after the environment
reset. Set the length to 524288 and seed to 0. Force
`--attention-backend TRITON_ATTN` for the reference and adaptive trials.
Omit speculative config for the reference. For adaptive, set
num_speculative_tokens to 15 and enable_adaptive_verification to true.
For fixed 7 keep the default backend and speculative config. Run
`bench.py 0`, `bench.py 15 --adaptive` or `bench.py 7` with
`--context 524288` on the corresponding worker. Restore the original
service after the trials. [All 72 measurements](../results/vllm/adaptive-512k.jsonl)
include greedy response hashes.
