# Resident Glimmer on an RTX 3090

Use `local/muse-glimmer-1.5-30b` or `local/muse-glimmer-1.5-30b-uncensored`
through CLIProxy. Both support streaming and eight active requests on a
single loaded profile. Only the second profile applies the 104 verified
OpenUncensored projections. Switching profiles reloads the model.

## One resident engine

Both profiles use packed INT4 Strata with DFlash-2. The adapter never
starts llama.cpp. Unsupported generation options return HTTP 400 before
leasing a lane. Unknown endpoints return 404. The separate GGUF build
remains available for historical benchmark comparisons.

* POST to `/v1/chat/completions` or `/v1/completions` with zero or omitted
  temperature. Reasoning effort defaults to low. Allow 16 verifier positions
  per request. Prompt plus output must fit 1,048,560 tokens.
  Omitted output limits use the smaller of 32,768 and the remaining space.
  Set an explicit output budget to generate longer responses.
* Up to eight requests fit concurrently when each uses at most 65,536
  positions including verifier space. Larger requests wait for active lanes
  to drain, then run exclusively. Later requests queue in arrival order.
  The adapter and CUDA worker both enforce exclusivity. The worker keeps
  the weights on lane zero, destroys the other seven lanes and their graphs,
  and allocates a 1,048,576-position cache on lane one with 1,024-wide
  attention chunks. Consecutive long requests reuse it. The next short
  request restores the eight-lane layout without reloading the model.
* Text supports up to four stop strings of 1–256 characters each. Matches
  span UTF-8 and verifier boundaries. Usage counts through the matching token.
* Chat accepts OpenAI function tools with automatic selection and tool-result
  history. Streaming emits complete calls at the end of the turn. Arguments
  use the declared top-level JSON types. Callers must validate the complete
  schema before execution. Malformed calls produce an error. Forced choices,
  strict schemas, disabling parallel calls and combining tools with stops
  are unsupported.
* Sampling, penalties, grammar-constrained JSON, longer contexts and
  llama.cpp-specific endpoints are unavailable. Clients relying on those
  features need the previous release. The [benchmark](../STRATA.md)
  explains why serial Strata is the parity reference.
* The loopback adapter accepts 64 in-flight requests and returns HTTP 429
  above that limit. Inspect `/health`, `/slots` and `/metrics` without
  acquiring a GPU lane. Monitor `glimmer_slots_busy` for occupancy.

Each native lane owns a CUDA stream, KV, draft ring, output state and
16-row decode workspace. Global KV uses packed 4-bit groups and sliding
KV uses BF16. The scheduler launches all ready decodes, interleaves one
128-row or smaller prefill block, then synchronizes before reusing the
shared prefill workspace. The [Lean bounds](../../proofs/glimmer/StrataBounds.lean)
check attention scratch, KV indexing and verifier headroom under these
launch limits. These checks do not establish peak memory use or retrieval
quality. The retrieval measurement below covers one edited model run.

## Wide prefill attention

[The wide kernel](wide.patch) expands a single global layer’s 4-bit keys and
values to BF16 once per 128 input rows. It computes attention in four
32-row passes, retaining the original split order, causal mask at the
boundary and FP32 merge rounding. The 96-row allocation holds 32 rows
of partials and 64 rows worth of KV storage. At 1,048,576 positions it
uses 1,560 MiB instead of 2,080 MiB. Strict FP32 retains the old kernel
and allocation. Short lanes, sliding attention and decode stay unchanged.

Synthetic CUDA events on denguinho-server, RTX 3090 at 300 W, CUDA 13.2,
SM86, 32 query heads and two packed KV heads, 1,024-key splits. Each
measurement covers one global attention layer for the final 128 rows of
the indicated bucket, including expansion, merge, gating and A8 conversion.
The original GGUF worker was resident and idle. The [full results](../results/strata/wide-attention.txt)
include off-boundary positions. Columns give capacity, prior tokens,
parity, reference ms, optimized ms and ratio. Each time is the median of
eight alternating trials after one warmup. These are kernel timings.
They exclude KV preparation, other layers, sampling and model loading.

| Positions | Reference ms | Optimized ms | Speedup |
|---:|---:|---:|---:|
| 65,536 | 3.4722 | 3.0417 | 1.14× |
| 131,072 | 7.1839 | 5.9960 | 1.20× |
| 262,144 | 14.3093 | 11.7417 | 1.22× |
| 524,288 | 29.0109 | 23.3723 | 1.24× |
| 1,048,576 | 58.0864 | 47.2376 | 1.23× |

Run `bash glimmer/strata/bench_wide.sh` after `make glimmer` with at least
3.3 GiB free. The [test](test_wide.cu) checks the BF16 and quantized
output bytes against the packed reference and guards the unused suffix of
the old scratch allocation. All 15 cases passed, including an empty prefix
for each bucket. The new flash specialization uses 168 registers and has
zero spills. [Lean](../../proofs/glimmer/StrataBounds.lean) checks the
scratch layout and alignment. It does not establish numerical parity.

## Million-token retrieval

This full-model test predates the wide prefill optimization above.

On 2026-12-20 the [resident worker](check_wide.py) on denguinho-server
(RTX 3090, 24 GiB, 300 W, SM86, CUDA 13.2) ran OpenUncensored with
packed INT4 weights, 4-bit global KV, BF16 sliding KV, greedy DFlash-2,
128-row prefill and one exclusive 1,048,576-position lane. The prompt used
1,048,048 tokens, reserving 512 for output and 16 for verification.
The [captured result](../results/strata/resident-wide-open.jsonl) includes
all three planted codes in order in the final answer. The same process
returned to short mode and repeated the initial 64 generated IDs exactly.

* Submission through first token took 3,779.39 s (277.31 prompt tokens/s),
  including layout allocation and graph capture. Model load and tokenization
  are excluded.
* The remaining 118 of 119 output tokens took 2.708 s (43.57 tokens/s).
* GPU memory sampled during prefill showed 115 MiB free. This is a narrow
  margin. Do not colocate another model.

This tests the worker protocol directly. It does not establish serial parity
at 1M, stock-model accuracy, or full-length HTTP behavior. To reproduce
after building, passing `make check` and confirming the GPU is free, run

```bash
base=/data/development/llama-serving/glimmer-cuda
GLIMMER_EDIT="$base/edit-3dad515a57dd.f32" python3 -B glimmer/strata/check_wide.py --weights "$base/strata-1e3cad12"
```

## Build and stage

Run from the repository root on the serving host. Use CUDA 13.2, CMake,
rsync, OpenSSL development files, Git and a C++20 compiler. The adapter
uses Python 3.11 or later, aiohttp, Jinja2 and tokenizers 0.22.2 from the serving
image. The [build](build.sh) fetches Strata commit
`163bf75776e12d299bf431912d9e7c6986203733`, applies the pinned patches,
runs the upstream CPU checks and rejects incompatible ELF dependencies.

```bash
make glimmer
sh qwen4/strata/check_container_abi.sh glimmer/build/strata-serving/bin/glimmer-resident
make all && make check && make check-glimmer check-glimmer-http && make check-glimmer-four
bash glimmer/strata/stage.sh
```

The [manifest](weights.sha256) pins the target, assistant and tokenizer
from [revision 1e3cad12](https://huggingface.co/alesha-pro/Muse-Glimmer-1.5-30B-Uncensored-Strata/tree/1e3cad120af5eb8b54b021ffd9ad09233bb64f55).
Put those files under `/data/development/model-cache/glimmer/strata-1e3cad12`.
The [stage script](stage.sh) hardlinks immutable shards on the same
filesystem and copies the smaller files. Replace cached shards atomically
to avoid mutating the live inodes. It verifies the initial import, checks
the release checksums and publishes versioned directories by rename.
Keep `edit-3dad515a57dd.f32` beside those directories for the edited profile.
No GGUF files are needed.

Point both llama-swap entries at the printed release directory under
`/opt/glimmer-cuda` in the serving container. Use the canonical model
name without the CLIProxy prefix. Set `GLIMMER_EDIT` only for the
uncensored entry. To roll back, revert the llama-swap configuration
through GitOps and retain the staged files until the old pod exits.

## Verification

With other models unloaded and the GPU free, start one adapter at a
time in the serving container and run the check from the same network
namespace. Replace the release path if a new build prints a new hash.

```bash
release=/opt/glimmer-cuda/strata-${RELEASE_DIGEST:?set the staged digest}
/opt/sglang/bin/python3 -IBu "$release/serve.py" --port 5902 --model muse-glimmer-1.5-30b
# In a second shell
python3 -B glimmer/strata/check_serving.py http://127.0.0.1:5902 muse-glimmer-1.5-30b
```

The [serving check](check_serving.py) compares eight concurrent chat streams
against isolated answers, checks UTF-8 and raw token accounting, cancels an
active stream and checks lane reuse. It checks a 65,537-token prompt, short-lane recovery, native UTF-8 stops, verifies that
sampling and oversized prompts fail before generation, and replays a short
request after the errors. Run `make check-glimmer-http` with aiohttp
installed for deterministic HTTP tests using synthetic worker responses.

On 2026-12-19 the [original release](../results/strata/serving.json) passed
the inference checks in the llama-swap container for each alias. That run
predates the passive metrics check. On the 24 GiB
RTX 3090 at 300 W, two warm, isolated 256-token raw `merge_sorted` runs
measured 446 and 430 decode tok/s for stock and 330 and 339 for the edit.
Those server timings exclude the first token and proxy overhead. The
prompt has only 18 tokens and is unusually predictable. Initial loads
took 20.74 and 17.42 seconds respectively.

A separate eight-stream replay used the seven [fixed prompts](inputs.py)
alongside the [40,960-token ledger](../STRATA.md#context-and-replay-checks)
on each profile. All 3,584 greedy IDs matched the saved serial Strata
outputs. The ledger matched the earlier wide graph runs for all 93 stock
and 104 edited tokens. The ledger reference was itself speculative.
