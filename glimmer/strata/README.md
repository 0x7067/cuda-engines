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

Both endpoints support native sampled DFlash-2 verification. A positive
temperature enables [sampling](sampling.cuh) with `top_p` (default 1),
`min_p` (0), `top_k` (0) and signed 64-bit `seed` (0). Each sampling lane
lazily allocates 16 × 202,048 FP32 logits and keeps device parameters at a
stable address so requests can reuse sampled decode graphs.

The last prompt row predicts the first token at the prompt length. Each
verification round samples all 16 target rows using the seed and absolute
output positions. The commit kernel accepts matching DFlash-2 proposals
and emits the target sample at the first mismatch. Sampled requests skip
suffix proposals. Zero or omitted temperature keeps the greedy graphs
and fused head hits.

* POST to `/v1/chat/completions` or `/v1/completions`.
  Reasoning effort defaults to low. Allow 16 verifier positions
  per request. Prompt plus output must fit 1,048,560 tokens.
  Omitted output limits use the smaller of 32,768 and the remaining space.
  Set an explicit output budget to generate longer responses.
  Chat prompts omit the server date so cached prefixes survive midnight.
  Include the date in a user message when the task needs it.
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
* Penalties, grammar-constrained JSON, longer contexts and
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

## Verifier throughput

The [fixed gate/up kernel](gate.patch) handles the single-card M16,
K=6656, N=19968 A8 verifier with BF16 SwiGLU output. It preloads both
sets of quantization parameters and activation sums for each K256 group
and stages two K128 tiles ahead. It preserves the integer dot products,
ordered FP32 additions and final rounding. Other shapes and explicit
tile choices still use upstream Strata dispatch. The specialized kernel
uses 72 registers per thread and 24 KiB shared memory per block with
zero spills.

The [CUDA event sweep](../results/strata/linear-tiles.txt) on a 300 W
RTX 3090 with the serving model idle measured 150.24 µs per gate/up
launch against 166.91 µs for the original 64-wide kernel in the same
binary. The 16- and 32-wide variants took 295.87 and 222.30 µs. The
[test](test_linear.cu) checks synthetic BF16 and FP32 outputs against
the previous build. Each median covers 12 rotated trials after one warmup,
with 16 launches per CUDA graph. Run `bash glimmer/strata/bench_linear.sh`
after building. Pass `--save FILE` on the original build and `--check FILE`
on the new build to compare both against the same reference bytes.

The resident scheduler can [propose repeated text](suffix.hpp) from the
current prompt and already accepted output. It compares all 16 suffix IDs
before proposing up to 15 more, including overlapping patterns. The
target verifies the proposals in the usual 16-row pass. The worker
updates DFlash history on every such pass and waits at least 16 more
tokens after a short acceptance before trying again. The index is
per lane and resets on each request. It takes 256 KiB plus four bytes
per reserved token on the host. Each lane retains at most one additional
[CUDA graph](suffix.patch) for this path. Use `--variants no-suffix` in
the decode benchmark to isolate the projection change.

### Resident decode comparison

On 2026-12-20 on denguinho-server, RTX 3090 at 300 W, CUDA 13.2, SM86,
one 65,536-position lane, greedy packed INT4 A8 target, FP32 reductions,
packed 4-bit global KV and BF16 sliding KV, 16-row verification. Before
is 6535c54 with DFlash-2. After adds both changes above. The
[edited](../results/strata/verifier-open.jsonl) and
[stock](../results/strata/verifier-stock.jsonl) trials used opposite
build orders. All 84 runs including warmups matched their serial
references for all 256 output tokens. The [loopback HTTP replay](../results/strata/verifier-http-open.json)
passed with eight concurrent clients, including wide-to-short recovery.

Each cell reports tokens/s across two timed runs following one warmup.
Overall divides 3,570 tokens by the sum of decode seconds, excluding the
first token of each run, model loading, prompt processing and HTTP.

| Prompt | Edited before | Edited after | Stock before | Stock after |
|---|---:|---:|---:|---:|
| code | 337.0 | 348.9 | 442.9 | 459.2 |
| prose | 104.4 | 107.1 | 125.7 | 130.6 |
| python | 131.1 | 133.7 | 120.6 | 124.9 |
| design | 105.9 | 107.9 | 108.2 | 111.9 |
| edit | 234.2 | 235.3 | 290.3 | 302.7 |
| copy | 623.8 | 803.9 | 631.7 | 826.3 |
| long | 185.1 | 185.8 | 233.1 | 239.5 |
| Overall | 171.2 | 175.8 | 188.9 | 197.4 |

The aggregate gains were 2.7% edited and 4.5% stock. Copy took 16
verification passes instead of 17 on both profiles, with most draft
work skipped. Edited long and edit each took one extra pass, leaving
throughput within 1% of the previous build. Other round counts stayed
the same. Small differences may reflect variation between runs.

Run once per build on an idle GPU after the checks below. Omit
`--edit "$edit"` for stock.

```bash
base=/data/development/llama-serving/glimmer-cuda
edit=$base/edit-3dad515a57dd.f32
python3 -Bu glimmer/strata/bench_decode.py --weights "$base/strata-1e3cad12" \
    --edit "$edit" --variants default --prompts code prose python design edit copy long --repeats 2
```

## Prefix reuse and edited projections

The [worker](prefix.patch) compares input token IDs with the last cacheable
prompt on lane zero in the short layout or lane one in the exclusive layout.
The adapter prefers lane zero whenever it is free. Other short lanes run
independently without caching. Prompts need at least 2,176 tokens. A worker
restart, layout switch, cancellation or an intervening small prompt on the
same lane discards the entry. A change of short attention bucket also
invalidates it. The cache is shared across callers on that worker. A
caller who can measure latency may infer whether a prefix was used recently.
Use separate workers for separate trust boundaries.

Global KV remains in place. The worker saves sliding KV after the final
128-row block before the 2,048-token draft window and again just before
the final block, including the draft ring at the latter cut. The first
cut supports growing conversations. The second requires matching draft
schedules. The worker always reruns the final block and generates every
output token anew. The short layout reserves 205.75 MiB for checkpoints.
The wide layout reuses idle prefill scratch. The [schedule proof](../../proofs/glimmer/StrataBounds.lean)
checks block alignment and draft decisions. [CPU tests](test_prefix.cpp)
cover changed IDs, growth and shrinkage.

Measurements on denguinho-server, RTX 3090 at 300 W, CUDA 13.2, SM86,
OpenUncensored packed INT4, A8, FP32 reduction, greedy DFlash-2 with 16
verifier slots, packed 4-bit global KV and BF16 sliding KV. The
[comparison](compare_wide.py) starts immediately before sending token IDs
to the resident worker and ends with the last response. It includes layout
changes and excludes loading, tokenization, queueing and HTTP. Output
budget was 512. The extension duplicates 128 filler tokens just before the
last 512 tokens. All three verification codes and all generated IDs matched
the corresponding uncached run. These are individual observations.

| Exclusive 1,048,576-position lane | Uncached | With reuse | Output IDs |
|---|---:|---:|---:|
| 65,537 tokens, first request | 53.266 s | 52.839 s | 91 |
| Same request again | 53.266 s | 0.516 s | 91 |
| Changed prompt, 65,665 tokens | 54.250 s | 2.752 s | 104 |
| Changed prompt repeated | 54.250 s | 0.651 s | 104 |

The [paired run](../results/strata/prefix-pair-open.jsonl) used one uncached
control per prompt on 58de4d3 and a candidate with prefix reuse and fused
projections, before the subsequent attention specialization and short cache.
The repeated and changed prompts reused 65,536 and 63,488 positions
respectively. An [earlier comparison](../results/strata/attention-pair-open.jsonl)
of 3df6f61 and 58de4d3 averaged 53.99 and 53.88 seconds across two runs
each. That difference is smaller than the variation between runs.

A [6535c54 replay](../results/strata/prefix-final-open.jsonl) matched the
uncached control's output hashes for both prompts and the short recovery
request. The four long requests took 53.162, 0.521, 2.751 and 0.656 seconds
in table order. First-token latency on the exact repeat was 40 ms.

The [short-lane pair](../results/strata/prefix-short-open.jsonl) compares
58de4d3 with 6535c54 on lane zero with 65,536 positions.

| Short lane | Uncached | With reuse | Output IDs |
|---|---:|---:|---:|
| 16,385 tokens, first request | 11.918 s | 11.831 s | 83 |
| Same request again | 11.918 s | 0.358 s | 83 |
| Changed prompt, 16,513 tokens | 12.141 s | 2.125 s | 91 |
| Changed prompt repeated | 12.141 s | 0.445 s | 91 |

The edited profile folds the BF16 residual update into each of the 104
projection writers, eliminating a temporary write/read and a kernel launch.
Both BF16 rounding steps remain. The [microbenchmark](test_residual.cu)
compares each writer against the two-kernel implementation with real edit
directions and synthetic inputs and gains. [CUDA event medians](../results/strata/writer-open.txt)
over 16 alternating graph trials after two warmups yielded 1.18× at one
row, 1.24× at 16 and 1.96× at 128. The fused writer uses 64 registers
with zero spills. These ratios apply only to the writers.

The [decode sweep](../results/strata/decode-sweep-open.jsonl) used the wide-cache
candidate with the diagnostic newline fixed, one short lane and four
pinned prompts (prose, Python, design and edit). One warmup per prompt
preceded two timed 256-token runs. Every run matched serial Strata.
Throughput divides 2,040 tokens by total time after each first token.
Defaults led at 127.52 tok/s. Disabling slab attention gave 125.88.
Forcing GQA group sizes of 2, 4 and 8 gave 126.42, 126.52 and 123.98.
The small differences do not justify hard-coding a group size.

A [stage profile](../results/strata/profile-design-open.txt) of the 6535c54
standalone graph runner with GLIMMER_PROFILE=1 on the 171-token design
prompt (64 output tokens, 22 rounds, same edited weights) averaged
17.73 ms per round in verify (74.2%), 3.04 ms in draft, 1.77 ms in the
heads, 1.36 ms in attention and 0.012 ms in commit. Stage labels come
from Strata's CUDA events. This breakdown applies to short decode.
Improving verification and increasing accepted tokens per round have the
most room to improve this case.

To reproduce on an idle GPU after the checks below, save a copy of the
reference worker before rebuilding. Repeating `--tokens` amortizes model
loading over several lengths.

```bash
base=/data/development/llama-serving/glimmer-cuda
weights=$base/strata-1e3cad12
edit=$base/edit-3dad515a57dd.f32
runner=glimmer/build/strata-serving/bin/glimmer-resident
bash glimmer/strata/bench_residual.sh "$edit"
GLIMMER_EDIT="$edit" python3 -Bu glimmer/strata/compare_wide.py --weights "$weights" \
    --tokens 16385 --tokens 65537 --extend --single-control "${REFERENCE:?saved reference worker}" "$runner"
python3 -Bu glimmer/strata/bench_decode.py --runner "$runner" --weights "$weights" \
    --edit "$edit" --variants default no-slab gqa4 gqa2 gqa8
```

## Wide prefill attention

[The wide kernel](wide.patch) expands a single global layer’s 4-bit keys and
values to BF16 once per 128 input rows. It computes attention in four
32-row passes, retaining the original split order, causal mask at the
boundary and FP32 merge rounding. The 96-row allocation holds 32 rows
of partials and 64 rows worth of KV storage. At 1,048,576 positions it
uses 1,560 MiB instead of 2,080 MiB. Strict FP32 retains the old kernel
and allocation. Short lanes, sliding attention and decode stay unchanged.

The current wide kernel specializes fully visible splits and uses three
shared-memory stages (25.5 KiB per block). The third stage leaves one
barrier between reading and reusing each tile, removing a second barrier
inside the loop. The [previous version](../results/strata/wide-attention.txt)
used two stages and a runtime mask check.

Synthetic CUDA events on denguinho-server, RTX 3090 at 300 W, CUDA 13.2,
SM86, 32 query heads and two packed KV heads, 1,024-key splits. Each
measurement covers one global attention layer for the final 128 rows of
the indicated bucket, including expansion, merge, gating and A8 conversion.
The GPU was dedicated to the test. The [full results](../results/strata/attention-pipeline.txt)
include off-boundary positions. Columns give capacity, prior tokens,
parity, reference ms, optimized ms and ratio. Each time is the median of
eight alternating trials after one warmup. These are kernel timings.
They exclude KV preparation, other layers, sampling and model loading.

| Positions | Reference ms | Optimized ms | Speedup |
|---:|---:|---:|---:|
| 65,536 | 3.5937 | 2.9398 | 1.22× |
| 131,072 | 7.3845 | 5.7641 | 1.28× |
| 262,144 | 14.9984 | 11.2548 | 1.33× |
| 524,288 | 30.6984 | 22.6278 | 1.36× |
| 1,048,576 | 60.5923 | 45.9172 | 1.32× |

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

## Profile startup

The [resident loader](load_pair.hpp) overlaps assistant validation with
the four target shards. Both weight sets must pass all original checks
before CUDA initialization. An exception in either constructor aborts
startup. The process only reads pinned files and keeps the same mappings.

On denguinho-server the [CPU test](../results/strata/load-pair.txt)
averaged 11.86 seconds sequentially and 9.08 seconds concurrently
(two runs each, serial then parallel then parallel then serial, weights
already in the OS file cache). This excludes GPU upload, packing, proxy
routing and inference. After `make glimmer`, run
`bash glimmer/strata/bench_load.sh /data/development/llama-serving/glimmer-cuda/strata-1e3cad12`
to compare the two paths without acquiring the GPU.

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

## Live rollout on 2026-12-20

Home Flux revision `ddce82e` deployed `strata-27b7fa1abc3ca0a6` from
cuda-engines `38a459a` on denguinho-server. Both aliases used Strata.
Through llama-swap, first and warm arithmetic requests took 29.52 s
and 269 ms for stock and 15.97 s and 249 ms for OpenUncensored.
On the preceding release they took 26.09 s and 269 ms, then 17.89 s
and 248 ms respectively. A faster CPU check alone does not establish a
cold-start improvement. Both aliases returned HTTP 400 for sampling
and stayed on Strata.

The [live replay](../results/strata/proxy-27b7fa1abc3ca0a6.jsonl)
sent the same ledger token arrays as the prefix test through the
pod's llama-swap completions endpoint on the loaded edited model.
The first request took 51.99 s, the repeat 0.527 s, and the changed
prompt 2.735 s. All three recovered the codes and matched the response
text hashes of the preceding release. A subsequent chat request selected
the declared weather function with the requested city. The tool was
not executed. These measurements exclude external network and CLIProxy.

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
negative temperatures and oversized prompts fail before generation, and replays a short
request after the errors. Run `make check-glimmer-http` with aiohttp
installed for deterministic HTTP tests using synthetic worker responses.

On 2026-12-20 the [edited build on loopback](../results/strata/prefix-http-open.json)
passed the HTTP check with eight active slots on denguinho-server. The
[stock worker](../results/strata/prefix-stock.jsonl) matched 256 serial IDs
on each of seven prompts, both warmup and replay, including a prefix hit
at 13,440 of 13,468 tokens. These checks ran outside the production proxy.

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
