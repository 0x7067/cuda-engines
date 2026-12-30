# Can three NemoChonk sessions deliver 500 generated tokens/s?

29 December 2026 · one RTX 3090 24 GiB at 300 W · PCIe 3.0 x16 · i9-10850K · 61 GiB RAM · CUDA 13.2

The target is one **committed output token every 2.00 ms** across three
independent clients. Reasoning counts. Prompt tokens, rejected drafts and
replayed outputs do not. GSQ-RCO IQ2_XXS, DMTP5, BF16 KV, 262,144-token
capacity and 256 permanent prefill rows. The tests
below use short prompts. See the [serving measurements](README.md#256k-and-three-active-requests)
for the separate 260,259-token retrieval test and the three-client HTTP
run at 208.17 tok/s.

## Three clients on the full model

The [packed scheduler](packed-serve.inc) takes up to three tagged
requests. It runs prefill separately and shares decode projections,
expert computation and the vocabulary head. It admits a waiting client
into a vacant slot between rounds. Each client keeps its own recurrent
state, KV cache, draft history and sampling RNG.

On SM86 (RTX 3090), the packed path combines:
- Coalesced `cp.async.cg` SM86 INT8 Tensor Core trunk GEMM (`k_trunk_tc_sk`,
  `k_trunk_tc_w4`, `k_gdp_in_r4_tc`, `gdp_db_strided` in [trunk-tc.cuh](trunk-tc.cuh))
  and SM86 BF16 Tensor Core linear + fused latent RMSNorm-up (`k_bf16_tc`,
  `k_rmsnorm_up_fused_tc`), all with fixed `(N, K)` schedules so every row in
  `M = 1..16` is bit-identical to serial `M = 1`.
- A single unified 40-layer CUDA graph per layout (capturing all 8 DSA layers
  via device-resident `NcPackedDsa`), batched multi-slot GDP verification and
  commit, asynchronous expert-plan promotion (`begin_plans`/`complete_plans`
  on `stc` overlapped with `lm_head` + `argmax`), and overlapped GDP state
  commit on `st3` hidden behind batched drafting.
- Batched `N = 1..3` DMTP5 drafting with a shared-base 2-bit proxy head
  (scanning the 32,768 immutable base rows once across active clients plus
  512 private context rows per client, `top_k = 6` for packed serving,
  graph-captured KV catch-up), lossless `SuffixDrafter` gating, lagging-slot
  row prioritization inside the `<= 8`-row (`NT = 1`) Tensor Core sweet spot,
  and branchless `cnt == 2` / `cnt == 3` deduplicated IQ routed-expert fast paths.

Run the comparison on the model host after the build and preflight.

```sh
scripts/with-gpu nemochonk/bench-strata.sh gsq --packed
```

The original scheduler and the packed scheduler use the same resident
model with 11,455 hot expert slots. The packed configuration reserves
256 MiB for private state and graph instances. A batch contains up to
eight rows total for widths 1–3 (`HIST_SLOTS = 12` for explicit width 4+).
Width here means the maximum number of rows per client, including the
current token.

### Current RTX 3090 results (SM86 TC trunk + unified graph + batched DMTP5)

All measurements below ran on one RTX 3090 24 GiB (BF16 KV, `--ctx 262144`,
`--tmax 256`, prefix cache disabled, mixed greedy code + temperature-1
seed-4242 prose + greedy edit, 256 output tokens per client = 768 tokens per
round). Every token matched its isolated non-speculative serial reference.

| Three native requests (256 tok × 3) | Rounds | End to end, tok/s | All three streaming, tok/s | Parity |
|---|---:|---:|---:|---|
| A · time-sliced speculation (`width=0`, ABBA/BAAB vs `width=1`) | 4 | 181.16 | 187.73 | EXACT |
| B · packed, 1 row/client (`width=1`, ABBA/BAAB vs `width=0`) | 4 | **293.99** | **321.04** | EXACT |
| Packed, up to 2 rows/client (`width=2`, `--packed` suite) | 1 | **328.28** | **369.11** | EXACT |
| Packed, up to 3 rows/client (`width=3`, `--packed` suite) | 1 | **334.52** | **368.77** | EXACT |
| Balanced ABBA/BAAB `width=0` vs `width=2` (one resident model) | 4 / 4 | 179.32 → **325.31** (+81.4%) | 186.30 → **364.22** | EXACT |
| Balanced ABBA/BAAB `width=0` vs `width=3` (one resident model) | 4 / 4 | 182.85 → **327.23** (+79.0%) | 190.83 → **362.08** | EXACT |

At `width=3`, three-client rounds averaged 5.60 committed tokens per 15.10 ms
step (`draft = 1.12 ms`, `fwd_g = 13.24 ms`, `logits = 0.56 ms`), reaching
**334.52 tok/s aggregate** (**368.77 tok/s** with all three streaming — **73.8%**
of the 500 tok/s target, and **+84.7%** over the current time-sliced baseline /
**+28.0%** over the previous 255.73 tok/s packed width-1 baseline). All
cancellation tests (`2` and `3` streams) and the hold + live slot refill test
passed `EXACT`. All new and modified hot kernels compile with **0 bytes of
register spills** on SM86 and pass `qwen4/strata/check_container_abi.sh`.

### Prior packed baseline (before SM86 TC trunk and batched DMTP5)

| Three native requests | Rounds | End to end, tok/s | All three streaming, tok/s |
|---|---:|---:|---:|
| A · time-sliced speculation | 4 | 178.95 | 186.07 |
| B · packed, one row per client | 4 | **255.73** | **276.13** |
| Packed, up to two rows | 1 | 242.00 | 260.72 |
| Packed, up to three rows | 1 | 220.58 | 236.65 |

In that earlier baseline, packing one row per client improved throughput by
42.9% (17.167 s vs 12.013 s for 3,072 tokens), while speculative widths 2
and 3 were slower than width 1 because trunk GEMVs were SIMT, DSA layers broke
CUDA graph capture, and drafting ran sequentially per client.

### Lean proof and full logit check

[NemoPacked.lean](../proofs/NemoPacked.lean) proves:
- Width-one state and score equivalence for distinct slots, recurrence count,
  break-even condition, and cached argmax sampling equivalence.
- Bijectivity of coalesced 16-row R4 and Q8_0 warp-staging layouts,
  fixed-schedule row-invariance across `M = 1..16`, device-resident packed DSA
  equivalence, fused RMSNorm + BF16 TC row equivalence, async expert-plan and
  async GDP-commit overlap exactness and latency bounds, and lossless
  speculative verification (`verify_drafts_exact`).
- Verified throughput lower bounds via `Rates.aggregate` on balanced ABBA/BAAB
  runs (768 tokens/round, 0.01 tok/s rounding):
  - Prior baseline `width=1` vs `width=0`: **>42.8%** (`three_stream_speedup`) and **>48.0%** (`repeat_speedup`).
  - Current SM86 TC + unified graph `width=1` vs `width=0` (178.58, 181.55, 182.16, 182.42 vs 294.92, 294.59, 293.35, 293.10): **>62.1%** (`tc_width1_speedup`).
  - Current `width=2` vs `width=0` (175.94, 181.01, 180.71, 179.70 vs 323.26, 327.76, 325.66, 324.60): **>81.2%** (`tc_width2_speedup`).
  - Current `width=3` vs `width=0` (182.82, 182.92, 182.36, 183.29 vs 326.09, 327.63, 327.49, 327.71): **>78.8%** (`tc_width3_speedup`).

Lean bounds apply to those reported observations and do not verify GPU clocks
or prove compiled CUDA implements the model.

We checked the CUDA implementation separately on the RTX 3090 after all
changes. Each of three serial references generated 256 tokens (greedy code,
prose at temperature 1 with seed 4242, greedy edit). Each packed width from
one to three reproduced all 768 tokens. At every emitted position, including
the first after prefill, all 262,144 FP32 logits were finite and bitwise
identical to the serial reference (`[ncx] LOGITS EXACT rows=768,768,768 vocab=262144`):
**603,979,776 exact comparisons** across 2,304 vectors. Rejected draft
suffixes are excluded. The audit stores the references in host RAM and runs
outside the timings.

```sh
# Use Lean 4.19.0 on PATH or set LEAN to its absolute executable path.
make check-nemochonk-proofs  # Only the batching proof and its dependency
make check-proofs            # Full axiom audit and historical replays
scripts/with-gpu nemochonk/bench-strata.sh gsq --logits
```

### HTTP streaming

```sh
scripts/with-gpu env NCX_PACKED=3 python3 -B nemochonk/bench.py gsq ncx --http --stream --out nemochonk/build/packed/http-w3
```

| Three greedy HTTP code streams | Tokens | Elapsed | Aggregate tok/s | 2-stream tok/s | Solo tok/s | Parity |
|---|---:|---:|---:|---:|---:|---|
| Time-sliced (`NCX_PACKED=0`, prior SIMT trunk) | 2,007 | 9.641 s | 208.17 | 200.26 | — | EXACT vs solo |
| Packed `NCX_PACKED=1` (prior SIMT trunk) | 2,007 | 8.693 s | 230.88 | 221.90 | — | EXACT vs solo |
| Packed `NCX_PACKED=2` (current SM86 TC + batched DMTP5) | 1,638 | 4.434 s | **369.39** | 296.41 | 203.6–221.0 | EXACT vs solo |
| Packed `NCX_PACKED=3` (current SM86 TC + batched DMTP5) | 1,638 | 4.341 s | **377.31** | **306.17** | 203.5–223.5 | EXACT vs solo |

At `NCX_PACKED=3`, all three clients streamed concurrently at 127.9–140.8 tok/s
each (`merge_intervals`: 611 tok in 4.341 s; `combine_ranges`: 501 tok in
3.916 s; `coalesce_intervals`: 526 tok in 4.025 s), matching their isolated
solo runs in answer, reasoning digest, and token count (`HTTP overlap
sessions=3 EXACT`). Note that switching the trunk GEMV from SIMT to INT8/BF16
Tensor Cores changes FP32 rounding order by ~3e-4 relative vs the prior SIMT
binary, which changed the reasoning length of `coalesce_intervals` (526 vs 970
tokens) while remaining 100% bit-exact between solo and 2-/3-client runs and
across all 603,979,776 FP32 logits in `--logits`.

## Single-window deduplication before cross-request batching

This earlier comparison used 11,616 hot expert slots.

Enabling IQ expert deduplication within each speculative window improved
aggregate throughput by **1.45%**. Both variants used
the original [time-slicing scheduler](slots.hpp).
Even the faster configuration would need another **2.82×** to reach 500.
This trial kept the defaults unchanged. The later [Stage 5 comparison](README.md#stage-5-verification-on-the-rtx-3090)
led to enabling both IQ projections' deduplication for staged verification.

| Native generation, three clients | Output tokens | Elapsed | End to end, tok/s | All three streaming, tok/s |
|---|---:|---:|---:|---:|
| A · original default | 6,144 | 35.139 s | 174.85 | 178.46 |
| B · deduplicate within each window | 6,144 | 34.638 s | 177.38 | 181.09 |

Both paths used one resident model with separate CUDA graph caches and
prefix reuse disabled. Each round submitted code and edit prompts with
greedy decoding and a prose prompt at temperature 1 with seed 4242.
After warming both paths with 128 tokens per client, I ran ABBA then
BAAB at 512 tokens per client. **All 12,288 measured tokens matched
isolated serial generation** in their respective streams.

End-to-end timing starts at submission and includes prefill until the
last client finishes. The streaming column counts tokens received after
all three clients have emitted a token through the first client's final
token. Each rate divides the total count by the sum of the corresponding
intervals. The separate HTTP run used three similar greedy code prompts.

## What can be shared?

I captured the router IDs, weights, latent inputs and reference BF16
outputs at all 28 routed layers for the code, prose and edit prompts from
the native suite. I used greedy `spec2`, no prediction or lookup,
128 output tokens per prompt. All three matched plain decoding. I paired
the first 32 verification cycles from each trace by ordinal position.
Each round therefore contains one verification window from each of the
three independent prompts. The traces had 265 input rows and 228 committed
tokens over 32 rounds. Thirteen rounds exceeded eight rows.

For replay, all selected expert weights fit in 12.57 GiB of the existing
pool. I timed only expert preparation, computation and combination with
CUDA events. Each variant had four timed passes in the order ABC, CBA,
CAB, BAC, each after an untimed pass checked against the captured outputs.
The streams shared no recurrent or attention state. This experiment omits
the rest of generation, all PCIe weight transfers and batching overhead.
These are **component timings**. They cannot be reported as serving rates.

| Routed experts, ms per three-client round | One row per client | Actual speculative windows |
|---|---:|---:|
| A · separate calls at each layer | 4.779 | 11.040 |
| B · grouped rows, decode summation | **3.937** | 10.144 |
| C · groups of up to eight rows with expert deduplication | 3.961 | **8.961** |
| Whole-engine budget at 500 tok/s | 6.000 | 14.250 |
| Budget left for all work that cannot overlap the fastest variant | 2.063 | 5.289 |

For the one-row test I retained the first row of each captured window
and budgeted one committed token per client. It measures a possible plain
decode shape. The speculative test uses actual acceptance, including the
cost of rejected rows. The 14.250 ms budget comes from 228 / 32 × 2.00 ms.
The current engine overlaps some mixer and expert work. Adding their
individual times would double count that overlap.

The 74,200 token–expert pairs in the speculative trace reduce to 55,185
unique expert selections when counted within each client's layer and
window, then 47,054 across clients. This last count assumes unrestricted
grouping. Variant C may split an expert across two groups. Together,
packing and deduplication reduced expert time by 18.8% versus A. In the
one-row comparison deduplication added no measurable benefit over B.
The direct comparison between B and C also changes group width.

## Correctness boundary

In the initial grouped replay, the normal launcher produced 81 differing
BF16 elements in the wide groups and zero differences at widths up to
eight. In [NCX's expert combiner](https://github.com/Niko1221/Strata/blob/464a7bde8c67caf98a65a971fa8bc9856720941c/engine/src/nemochonk/ncx/ncx_kernels.cu)
the prefill path above eight rows sums in FP64. Decode uses FP32.
I kept the grouped expert multiplication and split only the final
reduction into chunks of at most eight rows in B. A, B and C then
matched every captured BF16 output. The width mismatch occurred in a
research probe. The production server does not concatenate independent
verification windows.

## How the scheduler isolates state

The [attention path](packed-rows.inc) appends keys and values to a
private cache at the stream's committed position. No indexer is needed
within 2,048 tokens. Each slot occupies its own attention region. The
CUDA graphs cover position-independent segments, with separate layouts
for each tuple of row counts. Only the 12 most recently used packed
layouts are retained.

For one row per active stream, a second grid dimension dispatches
the existing fused GDP body over private states. Each block owns one
head for one client. This removes a second pass over recurrent state.
For speculative windows, [read-only GDP verification](packed-gdp.inc)
runs separately for each sequence after a shared input projection.
Each slot commits only its own accepted rows. Sampling stops at the
first disagreement with a draft or at EOS. Uncommitted attention rows
are overwritten before use. The [DMTP5 buffers](draft-slot.inc)
include a private ring, anchors, graphs and mutable proxy vocabulary.
Draft chains run sequentially on the engine stream.

[SGLang's hybrid memory pools](https://docs.sglang.io/docs/advanced_features/hybrid_model_memory)
and [vLLM's convolution state indices and per-sequence acceptance counts](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/mamba/ops/causal_conv1d.py)
illustrate related approaches to sequence isolation.

## Public comparisons

The [chonk.cpp benchmark](https://github.com/V3sr/chonk.cpp/blob/main/docs/benchmarks/serving.md)
reports 431.8 tok/s on a 3090 at 32 simultaneous requests, Q8_0-MXFP4,
16K context and numbered copies of one programming task. The timed
interval includes prefill. [Strata 0.2.36](https://www.stratat.com/en/releases/v0.2.36)
reports 146.6 tok/s DMTP5 writing on a 3090 with its 128K Compact pack.
Neither establishes three-session performance for GSQ-RCO IQ2_XXS.
