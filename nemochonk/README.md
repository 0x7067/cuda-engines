# NemoChonk Nano on one RTX 3090

The text server uses [llama.cpp at e922afc](https://github.com/ggml-org/llama.cpp/tree/e922afc6eaafefa3aafe1ef5a806643171b46841)
with local CUDA changes. The second build uses [Strata NCX at 464a7bd](https://github.com/Niko1221/Strata/tree/464a7bde8c67caf98a65a971fa8bc9856720941c/engine/src/nemochonk)
for GSQ-RCO and the native Compact pack with DMTP5. Both builds are
optional. Neither changes the running llama-swap configuration.

Start with **GSQ-RCO on NCX** for speed. It keeps more experts on
the GPU than Compact does. Use Compact to try a higher-precision
pack, or the patched GGUF server for a standalone executable without
a Python frontend. The run commands are [below](#build-and-serve).

## Choose a pack

| Profile | Download | What changes |
|---|---:|---|
| [unsloth](https://unsloth.ai/docs/models/mistral-5-nemochonk) | 26.76 GB | UD-IQ2_XXS, 432 MiB input embedding on the host, blocks 15 and 17 mapped |
| [gsq](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF) | 28.14 GB | GSQ-RCO IQ2_XXS, 1,536 MiB BF16 input embedding on the host, blocks 3, 4 and 5 mapped in the GGUF server |
| [atomic](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF) | 23.51 GB | Experimental refusal-direction edit and IQ1_S compression. All expert banks fit in VRAM |
| [compact](https://huggingface.co/strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata) | 38.15 GB | Strata, 2.92 bits per routed weight, dynamic expert cache |
| [dmtp](https://huggingface.co/strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata) | 1.08 GB | Strata DMTP5 draft for NCX |
| tekken | 34 MB | Tokenizer for the Strata HTTP frontend |

File sizes use decimal GB. The input embedding is a lookup and the model has
a separate output projection. The GGUF server keeps all attention, recurrent,
routing, shared expert and output projections on the GPU. Changing a pack
can change quality as well as speed. Unsloth reports 81.84% top-1 agreement
for its smallest quantization against its lossless reference. AtomicChat
reports failures even on short questions. Each publisher uses different
tests. The token comparisons below test execution within a pack.

Other options have different tradeoffs. Strata reports 98.25% top-1
agreement for Ultra and 94.58% for Compact on its 5,760-token evaluation.
Ultra and Unsloth's larger quants leave less host RAM free for the
expert cache. [BNENGL's 24 GB variant](https://huggingface.co/BNENGL/NemoChonk-Nano-95B-A7B-24GB-GGUF)
prunes experts to fit on the card. The four tested packs retain the
full router width. The larger and pruned alternatives were not tested.

## RTX 3090 results

Tested on 28–30 December 2026 on denguinho-server, one 24 GiB RTX 3090 at 300 W, PCIe 3.0 x16,
Core i9-10850K, 61 GiB usable RAM and CUDA 13.2. The tests cover text
with one request at a time unless marked as overlapping. They do not
establish a quality ranking.

### 30 December NCX measurements

These tests used GSQ-RCO IQ2_XXS, elastic BF16 KV, 262,144 context,
GPU-only experts, 11,611 hot slots and 128 scratch slots. The native server
ran without prefix reuse or packed scheduling. Each comparison alternated
the two paths in ABBA and BAAB order on one resident model.

**Contended prefill.** A 32,768-token prompt and a short prompt generated
8 and 32 greedy tokens respectively. All eight runs produced identical
IDs for both clients. The scheduler already yielded after 16,384 rows.
Sizing the workspace for that round kept more expert weights resident.

| Median of four runs per path | Previous allocation | Round-sized allocation |
|---|---:|---:|
| Expert bytes restored at first yield | 2,600,681,472 | 1,869,127,680 |
| Completed reload at first yield | 247 ms | 153 ms |
| Short client first token | 4.583 s | 4.446 s |
| Both requests complete | 9.298 s | 9.150 s |

The timing build drained the copy stream after the reload on both paths.
Normal serving only queues the dependency. Host compilation overlapped
some rounds, so the byte counts are more reliable than the time difference.

**Long retrieval.** With DMTP5 enabled, the native server returned both
labels in order from a 260,259-token prompt. It yielded at 16,384 rows
to one short request, then resumed with 32,768-row rounds. The short
request received its first token at 4.67 s and matched all 64 serial
greedy IDs. Both finished in 81.15 s. This was a single validation run
with a different client mix from the HTTP retrieval with two concurrent
code streams below.

**Kernel measurements.** Fully unrolling the four W1 row pairs kept all
six codecs at 40 registers per thread with zero spills. Summing synthetic
graph replay times weighted by the GGUF layer counts gave 716 → 688 µs
for one row and 2,547 → 2,488 µs for four rows. Explicit lookahead was
slower and spilled for IQ1_M and IQ3_XXS.

Combining the draft K/V projections and the residual addition with RMSNorm
saved 5.9–6.7 µs per non-reused draft graph in matched replays. The
anchor-reuse graph was flat. The first comparison with draft fusion alone
showed no clear end-to-end gain.

**Full-model decode.** The timing build used separate CUDA graph handles
for the original and combined W1 and draft paths. Four prompts generated
128 tokens four times per path and mode. All 96 outputs matched serial
token IDs, including temperature 1 with seed 4242. The kernel improvements
did not translate into higher end-to-end throughput.

| Mode | Original tok/s | Combined tok/s |
|---|---:|---:|
| Serial greedy | 144.99 | 144.73 |
| DMTP5 greedy | 222.22 | 222.03 |
| DMTP5 temperature 1 | 205.05 | 205.02 |

### Stage 5 verification on the RTX 3090

Single-session speculative verification now shares decoded IQ weights
when multiple rows select the same expert. The staged SM86 path uses the
existing W1 and W2 kernels from packed verification. The R4 GDP grid
also computes decay and beta in its first 24 blocks, saving one launch
per GDP layer while preserving the BF16 projection's reduction order.

In a new balanced comparison with the same settings as above, each
variant generated 2,048 tokens per mode. The baseline includes the
Stage 4 W1 and draft changes. All 96 outputs matched serial token IDs.

| Mode | Baseline tok/s | Stage 5 tok/s | Change |
|---|---:|---:|---:|
| Serial greedy | 144.45 | 148.90 | +3.1% |
| DMTP5 greedy | 223.20 | 234.07 | +4.9% |
| DMTP5 temperature 1, seed 4242 | 206.59 | 218.94 | +6.0% |

Median greedy verification times include the target forward pass,
logits and token selection. The adaptive policy chose different windows
on each path, so the per-width samples are descriptive.

| Rows | Baseline ms | Stage 5 ms | Windows per path |
|---:|---:|---:|---:|
| 2 | 8.38 | 7.96 | 237 / 211 |
| 3 | 9.52 | 8.95 | 257 / 271 |
| 4 | 10.70 | 9.88 | 152 / 216 |
| 5 | 12.00 | 10.74 | 68 / 46 |

In separate greedy trials, sharing both IQ projections improved
throughput by 5.4% and the GDP change alone improved it by 2.1%.
These gains did not add linearly. Sharing only W1 fell 1.0% and
coalescing BF16 activation loads fell 0.1%, so both trials were omitted.
Some host compilation overlapped the comparisons.

An instrumented run isolated IQ sharing with the original GDP grid.
CUDA events measured elapsed time across the 28 routed layers with
graphs and overlap enabled. At four rows, median W1 time including input
preparation and grouping went from 2.48 to 2.33 ms. W2 went from 2.47 to
2.16 ms. With sharing enabled the mixer branch totaled 7.78 ms at the
median and the routed branch 7.20 ms. The two branches overlap, so
their times cannot be added to predict throughput.

The production binary measured 149.23 tok/s serial greedy, 233.69 tok/s
DMTP5 greedy and 215.13 tok/s DMTP5 sampled in a separate run. All
64 generations matched by prompt and sampling mode. Two- and three-client
checks passed with and without cancellation. Packed verification matched
all 262,144 logits for 768 rows at each of widths 1, 2 and 3.

To repeat the production checks on the 3090 after building NCX, run
`scripts/with-gpu bash nemochonk/bench-strata.sh gsq --paired` and then
`scripts/with-gpu bash nemochonk/bench-strata.sh gsq --logits`.

### Stage 6 GDP verification on the RTX 3090

The GDP verifier now assigns one warp to each of the three keys and one
to the query. Each block computes 24 of the 192 value channels, exactly
the channels its eight output rows use. The R4 input projection for up to
eight rows shares activation scales with warp shuffles. BF16 rounding,
reduction order and committed state updates are unchanged.

The matched test used the Stage 5 settings above, CUDA 13.2, a 300 W
limit and one resident model. All 22.54 GiB of expert backing memory
were pinned. Check for `GPU expert staging enabled` in the startup log.
An earlier screening run had 0.36 GiB of pageable experts and used a
different execution path. Its rates are excluded from this comparison.

| Decode mode | Tokens per path | Stage 5 tok/s | Stage 6 tok/s | Change |
|---|---:|---:|---:|---:|
| Serial greedy | 2,048 | 148.31 | 148.66 | +0.23% |
| DMTP5 greedy | 4,096 | 238.54 | 242.47 | +1.65% |
| DMTP5 temperature 1, seed 4242 | 4,096 | 215.63 | 217.20 | +0.73% |

All 160 generations matched the serial reference. Both speculative modes
ran twice in opposite order around the serial comparison. Greedy gains
were 2.59% and 0.72%. A slow baseline request affected the first pass.
Using the median of the four timings per prompt and path in each pass
gave **0.83%** greedy and **0.62%** sampled. Median greedy four-row
verification fell from 9.821 to 9.782 ms across 291 and 290 windows.
The adaptive policy can choose different windows on the same prompt.

The separate production `--paired` run measured **150.05 tok/s** serial
greedy, **235.16 tok/s** DMTP5 greedy and **214.99 tok/s** DMTP5 sampled.
All eight prompt and sampling hashes matched the Stage 5 binary. These
standalone runs do not establish a sampled speedup.
Two- and three-client runs passed with and without cancellation.
The separate packed `--logits` check used 11,455 hot slots and compared
all 262,144 FP32 scores for each of 768 rows at widths 1, 2 and 3.
Every score matched serial execution.

CUDA 13.2 compiled the single-window verifier at 72 registers per thread
and 2,176 bytes of shared memory per block, compared with 102 and 1,408.
The packed verifier went from 108 to 77 registers. The R4 input kernel
uses 94 registers through eight rows and 96 through sixteen. All four
kernels compiled without spills. Whole-kernel disassembly of the single
verifier counted 528 instruction slots including padding, down from 672,
and 21 global loads, down from 43. These are static counts.

### Stage 7 DMTP5 on the RTX 3090

Each draft step returns a token and confidence to the CPU. The CPU
chooses whether to continue and gathers the next embedding from host
memory. Capturing the uploads and writing the result directly into
pinned host memory saved 26 µs at the median for four-step drafts
with a reused anchor. In two balanced passes the change measured
−0.15% greedy and +0.03% sampled, so the transfer path stays unchanged.

For sampled requests with GPU expert staging, the draft loop now uses
the previous token's confidence bin to cap its estimate of the next
step's acceptance probability. It still probes unseen window sizes.
The target sampler, RNG and committed KV updates are unchanged.
Each executed draft step still synchronizes after copying back the result.

The matched measurements used GSQ-RCO IQ2_XXS, CUDA 13.2, a 300 W limit,
elastic BF16 KV, a 262,144-token context, 11,611 hot slots and 128 scratch
slots. All 22.54 GiB of expert backing memory were pinned. With packing
and prefix reuse off, each run alternated ABBA and BAAB on one resident
model for three passes over four prompts. Each path generated 6,144
tokens per run at temperature 1 with seed 4242. All 192 generations
matched serial token IDs.

| Run | Stage 6 tok/s | Stage 7 tok/s | Draft steps before → after |
|---|---:|---:|---:|
| Host compilation in progress | 215.50 | 216.40 | 6,785 → 5,747 |
| After compilation | 218.02 | 218.09 | 6,726 → 5,956 |

Combined, the policy avoided **1,808 of 13,511 draft waits (13.4%)**.
Draft time fell by 571 ms, but 229 extra verification cycles added
264 ms of verification time. Total decode went from 216.75 to 217.24
tok/s (+0.23%). Individual passes ranged from −1.77% to +1.44%.
The edit prompt gained 4.90%, code gained 0.49%, JSON lost 1.52% and
prose lost 2.20%. This demonstrates fewer host waits with no clear
overall throughput gain.

The separate production `--paired` run measured **150.04 tok/s** serial
greedy, **235.37 tok/s** DMTP5 greedy and **217.78 tok/s** DMTP5 sampled
over 2,048 tokens per path. All eight token hashes matched Stage 6.
Two- and three-client checks passed with and without cancellation.
With 11,455 hot slots, the packed check matched all 262,144 FP32 logits
on each of 768 rows at widths 1, 2 and 3.

**Rejected variants.** A specialized R4 rescorer scanned up to nine
candidates per lane, used two warp ballots to find the valid prefix and
computed softmax corrections in parallel with the original summation
order. The full proxy head took 87.95 → 72.06 µs in synthetic graph
replays. Token ID, row, logit and probability matched byte for byte
in 96 cases. CUDA 13.2 compiled the rescorer at 40 versus 128 registers
per thread and 13,952 versus 13,696 bytes of shared memory. Both had
zero spills. Static instruction slots fell from 17,832 to 2,032, including
paths that an R4 request never executes.

Over 4,096 greedy tokens per path the rescorer saved 137 ms of drafting,
but verification took 354 ms longer across 52 additional cycles. Both
passes slowed down, from 240.00 to 238.11 tok/s overall. Combining it
with the new stopping rule gave 214.52 → 219.18 tok/s sampled (+2.18%)
and 240.54 → 239.14 tok/s greedy (−0.58%). The production build keeps
the original rescorer and greedy policy.

### 256K and three active requests

GSQ-RCO on NCX defaults to **262,144 tokens per request**, including the
response. The elastic BF16 KV cache grows to 2.50 GiB by reclaiming GPU
expert slots. The same command handles one to three clients.

```sh
scripts/with-gpu nemochonk/run-strata.sh
```

The HTTP server shares one model across three active text requests and
queues additional clients. Each request has its own token stream, sampler
state and cancellation ID. NCX time-slices the GPU at verification
boundaries. Each verification window belongs to a single conversation.
A solo request runs uninterrupted.

Under contention each decode turn lasts at least 48 tokens, rising to
192 at 16K context and 384 at 128K to amortize state transfers. Once all
waiting clients have started, the largest paused prefill can also extend
the turn. A new client skips that extension. Prefill rounds cap at 16,384
tokens under contention. Regular chunks yield after at least 4,096 tokens
and 1.5 seconds.

Each suspended request has a private host snapshot separate from the
prefix cache. A private text slot only saves new committed KV rows on
subsequent switches, and restores the full prefix. It reuses the recurrent
checkpoint and pins it when possible. Budget up to 7.5 GiB for three
full-length host KV snapshots plus recurrent state and draft rings.
GPU mappings survive switches. We tested one near-limit prompt with two
shorter streams, leaving three simultaneous 256K prompts untested.

#### Opt-in short-context batching

Use this mode for independent requests that fit in 2,048 tokens each
including the maximum requested output. It disables prefix caching for
the process. The general-purpose launcher above keeps prefix reuse.

```sh
scripts/with-gpu env NCX_PACKED=3 nemochonk/run-strata.sh gsq
```

With the SM86 `cp.async` INT8/BF16 Tensor Core trunk, unified 40-layer CUDA
graph, batched DMTP5 with a shared-base 2-bit proxy head, overlapped GDP
commit, and `cnt == 2`/`3` routed-expert fast paths, packed serving on one
RTX 3090 (BF16 KV, 262,144-token capacity) delivers:
- **334.52 tok/s aggregate** (**368.77 tok/s** all three streaming) at `width=3`
  and **328.28 tok/s aggregate** (**369.11 tok/s** live) at `width=2` on the
  three mixed native streams (balanced ABBA/BAAB vs time-slicing: **327.23** vs
  182.85 tok/s = **+79.0%** at `width=3`; **325.31** vs 179.32 tok/s = **+81.4%**
  at `width=2`; **293.99** vs 181.16 tok/s = **+62.3%** at `width=1`), with all
  **603,979,776** FP32 logits bitwise identical to isolated serial runs.
- **377.31 tok/s** across three concurrent HTTP code streams at `NCX_PACKED=3`
  (**369.39 tok/s** at `NCX_PACKED=2`, **306.17 tok/s** for two streams,
  **203.5–223.5 tok/s** solo; up from 230.88 tok/s at prior `NCX_PACKED=1` and
  208.17 tok/s time-sliced), all matching their isolated solo runs.

Width 1 uses one row per client and skips speculative drafting; widths 2 and 3
add batched DMTP5 proposals (capped to the `<= 8`-row `NT = 1` Tensor Core
sweet spot for `width <= 3`, prioritizing lagging slots, with full DMTP5 depth
on solo/pair tails). The mode requires SM86, BF16 KV, the
GSQ text profile and GPU expert staging. Longer requests, predictions
and untagged requests use the existing scheduler after the active batch
drains. The private KV allocation cannot grow into sparse attention.
Per-request expert hit counters in this mode cover prefill only because
the decode pass shares expert loads across requests.

See the [three-client benchmark](THREE-SESSIONS.md#three-clients-on-the-full-model)
for the comparison with time-slicing and the
[Lean proof and full logit check](THREE-SESSIONS.md#lean-proof-and-full-logit-check).

#### Runtime Heretic 2.0 / abliteration (`NCX_EDIT`)

`strata-edit.patch` and `edit.cuh` add a graph-safe, row-invariant runtime
low-rank projection (`y' = y + (y A^T) B^T`, rank `<= 16`, 40 regs / 0 spills
on SM86) applied directly to NemoChonk's residual-writer outputs across all 40
blocks (72 active mixer + FFN writers) without duplicating or re-quantizing the
28.14 GB GSQ-RCO pack.

`nemochonk/heretic.py` implements [Heretic 2.0](https://github.com/Vinay-Umrethe/heretic)
(Arbitrary-Rank Ablation `ARA` L-BFGS + subspace-protected directional ablation
with Optuna TPE multi-objective search minimizing `KeywordRate` refusals on
`mlabonne/harmful_behaviors` `test[:100]` and first-token `KLDivergence` on
`mlabonne/harmless_alpaca` `test[:100]`) against one resident `ncx serve`
(`NCX_HERETIC_SERVE=1 NCX_PACKED=3`) using dual-mode taps (thinking-off
`[THINK][/THINK]` and thinking-on `reasoning_effort="low"` prompt boundaries).

Measured on RTX 3090 (GSQ-RCO IQ2_XXS, BF16 KV, `reasoning_effort="none"` with
`[THINK][/THINK]` prefill, greedy, official 100/100 Heretic test split):

| Edit | Method | Active writers | Rank | Refusals (`100`) | KL (`100`) |
|---|---|---:|---:|---:|---:|
| Baseline (`GSQ-RCO`) | — | 0 | 0 | `99/100` | `0.0000` |
| `OpenUncensored` control (`abliteration_edit.safetensors`) | Directional | 56 | 3 | `14/100` | `0.0928` |
| **Dual-tap Subspace winner (`6a9b9b6cac98`)** | **Heretic Optuna (`blks 14..32`, `protect_pcs=3`)** | **34** | **3** | **`11/100`** | **`0.0458`** |
| Dual-tap Subspace Trial 15 (`172e75797c3c`) | Heretic Optuna (`blks 14..30`, `protect_pcs=3`) | 31 | 3 | `11/100` | **`0.0376`** |
| Dual-tap `ARA` Trial 10 (`8d017f499292`) | Heretic 2.0 `ARA` (`blks 11..33`) | 42 | 8 | `11/100` | `0.0795` |
| Single-tap `ARA` Trial 3 (`41342e3cd552`) | Heretic 2.0 `ARA` (`blks 6..39`) | 60 | 8 | **`6/100`** | `0.1488` |

With `NCX_EDIT` set to the `6a9b9b6cac98` winner on the full 3-session packed
suite (`nemochonk/bench-strata.sh gsq --packed`), all widths (`0, 1, 2, 3`),
cancellations, and hold/refill checks remain bitwise **EXACT** vs isolated
serial runs at **321.01 tok/s aggregate / 358.94 tok/s live** (`width=3`) and
**308.24 aggregate / 362.19 live** (`width=2`).

```sh
scripts/with-gpu env NCX_PACKED=3 NCX_EDIT=/path/to/nemochonk-heretic-6a9b9b6cac98.edit nemochonk/run-strata.sh gsq
```

#### Three HTTP streams

Three simultaneous requests generated **2,007 tokens in 9.641 s**
(**208.17 tok/s aggregate**, 41.6% of the 500 tok/s target). This
includes prompt processing, switching, streaming and the tail after the
first two requests finished. The timer starts at submission and ends
when the last stream closes. The server counted 1,574 reasoning tokens
and 433 visible answer tokens. No prompt tokens were cached.

Each client requested the same interval-merging algorithm with a different
function name at temperature zero and low reasoning effort. All three
answers, reasoning digests and token counts matched isolated runs. The
per-client rates below use each client's own elapsed time. The paired
run of the first two functions averaged 200.26 tok/s.

| Function | Tokens | First token | First code | Complete | Client tok/s |
|---|---:|---:|---:|---:|---:|
| `merge_intervals` | 510 | 0.757 s | 5.986 s | 7.786 s | 65.50 |
| `combine_ranges` | 527 | 0.418 s | 5.736 s | 7.705 s | 68.40 |
| `coalesce_intervals` | 970 | 0.101 s | 9.098 s | 9.641 s | 100.62 |

With both code streams already generating `merge_intervals` and
`combine_ranges`, a third client submitted a 260,259-token prompt
with two labels separated by repetitive filler. The code streams
matched their solo outputs and finished 14.43 and 14.33 seconds after
the third client started. Retrieval returned both labels in order
in **87.18 seconds**, including 48 generated tokens.

The follow-up test reused 56 tokens and returned the correct result.
The four capped high-effort requests measured 175.65 tok/s over HTTP.
Those requests can exhaust their 256-token budget while reasoning.

#### Native generation

The native test loaded GSQ once with 11,616 hot expert slots, 128 scratch
slots and 22.54 GiB of pinned host weights. Prefix reuse was disabled.
It alternated serial and speculative runs in ABBA and BAAB order on each
of four prompts. Both methods generated 2,048 tokens per temperature.
Every token ID matched across all 64 runs and against the previous build.

| Sampling | Serial tok/s | DMTP5 tok/s | Accepted DMTP5 drafts |
|---|---:|---:|---:|
| Greedy | 158.53 | 207.21 | 1,010 / 1,310 |
| Temperature 1, seed 4242 | 157.69 | 189.56 | 920 / 1,374 |

A separate ABBA/BAAB comparison kept DMTP5 enabled for both paths and
switched GPU staging on and off within one loaded model. Moving expert
selection and miss staging onto the GPU improved greedy throughput from
203.34 to 208.48 tok/s (+2.5%) and sampled throughput from 184.77 to
191.50 tok/s (+3.6%). Outputs matched in all eight prompt and temperature
combinations. No runtime switch is needed in the shipped profile.

Three native requests generated 768 tokens in 4.393 seconds with 17
switches. Two were greedy and one used temperature 1. Aggregate throughput
rose from 165.41 tok/s with only the admission limit raised to **174.83
tok/s** with all optimizations (+5.7%). This comparison used separate
model loads. Cancelling the first client after 48 tokens left the other
two 256-token sequences identical to their isolated references.

| Request | First token | Wall time | Output tok/s |
|---|---:|---:|---:|
| Code | 0.077 s | 4.255 s | 60.16 |
| Prose | 0.367 s | 4.316 s | 59.31 |
| Edit | 0.706 s | 4.393 s | 58.28 |

#### Gap to 500 tok/s

The [three-session investigation](THREE-SESSIONS.md) measures how much
work the expert kernels can share across independent prompts and checks
where wider batches change the arithmetic.

In a separate 64-token-per-prompt greedy `spec2` run with lookup disabled,
all four outputs matched serial generation. The short run measured 152.4
tok/s serial and 226.2 tok/s speculative. NCX averaged 2.47 committed
tokens per cycle. Drafting took 0.90 ms per cycle and verification took
10.11 ms. At that acceptance rate, 500 tok/s would require **4.94 ms
for the whole cycle**. The measured verification cost alone exceeds
that budget.

| Verified rows | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|
| Time (ms) | 6.30 | 8.27 | 10.39 | 12.68 | 14.76 |
| Observations | 10 | 34 | 28 | 10 | 14 |

Even if every five-row window committed five tokens and drafting were
free, 14.76 ms per window would yield about 339 tok/s. This estimate
applies to the measured path. The three sessions take turns on that
path, so increasing the admission limit cannot multiply its throughput.

### Earlier two-client run

Two simultaneous low-effort, greedy HTTP requests asked for the same
interval algorithm under different function names. Both returned the same
text, reasoning digest and token count as their isolated runs. Together
they delivered **1,037 tokens in 5.255 s** (197.32 tok/s including
reasoning and prompt processing) on one 3090. Rates vary by workload.

| Stream | Tokens | Solo time | First token together | First visible code together | Total time together |
|---|---:|---:|---:|---:|---:|
| `merge_intervals` | 510 | 2.48 s | 0.43 s | 4.15 s | 5.25 s |
| `combine_ranges` | 527 | 2.57 s | 0.10 s | 3.89 s | 5.17 s |

In the mixed test the client submitted the 260,259-token retrieval
request after the code stream began. The long prompt used repetitive
filler. Both runs returned `VIOLET-5842, AMBER-7319` in order and
generated the same 510-token code answer. The reasoning digest, answer
and token count matched the isolated stream in each run.

| Elapsed time | Prior build | Parallel DSA and longer decode turns |
|---|---:|---:|
| First visible code | 33.82 s | 6.51 s |
| Code completion | 57.57 s | 11.77 s |
| Retrieval including 48 generated tokens | 138.30 s | 84.57 s |

These are single wall-clock measurements per build. The code timings
start with the stream and retrieval starts with the second request.
We did not test two simultaneous full 256K prompts.

The earlier 256K native test used one resident model per build, 11,616 hot
expert slots, no prefix reuse and the four prompts described below.
Within each build we alternated serial and DMTP5 in ABBA and BAAB order.
All eight prompt and temperature combinations matched on every token
across the two builds and both decoding paths.

| Sampling | Prior serial | Two-slot serial | Prior DMTP5 | Two-slot DMTP5 |
|---|---:|---:|---:|---:|
| Greedy | 148.96 | 145.15 | 202.70 | 195.64 |
| Temperature 1, seed 4242 | 147.86 | 145.36 | 183.50 | 181.07 |

Rates are in tokens per second. The prior build ran first. The individual
runs show lower short-prompt rates on the two-slot build. They do not isolate
a cause for that difference. A separate packed IQ2/IQ3 sign arithmetic
experiment measured 197.87 greedy and 181.84 sampled with exact outputs.
It showed no clear gain, so NCX keeps the original IQ arithmetic.

Two concurrent native requests, one greedy and one sampled, switched
11 times and generated 512 tokens at **158.61 tok/s** combined. Both
matched their isolated references. Cancelling one after 48 tokens left
the other's 256 tokens unchanged. These prompts differ from the streaming
code test.

An earlier balanced native comparison of the SM86 IQ and R4 trunk
kernels with preemptible slots improved 4,096-token prefill from 2,345
to 3,293 tok/s (+40.4%) and 32,768-token prefill from 2,601 to 3,786 tok/s
(+45.6%). These measurements predate the long-context DSA changes.

### Tuned GSQ-RCO on NCX at 64K

The earlier GSQ comparison used 65,536 context tokens, elastic BF16 KV and
GPU-only expert computation. We alternated serial (A) and speculative (B)
generation in ABBA and BAAB rounds on one resident model, reversing the
starting order on successive prompts. We warmed both paths, disabled prefix
reuse and compared every token ID on each of four prompts. At each
temperature each path produced 16 × 128 tokens, with the first token
included and prompt processing excluded from the rates.

| Sampling | Serial tok/s | DMTP5 + lookup tok/s | Gain | Accepted DMTP5 drafts | Output |
|---|---:|---:|---:|---:|---|
| Greedy | 147.11 | 194.85 | 32.5% | 1,045 / 1,486 | EXACT |
| Temperature 1, seed 4242 | 147.14 | 182.43 | 24.0% | 919 / 1,389 | EXACT |

The shorter native `spec2` test with lookup disabled measured 144.2
serial and 208.1 speculative tok/s. All four 64-token outputs matched.
This test runs serial first, so the speculative pass can reuse warm experts.

With the same capped HTTP workload as below, GSQ finished in 6.210 s
(1.497, 1.570, 1.440 and 1.703 s), **164.9 tok/s** including prefill.
That is 12.3% above the initial 8K profile in single runs. All four
requests reached the cap during reasoning. A separate low-effort streaming
request for the interval function produced its first token in 0.17 s,
visible code in 2.09 s and a normal stop in 2.63 s (510 tokens including
375 reasoning tokens). The arithmetic and 2,672-token smoke tests passed.
The server returned both archive labels in order from a 63,651-token
prompt in 25.75 s including generation.

In the earlier 128K profile the same test recovered both labels from 129,171
tokens in 55.02 s. Short HTTP requests averaged 159.5 tok/s in that run.

### Initial 8,192-token HTTP comparison

The same four high-effort greedy chat requests used 55, 88, 53 and 47
prompt tokens. Each was capped at 256 generated tokens. The timer
covers the request through the final JSON response, including prefill
and excluding startup and a separate warmup. The rate counts reasoning
tokens. Both NCX runs exhausted this cap during reasoning. Allow a larger
budget for actual answers.

| Pack | Server | Code (s) | Edit (s) | JSON (s) | Prose (s) | Total (s) | Tokens/s |
|---|---|---:|---:|---:|---:|---:|---:|
| GSQ-RCO | NCX + DMTP5 | 1.845 | 1.685 | 1.612 | 1.833 | 6.975 | 146.8 |
| AtomicChat | GGUF | 2.990 | 3.138 | 3.061 | 3.132 | 12.321 | 83.1 |
| Compact | NCX + DMTP5 | 2.403 | 3.082 | 3.992 | 3.423 | 12.900 | 79.4 |
| Unsloth | GGUF | 3.769 | 3.862 | 4.041 | 3.986 | 15.657 | 65.4 |
| GSQ-RCO | GGUF | 4.588 | 5.239 | 4.802 | 4.563 | 19.192 | 53.4 |

The separate low-effort smoke tests used a 384-token output budget.
All five profiles returned exactly `323` for 17 × 19 and recovered
`VIOLET-5842` from a 2,672-token prompt.

A separate streaming GSQ-RCO + NCX request asked for a Python function
to merge closed intervals and three assertions. With low effort and a
2,048-token cap, the first token arrived in 0.35 s and the first visible
code in 2.77 s. The stream ended normally at 3.46 s after 510 generated
tokens, including 375 reasoning tokens.

### Initial 8,192-token decode and parity

The GGUF measurements use FP16 KV. The direct path already keeps every
matrix multiplication on the GPU. The final two columns give the sum of
prompt times across all four requests and VRAM used after the smoke tests.

| GGUF | Direct tok/s | Fast tok/s | Direct → fast prefill | Fast VRAM |
|---|---:|---:|---:|---:|
| Unsloth | 57.6 | 69.9 | 2,229 → 592 ms | 23,966 MiB |
| GSQ-RCO | 62.1 | 65.7 | 2,065 → 965 ms | 23,874 MiB |
| AtomicChat | 86.5 | 91.3 | 278 → 290 ms | 22,140 MiB |

All three fast profiles matched their direct CUDA paths for all 256
greedy IDs per pack. A separate Unsloth run measured 22.0 tok/s with
two banks on CPU, 56.4 direct, 66.0 with gather and 70.5 with gather
plus specialized decode. The CPU path differed on one continuation.
The 3090 has very little headroom with these settings. Use an exclusive
GPU and keep the tested batch size and slot count.

NCX used BF16 KV, an 8 GiB pinned host cache, no CPU expert computation
and the DMTP5 pack. Both runs matched serial output on all four prompts.

| NCX | Serial tok/s | DMTP5 tok/s | Initial GPU expert slots | Pageable host experts |
|---|---:|---:|---:|---:|
| GSQ-RCO | 142.9 | 188.6 | 11,033 / 14,336 | 14.54 GiB |
| Compact | 76.0 | 181.7 | 7,187 / 14,336 | 22.72 GiB |

NCX times the serial pass first on each prompt. Its speculative pass
can benefit from warm experts. Its native rate includes the first token
in the count and excludes prefill time. Use the HTTP comparison to
choose between backends.

## Build and serve

Run from the repository root. The build uses the CUDA 13.2 path in
`qwen/Makefile` unless `CUDA_ROOT` is set. It requires CMake and a C++ compiler.
NCX also needs Ninja and its optional Python HTTP frontend uses uv. Downloads resume into the model cache and the script
checks the pinned SHA-256 before publishing each file.

```sh
bb ax run --timeout 900 --hand gpu-box 'make CUDA_ROOT=$CUDA_ROOT all check check-nemochonk'
make nemochonk-strata
nemochonk/fetch.sh gsq
nemochonk/fetch.sh dmtp
nemochonk/setup-strata.sh
scripts/with-gpu nemochonk/run-strata.sh
```

For Compact, fetch `compact` and pass `compact` to `run-strata.sh`. Both use the
same tokenizer and draft. The Strata frontend runs from the pinned
source tree in a separate Python 3.12 environment. The native NCX
benchmark needs neither Python nor the tokenizer once prompt IDs exist.
Compact uses 8,192 tokens and a single active request.

For the standalone GGUF server, use the following commands.

```sh
make nemochonk
nemochonk/fetch.sh unsloth
scripts/with-gpu nemochonk/run.sh unsloth
```

Use `gsq` or `atomic` in both commands to switch packs. Both servers bind
to loopback port 18999 without authentication. Run one at a time.
The standalone server has one slot, 8,192 context tokens, FP16 KV, a 128-token
microbatch and no draft or vision projector. It uses the GGUF chat template
except for AtomicChat, whose built-in template leaks reasoning into
the final answer. For that pack we use llama.cpp's NemoChonk template.
The GGUF server defaults to high reasoning effort, temperature 1, top-p 1, top-k disabled
and min-p 0.005. Stop the foreground command to restore llama-swap.
For the following request, use the model name `nemochonk-<profile>` on
the server host.

```sh
curl -sS http://127.0.0.1:18999/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"nemochonk-gsq","messages":[{"role":"user","content":"What is 17 times 19?"}],"reasoning_effort":"low","temperature":0,"max_tokens":384}'
```

## How the SM86 paths work

### NCX

The GSQ output projection uses IQ3_S repacked into R4. At the pinned
revision the draft candidate scorer sent those rows to a raw IQ dot
product that returned zero for this format. The added CUDA path scores
eight values per lane from the packed projection. The target model
keeps its original arithmetic and verifies the proposals. Adaptive draft
depth beat fixed depths 1 through 6 in a four-prompt greedy sweep.
Disabling repacking throughout the model changed greedy IDs, so the
patch only changes the draft scorer.

The GSQ profile reduces permanent prompt scratch from 2,048 to 256 rows.
NCX temporarily borrows expert memory for larger prefill batches. The
initial GPU expert pool grew from 17.45 to 18.39 GiB (11,033 to 11,622
of 14,336 experts). The host cache now sizes itself to available RAM
with an 8 GiB reserve. On the test host all 22.54 GiB of expert weights
fit in pinned RAM. The loader reads pinned experts in GGUF file order
after assigning cache slots by routing prior. The measured native
load time was 23.2 s before DMTP5 and frontend startup.

These patches handle SM86 execution and concurrency.

- `strata-packed.patch` adds continuous short-request batching. The
  fused GDP kernel reuses the single-row device function with the
  client along the second grid dimension.

- `strata-sm86-iq.patch` adds template-specialized IQ prefill Tensor Core
  kernels (`k_iq_tc_w1_spec`, `k_iq_tc_w2_spec`) with shared-memory
  codebooks and 2× load-halving `iq_tc16_row_smem`, L1-resident
  zero-smem-LUT specialized decode kernels (`k_iq_w1_spec`, `k_iq_w2_spec`,
  and dedup variants) preserving ReLU² sparse weight skips with
  pre-quantized `k_iq_zq` activations and aligned `DC_IQ1_M` `uint2` loads,
  and an R4-only `k_gdp_in_r4_fused` trunk kernel (dropping 64 → 40
  registers/thread on SM86) with `M=5` dispatch.
- `strata-slots.patch` adds a batched 32 MiB pinned bounce helper
  (`NcxPinBatch`) for checkpoint/snapshot D2H/H2D transfers, trims the
  saved `mtp_ring` to the live written prefix, and makes long prefills
  preemptible under contention. Private slots append KV rows in 4,096-row
  pages and skip clearing the recurrent buffers immediately before restore.
- `strata-verify.patch` and `stage.cuh` let CUDA graphs plan and stage IQ
  expert misses for up to eight rows using the existing pool scratch.
  This path requires fully mapped host weights on SM86 and GPU-only
  experts. Other configurations retain the existing pool path. Duplicate
  selections share one copy. Overflow reads the mapped source directly.
  The CPU updates the LRU once per forward pass after all 28 routed
  layers finish. A two-kernel argmax covers the entire greedy verification
  window. With BF16 Tensor Cores enabled, multi-row verification
  uses separate RMS normalization and up projection kernels. The earlier
  path without Tensor Cores fuses widths one through three. Over 28
  layers that fused pair took 197, 211 and
  236 µs versus 258, 243 and 250 µs separately on the 3090. Widths four
  and five regressed 4% and 10% in the same ABBA/BAAB graph test, so
  they keep the separate operations.
- `strata-dsa.patch` reuses the GDP workspace during sparse attention.
  The two mixers run on the same CUDA stream in different layers. At
  256K, the permanent 16 MiB indexer buffer fits only 16 score rows.
  The idle workspace fits 64, so the indexer can merge full tiles and
  run the 64×64 Tensor Core scorer. It keeps the original final tile
  because fewer than 16 rows use a different reduction. From 65,536
  preceding tokens, up to 64 rows can use parallel radix selection
  across the key sequence when the existing scratch allocation fits.
  No additional GPU memory or launch settings are required.
- `strata-round.patch` limits borrowed layer-major scratch when another
  client is waiting. KV capacity and chunk boundaries stay unchanged.
  The scheduler still checks for new arrivals before each round.
- `strata-draft-fuse.patch` pairs K and V in one grid on the SM86 BF16
  Tensor Core path. The fused residual kernel writes the BF16 sum and
  uses that rounded value in the original 256-thread RMS reduction.
  `test_draft_fuse.cu` checks all four outputs bitwise across 64 graph
  replays, including cancellation and halfway rounding cases.
- `strata-mixer.patch` shares normalized Q and K across the GDP verifier
  block. `test_packed_gdp.cu` checks single and packed windows against
  sequential decode and checks that verification leaves the convolution
  history and recurrent state intact.
- `strata-proxy.patch` adjusts the continuation estimate for sampled
  requests with GPU expert staging. `test_batch_mtp.cu` compares the R4
  result with the independent batched rescorer for full, tied and
  masked inputs.

When `nemochonk/build/strata-src` is present, `make check-nemochonk` also
builds and runs `nemochonk/test_iq_sm86.cu` to verify bitwise parity
against the reference Strata kernels across all six GSQ-RCO expert codes
and all six R4 trunk codes for `M=1..5`. The DSA test compares FP32
score bits and all 2,048 selected indices per row at strides 260,259
and 262,144. It covers tied scores, signed zero, causal masking and
the fallback when scratch is one word short. The additional verification
tests compare batched argmax against CPU and single-row results, compare
the fused projection bitwise, and check expert hits, duplicate IDs,
misses, partial copies and scratch overflow. The packed GDP test checks
all seven nonempty client masks against single-row execution after each
round, including every convolution tail and recurrent state element.

AX skips ignored build directories. To run those extra tests on its
RTX 3080 after `make nemochonk-strata`, include just the patched sources.

```sh
archive=$(mktemp -p . ncx-source.XXXXXXXX)
tar -czf "$archive" -C nemochonk/build/strata-src engine/include engine/src/nemochonk
bb ax run --timeout 600 --hand gpu-box --include "${archive#./}" \
  "mkdir -p nemochonk/build/strata-src && tar -xzf $archive -C nemochonk/build/strata-src && make CUDA_ROOT=\$CUDA_ROOT check-nemochonk"
unlink "$archive"
```

### Standalone GGUF

NemoChonk uses 28 MoE blocks with 512 routed experts apiece. A token
chooses 10 experts per block. The GGUF server gives the selected blocks' up and
down tensors a CUDA-visible pinned allocation. The allocator caps this
storage at 8 GiB per process and requires unified addressing. For Unsloth
these banks total 1,776 MiB. A single decode row needs only 34.69 MiB of
that data. For GSQ the figures are 2,040 MiB and 39.84 MiB.

During decode a CUDA kernel reads the router IDs and copies adjacent
16-byte vectors to device scratch. It rewrites the IDs to point to the ten
slots in that scratch. The transfers stay on the graph's stream. The same
quantized dot products consume the original bytes. For prompt batches the
server divides 512 experts into four groups of 128. It stages each active
expert once per projection per microbatch, then runs the original MMQ
kernel with only the tiles for that group enabled. A separate set of kernels specializes the
three tiny hyperconnection matrix shapes at width 3,072, using the
accumulation order observed with CUDA 13.2 on SM86.

`make check-nemochonk` compares those projections against cuBLAS and checks
32 replays of a captured gather graph with changing expert IDs, repeats,
invalid IDs and a partial block. The latter checks every valid byte.
The tests also check prefill tile masks, remapped IDs and slab copies.
The NCX scorer test compares 49,152 lane dot products bitwise against
an independent scalar implementation. Recheck these tests and greedy
continuations when changing the toolkit.

## Reproduce the comparison

After the GSQ build and setup above, the NCX benchmarks render the four
prompts with the Strata tokenizer. The IDs match the GGUF renderer.
The paired run uses the native server protocol without the HTTP frontend.
It checks greedy and seeded sampled output, then interleaves two and three
requests with and without cancellation. The HTTP run checks follow-up
reuse, solo, paired and three-way streams, and a long prompt while two
answers are streaming.

```sh
scripts/with-gpu nemochonk/bench-strata.sh gsq --paired
scripts/with-gpu python3 -B nemochonk/bench.py gsq ncx --http --smoke --stream --long --out nemochonk/build/triple256
```

For cross-pack comparisons, the commands below use the current profiles.
The initial GSQ measurements above predate the scorer and memory changes.

```sh
scripts/with-gpu python3 -B nemochonk/bench.py unsloth cpu direct gather decode fast --smoke --out nemochonk/build/unsloth
scripts/with-gpu python3 -B nemochonk/bench.py gsq direct fast --smoke --out nemochonk/build/gsq
scripts/with-gpu python3 -B nemochonk/bench.py atomic direct fast --smoke --out nemochonk/build/atomic
make nemochonk-strata
nemochonk/fetch.sh dmtp
nemochonk/fetch.sh compact
scripts/with-gpu nemochonk/bench-strata.sh gsq nemochonk/build/gsq/prompts.json
scripts/with-gpu nemochonk/bench-strata.sh compact nemochonk/build/gsq/prompts.json

# Complete HTTP requests after building both servers and fetching the packs.
for item in compact-ncx gsq-ncx gsq-fast unsloth-fast atomic-fast; do
    scripts/with-gpu python3 -B nemochonk/bench.py "${item%-*}" "${item#*-}" \
        --http --smoke --out "nemochonk/build/http/$item"
done
```

In the decode test each GGUF mode starts its own server, warms it and runs the four
[code, edit, JSON and prose prompts](../glimmer/turbo/bench_amuse.py) with
prompt reuse disabled. Each returns 64 greedy tokens. Decode throughput
divides 252 steps by their total time, excluding each first token. The script
records token digests, timings and a post-run VRAM reading. It fails if
CUDA modes disagree. The CPU control uses different arithmetic and is
timed separately. `--smoke` also asks an arithmetic question and looks up
a label beyond the 2,048-token sparse attention threshold.

* `cpu` runs the chosen banks on eight CPU threads.
* `direct` lets CUDA dot products read the mapped banks in place and uses cuBLAS for hyperconnections.
* `gather` adds contiguous staging.
* `decode` also specializes hyperconnections.
* `fast` adds prompt staging. Atomic has no mapped banks.
* `ncx` runs the Strata HTTP smoke test or the HTTP benchmark with `--http`.

The native NCX benchmark replays the rendered GSQ token IDs with BF16 KV and compares greedy
serial and DMTP5 generation in one process. It counts the first token in
each rate, stops at EOS and checks the entire output for each prompt.
Its arithmetic and cache policy differ from the GGUF server's.
