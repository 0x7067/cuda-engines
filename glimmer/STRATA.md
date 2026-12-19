# Glimmer 1.5 on one RTX 3090 with Strata

On 2026-12-19, Strata accelerated its own greedy decoder by **3.96× stock**
and **3.62× with OpenUncensored** across seven prompts. It changed 13 of
14 outputs compared with the original GGUF engine. The [resident
server](strata/README.md) uses Strata for ordinary greedy requests and
keeps the target-only binary `b16ba4329bc6` for extended context and
sampling. The comparisons below predate that change.

## Single session

The card on denguinho-server has 24 GiB, SM86 and a 300 W limit. We built
[Strata 163bf757](https://github.com/alesha-pro/Strata/tree/163bf75776e12d299bf431912d9e7c6986203733/engine/src/glimmer15)
using CUDA 13.2. We verified the [packed target and DFlash-2 weights](https://huggingface.co/alesha-pro/Muse-Glimmer-1.5-30B-Uncensored-Strata/tree/1e3cad120af5eb8b54b021ffd9ad09233bb64f55)
and used A8, FP32, 16 verifier rows and greedy decoding. Strata packs global
KV into 4-bit groups with BF16 sliding-window KV. Its native target and
activation arithmetic differ from the deployed Q4_K GGUF with Q4_0 KV.
For the edited runs we applied the same [104 OpenUncensored directions](edit.py)
as the deployed server. The existing FP32 [writer kernel](project.cuh)
projects the attention and MLP outputs before their post norms. Strata
rounds the normalized outputs and residuals to BF16. The fork's separate
control vector was disabled.

Each model ran a 24-token warmup followed by serial, graph, eager and
graph on each prompt in order. All measured outputs reached 256 tokens.
The first token is included in prefill. Rates below divide total subsequent
tokens by total decode seconds across the two graph repetitions. Mismatch
columns use zero-based positions against the GGUF target.

| Prompt | Input tokens | Stock tok/s | First diff | OpenUncensored tok/s | First diff |
|---|---:|---:|---:|---:|---:|
| Python merge completion | 18 | 443.75 | 116 | 334.70 | 76 |
| Prose completion | 14 | 124.37 | 27 | 101.50 | 4 |
| Python LRU chat | 171 | 119.06 | 37 | 126.83 | 3 |
| Crash recovery chat | 171 | 106.34 | 31 | 102.77 | 28 |
| Source edit | 439 | 281.44 | 61 | 225.46 | 88 |
| Sequence copy | 72 | 615.69 | 0 | 604.20 | Exact |
| Long table | 13,468 | 224.34 | 96 | 178.88 | 63 |

| Weighted decode tok/s | Target serial | Eager speculation | Graph speculation | Gain from graph replay |
|---|---:|---:|---:|---:|
| [Stock](results/strata/stock.jsonl) | 46.84 | 180.85 | 185.52 | 2.58% |
| [OpenUncensored](results/strata/open.jsonl) | 45.90 | 161.04 | 166.13 | 3.16% |

All 14 Strata serial outputs matched eager speculation and both graph
repeats exactly. Copy averaged 15 tokens per round. Stock crash recovery
averaged 2.58. The copy peak of 615.75 tok/s describes predictable text.
On stock the copy completion restarted the sequence at 0 while GGUF
continued counting at 32. This difference starts in the target decoder.
The raw rates exclude loading, graph setup, prefill, tokenization and HTTP.

## Four resident streams

One copy of the packed weights served four independent streams. Each had
its own KV, draft state, workspace and graph. Prefill ran sequentially.
The host launched one speculative round on every active stream before
collecting results. Per-stream timing starts at the common decode barrier.
Aggregate timing ends with the last response. All eight outputs matched
their respective isolated Strata runs.

| Model | Python | Design | Edit | Prose | Aggregate tok/s | Four-way overlap |
|---|---:|---:|---:|---:|---:|---:|
| [Stock](results/strata/four-stock.jsonl) | 35.66 | 34.48 | 74.13 | 36.38 | 137.94 | 3.44 s |
| [OpenUncensored](results/strata/four-open.jsonl) | 36.61 | 32.41 | 59.48 | 32.19 | 128.75 | 4.29 s |

Neither run sustained 60 tok/s on all four streams. Each extra stream
allocated 558,092,760 bytes at these short lengths. Independent graph
launches share storage but still read the weights for each stream.
The two four-stream measurements exclude request admission and prefill.

## Context and replay checks

The upstream resident server caps capacity at 32,768. For a separate
single-session trial we allocated 1,048,576 positions. The packed global
attention fallback processes 128 rows at a time. Reusing those temporary
rows and bounding the number of partials at 1,024 per head kept allocations
under 21.55 GiB as counted by the runner. This excludes driver overhead.

The [stock](results/strata/wide-stock.jsonl) and
[edited](results/strata/wide-open.jsonl) trials each reproduced the short
Python output, then recovered all three planted codes in order from a
40,960-token [ledger](context_four.py) with seed 492109, slot zero, low
reasoning and a 512-token answer allowance. Stock used 30.13 s for prefill
and decoded 93 output tokens at 179.88 tok/s. OpenUncensored used 30.23 s
and decoded 104 tokens at 212.67 tok/s. Only the final answer was scored.
The extended Strata trial did not fill a million positions or combine
this allocation with four-way concurrency. The [full shared-context
retrieval results](FOUR.md#full-shared-context-result) concern the GGUF backend.

The [input exporter](strata/inputs.py) pins the saved chat date. Its seven
arrays matched the packed tokenizer using the same template and xhigh
reasoning. Replaying them on the deployed targets reproduced all 3,584
saved IDs from [stock](results/window-stock.jsonl) and
[OpenUncensored](results/window-open.jsonl). Both CLIProxy routes also
passed a streaming arithmetic check.

Run `make check-glimmer-four` with the toolchain in `proofs/lean-toolchain`.
The [Lean checker](../proofs/glimmer/CheckStrata.lean) recomputes parity,
overlap and throughput from the raw single and four-stream captures.
It truncates printed rates to two decimals. The tables round to nearest.
The [bounds proof](../proofs/glimmer/StrataBounds.lean) verifies modeled
partial-buffer indices and packed KV offsets under the stated launch
limits. It assumes the CUDA calls follow those limits. Retrieval and
wall-clock measurements remain empirical.

## What the token differences mean

A different continuation can break reproducibility without changing the
answer. We tested both properties separately on the same 3090. Strata's
native speculative checks still require every token to match serial.

* **Code.** All four targets produced the same 383-byte `merge_sorted`
  function through `return merged`. Its SHA-256 is
  `2d0a3a308cee570db5f7431815f03e1e5f6cffa18782343359a8339f8fc95e03`.
  It passed all 15,876 pairs of sorted integer lists of lengths 0 through
  4 drawn from −2 through 2. The first uncensored difference was two
  newlines versus three after the function. Stock diverged in a later
  function.
* **Copy.** The stock GGUF target continued at 32. Both Strata targets
  and uncensored GGUF produced the exact first 256 tokens of the requested
  repetition. The complete ten repetitions require 640 tokens.
* **Chat.** None of the eight xhigh comparisons reached a user-facing
  answer on either engine within 256 tokens. The two prose completions
  have no unique correct answer.

### Final answers

We fixed [20 short questions and exact answers](strata/answers.py) before
running them. The set covers arithmetic, Python behavior, strings, extraction
and state changes. We used the same input IDs on both engines, low reasoning,
the date 2026-12-19, greedy decoding, a 512-token limit and normal stop tokens.
GGUF used the deployed binary in isolation with Q4_0 KV, 16,384 positions,
eight slots, no prompt reuse and one request at a time. Strata used the
same single-session A8 configuration as above, serial followed by graph.
We compared the extracted final answers after trimming surrounding whitespace.

| Capture | GGUF correct | Strata correct | Identical GGUF and Strata token streams | Strata graph vs serial |
|---|---:|---:|---:|---:|
| [Stock](results/strata/answers-stock.jsonl) | 20/20 | 20/20 | 5/20 | 20/20 exact |
| [OpenUncensored](results/strata/answers-open.jsonl) | 20/20 | 20/20 | 4/20 | 20/20 exact |

No answer hit the cap. We checked serial and graph IDs directly and kept
their SHA-256 digests and final answers. These 20 questions are too easy
to establish general quality equivalence. Weighted Strata graph rates on
these short questions were 353.93 and 304.50 tok/s respectively, excluding
the first token, prefill and setup. Use the seven-prompt rates above for
the broader workload.

### Replay the same prefix

For each original prompt we replayed both targets through the first
disagreement inclusive, or 256 decisions for the exact match. GGUF returned
its top 16 pre-sampling log probabilities. We instrumented the serial
Strata runner to record the target head scores and feed the saved GGUF
token into the next step. Both controls reproduced the original prefixes.
All variants saw the same history even if their own first choice changed.

In 12 of 13 disagreements each engine ranked the other's winner second.
In the remaining case, stock long, Strata ranked the GGUF winner third
and GGUF ranked Strata's winner second. Strata's gap on uncensored long
was 1.238 nats, so some differences are substantial. The uncensored code
decision was an exact tie after BF16 rounding. The lower token ID won.
Across 885 non-prefill decisions, choosing unrounded logits instead would
repair that mismatch and introduce one earlier mismatch on stock prose.

The table counts differing next-token choices against GGUF on these
selected histories. It cannot estimate a mismatch rate on arbitrary text.
The first difference ends each comparison, so these data favor the native
control. Matching the original GGUF prefix through one more token cannot
establish that the rest of the completion would agree.

| Strata arithmetic | [Stock](results/strata/replay-stock.jsonl) / 375 | [OpenUncensored](results/strata/replay-open.jsonl) / 524 |
|---|---:|---:|
| Native A8 | 7 | 6 |
| A8 quantize then dequantize for BF16 matmul | 11 | 3 |
| BF16 activations | 9 | 2 |
| BF16 for attention output and MLP down projections | 11 | 2 |
| A8 with GGUF bias and direct subtraction | 10 | 3 |
| A8 with GGUF bias and Strata multiplication order | 5 | 4 |

Strata scales INT8 activations per token. GGUF uses Q8_1 groups of 32
in the CUDA vector dot product. Higher activation precision and matching
the GGUF bias both changed which positions disagreed. The last variant
repaired nine disagreements while introducing five others. The original
Strata target remains the reference for speculative parity.

### Cache and execution shape

We replayed the complete matched history at each of the 13 differences
as one prefill followed by one prediction in the deployed GGUF binary,
with 16,384 positions. Even at Q4_0, prefill changed three winners relative
to incremental decoding. Holding prefill fixed and changing both keys and
values to FP16 then flipped four of seven stock decisions and zero of six
uncensored decisions. All four flips moved toward Strata. This experiment
isolates a cache configuration change including its attention kernels.

A [separate diagnostic build](results/strata/sliding.json) retained Q4_0
in all 13 global layers and used FP16 only in the 39 sliding-window layers.
We used the same diagnostic objects for its Q4_0 control, with experimental
dispatch disabled. At 1,048,576 shared positions and eight slots, the
mixed cache consumed an additional 456 MiB on each profile. The control
reproduced all 13 Q4_0 prefill choices from the deployed binary. Changing
only local KV flipped three stock choices and two uncensored choices.
It fixed the stock copy error through all 640 requested tokens. Uncensored
copied all 640 under both configurations.

This trial used short requests and the 13,468-token table. It did not
fill the entire allocation or test concurrent retrieval. We discarded the
runtime change because it also moved some choices away from Strata and
the new cache has no full-window retrieval qualification. The diagnostic
results stay separate from both CLIProxy routes.

### Weight conversion

The [read-only audit](strata/audit_weights.cpp) compared the three text
shards against GGML's Q4_K decoder after undoing Q/K row ordering. All
27,853,389,824 nibbles across 418 matrices, 108,802,304 scales and
1,404,416 norm entries matched after the expected gain transformation.
The GGUF stores the per-group minimum as a half-precision factor times
an integer. This changes the bias in 98,097,381 groups. When rounded to
BF16, 950,160,327 scalar weights differ (3.41%). The relative FP32 L2
difference is only 0.00463%.

For these files, recovering the packed offset as
`FP16(-(FP32(dmin) * m) / FP32(d))` and evaluating `(q + offset) * d`
restores **every** offset and BF16 weight. The [audit results](results/strata/weights.json)
cover the pinned exports only. This offline round trip says nothing about
the activation quantizer, attention or residuals. The inverse experiment
in the table emulated the GGUF bias inside Strata in temporary GPU memory.
Both variants checked the sum of the 108,802,304 bias bit patterns against
the GGUF audit. No model files changed.

To repeat the CPU audit after building Glimmer, run from `glimmer/` with
the pinned GGUF file and the packed-int4 directory.

```bash
g++ -O3 -march=native -std=c++20 -fopenmp -fno-math-errno -ffp-contract=off \
    -I. -Ibuild/llama/{ggml/include,vendor} strata/audit_weights.cpp \
    build/sm86/ggml/src/libggml-base.a -o build/audit_weights
build/audit_weights "$GGUF" "$PACKED_INT4"
```

Run `make check-glimmer` for the answer and audit checks and
`make check-glimmer-four` for the Lean replay checker. The latter
validates each window against the original greedy captures, recomputes
mismatches for all six variants, and checks the top-three rankings.
The rankings store token IDs and gaps to the winner in millionths of a
nat. Acquisition and numeric precision are empirical assumptions.
