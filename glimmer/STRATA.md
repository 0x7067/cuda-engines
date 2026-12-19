# Glimmer 1.5 on one RTX 3090 with Strata

On 2026-12-19, Strata accelerated its own greedy decoder by **3.96× stock**
and **3.62× with OpenUncensored** across seven prompts. It changed 13 of
14 outputs compared with the deployed GGUF engine. Both CLIProxy routes
retain the existing target-only binary `b16ba4329bc6`. No Strata serving
profile was added.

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
retrieval results](FOUR.md#full-shared-context-result) concern the deployed engine.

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
