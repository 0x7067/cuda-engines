# Unbound v1.4 suffix lookup

**Suffix lookup slowed down all six greedy runs on this panel.**
It saved 20 target invocations per 381 decoded tokens. The measured time
includes wider verification steps, indexing and rollback. This experiment
does not isolate their individual costs.

| Mode | Serial tok/s | Suffix tok/s | Median ratio | Strict bounds |
|---|---:|---:|---:|---:|
| Greedy | 223.73 | 219.82 | 0.982× | (0.977, 0.988) |

One RTX 3090 at 300 W, SM86, CUDA 13.2. The [probe](../../qwen4/tests/bench_suffix.cpp)
loads the [pinned](packs.sha256) W4 / PLE W8 Unbound v1.4 pack once.
It allocates two static K8V5 workers with 262,144 positions each and
chunk size 512. One worker decodes while the other stays idle. MTP and
DFlash are off. Verification uses the default exact path and the binary
QSA selector. These short prompts do not exercise sparse long-context QSA.
This measures the checkout's engine and suffix policy directly. It
excludes HTTP, tokenization, prefill, shared prefixes and concurrent traffic.

The [capture](unbound-suffix.txt) includes a warm-up pair, six timed
pairs in alternating order, then a sampled pair. Each path emits 128 IDs
per [prompt](continuations.tokens). The decode timer starts after the
first ID is selected and includes building the prompt index for suffix
lookup. Throughput uses 3 × 127 tokens divided by the median of six
three-prompt durations. The strict bounds cover all 36 ratios of these
same observations. Each truncated nanosecond measurement is widened by
one nanosecond in each direction. No population estimate is implied.

| Prompt | Verifications | Proposed | Accepted |
|---|---:|---:|---:|
| chat | 6 | 42 | 6 |
| code | 18 | 120 | 48 |
| math | 18 | 126 | 66 |
| Total | 42 | 288 | 120 |

The table counts timed pairs only. For each suffix trial, 354 serial steps
and seven verifications emitted the 381 timed tokens. Each verification
emits its accepted prefix plus one target ID. The [independent replay](unbound_suffix.py)
rebuilds each match from the prompt and visible history, including the
16-entry hash search, control-token cutoff, eight-step cooldown after
zero or one acceptance, and reservation of a final target token.
Each log row gives pass, order, suffix flag, prompt, nanoseconds,
final RNG state, event count, verification triples and all output IDs.
The triples give the number of IDs already emitted, proposals and accepts.

The 5,376 greedy IDs across both modes and warm-up matched the serial
controls. On the 384 distinct positions, both paths agreed with the
[source BF16 checkpoint](CONTINUATIONS.md) at the same 330 positions.
The CPU evaluated each position given the serial CUDA history.
The sampled pair used temperature 1, top-k 20, top-p 0.95, no penalties
and seed 42 reset for each prompt. All 384 sampled choices agreed between
the two paths. Both ended at RNG state 7370993500602300764 on each prompt.
Sampling times are excluded. The [Lean checker](CheckSuffix.lean)
certifies the timed greedy comparisons and the three seeded pairs,
including the xorshift recurrence over 128 draws. A final-state check
does not record intermediate draws or prove distributional equality.
See [the adaptive policy theorem](../Adaptive.lean) for the assumptions
on verification and [the reproduction commands](README.md#qwen4).
