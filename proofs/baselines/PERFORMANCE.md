# Speed and parity on one RTX 3090

All ratios below are candidate speed divided by reference speed for
the same work. Values below one are slowdowns. Times for the kernel
and image tests are in microseconds and milliseconds respectively.
The other measurements are tokens per second. The device ran at a
300 W power limit with CUDA 13.2. Click the name for the observations.

| Test | Unit | Reference | Candidate | Ratio |
|---|---|---:|---:|---:|
| [Qwen4 draft 98304](timings/keys.txt) | us | 10.066 | 9.508 | 1.059× |
| [Qwen4 draft 248320](timings/keys.txt) | us | 13.478 | 11.890 | 1.134× |
| [QSA rows=1 ctx=2563](timings/qsa.txt) | us | 15.524 | 9.175 | 1.692× |
| [QSA rows=1 ctx=4096](timings/qsa.txt) | us | 17.490 | 9.318 | 1.877× |
| [QSA rows=1 ctx=16384](timings/qsa.txt) | us | 41.329 | 12.493 | 3.308× |
| [QSA rows=1 ctx=65536](timings/qsa.txt) | us | 136.028 | 20.644 | 6.589× |
| [QSA rows=1 ctx=262144](timings/qsa.txt) | us | 1357.802 | 56.074 | 24.214× |
| [QSA rows=512 ctx=2563](timings/qsa.txt) | us | 34.202 | 18.842 | 1.815× |
| [QSA rows=512 ctx=4096](timings/qsa.txt) | us | 41.984 | 21.299 | 1.971× |
| [QSA rows=512 ctx=16384](timings/qsa.txt) | us | 126.976 | 60.416 | 2.102× |
| [QSA rows=512 ctx=65536](timings/qsa.txt) | us | 1448.960 | 145.818 | 9.937× |
| [QSA rows=512 ctx=262144](timings/qsa.txt) | us | 5892.915 | 867.738 | 6.791× |
| [Unbound radix QSA decode after 4096 tokens](timings/qsa-decode.txt) | tok/s | 208.494 | 212.113 | 1.017× |
| [Unbound radix QSA decode after 16384 tokens](timings/qsa-decode.txt) | tok/s | 200.271 | 210.954 | 1.053× |
| [Paired block sums 128](timings/paired.txt) | us | 7.032 | 5.692 | 1.235× |
| [Paired block sums 256](timings/paired.txt) | us | 12.476 | 11.840 | 1.054× |
| [Swift greedy DFlash](timings/swift.txt) | tok/s | 193.711 | 233.492 | 1.205× |
| [Swift greedy suffix](timings/swift.txt) | tok/s | 193.711 | 187.981 | 0.970× |
| [Swift sampled DFlash](timings/swift.txt) | tok/s | 193.733 | 219.882 | 1.135× |
| [Swift sampled suffix](timings/swift.txt) | tok/s | 193.733 | 187.919 | 0.970× |
| [Unbound MTP1 (old draft)](timings/unbound.txt) | tok/s | 224.633 | 209.828 | 0.934× |
| [Unbound MTP2 (old draft)](timings/unbound.txt) | tok/s | 224.633 | 195.780 | 0.872× |
| [Unbound MTP3 (old draft)](timings/unbound.txt) | tok/s | 224.633 | 167.435 | 0.745× |
| [Unbound MTP4 (old draft)](timings/unbound.txt) | tok/s | 224.633 | 149.914 | 0.667× |
| [Inkling DSpark all](timings/inkling.txt) | tok/s | 88.579 | 76.562 | 0.864× |
| [Inkling DSpark python](timings/inkling.txt) | tok/s | 88.557 | 77.947 | 0.880× |
| [Inkling DSpark portuguese](timings/inkling.txt) | tok/s | 88.584 | 65.359 | 0.738× |
| [Inkling DSpark arithmetic](timings/inkling.txt) | tok/s | 88.807 | 102.969 | 1.159× |
| [qwen vision exact](timings/vision.txt) | ms | 16.411 | 9.910 | 1.656× |
| [qwen4 vision exact](timings/vision.txt) | ms | 16.371 | 10.027 | 1.633× |
| [inkling vision changed](timings/vision.txt) | ms | 83.969 | 22.615 | 3.713× |
| [Qwen4 base MTP1](timings/qwen4.txt) | tok/s | 225.465 | 206.579 | 0.916× |
| [Qwen4 base MTP2](timings/qwen4.txt) | tok/s | 225.465 | 166.107 | 0.737× |
| [Qwen4 base MTP3](timings/qwen4.txt) | tok/s | 225.465 | 133.688 | 0.593× |
| [Qwen4 base MTP4](timings/qwen4.txt) | tok/s | 225.465 | 109.516 | 0.486× |
| [Pi-first MTP4](timings/pi-first.txt) | tok/s | 48.310 | 100.390 | 2.078× |
| [Pi MTP4](timings/pi.txt) | tok/s | 49.200 | 102.430 | 2.082× |
| [Terminal MTP4](timings/terminal.txt) | tok/s | 48.780 | 120.320 | 2.467× |
| [Cyber MTP4](timings/cyber.txt) | tok/s | 48.260 | 119.350 | 2.473× |
| [Qwen4 draft 98304 (recheck)](timings/recheck/keys.txt) | us | 9.901 | 9.355 | 1.058× |
| [Qwen4 draft 248320 (recheck)](timings/recheck/keys.txt) | us | 13.278 | 11.694 | 1.135× |
| [QSA rows=1 ctx=2563 (recheck)](timings/recheck/qsa.txt) | us | 15.524 | 9.298 | 1.670× |
| [QSA rows=1 ctx=4096 (recheck)](timings/recheck/qsa.txt) | us | 17.510 | 9.339 | 1.875× |
| [QSA rows=1 ctx=16384 (recheck)](timings/recheck/qsa.txt) | us | 41.308 | 12.534 | 3.296× |
| [QSA rows=1 ctx=65536 (recheck)](timings/recheck/qsa.txt) | us | 136.008 | 20.705 | 6.569× |
| [QSA rows=1 ctx=262144 (recheck)](timings/recheck/qsa.txt) | us | 1358.950 | 56.238 | 24.164× |
| [QSA rows=512 ctx=2563 (recheck)](timings/recheck/qsa.txt) | us | 34.202 | 18.842 | 1.815× |
| [QSA rows=512 ctx=4096 (recheck)](timings/recheck/qsa.txt) | us | 41.779 | 21.299 | 1.962× |
| [QSA rows=512 ctx=16384 (recheck)](timings/recheck/qsa.txt) | us | 127.181 | 60.621 | 2.098× |
| [QSA rows=512 ctx=65536 (recheck)](timings/recheck/qsa.txt) | us | 1453.261 | 151.962 | 9.563× |
| [QSA rows=512 ctx=262144 (recheck)](timings/recheck/qsa.txt) | us | 5910.118 | 868.966 | 6.801× |
| [Swift greedy DFlash (recheck)](timings/recheck/swift.txt) | tok/s | 194.633 | 233.264 | 1.198× |
| [Swift greedy suffix (recheck)](timings/recheck/swift.txt) | tok/s | 194.633 | 188.110 | 0.966× |
| [Swift sampled DFlash (recheck)](timings/recheck/swift.txt) | tok/s | 193.533 | 219.500 | 1.134× |
| [Swift sampled suffix (recheck)](timings/recheck/swift.txt) | tok/s | 193.533 | 187.486 | 0.969× |
| [Unbound MTP1 (old draft, repeat)](timings/recheck/unbound.txt) | tok/s | 225.066 | 210.118 | 0.934× |
| [Unbound MTP2 (old draft, repeat)](timings/recheck/unbound.txt) | tok/s | 225.066 | 196.166 | 0.872× |
| [Unbound MTP3 (old draft, repeat)](timings/recheck/unbound.txt) | tok/s | 225.066 | 167.557 | 0.744× |
| [Unbound MTP4 (old draft, repeat)](timings/recheck/unbound.txt) | tok/s | 225.066 | 150.302 | 0.668× |
| [Inkling DSpark all (recheck)](timings/recheck/inkling.txt) | tok/s | 89.322 | 76.814 | 0.860× |
| [Inkling DSpark python (recheck)](timings/recheck/inkling.txt) | tok/s | 89.177 | 78.100 | 0.876× |
| [Inkling DSpark portuguese (recheck)](timings/recheck/inkling.txt) | tok/s | 89.267 | 65.539 | 0.734× |
| [Inkling DSpark arithmetic (recheck)](timings/recheck/inkling.txt) | tok/s | 89.563 | 103.119 | 1.151× |
| [Pi MTP4 (recheck)](timings/recheck/pi.txt) | tok/s | 49.060 | 102.200 | 2.083× |
| [Terminal MTP4 (recheck)](timings/recheck/terminal.txt) | tok/s | 48.870 | 120.620 | 2.468× |
| [Cyber MTP4 (recheck)](timings/recheck/cyber.txt) | tok/s | 49.080 | 121.110 | 2.468× |
| [Inkling DSpark all (final)](timings/final/inkling.txt) | tok/s | 89.260 | 76.845 | 0.861× |
| [Inkling DSpark python (final)](timings/final/inkling.txt) | tok/s | 89.214 | 78.042 | 0.875× |
| [Inkling DSpark portuguese (final)](timings/final/inkling.txt) | tok/s | 89.235 | 65.531 | 0.734× |
| [Inkling DSpark arithmetic (final)](timings/final/inkling.txt) | tok/s | 89.360 | 103.409 | 1.157× |
| [Unbound MTP1 (final)](timings/final/unbound.txt) | tok/s | 226.166 | 205.761 | 0.910× |
| [Unbound MTP2 (final)](timings/final/unbound.txt) | tok/s | 226.166 | 177.610 | 0.785× |
| [Unbound MTP3 (final)](timings/final/unbound.txt) | tok/s | 226.166 | 148.567 | 0.657× |
| [Unbound MTP4 (final)](timings/final/unbound.txt) | tok/s | 226.166 | 123.772 | 0.547× |

See the separately checked [worker throughput](WORKERS.md) and the
[fast verifier](FAST-VERIFY.md), which changes four greedy continuations.

## Qwen4 QSA selection

After the rank synchronization fix, radix selection reduced median time in 10 of 10 workloads.
The ratios of binary to radix median time ranged from 1.670× to 24.164×.
These are selector times on synthetic scores. They exclude model execution.

The [benchmark](../../qwen4/tests/bench_qsa_select.cu) alternates which
selector runs first for five pairs after warm-up. Each CUDA event sample
times 50 launches for one row or five launches for 512 rows. The table
gives microseconds per launch. `ctx` is the final row's context length.
After each sample, both the counts and ordered token IDs must match CPU
partial sort, including ties and the incomplete four-token block.
[Lean](CheckDurations.lean) checks the rounded median ratio and a lower
bound on all 25 binary and radix time comparisons for each workload.

The [full-model benchmark](../../qwen4/tests/bench_qsa_decode.cpp) runs
Unbound v1.4 W4 with PLE W8, K8V5, chunk 512, one sequence and no draft.
Each prompt uses a capacity of its length plus 64. The two selectors
must independently produce the same prefill snapshot, all 65 predicted
tokens and every score byte. They use separate warm CUDA graphs. Each
timed sample starts from the same restored snapshot and covers all 64
greedy decode calls through the last ID transfer. Timing excludes prompt
processing, restoration and score capture. Five pairs alternate order.
These rates measure full decode on two CSV programming prompts, with
binary as the reference. See also [attention under rollback](SPARSE.md).

## What the comparison establishes

- **Draft keys.** The Qwen4 DFlash integer key replaces the BF16 widening
  path. Lean proves the key equality and the device test covers all
  encodings and offsets. These are kernel medians for two vocabulary sizes.
  The repeat includes the individual times from 20 alternating pairs of
  500 calls after warm-up. It checks the 32 IDs and scores for both rows
  after each timing and reconstructs the median from the two central values.
- **Paired block sums.** Each test uses 257 blocks, eight iterations
  per block and five alternating pairs of 256 launches. Every component
  matched the two separate sums. See [full-model effects](PAIRED.md).
- **Swift.** Mixed W4/W8, K8V5 cache, context 262144. Six prompts per
  mode, each with 192 generated IDs and 191 timed transitions. The harmonic mean of
  reported rates compares target-only with DFlash 2 or suffix lookup.
  The check requires exact ID sequences and final RNG for the measured
  greedy and sampled runs. The sampled check uses temperature 1 and
  seed 42. The context setting gives the capacity. We check that the
  DFlash verification count and reported mean are possible under the
  two-proposal schedule. Both suffix modes must verify at least once
  across the six prompts.
- **Unbound v1.4 and Qwen4 base.** W4 with PLE W8 and W4 respectively,
  K8V5 cache, radix QSA, context 8192, prefill chunk 512.
  Three greedy prompts with 128 generated tokens each. Harmonic means
  compare each MTP depth with zero. The two old Unbound sweeps used
  incomplete proposal history. Use the final sweep and the base run for
  the [corrected proposal policy](WORKERS.md). Lean checks the sequence
  hashes against the [emitted IDs](continuations.tokens) for every run.
  The benchmark times 127 transitions after prefill and divides 128 by
  that duration. The common factor cancels in the speedup ratio.
- **Inkling Unbound v3.** WHT4 global and BF16 sliding-window cache,
  context 4096. Median of five repeats with greedy DSpark and serial
  decoding. Each repeat includes Python, Portuguese and arithmetic.
  Every emitted ID and finish reason must match. The total rate divides
  the number of post-prefill transitions by the sum of decode times
  in each repetition. The timer includes selection of the first token.
  Arithmetic stops after 39 IDs.
- **Vision.** Five alternating pairs, five encodes after warm-up per
  sample. Report the median of the five per-sample medians. Labels
  distinguish exact embeddings from changed embeddings compared to the
  previous CUDA encoder. See [upstream comparisons](VISION.md) for
  the separate accuracy checks, including failures.
- **Qwen3.8.** Pi, Terminal and Cyber v3 each compare greedy MTP-4 to
  MTP-0 on the same W4/W8 pack, BF16 KV, context 4096, no prefix reuse
  or suffix speculation. Four prompts of 64 tokens, five alternating
  pairs after warm-up. All 256 IDs per run must match. Decode rates
  count 252 tokens per run after the first token for each prompt.
  Pi-first retains the summary of an earlier independent run.
- **Rechecks.** Each compares draft versus serial on the same build.
  The [two orders](PAIRED.md) isolate the paired reduction change itself.

[Lean](CheckTime.lean) checks strict bounds over all 25 combinations
of the five Qwen3.8 runs per side with timing records. It also checks
[aggregate rates](CheckRates.lean) and [duration inequalities](CheckDurations.lean).
[Python](timing.py) independently validates the measurement formats,
recomputes the summaries and regenerates this table. Each result is
specific to this host and workload. Clock precision bounds do not account
for run-to-run variability or guarantee future performance.
