# Qwen4 on RTX 3090: measured tuning and DFlash 2 research

[December 2026 RTX 3090 measurements, parity checks and reproduction commands](../PERFORMANCE-3090.md)

## Swift prefill and verification on 28 December

With the Swift W4/PLE-W8 pack, dense W8 override, K8V5, radix QSA
and adaptive DFlash 2, the [four-prompt suite](../PERFORMANCE-2026-12-28.md)
measured **4,805.0 → 5,108.0 input tokens/s** and **277.2 → 283.4
output tokens/s**. Mean time for a prompt plus 64 greedy tokens fell
from 464.7 to 445.7 ms. All 16 balanced rounds improved.

For prefill, the expert router stages three tiles and computes 32×32
output blocks. Hyper-Connections reuse the same normalized input for
mixing and all four gates. W8 keeps wide tiles for full-length attention
and expert projections and uses smaller ones for short tails. During
verification, the GDN recurrence prepares multiple rows together and
keeps the serial reduction order. Two-channel W8 projections and
interleaved shared and routed experts reduce repeated reads.

Run `qwen4/build/test_decode_reductions --bench-hc-prefill` to compare
the fused Hyper-Connections path to the scalar implementation.
`qwen4/build/test_gdn_m1` checks every retained prefix of two through
eight verifier rows.

## Swift weight loading on 28 December

The 19.85 GiB host table used to request transparent huge pages on
every load. On `denguinho-server`, Linux had both transparent huge pages
and defragmentation set to `madvise`. Allocation could stall all the
readers while the kernel tried to free contiguous memory. Temporary
mappings now follow the host policy. A persistent `--host-table` mapping
keeps the hint. Neither the pack format nor CUDA registration changed.

| Swift load | `4b29bbf` | Default pages for temporary mappings |
|---|---:|---:|
| Time reported by the weight loader | 32.16 s | 13.76 s |
| Host compaction stalls | 21,239 | 0 |
| Failed compactions | 19,331 | 0 |
| Huge-page allocation fallbacks | 5,993 | 0 |
| GPU / mapped host weights | 17.69 / 19.85 GiB | 17.69 / 19.85 GiB |

The [two suite logs and counters](../proofs/baselines/sm86/2026-12-28/swift-load.txt)
come from fresh processes, baseline first, in one exclusive RTX 3090
window at 300 W. Each suite passed 21 greedy parity checks and the
radix QSA rollback check. All 23 output hashes matched. Counter deltas
cover the whole host during each suite. The 18.40 s saving describes
this pair and depends on memory fragmentation. It excludes token
generation, server startup and the time to unload the previous model.

To repeat after `make check`, set `before` and `after` to the two binaries
and run from the repository root.

```bash
w=/data/development/llama-serving/qwen4-cuda
scripts/with-gpu bash -ec '
  w=$1
  for bin in "$2" "$3"; do
    "$bin" --qbin "$w/swift-qwen4-35b-a3b-w4-ple-w8.qbin" \
      --swift-dense-w8 "$w/swift-dense-fable5-42d1ef10da22.w8" \
      --tokenizer "$w/tokenizer.json" --ctx 8192 --kv-cache k8v5 \
      --radix-qsa --mtp 0 --dflash2 "$w/dflash2" --dflash2-drafts 5 \
      --dflash2-shortlist --bench-suite
  done
' _ "$w" "$before" "$after"
```

## Small-batch Hyper-Connection normalization

When the fused residual update and Gemma RMSNorm see four streams of
width 2048 and one to eight rows, each thread loads eight norm weights
before the reduction. The fixed stride removes a loop and keeps the
weights in registers. Larger batches retain the generic kernel. The
single-token cooperative kernel is unchanged.

Run `make -C qwen4 build/test_moe_decode` and
`qwen4/build/test_moe_decode --bench-hc`. The two CUDA graphs rotate
through 78 weight sets per replay and check both BF16 outputs exactly.
The specialized kernel used 40 registers with no spills. It won all
128 pairs on the AX RTX 3080 and [127 of 128](../proofs/baselines/sm86/hc.txt)
on a 300 W RTX 3090 with CUDA 13.2. At six rows the 3090 kernel
medians fell from 2.137 to 1.838 µs.

The [resident Swift comparison](../proofs/baselines/sm86/swift.csv)
used the W4 pack with W8 PLE and Fable 5 W8 dense overlay, K8V5, context
8192, chunk 512, radix QSA and greedy DFlash 2 with a shortlist and up to
five proposals. Each round used the chat, code and math prompts from
[the continuation panel](../proofs/baselines/continuations.tokens).
Both paths matched 64 freshly generated serial IDs per prompt and each
other's full BF16 score rows. All rounds took 60 steps for 189 timed
tokens, excluding prefill.

The specialized verifier won 14 of 16 pairs. Median paired throughput
improved **0.277%** (0.306% baseline first, 0.261% candidate first).
Eight subsequent pairs of independent baseline graphs differed by a
median −0.021%. In the CSV, `order=0` runs first, `ns` measures decode,
and `fast=1` selects the second graph, which also runs the baseline
when `control=1`. The optional Tensor Core verifier stayed off.

## Checking optimization claims

On Unbound v1.4 W4 with W8 PLE and K8V5, serial greedy decode reached
**231.80 tokens/s**, up from 221.86 at `e6c575f`. Suffix generation
rose from 217.83 to 226.97. The [matched-build comparison](../proofs/baselines/SPEEDUPS.md)
uses three short prompts, two static workers with one active, context
capacity 262,144, binary selection, a 300 W RTX 3090 and CUDA 13.2. These are decode rates
at short prefixes. A separate test crossing the first sparse row at
position 2,051 matched full BF16 logits, sampled IDs and final RNG state
across five KV formats.

The [longer prompts](../proofs/baselines/SPEEDUPS.md#longer-unbound-prompts)
use one sequence, the same pack and K8V5, with radix selection enabled
in both builds. Greedy decode rose from 206.48 to **215.87 tokens/s**
after 4,096 input tokens and from 206.43 to **215.14** after 16,384.
With the default binary selector, it rose from 202.48 to **210.15**
and from 195.13 to **201.88** respectively.
Both build orders reproduced the archived 65 full score rows per
prompt. The 64 timed steps start from a restored prefix.

The changes share one dense selection while every block fits, retain the
indexer keys for future sparse steps, and commit only the accepted live
tail after verification. The sparse path selects the cutoff with eight
warps. Single-token GDN uses one block per head. Warp routing and paired
MoE coefficients preserve the order of arithmetic. See the [kernel
results](../proofs/baselines/KERNEL_SPEEDUPS.md) and [proof scope](../proofs/COVERAGE.md).

The [revision replay](../proofs/baselines/REVISIONS.md) holds the base
pack, token sequence and cache mode fixed across builds. The
[checkpoint comparisons](../proofs/baselines/COMPARISONS.md) vary the
weights, execution backend and KV precision in separate steps.

On the [paired generation recheck](../proofs/baselines/PERFORMANCE.md),
Swift DFlash 2 gave 194.63 → 233.26 tok/s greedy (1.198×) and
193.53 → 219.50 sampled (1.134×). Suffix alone gave 0.966× and 0.969×.
These are six 192-ID trials per mode at K8V5, context 262144, with the
dense W8 overlay. Every sequence and final RNG state matched. The initial
1.205× greedy result did not sustain a strict 1.20× bound.

The [fast verifier](../proofs/baselines/FAST-VERIFY.md) is an approximate
option. With Swift dense W8 at context 8192, K8V5, radix and DFlash
depth 4, it improved the six-prompt median by 7.8%. Scores changed
on every prompt. Four continuations diverged within 128 generated IDs.
Leave `--fast-verify` off for exact greedy verification.

### Batched decode

With eight workers, the [batch comparison](../proofs/baselines/WORKERS.md)
measured 222.39 → 331.84 predictions/s for Unbound v1.4 and
193.71 → 335.80 for Swift dense W8. Those are aggregate rates against
the same paged workers running serially. The fixture uses context 128,
radix QSA, K8V5 and 32 greedy decode inputs per worker. On all four
packs, every timed trial matched the greedy IDs and final BF16 score
rows. The untimed checks compare the intermediate rows too.

### Native MTP

The former MTP layer read unwritten history after target prefill. The
[cache probes](../proofs/baselines/WORKERS.md) show a difference in
proposal scores even with the same committed prefix. The corrected
version starts an independent KV chain on every proposal block and
uses absolute RoPE positions. The target and drafter have separate
hidden buffers. The two older Unbound timing sweeps describe the former
proposal policy.

The [current sweep](../proofs/baselines/PERFORMANCE.md) used K8V5,
radix QSA, chunk 512, context 8192 and three 128-ID greedy generations
per pack on a 300 W RTX 3090. Each entry is the harmonic mean of the
three reported rates in tok/s. The suite counts 128 IDs in the time
to decode 127 transitions. All 15 hashes per pack match the corresponding
[serial IDs](../proofs/baselines/CONTINUATIONS.md).

| Pack | Serial | MTP 1 | MTP 2 | MTP 3 | MTP 4 |
|---|---:|---:|---:|---:|---:|
| Unbound v1.4 W4 + PLE W8 | 226.17 | 205.76 | 177.61 | 148.57 | 123.77 |
| Base W4 | 225.46 | 206.58 | 166.11 | 133.69 | 109.52 |

For these inputs use `--mtp 0`. The extra work for drafting and verifying
outweighs the reduction in target calls on both packs.

### Unbound v1.4 suffix lookup

The [suffix replay](../proofs/baselines/UNBOUND-SUFFIX.md) used K8V5,
two static 262,144-position workers, one active request and no MTP or
DFlash. For these short prompts the serial median was 223.73 tokens/s.
Suffix lookup reached 219.82 tokens/s, or 0.982×. All 36 timing ratios
were below 0.988. Each trial timed 381 decode transitions, excluding
the first ID on each prompt. The greedy and seed-42 sampled IDs matched
their respective controls. With other workloads, especially long repeated
passages, measure acceptance and elapsed time again.

### Fixed-input controls

The [two-order replay](../proofs/baselines/README.md#checking-a-new-change)
of `9b4d3db` and `5350d83` reproduced all 256 score rows per KV mode.
For the same 127 forced decode steps, the ratio of median elapsed times
was 1.0201× with BF16 KV and 1.0195× with WHT4. All 100 WHT4 ratios
exceeded 1.01. The BF16 minimum was 1.00425. The control is the base W4
pack with speculation off, on a single RTX 3090 at 300 W. The result does
not isolate one of the several changes in that commit.

Since `ce87479`, eligible prefill chunks use Tensor Cores automatically.
`--tensor-prefill` remains accepted for compatibility. On the Swift pack
without a dense overlay, the [128-token prefill comparison](../proofs/baselines/PREFILL.md)
measured 1.218× with BF16 KV and 1.209× with K8V5 for the combined
GDN and expert changes. Scores started to diverge at 32 tokens.
The [four-prompt K8V5 panel](../proofs/baselines/SWIFT-HISTORY.md)
kept 122 of 128 top picks. Restoring both former dispatches recovered
all 128 rows byte for byte.

For the 256-expert router, the cooperative decode kernel and its
eight-warp verification path agree byte for byte on the two synthetic
inputs with routing enabled in `test_decode_reductions`. The one-warp
path changed 177 and 190 of 256 scores and changed the top-eight weights
on both inputs. The largest score difference was 2.98e-8. A separate
cancellation case with contributions 1, 2⁻²⁴ and −1 at features 0, 256
and 512 changes the winning expert from 8 to 0. See the
[binary32 proof](../proofs/Binary32.lean). The fallback now uses the
decode reduction order and `match_decode` takes priority over the
single-token shortcut. Ordinary one-warp routing remains available.

## Two-worker context check

Run `python3 -u qwen4/tests/check_dual_context.py PORT` against a freshly loaded native Qwen4 server with `--ctx 262144 --parallel-text --prefill-chunk 512 --mtp 0 --reuse-prefix`. Reserve both workers for this test. It replaces cached prompts and can take several minutes. Two greedy requests retrieve distinct codes placed a quarter and three quarters of the way into repeated padding. Edits leave eight and then one generation slot on each worker. The check requires aligned prefix hits, identical exact retries and HTTP 400 when no slot remains. This synthetic test measures capacity and simple retrieval only.

## BF16 vision projections

The shared 64×64 Tensor Core kernel tiles the inner dimension in groups of 32 and handles the 4304-wide MLP tail. Attention retains its BF16 rounding steps. On the RTX 3090, `tests/test_vision.cu` with `qwen4-35b-a3b-vision.vbin` produced identical embeddings to revision `ce87479` for the 256×256 gradient (RMSE 0). Streamed and resident weights also matched bit for bit.

The December 16 paired run measured **16.371 → 10.027 ms** for a resident
encode (1.63×, five pairs, five synchronized encodes per build and pair).
`test_vision_linear` also matched the old WMMA projection on 310 shapes.
The [upstream vision comparison](../proofs/baselines/VISION.md) fails the
0.995 minimum row cosine requirement both before and after tiling.
Transformers on CPU and CUDA also disagree with one another on this image.

## Swift Qwen4 on SM86

[Swift Qwen4-35B-A3B](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B/tree/b4be5d497ee6c2ac6312aa32f88fdfead364422e)
is a reasoning fine-tune. Its published task-time results include changes in
generated token count. The launcher has a single multimodal profile for the 24 GiB RTX 3090.
Both workers have 262,144 positions, independent recurrent state and
an independent KV cache with INT8 keys and rotated 5-bit values (K8V5).
They share W4A16 routed experts, W8 GDN/QSA projections, W8 shared expert
projections and a W8 host-mapped PLE table. Radix QSA and prefix reuse are
enabled. Both workers share one DFlash 2 drafter with two proposals and
independent state. MTP and suffix lookup are off. Tensor prefill selection
is automatic. The server defaults
to `xhigh`, temperature 1, top-p 0.95, top-k 20 and no penalties.
Clients can override `reasoning_effort` per request.

For image requests the primary worker streams the shared Qwen4 BF16 encoder
from pinned RAM with `--vision-host`. The local launcher expects
`/data/development/llama-serving/qwen4-cuda/qwen4-35b-a3b-vision.vbin`.
The largest layer needs 40.51 MiB of temporary GPU storage in addition to
image activations. Text requests skip these transfers. Use inline base64
`image_url` data URLs. Run `qwen4/build/test_vision PATH_TO_VBIN` to
compare streamed and resident embeddings byte for byte.

The [eight versus sixteen expert study](experiments/swift-routing/README.md)
compared the trained router, sixteen normally weighted experts and
sixteen with per-token rescaling. The daily profile keeps eight. It
passed 22/24 local Python programming tasks in 122 seconds at xhigh.
The rescaled variant passed 18/24 in 136 seconds and plain sixteen
passed 23/24 in 153 seconds.

### Selecting Swift or Swift Heretic

Run `make all && make check` on the AX GPU before loading the full model.
Use `scripts/with-gpu` for private runs on the RTX 3090. It suspends the
production worker for the lifetime of the command and restores it on exit.

For a single resident process with both profiles, run
`scripts/with-gpu qwen4/swift.sh both serve --port 18749` with the tested
binary installed in `qwen4/build/`. The launcher verifies both W8 files.
Use the exact HTTP model IDs `swift-qwen4-35b-a3b` for unmodified
[UkisAI Swift](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B)
and `swift-qwen4-35b-a3b-heretic` for the
[OS-Software edit](https://huggingface.co/OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic).
Here Stock means the published Swift fine-tune, with no extra adapter.
A missing or unknown ID gets HTTP 400 before tokenization or worker selection.

The two immutable weight views share the W4 experts, W8 PLE, token and
head weights, and every identical dense projection. Comparing packed bytes
and scales at startup leaves 44 of 210 dense projections private to Heretic.
That costs 210,862,080 additional device bytes (201.09 MiB), saving
1,216,184,320 bytes compared with two dense copies. Each profile owns its
workers, CUDA graphs, recurrent state, decode queue and host prefix cache.
The six workers (three per profile) return KV pages to one common allocator
when a request finishes. Each request can use 307,200 positions. All active
requests share 327,680 positions, leaving room for 20,480 more tokens during
one full-window request. The 6 GiB host prefix budget splits equally so that
each profile can retain a full-length aligned checkpoint. Image prefill is
serialized across profiles to bound scratch memory.

Exact DFlash verification uses each worker's own CUDA stream. Previously,
three or more simultaneous requests could silently enter the packed Tensor
Core verifier, changing rounding and greedy output. The packed path now
requires `--fast-verify`. Normal one-token decode batching stays enabled.
Run `python3 qwen4/tests/check_swift_peer.py --port 18749` against a fresh
dual server to compare both IDs with their separate controls under load,
check prefix isolation and test concurrent red and blue images.

For single-profile controls, omit the profile name for original Swift.

```sh
qwen4/swift.sh heretic prepare  # prepares and verifies both overlays
scripts/with-gpu qwen4/swift.sh swift generate "Explain warp divergence" --seed 42
scripts/with-gpu qwen4/swift.sh heretic generate "Explain warp divergence" --effort off --seed 42
scripts/with-gpu qwen4/swift.sh heretic serve --port 18749
```

In single-profile mode the server advertises the selected Hugging Face model ID. Each launch verifies its overlay's SHA-256.
Preparation also verifies the shared pack, tokenizer and DFlash 2 files.
The [Heretic edit list](https://huggingface.co/OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic/blob/957ef262b83d3512d6b193741c1046c667105d21/NOTICE.txt)
covers attention output and shared expert down projections in layers 18–39.
The builder uses curl range requests for those 44 BF16 matrices from five
shards, requantizes them and atomically installs `swift-eval/heretic.w8`
alongside `dense.w8`. Both use the pinned Swift W4 pack. Published Swift
measurements above apply to the original overlay only.

Both profiles inherit [Swift's xhigh default](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B).
The [Heretic usage guide](https://huggingface.co/OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF)
gives separate settings for direct answers. Use `--effort off` or HTTP
`"enable_thinking": false`. Explicit HTTP sampling parameters take priority.

| Mode | Temperature | Top p | Top k | Min p | Presence penalty | Repetition penalty |
|---|---:|---:|---:|---:|---:|---:|
| Thinking | 1 | 0.95 | 20 | 0 | 0 | 1 |
| Off | 0.7 | 0.8 | 20 | 0 | 1.5 | 1 |

The launcher samples up to 32,768 new tokens by default. Override with
`--max-tokens`. Raw `qwen4-cuda --prompt` remains greedy unless given
`--sample`. The launcher keeps `bench` greedy.

#### Resident profile selection on 2027-01-01

On the RTX 3090 (24 GiB, 300 W, SM86) both published Swift overlays
scored 23/36 in the seeded short-answer fixture from
[`quality_swift.py`](tests/quality_swift.py), versus 22/36 for the
original upstream W4 pack. Thinking was disabled and penalties were zero.
At temperature zero with `xhigh` and a 2,048-token limit, both Swift profiles
solved the 12 Python expressions that all three missed with thinking off.
Upstream Qwen4 solved 9/12. This is a small task-specific sample.

With four resident workers and a 307,200-token paged pool, both K8V5 and
INT8 gave 23/36 on both profiles. Median end-to-end throughput on six
257-token counting streams was 527.33 versus 526.92 tokens/s respectively.
K8V5 left 562 MiB more free at startup. See the
[forced-token comparisons](experiments/swift-gptq/README.md#weight-and-kv-sweep-on-2026-12-12)
for the choice of dense W8 over W4. Both independent Swift benchmark
suites (8,192 context, K8V5, radix QSA, DFlash 2 shortlist) passed the sparse
replay test and all 21 serial and speculative rows per profile.

The table measures total reply tokens divided by wall time for six
simultaneous 64-token LRU-cache requests, split evenly across profiles.
Each burst used a barrier, seed 42, temperature zero, thinking off and the
default presence penalty. Values are medians of repeated bursts in one
reservation, including queue time. Cold first token uses two 8,240-token
prompts. The resident trials have a 307,200-token shared pool.

| Workers per profile | Prefill chunk | Adaptive draft ceiling | Six requests, tokens/s | Last first token, ms | Cold 8K, ms |
|---:|---:|---:|---:|---:|---:|
| 3 | 1,024 | 5 | 370.8 | 118 | 1,567 |
| 4 | 512 | 5 | 347.9 | 123 | 1,706 |
| 3 | 512 | 5 | 357.5 | 122 | 1,679 |
| 3 | 1,024 | 3 | 354.6 | 120 | 1,579 |
| 3 | 1,024 | 7 | 352.2 | 118 | 1,574 |

At eight simultaneous requests the four-worker pools returned the last
first token in 163 ms instead of 1,099 ms. Three per profile gave the
better six-request result and faster prefill. An eight-worker trial with
1,024-token chunks and the old packed verifier left just 133 MiB before
image encoding and failed the 1,024-pixel test. The dual launcher reserves
extra KV space for concurrent use as described above. Use the checks in
[`check_swift_peer.py`](tests/check_swift_peer.py) on a fresh server to
recheck identity, both verification paths and images.

#### Swift pair verification on 2026-12-19

On the RTX 3090, build `6b10ff5` ran `qwen4/swift.sh PROFILE bench --bench-suite`
sequentially for each overlay with K8V5, `--ctx 262144`, xhigh, W4 routed
experts, W8 dense and W8 PLE. Each suite reported EXACT for all 30 greedy
prompt rows and the radix QSA check. Parity is relative to each overlay's
own serial output. The two overlays produced different token hashes.

| DFlash 2, two drafts, 128 tokens | Chat tok/s | Code tok/s | Math tok/s |
|---|---:|---:|---:|
| Swift | 207.2 | 237.9 | 256.7 |
| Swift Heretic | 189.0 | 218.0 | 249.2 |

These are single-run decode measurements. They exclude prefill and do
not measure answer quality or sampled HTTP throughput.

The development volume also holds k3s images. Fresh preparation needs
148 GiB plus 20% of the volume kept free. It uses `hf`, `uv` and the built
engine. A cached pack, tokenizer, verified overlay and verified drafter skip network
and quantization. With an existing pack and a missing overlay, only the
index and seven source shards are needed. Reserve the GPU before running
a benchmark or server and restore the serving deployment afterward.
The local launcher also checks available host RAM and inherited cgroup
v2 memory limits before loading. It budgets 24 GiB for the 19.85 GiB PLE
table, CUDA staging, drafter and working memory, plus 2 GiB for the
server's host cache and 1 GiB for the vision pack. Run `python3 qwen4/swift_memory.py` before direct
benchmark invocations. The check is a snapshot. Concurrent jobs can
consume the remaining memory during a run.

```sh
make all && make check
qwen4/swift.sh prepare
qwen4/swift.sh bench
qwen4/swift.sh serve --port 18749
# From another shell
python3 qwen4/tests/check_swift_vision.py
python3 qwen4/tests/bench_swift_parallel.py 18749
python3 qwen4/tests/bench_swift.py 18749 128 4096 16384 65536
```

### Swift mixed precision and concurrent streams

On 2026-12-12, the [weight and KV sweep](experiments/swift-gptq/README.md#weight-and-kv-sweep-on-2026-12-12)
measured 0.1273 nats mean KL and 67/78 greedy matches against CPU BF16
for the selected W8/K8V5 combination on a single coding trace, versus
0.2524 and 62/78 with the original W4/WHT4 setup. With W4 weights fixed,
K8V5 matched 123/128 BF16-cache choices across four short prompts.
That small panel cannot establish general superiority over INT8 (122/128).
K8V5 saves 480 MiB per 256K worker compared with INT8 KV.

The serving loader substitutes W8 projections directly into the device pool.
This avoids holding 691 MiB of superseded W4 weights. Each worker also reuses
scratch across PLE, GDN, QSA scores and MoE, tiling long score rows as needed.
The single-load `--qualify` check matched all 127 full-vocabulary rows for
each of four KV modes byte for byte. At `8fedab5` on SM86 with CUDA 13.2, 300 W, the
17.69 GiB of GPU weights and 19.85 GiB host table left 650 MiB of GPU memory
free **after** both 256K workers had captured greedy and sampling graphs
and saved short resident prompts. This is an allocation and replay check.
The host cache saves the longest whole-chunk prefix within its 2048 MiB
budget when a full checkpoint would be too large.

### Swift DFlash 2

This profile uses [RadixArk DFlash 2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7)
with `--dflash2-drafts 5 --dflash2-shortlist --mtp 0`. The loader quantizes the
five-layer drafter's linear projections to W4A16 in groups of 128. The
proposal head scores the first 98,304 IDs. Every anchor can still use the
full predecessor table and the target verifies against all 248,320 IDs.
Text outside the shortlist can reduce acceptance.

The drafter always proposes five tokens, since its cost barely depends on
depth. `DraftSchedule` then verifies only the first k. Each proposal comes
with its softmax over the 16 candidate path scores, which tracks real
acceptance closely (0.5 accepted 47% of the time, 0.7 64%, 0.9 or more 97%).
The schedule picks the k that maximizes expected tokens minus 0.36 tokens
per extra millisecond of verification. k = 0 runs a plain step. Drafting
that keeps losing to plain decoding pauses for 8 to 64 steps. In a
simulation where every draft is rejected this costs about 2%. The choice
cannot change the output, only how many rows are verified.

Measured on 2026-12-25 on the RTX 3090 with K8V5, radix QSA and dense W8
over HTTP, against the previous release with two fixed proposals. Text was
identical for every request. The first two rows use `--ctx 32768`, six
prompts of 512 tokens, one greedy and two sampled runs each (temperature
0.7, top-p 0.9, top-k 40). The last row uses the serving configuration
(`--ctx 262144`, two workers, vision, prefix reuse) with 36 to 30,351
prompt tokens, alone and two at a time.

| Workload | Previous tok/s | Current tok/s | Change |
|---|---:|---:|---:|
| Greedy, 6 requests | 267.1 | 301.1 | +13% (9 to 20% per request) |
| Sampled, 12 requests | 259.3 | 293.5 | +13% (7 to 18% per request) |
| Serving configuration, 12 requests | | | +9 to 29% per request |

GPU memory after the serving run was 23,884 MiB, 108 MiB more than before.
`--bench-suite` (`--ctx 4608`, 128 greedy tokens) reported `parity=EXACT` on
every row. Medians of three runs:

| Tokens/s | Two proposals | Adaptive, up to five |
|---|---:|---:|
| Chat | 277.8 | 282.4 |
| Code | 319.0 | 371.6 |
| Math | 345.2 | 390.7 |

The drafter's W4 projections are stored as tensor core fragments
(`qwen4/src/dflash2_linear.cuh`). Q, K and V share one launch, as do gate, up
and SiLU, and the output projections include the convolution and residual
that follow. A drafter layer went from 18 launches and about 140 µs to 12
launches and 82 µs at six rows. Committing accepted tokens takes four launches
instead of 17.

Tried and dropped: drafting with the target's own random draws accepted fewer
tokens on all four sampled prompts. Reading only the high nibbles of the output
head and recomputing the survivors is not worthwhile, because with a bound that
guarantees the result nearly every row survives for the top 20. Copying the
codebook rows in one batch and using 16 attention warps made no difference.

The measurements below are from earlier builds with fixed proposals.

On 2026-12-12 at `66dde35` the RTX 3090 at 300 W, CUDA 13.2, radix QSA, W4 routed
experts, W8 projections and PLE, K8V5, `--ctx 8192`, `xhigh` produced
these greedy rates. Each cell covers a single 128-token generation,
excluding prompt processing. Depths in parentheses indicate the best
MTP setting among 1 to 4. The best DFlash depth varied by task.

| Tokens/s | Target | Best MTP | DFlash 1 | DFlash 2 proposals | DFlash 3 | DFlash 4 | DFlash 7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Chat | 185.4 | 194.3 (1) | 202.1 | 187.4 | 172.0 | 146.3 | 104.4 |
| Code | 177.2 | 201.2 (1) | 200.1 | 217.9 | 217.3 | 197.2 | 170.4 |
| Math | 186.3 | 206.8 (1) | 209.5 | 218.6 | 207.3 | 187.1 | 153.6 |

All 30 `--bench-suite` rows, including MTP depth zero, reported
`parity=EXACT`, as did sparse verification, restore and rollback. The
same 30 checks also passed separately with the original W4 projections,
WHT4 KV and full DFlash vocabulary. Each suite compared against its own
target. MTP and suffix remain available as offline controls for Swift.

The [qualification run](experiments/swift-gptq/README.md#weight-and-kv-sweep-on-2026-12-12)
used the 262,144-token profile with short prompts. It timed one stream
at a time on chat, code and math with `xhigh`, then Portuguese, JSON and
counting with reasoning off. Each generated 192 tokens, timing the last
191. Sampled requests used seed 42, temperature 1, top-k 20, top-p 0.95
and no penalties. Each rate is total timed tokens divided by total
decode time across the indicated prompts, rounded from per-run rates.

| Tokens/s | Plain | Suffix only | DFlash with pauses, two proposals |
|---|---:|---:|---:|
| Greedy | 180.7 | 179.8 | 223.2 |
| Sampled | 178.1 | 179.2 | 207.8 |
| Both | 179.4 | 179.5 | 215.2 |

All 12 DFlash outputs and all 12 suffix outputs matched plain token IDs
and final RNG state. DFlash improved all 12 in this run, with the largest
gains on counting. These single trials include warm-up variation and
cannot predict gains on an arbitrary conversation.

Two- and three-row verification specialize the W4 and W8 projections
and use the target's fused MoE arithmetic. Commit launches for the 30
GDN layers fell from 60 to two. Sampled verification batches candidate
copies and consumes draws only through the accepted prefix and correction.
The 2,048-token sliding-window attention uses 32 warps per head and
vectorized KV loads. The compiler reported 63 registers per thread
for this draft kernel and at most 52 for the short projection kernels,
all with zero spills. Only draft proposals use this attention reduction.

Both workers share 135.3 MiB of GPU weights and 169.2 MiB of mapped BF16
selector rows. Each has its own scratch and 10.3 MiB KV ring. With a
2,591-token prompt, both 256K allocations, both resident checkpoints
and greedy and sampled graphs, 356 MiB remained free. Exact, aligned
and host restores reproduced the rings on both workers. The four
127-row full-vocabulary logit checks still matched byte for byte.

### Swift prompt processing and follow-ups

On the same RTX 3090, each worker can retain the final prompt for an exact
retry and the last completed 512-token boundary for edited or extended
prompts. A checkpoint contains the GDN and PLE states and indexer tails.
KV and complete index blocks stay in place. The exact entry also saves
logits for resampling. The two entries cost about 124 MiB per worker
plus 21 MiB when DFlash rings are included. At `9f3e769`, before adding
the drafter, the two-worker qualification run left 600 MiB of GPU memory
free with 2,079 prompt tokens, both saved states and both graph types.
The scheduler compares only idle workers, favors exact hits,
then chooses the longest usable prefix. The primary still owns the host
LRU. A worker can overwrite a conversation on a miss.

Use an idle server with two workers. The long case requests two cold
prompts, checks each against a solo replay, then repeats the pair three
times and extends both prompts separately. Prefix hits on the extensions
must match the largest whole-chunk boundary. Use `--baseline` with the
older server to measure missed extensions. From inside llama-swap use port
8080 and `--llama-swap` to exercise its authenticated Swift route.

```sh
python3 qwen4/tests/check_swift_vision.py
python3 qwen4/tests/bench_swift_parallel.py 18749 --padding 8192
# Two complete sampled replies at the daily defaults, seed 42
python3 qwen4/tests/check_swift_vision.py
python3 qwen4/tests/bench_swift_parallel.py 18749 --sampled
# Long stress run on an idle server with the default 2 GiB host cache
python3 qwen4/tests/check_swift_vision.py
python3 qwen4/tests/bench_swift_parallel.py 18749 --padding 261632
```

### Swift through llama-swap

On 2026-12-12 the authenticated loopback endpoint on the RTX 3090 used
the 300 W profile with +1,500 MHz memory offset, CUDA 13.2 and two
262,144-token workers. All builds used the same W4 routed experts,
W8 dense projections and PLE, K8V5 and radix QSA. The second build
includes the prefill and cache changes at `9f3e769` and DFlash 2 at
`66dde35`. Build `6f8c44a` also includes the K8V5 attention changes below.
Build `68e0fee` adds the draft selection and expert prefill changes.

Two different counting prompts used temperature zero, no penalties,
reasoning off and 257 output tokens per stream. Each solo rate measures
the last 256 tokens from first content to completion. Concurrent rates
are medians over three pairs with full cache hits. Combined throughput
includes HTTP and time to first content. Concurrent output text matched
solo replay and both streams overlapped. Repetitive counting favors
speculation. See the mixed prompts above for a separate decode test.

| Build | Prompt tokens A / B | Solo tok/s A / B | Concurrent tok/s A / B | Combined tok/s |
|---|---|---:|---:|---:|
| `8fedab5` | Short | 189.4 / 189.1 | 110.4 / 110.4 | 221.6 |
| `66dde35` | Short | 268.8 / 269.3 | 159.1 / 158.8 | 318.3 |
| `6f8c44a` | Short | 275.0 / 276.1 | 160.5 / 160.3 | 321.7 |
| `68e0fee` | Short | 275.4 / 276.3 | 159.9 / 159.8 | 320.7 |
| `8fedab5` | 8,250 / 8,255 | 167.7 / 168.2 | 103.1 / 103.1 | 206.8 |
| `66dde35` | 8,250 / 8,255 | 249.6 / 249.7 | 148.8 / 148.8 | 297.3 |
| `6f8c44a` | 8,250 / 8,255 | 260.3 / 260.6 | 152.4 / 152.4 | 305.5 |
| `68e0fee` | 8,250 / 8,255 | 263.7 / 263.5 | 153.1 / 153.1 | 307.0 |
| `66dde35` | 261,692 / 261,697 | 222.3 / 222.5 | 133.7 / 133.7 | 259.8 |
| `68e0fee` | 261,692 / 261,697 | 231.1 / 231.2 | 135.1 / 135.0 | 265.8 |

At `66dde35`, first content for the cold 8K requests arrived in 15.006 / 15.049 s,
previously 15.826 / 15.802 s. A short edit followed by one generated
token took 80 / 82 ms with 8,192 reused tokens on each worker. The
previous build took 101 ms / 7.273 s and reused 8,192 / 0 tokens.
A separate cold switch from Unbound to Swift, including a 16-token
arithmetic answer, took 26.653 s. Both Swift aliases reused all 39
prompt tokens and produced the same seeded result as the canonical ID.

At `6f8c44a`, the same cold 8K requests took 14.261 / 14.143 s to first
content and both edits took 77 ms. A switch from Unbound to Swift and
the same 16-token completion took 20.283 s. Concurrent seeded responses
in Portuguese and Python matched solo responses, including with different
penalties. Changing the seeds changed both answers. The API also passed
the tool call, in-batch stop and over-capacity request checks.

At `68e0fee`, the two cold 8K requests took 13.387 / 13.119 s to
first content and edits took 77 ms each. Switching models and returning
the same arithmetic completion took 31.100 s. Host memory pressure and
filesystem cache residency varied between switches. Both aliases reused
all 39 tokens in 66 ms each. The seeded, tool, stop and capacity checks
passed again.

At `66dde35`, two near-full prompts used repeated padding. Cold first content took
566.916 / 565.127 s. Both edits hit 261,632 tokens and took 146 / 158 ms
for a one-token response. GPU memory free after the run was 359 MiB.
With one through eight slots left on each worker, requests for 16 tokens
stopped at exactly 262,144 total tokens and produced identical retries.
A shorter 235,565-token prompt hit the primary's 228,864-token checkpoint
in the 2 GiB host pool and finished in 8.093 s. A prompt over capacity
returned HTTP 400. These checks establish capacity and replay behavior.
They do not measure long-document retrieval accuracy.

At `68e0fee`, simultaneous cold requests for those two near-full prompts
took 511.205 / 508.768 s to first content. The average fell by 56.0 s
(9.9%) from `66dde35` across one pair per build. This comparison includes
both the K8V5 attention and expert changes. Edits reused 261,632 tokens
on each worker and took 143 / 147 ms for one generated token. With
one through eight slots left, all 16 boundary requests stopped at the
window limit and all 16 retries matched. The shorter prompt recovered
228,864 of 235,565 tokens from the host cache in a 7.234 s request.
The GPU still had 359 MiB free after the test.

### Two sampled Swift requests

At `68e0fee`, `--sampled` used the deployed defaults, including `xhigh`,
and seed 42. The Portuguese prompt asks how trees cool a street. The
Python prompt asks for an interval merge function with tests. Both
reached EOS within the 4,096-token cap. The first streamed text, including
reasoning, arrived after 114 / 102 ms with both prompts uncached. The
test then timed each request alone and three simultaneous pairs with
cached prompts. Visible text, reasoning hashes and generated token counts
matched the initial responses every time.

| Prompt | Input tokens | Generated incl. reasoning | Solo seconds | Solo tok/s | Concurrent tok/s |
|---|---:|---:|---:|---:|---:|
| Portuguese | 63 | 515 | 2.862 | 179.6 | 103.1 |
| Python | 50 | 2,394 | 11.384 | 210.2 | 174.6 |

The median pair took about 13.71 s including first-token latency, or
212.2 tok/s combined. The solo requests totaled 14.25 s. The streams
overlapped for 4.97 s, then the longer Python response ran alone.
Per-stream decode rates cover the entire response after the first text
delta. Summing them would overstate actual throughput. This measures one
pair of prompts with unequal answer lengths, without grading the answers.

### W8 prefill and sparse scoring

Isolated kernel timings in microseconds, SM86, CUDA 13.2, 300 W, median of
five samples. All output elements matched the original kernels. Input
projection tiles use the same BF16 round and FP32 accumulator order. The
sparse score kernel loads four adjacent BF16 elements per lane, reuses a
key for four prefill rows and retains the query in registers during decode.

| Operation | Before | After |
|---|---:|---:|
| W8 input projection, 512 rows, 8192 × 2048 | 529.7 | 355.8 |
| W8 output projection, 512 rows, 2048 × 4096 | 310.0 | 216.8 |
| QSA scores at 262,144, 128 rows | 5278.3 | 3222.2 |
| QSA scores at 262,144, one dynamic row | 51.0 | 30.3 |

The W8 kernels used 40 registers for 16 rows and 56 for 32 and 64.
Score kernels used 36 registers for one row and 39 for four. All had
zero spills. The attention timing excludes top-k and GQA. It measures
only scoring at the indicated position. The benchmark uses synthetic
BF16 inputs and a 128-row score tile.

### Swift K8V5 attention

On 2026-12-12 the same SM86 setup ran CUDA event measurements on
synthetic K8V5 data. Each row shows median microseconds over five
samples, with 2,051 selected positions, 16 query heads and two KV heads.
The split and merge rows use 40 splits and exclude indexer selection.

| Operation | Previous | Optimized |
|---|---:|---:|
| Prefill, 64 rows | 960.83 | 697.86 |
| Split, one decode row | 52.91 | 20.03 |
| Merge, one decode row | 9.50 | 3.75 |
| Split, three verification rows | 66.89 | 31.02 |
| Merge, three verification rows | 10.55 | 4.30 |

Four query heads share each unpacked KV pair in prefill. During short
verification, eight warps unpack eight positions into alternating tiles.
The merge computes the rescaling factors in parallel and accumulates
the 40 partial sums in the original order. The compiler reported
112, 40 and 44 registers for prefill, split and merge with zero spills.
Both flat and paged tests matched BF16 output and FP32 split buffers
byte for byte, including masked positions, empty splits and partial tiles.

The mixed 12-prompt qualification above now measured 193.6 tok/s plain,
188.0 with suffix and 222.3 with adaptive DFlash (230.9 greedy and
214.2 sampled). Both 256K workers retained their exact and aligned
checkpoints, with 356 MiB free. All token IDs and final sampling states
matched their controls. All 508 full-vocabulary logit rows and all 60
greedy hashes across the two 8K suites matched the previous build.

### Swift draft selection and expert prefill

On 2026-12-12 the RTX 3090 at 300 W, CUDA 13.2, ran isolated CUDA event
tests with synthetic inputs. Times are median microseconds per call.
Candidate selection includes both reduction stages over two rows.
Attention uses three rows, 16 query heads, two KV heads and a 2,048-token
window at position 261,777. Both use five samples. The expert tests
use nine interleaved samples of five calls, 256 experts, top eight and
the native 2,048 × 512 W4A16 gate and up projections.

| Operation | Previous | Optimized |
|---|---:|---:|
| Draft top 16, 98,304 IDs | 23.75 | 9.76 |
| Draft top 16, 248,320 IDs | 29.08 | 13.19 |
| Draft window attention | 34.62 | 30.19 |
| Expert gate and up, 32 rows, even routing | 299.0 | 294.7 |
| Expert gate and up, 256 rows, even routing | 1,564.3 | 1,456.7 |
| Expert gate and up, 512 rows, even routing | 2,975.9 | 2,655.2 |
| Expert gate and up, 512 rows, skewed routing | 2,901.4 | 2,757.0 |

Packing the BF16 score rank and inverted offset into one word allows
warp integer maximum reductions. Equal scores prefer the earliest ID,
including signed zeros. A final gather recovers the original score.
Scratch fell from 56 to 28 KiB per worker. Draft attention computes
the merge factors in parallel and retains the original summation order.
At 256 or more prompt rows the native expert kernel holds both packed
halves in registers and shares each unpack across three routes. It keeps
two routes for shorter prompts, where three took 368.2 µs at 32 rows.
The compiler reported 18 and 28 registers for the two vocabulary sizes,
20 for the merge, 56 for attention, and 56 and 72 for the two expert
kernels. All had zero spills. The kernel comparisons were byte-exact.

At `68e0fee`, the same 12 short generations measured 192.7 tok/s for the plain
target, 187.1 with suffix and 220.4 with adaptive DFlash (229.6 greedy
and 212.0 sampled). The previous DFlash run measured 222.3 tok/s, so
these kernel gains did not establish a further short decode speedup.
All 12 outputs and final RNG states matched the plain target for both
speculative methods. All 508 full-vocabulary rows matched, and the
dual-worker 256K graph and checkpoint test left 356 MiB free. Across
the two 8K suites all 60 greedy hashes matched `6f8c44a`, including
W4/WHT4 with the full draft vocabulary.

| Prompt | Greedy plain | Greedy DFlash | Sampled plain | Sampled DFlash |
|---|---:|---:|---:|---:|
| Chat | 194.4 | 197.9 | 193.5 | 196.3 |
| Code | 194.5 | 235.5 | 189.8 | 201.8 |
| Math | 194.3 | 229.6 | 187.0 | 204.0 |
| Portuguese | 194.0 | 211.4 | 191.5 | 194.1 |
| JSON | 194.5 | 245.7 | 192.6 | 222.7 |
| Counting | 194.3 | 271.8 | 191.9 | 269.7 |

Rates in tokens/s exclude prefill and the first of 192 tokens. Small
differences on sampled chat and Portuguese are within normal run variation.

### Earlier cache and concurrency measurements

On the RTX 3090 at 300 W, CUDA 13.2, 2026-12-12, the benchmark used
two short counting prompts with reasoning off, temperature zero and 257
output tokens per stream. It ran each prompt alone, then both together
three times with prefix reuse enabled. All concurrent replies matched their
solo text exactly. Content overlapped for at least 2.489 s per pair.
The per-stream rates exclude time to first visible content. Combined rates
include both requests from first submission through last completion.
These are median concurrent rates at the listed capacities. The prompts
did not fill the windows. Additional text requests wait for a worker.

| KV | Capacity per worker | Solo A/B tok/s | Concurrent A/B tok/s | Combined tok/s | Free GPU MiB after run |
|---|---:|---:|---:|---:|---:|
| INT8 | 131,072 | 163.0 / 162.3 | 102.8 / 102.8 | 206.3 | 1515 |
| WHT4 | 262,144 | 162.6 / 162.1 | 102.7 / 102.7 | 206.2 | 1211 |

### Swift W8 decode fusion

On 2026-12-12, the W8 path combined GDN inputs and convolution into one
kernel, QSA inputs and the indexer into one kernel, and routed W4 and shared
W8 expert operations into two kernels. This removed 310 launches per
single-token decode across 40 layers. BF16 rounding remains in the shared
gate, up and down projections. The sigmoid reduction retains the original
256-thread order. The four SM86 kernels used 42, 40, 80 and 42 registers
respectively, with no spills.

All 12 trace files and five KV panels matched their unfused counterparts
byte for byte. On the same RTX 3090 at 300 W with CUDA 13.2 and radix QSA,
the median of three forced 128-token runs after 128 tokens of prefill at
capacity 512 rose from 167.0 to 191.2 tok/s with INT8 KV and from 165.6
to 189.6 with WHT4. See the [sweep](experiments/swift-gptq/README.md#weight-and-kv-sweep-on-2026-12-12)
for the read-only parity command.

Using the same two short prompts and 128K per worker as above, INT8 KV,
no speculation, temperature zero and reasoning off, both fused runs gave
exact solo/concurrent text matches in all three pairs. Each pair consists
of two 257-token streams. The final run had 1,519 MiB free. Rates vary
between server starts. Neither run measured concurrent long prompt prefill.

| Build | Solo A/B tok/s | Concurrent A/B median tok/s | Combined median incl. TTFT |
|---|---:|---:|---:|
| Before fusion | 163.0 / 162.3 | 102.8 / 102.8 | 206.3 |
| First fused run | 175.4 / 182.2 | 107.1 / 106.8 | 214.0 |
| Final fused dispatch | 191.0 / 191.0 | 111.2 / 111.2 | 223.2 |

### Swift BF16 and GPTQ comparison, 2026-12-12

The [offline calibration experiment](experiments/swift-gptq/README.md)
compared the original Swift pack with two GPTQ variants on one held-out
coding trace. On the 300 W RTX 3090 with W4A16, W8 PLE, WHT4 KV, 512
positions and teacher-forced xhigh text, the combined shared and routed
gate/up candidate matched BF16 greedy top-1 on 65/78 response positions
versus 62/78 originally. Mean response KL fell from 0.25239 to 0.24876
nats. Including the prompt raised KL from 0.28538 to 0.31063. This mixed
result kept GPTQ out of the serving pack.

### Swift Python expression accuracy

The optional client presents a Python expression as a fenced print call,
asks Swift to trace subexpressions using zero-based positions and requests
only the predicted output. It never runs the expression. Start the normal
Swift server with `qwen4/swift.sh serve --port 18749 --prefix-cache-slots 2`.
In another shell run the client or the paired comparison.

```sh
python3 qwen4/swift_trace.py 18749 'sum([3, 8, 2, 4][1::2])'
for seed in 143 164 332 571; do
    python3 qwen4/tests/quality_swift.py 18749 --paired --case-seed "$seed"
done
```

On the RTX 3090 with W4A16 Swift, W8 PLE, WHT4 KV, 262,144 positions,
two workers and suffix speculation, both prompts used one sample with
`xhigh`, temperature 1, top-p 0.95, top-k 20, seed 42 and a 2,048-token
limit. Each set contains 12 random lists in the same Python slicing,
filtering and summation template. Exact text matches include formatting.
The first 36 cases informed prompt development and ran in separate
passes. The final 12 used fresh values and alternating requests.

| Case seed | Plain | Trace |
| --- | ---: | ---: |
| 143 | 8 | 11 |
| 164 | 8 | 9 |
| 332 | 9 | 12 |
| 571 | 10 | 11 |
| Total | 35/48 | 43/48 |

The first 36 took 34.3 seconds for plain requests and 41.2 seconds for
trace requests, excluding startup. Voting across up to three samples
tied the plain score at 25/36 and took 77.8 seconds. Switching to INT8 KV
also failed to improve seed 143 (7/12). The server defaults remain
unchanged. These results cover one expression template and one sampling
seed. They do not establish broader coding or reasoning gains.

### Earlier Swift short speculative decoding, 2026-12-12

On the 300 W RTX 3090 with CUDA 13.2, W4A16 Swift, W8 PLE, WHT4 KV,
radix QSA, `--ctx 8192` and `xhigh`, each row below is one greedy
128-token generation per built-in prompt. Rates exclude model load and
prompt processing. Tensor Core prefill was off. The instrumented DFlash
runs included host timers around the draft, verification and commit stages.

| Tokens/s | Chat | Code | Math |
| --- | ---: | ---: | ---: |
| Two drafts before GDN changes | 162.2 | 181.2 | 209.6 |
| Two drafts after GDN changes | 179.3 | 201.3 | 233.6 |
| Two drafts with experimental 32,768-ID prefix | 187.4 | 207.6 | 227.6 |

The verifier keeps each 128-cell state column in registers and replays
accepted updates across independent cells in parallel. The compiler
reported 185 registers for recurrence and 40 for replay, with zero spills
in both kernels. On four-draft math, mean commit time fell from 2.245 to
0.617 ms. Verification still took 14.089 ms per step. Even free drafting
and commits would yield about 260 tokens/s at 3.66 tokens per step with
that verifier.

The optional `--dflash2-shortlist` scores the first 98,304 token IDs in
the drafter. This is a static prefix inspired by the vocabulary selection
problem in [SpecVocab](https://arxiv.org/abs/2602.13836), whose method
selects IDs dynamically. The target scores the full vocabulary. Text
with many IDs outside the prefix can lose acceptance, especially across
languages. The 32,768-ID trial lost enough math tokens to erase its
extra projection savings and is omitted from the CLI.

| Release binary, tokens/s | Chat | Code | Math |
| --- | ---: | ---: | ---: |
| Greedy | 219.0 | 217.3 | 216.1 |
| Shortlist, one draft | 195.9 | 203.5 | 215.9 |
| Shortlist, two drafts | 187.6 | 209.0 | 242.2 |
| Shortlist, three drafts | 176.9 | 203.0 | 238.0 |
| Shortlist, four drafts | 163.0 | 199.2 | 226.2 |
| Shortlist, seven drafts | 127.4 | 155.2 | 203.2 |

All 15 DFlash cases matched greedy token IDs exactly. Sparse replay and
rollback passed. The DFlash benchmark covers depths 1, 2, 3,
4 and 7 in one model load. These tests used the original W4 projections.
On the separate 512-token sum-of-squares prompt below, the two-draft
shortlist ran at 238.1 and 234.0 tokens/s against 215.7 and 212.5 greedy.
The second pair produced byte-identical text after excluding the first
stdout line, which reports variable model load time. For the greedy
control omit all three DFlash options. Each command loads its own model,
so these gains apply to decoding and exclude startup.

```sh
cache=/data/development/model-cache
df=/data/development/llama-serving/qwen4-cuda/dflash2
# Bash array for the historical W4 benchmark only
base=(qwen4/build/qwen4-cuda --qbin "$cache/qwen4/swift-qwen4-35b-a3b-w4-ple-w8.qbin"
      --tokenizer "$cache/swift-qwen4/tokenizer-compat/tokenizer.json"
      --kv-cache wht4 --mtp 0 --effort xhigh --radix-qsa)
"${base[@]}" --bench-suite --ctx 8192 --dflash2 "$df" --dflash2-shortlist
"${base[@]}" --prompt 'Derive the sum of squares of the first n integers by telescoping consecutive cubes, then evaluate it for n=120.' \
    --ctx 8192 --max-tokens 512 --dflash2 "$df" --dflash2-drafts 2 --dflash2-shortlist
```

### Corrected expert routing and Tensor Core prefill, 2026-12-12

Grouped prefill used 256 threads to publish 257 offsets. The last offset
was unwritten, so expert 255 could be skipped or consume an invalid range.
The new regression test reproduced an untouched sentinel at offset 256
instead of 4,096. It now verifies every route exactly once for 16 and 256
experts. The fix applies to both modes. Earlier Swift measurements below
predate this correction. Their chat, code and math hashes changed after
the fix. Speculative parity alone could not detect a shared prefill bug.

In the historical builds before `ce87479`, the optional
`--tensor-prefill` path used the existing BF16 WMMA expert
kernels with FP32 accumulation, splitting each busy expert's 16-route
tiles across blocks. On 512-token chunks there are 4,096 routes for 256
experts. The down projection uses two splits starting at 256 tokens and
gate/up uses eight splits at 512. Shorter chunks keep the corresponding
scalar kernels. SM86 register counts are 44 and 56, with zero spills.
The thresholds come from timing skewed synthetic batches. At 512 tokens
the down projection fell from 2.22 to 0.86 ms and gate/up from 3.11 to
1.95 ms. At 128 tokens both Tensor Core paths lost to scalar.

| Swift, corrected routing | Default | With `--tensor-prefill` |
|---|---:|---:|
| Prefill 1,024 (tok/s) | 1,344.5 | 1,873.0 |
| Prefill 4,096 (tok/s) | 1,227.2 | 1,664.7 |
| Greedy decode after 128 (tok/s) | 217.4 | 216.2 |
| Greedy decode after 4,096 (tok/s) | 193.6 | 193.3 |
| HTTP cold 569 (s) | 0.458 | 0.350 |
| HTTP cold 1,082 (s) | 0.859 | 0.623 |
| HTTP cold 4,154 (s) | 3.490 | 2.480 |

Single runs on RTX 3090 at 300 W, CUDA 13.2, W4A16 Swift, W8 PLE, WHT4 KV,
radix QSA, text only. Repeat the following commands with the flag removed
for the corrected control. Run each engine separately on an idle GPU.

```sh
# Use the historical W4 base array and df path from the previous section
"${base[@]}" --bench-suite --ctx 8192 --dflash2 "$df" --tensor-prefill
"${base[@]}" --serve --host 127.0.0.1 --port 18749 --ctx 262144 --parallel-text --reuse-prefix \
    --spec-suffix --served-model-name ukisai/Swift-Qwen4-35B-A3B --prefix-cache-slots 2 --tensor-prefill
# On the private server with 262,144 positions and two workers
python3 qwen4/tests/bench_swift.py 18749 128 512 1024 4096
python3 qwen4/tests/check_live_prefix.py 18749 2
```

Both modes passed all 21 greedy comparisons with MTP and DFlash 2 and
the sparse replay/rollback check. The HTTP counting hashes matched across
modes. Tensor Core rounding changed the last token of the synthetic
4,096-context decode (279 vs 737). Keep the mode opt-in. No broad quality
comparison has been run.

### Research findings for Swift

- [Marlin](https://arxiv.org/abs/2408.11743) motivates amortizing unpack
  cost over small batches. Reusing unpacked weights for two to eight routes
  in the scalar down projection failed to improve our 512-token benchmark.
  Grouped Tensor Core prefill gave the gains above.
- [MonoMoE](https://arxiv.org/abs/2609.04244) schedules work around weights
  and fuses more of the expert pipeline. Its H200 FP8 numbers do not predict
  SM86 W4A16 performance. Test small verification batches first.
- [SpecVocab](https://arxiv.org/abs/2602.13836) reduces the draft vocabulary
  dynamically. Keep full target verification. At 3.66 emitted tokens per
  step, four-draft math ran at 198.6 tok/s against 215.9 greedy. Holding
  acceptance fixed requires about 8% less total step time to break even.
- [ReplaySSM](https://arxiv.org/abs/2610.13778) defers recurrent state
  writes. Its batch-256 results are a poor predictor for single requests.
  [TreeWY](https://arxiv.org/abs/2608.20961) targets branching verification.
  Swift already commits compact updates for a linear draft chain.
- [MoE-Spec](https://arxiv.org/abs/2602.16052) drops experts to constrain
  verification bandwidth. That can change the target and violates our
  exact greedy verification requirement.

### Swift decode and alternating prompts, 2026-12-11

The RTX 3090 at 300 W with CUDA 13.2 used the same W4A16 pack, W8 PLE,
WHT4 KV and radix QSA as `9b4d3db`. No vision weights were loaded.
The single-load suite below used 8,192 positions and the same base DFlash 2
drafter. Greedy decode after 128 and 4,096 prompt tokens rose from 211.2
and 189.4 to **216.3 and 193.8 tok/s** respectively. The 1,024-token
prefill measured 1,355.8 tok/s. Chat, code and math measured 219.0, 216.8
and 216.1 tok/s without drafting. All 21 sequence comparisons plus sparse
restore and rollback passed again.

The GDN decode kernel unrolls the sequential reductions and issues eight
state loads at a time. The MoE down projection now assigns one warp to
each of eight routed experts and the shared expert for two output channels.
The final weighted sum preserves expert order and BF16 rounding. The
kernels use 44 and 37 registers respectively with zero spills on SM86.

For the historical HTTP comparison, use the W4 server command above
without `--tensor-prefill` and run `python3 qwen4/tests/bench_swift_alternating.py 18749`. Pass
`--baseline` to the Python script for the old server. Both runs used
262,144 positions, two workers, suffix speculation, greedy decoding with
reasoning off and no penalties. After one request per prompt, the median
of six alternating requests (401 input and 32 output tokens each) fell
from **439.4 to 144.5 ms**. Response hashes matched across builds. The
test also checks seeded sampling against cold replay. On the separate
`bench_swift.py` counting test, cached 185- and 4,154-token prompts went
from 198.9 and 180.9 to 202.9 and 184.2 tok/s.

The 3.04× latency improvement requires reuse. Each idle worker can restore
one prompt and its logits, then generate a new response. That costs up to
62 MiB additional VRAM on the second worker. When both workers are idle,
a miss shorter than 512 tokens replaces the least recently used entry.
Longer misses prefer the primary for host checkpoint reuse. Busy workers
are skipped. Cold prompts still incur prefill.

### Swift measurements at `9b4d3db`

On the RTX 3090 at 300 W with CUDA 13.2, WHT4 KV, W4A16 weights,
W8 PLE, no vision, `--ctx 8192 --radix-qsa --effort xhigh` and the
base Qwen4 DFlash 2 drafter attached, the single-load suite measured
1,342.7 tok/s prefill at 1,024 tokens. Greedy decode measured 211.2 tok/s
at 128 tokens and 189.4 tok/s at 4,096 tokens. Use the historical W4 benchmark command above without
`--dflash2-shortlist` to include both draft lengths.

| 128 generated tokens, greedy | Target alone | Best MTP (depth) | Best DFlash 2 (drafts) |
|---|---:|---:|---:|
| Chat | 212.7 | 166.4 (1) | 130.0 (4) |
| Code | 211.1 | 167.2 (1) | 178.1 (4) |
| Math | 211.2 | 182.6 (2) | 174.5 (4) |

All rates are tokens/s. All 21 sequences matched the corresponding greedy
token IDs, including MTP depths 0–4 and DFlash 2 lengths 4 and 7. Sparse
replay and rollback also matched. The original verifier produced different
sequences on Swift. Verification now uses the decode projection arithmetic,
eight-warp router reduction, selected-logit normalization and fused
routed/shared experts for each row. Both learned drafters were off in
the launcher at that revision.

### HTTP comparison during tuning

An earlier build compared the original and radix selectors on the same
RTX 3090 with the Swift serving profile above and `--prefix-cache-slots 2`.
The speculative verifier was subsequently corrected. These measurements
describe that tuning run, while the suite above uses the final verifier.

| Prompt tokens | Cold request, original / radix (s) | Cached greedy decode, original / radix (tok/s) |
|---:|---:|---:|
| 185 | 0.146 / 0.147 | 203.3 / 199.3 |
| 4,154 | 3.478 / 3.508 | 181.6 / 179.9 |
| 16,443 | 14.293 / 14.552 | 175.2 / 177.1 |
| 65,595 | 60.869 / 61.391 | 153.2 / 170.4 |

The largest gain was 11.2% on the longest cached prompt. Cold requests
were slightly slower. Generated text hashes matched on this counting task.
Neither this test nor the greedy suite measures reasoning quality against BF16.

### Sparse selection

`--radix-qsa` uses four histogram passes over nonnegative scores and
emits blocks above the cutoff in index order, then cutoff ties in index
order. Short prefills use 256 threads per row. Long rows use 1,024 threads
and four-way loop unrolling. Captured graphs choose the launch size using
the allocated context and read the active position on device. Both radix
sizes use 40 registers and 8,208 shared bytes. The binary default uses
38 registers and 112 shared bytes. All three compiled without spills.

Both searches now use the same ordered emission. A zero of either sign
is tied. Invalid negative scores and NaNs follow valid scores. A warp
barrier protects the read of the shared rank before the next digit
update. CUDA racecheck flagged both radix sizes before that barrier and
reported zero hazards afterwards. The [Lean model](../proofs/Sparse.lean)
assumes synchronized histogram updates, counts and scans.

The [Unbound v1.4 replay](../proofs/baselines/SPARSE.md) shows why the
binary ordering changed. The original cursor reordered 2,080 sparse
rows despite selecting identical block sets. This changed 1,527 BF16
attention rows and a greedy prediction before a stop token in a code
prompt. The repaired binary and radix selectors agreed through all
2,240 rows on four inputs, including restore and partial rejection.

On the RTX 3090 at 300 W with CUDA 13.2, the [paired decode test](../proofs/baselines/PERFORMANCE.md)
used Unbound v1.4 W4, PLE W8, K8V5, one chat sequence, no draft and
512-token chunks. Capacity was prompt length plus 64. Each pair timed
the same 64 greedy decode calls with warm graphs, alternating order
across five pairs. Prefill, snapshot restore and score readback were
outside the timer. Each selector computed its own prefill snapshot and
65 full score rows before timing. The snapshots, rows and IDs matched
byte for byte.

| Prompt | Binary median tok/s | Radix median tok/s | Median gain | Lower bound across all 25 comparisons |
|---|---:|---:|---:|---:|
| 4,096 | 208.49 | 212.11 | 1.74% | >1.1% |
| 16,384 | 200.27 | 210.95 | 5.33% | >5.0% |

An earlier `make -C qwen4 bench-qsa-select` on the same device
measured 1,276.23 → 46.12 µs for one synthetic row at 262,144 positions
and 5,704.70 → 841.45 µs for 512 rows. The radix outputs matched CPU
partial sort. These times cover selection alone. `make check` also exercises
graph replay through full context and speculative acceptance, rejection
and snapshot restore across the first sparse row.

## Unbound HTTP prefill and retries, 2026-12-11

RTX 3090 at 300 W, CUDA 13.2, Qwen4-35B-A3B Unbound W4A16, W8 PLE, vision loaded,
`--ctx 262144 --kv-cache wht4 --mtp 0 --spec-suffix --parallel-text --reuse-prefix`.
Loopback HTTP, reasoning off, temperature zero, default penalties. Each pair
is the median of three cold requests and their immediate identical retries
with one output token. Times include tokenization and HTTP. These are
short prompts with the full context allocated.

| Prompt tokens | e2395629192f cold / retry (ms) | fbfee36329e5 cold / retry (ms) |
|---:|---:|---:|
| 177 | 156.4 / 156.2 | 139.2 / 0.6 |
| 561 | 488.4 / 67.4 | 442.9 / 0.6 |
| 1,074 | 914.1 / 71.1 | 834.0 / 0.6 |
| 2,098 | 1820.0 / 74.3 | 1678.0 / 0.7 |
| 4,146 | 3711.4 / 76.5 | 3456.9 / 0.8 |

All 15 digits matched the control. The primary restores the exact prompt's
mutable device state and logits before generating a new answer. A changed
727-token follow-up reused 512 tokens in 177 ms versus 559 ms cold.
The 32-token follow-up and seeded retry checks matched cold responses.
The overflow worker started cold in this measurement. For the same four prompts with 512
total output tokens, serial throughput including prefill went from 185.80
to 190.98 tok/s and concurrent SSE from 215.98 to 223.54 tok/s. Text,
finish reasons and counts matched. Single runs cannot establish a sustained
decode gain or token-ID parity.

Use `python3 qwen4/tests/bench_prefill.py PORT control.json --record` on the
private control once, then reuse the file without `--record` for candidates.
Use a fresh server for each run. Run `check_live_prefix.py PORT` separately
for changed turns, eviction and sampling.

The grouped gate/up kernel shares dequantization across two routes,
cutting register count from 146 to 64 with zero spills. Independent warps
compress index keys. Scoring skips rows where all blocks fit and uses
the active context during prefill. Synthetic tests compare the grouped
projection, index compression and dynamic score grid against references
through 262,144 positions. LM head unpack variants and Hyper-Connection
prefetch experiments showed no reliable benefit.

## Historical deployment and experiments

**Deployment update:** the user subsequently requested commit and deployment.
The tuned custom engine is now committed on `main` in `qwen4/` (the temporary
worktree was removed after verifying every source file matched the commit).
Strata was served through authenticated llama-swap as `qwen4-35b-a3b` / `qwen4`.
Live counting measured 449–460 tok/s; arithmetic, aliases, auth and
Qwen4 → Pi → Qwen4 switching passed. See `strata/README.md` for the
production-compatible binary, committed checksums and raw deployment evidence.
The sections below preserve the original pre-deployment experiment record.

## Optimization campaign: SM86 WMMA prefill, fused HC, split-K GQA, grouped MoE (2026-12-05)

Same RTX 3090 24 GiB (300 W limit, driver 595.91.07, CUDA 13.2), same
`qwen4-35b-a3b-w4.qbin`, INT8 KV, `--ctx 8192`, greedy decoding.

| Benchmark | Pre-campaign (`743931d`) | Round 1 (`260bb9b`) | Round 2 (current) | Total speedup |
|---|---:|---:|---:|---:|
| Prefill `pp=128` | 420.3 tok/s | 1,121.2 tok/s | **1,167.3 tok/s** | **2.78x** |
| Prefill `pp=1024` | 415.7 tok/s | 1,236.0 tok/s | **1,399.4 tok/s** | **3.37x** |
| Prefill `pp=4096` | 393.4 tok/s | 1,134.3 tok/s | **1,274.4 tok/s** | **3.24x** |
| Decode `ctx=128` (`mtp=0`) | 133.5 tok/s (7.49 ms/tok) | 178.8 tok/s (5.59 ms/tok) | **199.6 tok/s (5.01 ms/tok)** | **1.50x** |
| Decode `ctx=4096` (`mtp=0`) | 103.1 tok/s (9.70 ms/tok) | 161.3 tok/s (6.20 ms/tok) | **180.1 tok/s (5.55 ms/tok)** | **1.75x** |
| Short chat / code / math (`mtp=0`) | 135.0 / 134.8 / 134.4 tok/s | 181.4 / 180.7 / 180.4 tok/s | **201.7 / 200.8 / 201.1 tok/s** | **1.49x** |
| Verify `T=4` (isolated profile) | 17.29 ms | 12.56 ms | **12.46 ms** | **1.39x** |

Round 2 additions (`qwen4/src/kernels.cu`, `kernels.cuh`, `model.cu`, `model.hpp`, `main.cpp`):
- **238 fewer decode kernel launches/token**: fused GDN input projections (`qkv` + `z` + `a` + `b`, 30×3 = 90 fewer), fused QSA input + indexer projections (`q` + `k` + `v` + `idx_qk`, 10×3 = 30 fewer), fused `hc_inject_and_gemma_rmsnorm` (40× attn→MLP + 38× cross-layer MLP→next-attn = 78 fewer), and fused `moe_shared_down_gate_add_w4a16` (40×1 = 40 fewer).
- **One-warp register-only router** (`moe_router_topk8_warp256_kernel`, 0 `__syncthreads()`) + 128-block (2-warp) `moe_router_logits_kernel` + WMMA router logits for `T >= 128`. See the [reduction-order counterexample](#checking-optimization-claims) above.
- **40-split double-buffered GQA QSA** (`80` blocks saturating 82 SMs, 1 `__syncthreads()`/token; isolated `pos=3000` `qsa_attn` 0.72 → 0.62 ms).
- **Zero-spill K2×V4 GDN prefill recurrence** (`gated_deltanet_recurrent_k2_v4_kernel`, `T >= 16`, 128 blocks × 64 threads, `s_reg[64]` in registers; isolated `T=256` `gdn_recur` 27.02 → 19.98 ms).
- **Narrow-N `w8a16_gemm_wmma<16>`** (`N <= 512`, `T >= 64` for HC `W_down` prefill) + `max_chunk = 512` for 2× higher expert reuse during prefill.
- All 5 unit suites (`test_decode_reductions`, `test_kernels`, `test_parsers`, `test_vision`, `--self-test`) and all 15/15 MTP depth 0–4 parity checks (`EXACT`) pass.

Round 1 changes (`260bb9b`, `qwen4/src/kernels.cu`, `model.cu`, `model.hpp`, `main.cpp`):
- **SM86 BF16 WMMA GEMM for W4A16 & W8A16** (`M >= 16`): `w4a16_gemm_wmma_kernel`
  (with `0x6400` FP16/BF16 bit-hack dequantization and `mma`/WMMA `16×16×16`
  tensor cores) and `w8a16_gemm_wmma_kernel` (with grid-size guard so narrow
  long-K projections like HC `W_down` keep full SM utilization).
- **Half-warp short-K W4A16 & W8A16 decode** (`16` threads/row, 0 idle lanes
  for `K <= 512` W4 and `K <= 256` W8) + fused `moe_shared_gate_up_swiglu_w4a16`
  for `T < 16`.
- **Fused Hyper-Connections (`T < 16`)**: vectorized `uint4` grouped Gemma
  RMSNorm and `hc_inject_add`, fused `hc_down_silu_inject_w8_kernel`, and fused
  `hc_up_sigmoid_mix_w8_kernel` (eliminates `d_up[T, 8192]` global write/read).
- **GQA-grouped split-K QSA sparse attention** (`T <= 8`, 32 splits × 2 KV
  heads = 64 blocks): loads each selected token's K/V into shared memory once
  for all 8 Q heads in the GQA group (8x lower KV DRAM traffic); isolated
  `qsa_attn` at `pos=3000` dropped from 2.64 ms to 0.72 ms.
- **Deterministic grouped MoE prefill (`T >= 16`) + `max_chunk=256`**: GPU
  counting-sort by expert ID, register-unrolled 8-token batched `gate_up`
  SwiGLU, half-warp `down` projection writing conflict-free FP32 partials with
  fixed-order `k=0..7` reduction, and parallel warp/block reductions in
  `moe_router_topk8_kernel`.

Verified with `test_decode_reductions` (including split-K GQA vs serial
reference across BF16/INT8/WHT4, paged & unpaged), `test_kernels`,
`test_parsers`, `test_vision`, `--self-test` (`max_logit_diff` 0.00000 BF16 /
0.00781 INT8 / 0.00000 WHT4), all 15/15 `--bench-suite` MTP parity checks
(`EXACT`), and the `17 * 23 = 391` real-model smoke test.

## Measured local engine changes (2026-12-05)

RTX 3090 24 GiB, existing 300 W limit, driver 595.91.07, CUDA 13.2.
Same `qwen4-35b-a3b-w4.qbin`, INT8 KV, context allocation 8192, greedy
decoding. No overclock, new quantization, or live-service replacement.

| Test | Original | Tuned | Improvement |
|---|---:|---:|---:|
| Short chat, MTP off | 91.3 tok/s | 134.7 tok/s | 1.48x |
| Short code, MTP off | 90.6 | 134.5 | 1.48x |
| Short math, MTP off | 90.5 | 134.1 | 1.48x |
| Decode after 4096 synthetic prompt tokens | 40.4 | 102.5 | 2.54x |
| 4096-token synthetic prefill | 384.9 | 393.1 | 1.02x |

These are single-run 128-token measurements, not statistical estimates or a
comparison against Basalt on the same prompts. Chat timing includes the first
token already computed by prefill, as in the existing benchmark.

Changes in `src/kernels.cu`:
- Parallel MoE top-k, then an optional model-owned FP32 logits buffer enabling
  multi-SM router matrix-vector products for up to 8 tokens. Router weights and
  expert IDs match the fused reference bit-for-bit in the regression test.
- Multi-block argmax with deterministic lowest-index ties, no extra scratch,
  and graph-replay, NaN, and infinity tests.
- Eight-warp sparse-attention stripes with online-softmax merge.
- Block-per-row W8 reductions for the narrow, long HC down projection.

The isolated profiler (not end-to-end throughput) reduced routing from about
3.4 to 0.6–0.7 ms, and attention at position 3000 from 15.4 to 2.6 ms.
Full-vocabulary argmax fell from about 0.3 to 0.01 ms.

### Correctness and limits

Passed kernel, parser, vision, synthetic end-to-end tests for BF16/INT8/WHT4,
and `test_decode_reductions` (long W8 rows, paged/unpaged attention, empty and
irregular selections, router ties, argmax graph replay). The latest reference
attention test had maximum absolute output differences at or below 0.000123.
The earlier random seed also exercised a BF16 rounding difference of 0.000977.

All 15 real-model benchmark combinations (chat/code/math, MTP depth 0–4)
matched their **new-build** non-speculative token sequence exactly. Parallel
floating-point reductions change some sequences relative to the old binary;
this is not a claim of bit-identical cross-build output or a full quality eval.
The real-model arithmetic smoke test returned 391 for 17 × 23.

After tuning, MTP off was fastest on these three short tests. Deeper MTP is
not a free speedup: draft acceptance was only about 1.7–2.3 tokens/window.
Prefill remains mostly untuned. This W4 custom engine did not reach 300 tok/s;
the separate IQ3 Strata experiment below did.

### Reproduce

```sh
make -C qwen4 -j4 tests
qwen4/build/test_decode_reductions
qwen4/build/test_kernels
qwen4/build/qwen4-cuda --self-test
qwen4/build/qwen4-cuda \
  --qbin /data/development/model-cache/qwen4/qwen4-35b-a3b-w4.qbin \
  --tokenizer /data/sunrise_8tb/models/Qwen4-35B-A3B/tokenizer-compat/tokenizer.json \
  --ctx 8192 --profile --bench-suite
```

Use an otherwise idle GPU; do not run two model-sized engines together.
`--bench-suite` now exits nonzero on token-parity failure or a supplied tokenizer
that cannot load, rather than printing a failure and returning success.
Raw runs: BB thread storage `baseline-8192.txt`, `tuned-8192.txt`,
`final-8192.txt`; original binary preserved under `baseline/qwen4-cuda`.

## Research: what is portable from the Reddit result?

[Basalt Qwen4 documentation](https://github.com/jesdga95/basalt/blob/d4c6739dfa01abfd8663980681583a088d72e601/docs/models/qwen4-35b-a3b.md)
and the corresponding DFlash 2 source were inspected. Native NVFP4 tensor
instructions are Blackwell-specific, but the DFlash 2 algorithm is not.

The BF16 drafter is about 0.8 GB, has five layers, reads five target-layer
block-input taps, and proposes seven tokens with a candidate-path selector.
It needs sliding-window attention, grouped dynamic convolutions, tap capture,
and commit/rollback integration—not just an MTP flag. Basalt reports 7.4
tokens/window on structured output versus 2.7 on conversation; its headline
speed is workload-dependent. These are upstream claims, not local measurements.

Next custom-engine bottlenecks are HC mixing and batched dense/expert
verification. The existing `qwen/` engine already has SM86 Marlin/WMMA
implementations and split attention; reuse them where layouts and arithmetic
contracts permit rather than assuming missing hardware is the only obstacle.

## More direct experiment: Strata + DFlash 2 on SM86

[ezra-ch/qwen4-35b-strata-rtx3090](https://github.com/ezra-ch/qwen4-35b-strata-rtx3090)
reports ~401 tok/s on counting and 132–182 tok/s on prose at varying context,
using Unsloth UD-IQ3_XXS and DFlash 2. This is lower precision than our W4
baseline; do not present it as an equal-quality speed comparison.

The recipe pins Strata `781d7d55abe30e99eb9394a8601f68536cf99f6c`.
Its patch initially fails `git apply --check` on that exact commit: an
identical remove/add `#include <cstdio>` hunk is rejected. Removing just that
verified no-op hunk produces a patch that applies cleanly. Both the original
and fixed patches are preserved in BB thread storage.

### Local Strata results

Successfully built for SM86 and ran on this 3090, at the existing 300 W limit.
Same recipe commit `9e6df5f313087adbb4f4c4102e2fd30ed31488d8`, INT8 KV,
all experts resident, DFlash 2 `--spec 6`, native draft head.

| Workload | Decode tok/s | Notes |
|---|---:|---|
| Validated visible counting, 800 tokens, three runs | 446.7 / 462.3 / 461.7 | median 461.7; reasoning off |
| Python sorted-list merge function | 380.1 | 125 tokens, syntax checked, complete answer |
| Prose after 588 prompt tokens | 195.3 | 512 output tokens |
| Prose after 6,766 prompt tokens | 181.8 | 512 output tokens |
| Prose after 31,547 prompt tokens | 155.2 | 512 output tokens |

Visible counting validated 226 complete consecutive numbers on every run;
generation ends at the 800-token cap. No reasoning tokens were generated.
The last two runs reused 39 prompt tokens. Wall times including prefill were
1.930, 1.752, and 1.753 seconds; these are not just a synthetic kernel metric.
The original recipe peak script also measured 418–436 tok/s, but generated
hidden reasoning rather than a final answer, so use the visible-count result.

Counting, arithmetic (391), and the complete code response matched exactly
with DFlash disabled. That reference still has Strata suffix lookup fallback
(some proposals and two accepted code tokens); it is not strictly zero-spec.
Its short count/code runs measured 167/172 tok/s versus 413/380 with DFlash.
These are smoke tests, not a broad quality evaluation or proof of universal
lossless parity. IQ3_XXS quality is not equivalent to the custom W4 model.

The selected upstream Python suite is **not fully green**: 17 passed, 9 failed
in `strata_control/test_drafting_q4_lite.py` (custom-pack selection/config
variants). The explicit recipe config and runtime smoke tests work. This
remains an experimental backend, not a production replacement.

### Installed experiment and artifacts

Durable runtime: `/data/development/shared/qwen4-strata/` (`run.sh`, config,
patched binary, Python runtime, benchmark scripts/results). Its relocated
launcher was tested with the three visible-count runs. Models consume ~45 GiB
under `/data/development/model-cache/qwen4-strata/`. CUDA libraries are resolved
from the existing CUDA 13.2 runtime under `llama-serving/inkling-2-mini/`.
Original source/build and engine logs remain in BB thread storage `strata/`.

`run.sh` binds to loopback port 9017, unauthenticated; do not expose it publicly.
Only launch when llama-swap has unloaded its model: both engines cannot share
the GPU at these sizes. No live service configuration was changed.

Persistent evidence: `bench/peak-visible-results.json`, `strata-context.jsonl`,
and `strata-smoke-{dflash,nodraft}.json` inside that runtime. Custom-engine patch
against the original uncommitted checkout: thread storage
`qwen4-3090-tuning.patch`; the original checkout was not overwritten.

## Faster investigation next time

Search for current **model + GPU + drafter** recipes before hand-porting an
engine: the compatible Strata recipe was found late in this investigation.
Use the small kernel reference tests to reject numerical regressions before
loading the 28 GB pack (14–17 seconds per load), then run the single-load
profile/benchmark suite. Keep progress visible for model downloads and builds.

## Research follow-up on fdf7c56 — sparse selection

The following historical experiment compared two prototype selectors with
the original implementation. The current `make -C qwen4 bench-qsa-select`
compares the repaired binary and tuned radix paths without loading model weights.

### Measurements

RTX 3090, 300 W, CUDA 13.2, resident idle server. Times in microseconds per
selector launch, median of five CUDA event samples of 50 launches for one row
or five launches for 512 rows. Synthetic scores sum four rectified normal
variates. Two rows per batch of 512 explicitly test all zeros and five-way
score buckets. Each row selects 512 complete four-token blocks plus its tail.

| Last context length | One row, current | One row, radix | 512 rows, current | 512 rows, radix |
|---:|---:|---:|---:|---:|
| 2,563 | 14.97 | 8.13 | 33.61 | 15.97 |
| 4,096 | 16.59 | 7.66 | 38.50 | 18.43 |
| 16,384 | 37.13 | 12.16 | 108.10 | 45.63 |
| 65,536 | 117.13 | 35.72 | 1408.00 | 251.64 |
| 262,144 | 1291.93 | 124.93 | 5702.28 | 979.35 |

The serving selector scans every row 31 times to locate a threshold.
Inspired by [RadiK](https://arxiv.org/abs/2501.14336), the prototype
uses four byte histograms, then counts and emits winners in contiguous
warp ranges. Both variants used 39 registers, 8,200 shared bytes and zero
spills. Combining matching lanes before histogram updates lost every case.
Below the sparse cutoff the existing all-blocks path needs no selector change.

### Correctness and rollout boundary

The prototype matched a CPU partial sort on every tested row, including
output order, count, tail and lowest-index tie breaking. It emits blocks
above the threshold in ascending index order, then boundary ties in ascending
index order. Inputs here are finite nonnegative scores.

The historical atomic output cursor changed the order or membership of 477
of 512 rows across two identical launches at length 2,563. Sorting the
results still left 105 different sets (110 on another run). Many rows
include zeros at the threshold. This demonstrates a reproducibility issue
on synthetic inputs. The [later chat replay](#sparse-selection) supplies
a real-weight example. Neither workload estimates the incidence in live traffic.

Sparse GQA consumes the list in order. Changing it can change floating-point
rounding even with identical membership. The table excludes score computation
and attention. See [the later measurements](#sparse-selection) for full decode.

### Other experiments ranked after selection

1. **Shared-prefix follow-ups.** The current host snapshots copy all prompt
   KV back to the GPU, even when the primary worker still holds the same
   prefix. Retain an aligned recurrent checkpoint with a worker generation
   counter and restore only mutable state while the KV prefix is intact.
   Invalidate on overwrite, multimodal input or host restore. Compare changed
   follow-ups against cold replay and measure extra VRAM under two workers.
   [vLLM's hybrid cache design](https://docs.vllm.ai/en/stable/design/hybrid_kv_cache_manager/)
   also requires compatible state boundaries across attention types.
2. **Expert down projection.** A 512-token chunk with eight routes and
   256 experts averages 16 routes per expert. Measure the actual distribution
   and compare grouped short-K against tiled weight reuse on busy experts.
   [Marlin](https://arxiv.org/abs/2408.11743) motivates testing small-batch
   W4A16 tiling on Ampere. The existing WMMA path rounds dequantized values
   differently, so test numerical equivalence before switching dispatch.

### Integer DFlash keys

On 2026-12-16 the RTX 3090 at 300 W with CUDA 13.2 (SM86) ran
`./qwen4/build/test_kernels --bench-keys` three times after `make check`.
Each entry is the median of three run medians in µs per two-row top-16
call, including the merge. Each run warmed both variants, then alternated
order over 20 pairs of 500 calls timed by CUDA events. Both saw the same
seeded synthetic BF16 scores. The serving model remained resident.
KV, context length and sampling do not enter this kernel benchmark.

| IDs | Reference (fa42818 logic) | Integer | Time saved |
|---:|---:|---:|---:|
| 98,304 | 9.765 | 9.191 | 5.9% |
| 248,320 | 13.127 | 11.545 | 12.1% |

The first stage uses 22 and 33 registers per thread respectively, up
from 18 and 28, with no spills. No end-to-end throughput claim follows.

[Lean 4.19.0](../proofs/Qwen4DraftKey.lean) verifies a hand model of the
ordering, padding, offset recovery, both integer rewrites and merge
rekeying under IEEE BF16 widening. The kernel uses the direct encoding
checks. The alternative single rank interval showed no clear advantage
in exploratory runs. Lean checks the bit-vector proof through exact integer
identities. The axiom audit rejects native reduction. Compiler behavior
and warp scheduling remain outside this proof.
The compiled GPU comparison matched all 2^32 score and offset pairs.
Top-16 IDs and score bits matched the CPU on both vocabulary sizes,
ragged slices, ties and nonfinite values.

An [exclusive-device repeat](../proofs/baselines/timings/recheck/keys.txt)
reduced the median from 9.901 to 9.355 µs at 98,304 IDs and from 13.278
to 11.694 µs at 248,320 IDs. Both rows' IDs and score bits were read
back after every timed sample. For each size all 400 pairwise ratios
exceeded one, including the worst integer sample against the best
reference sample.
