# Qwen4 workers, snapshots and proposal state

## Batched decode throughput

One RTX 3090, 300 W, CUDA 13.2. Each [trial](../../qwen4/tests/bench_batch_decode.cpp)
uses greedy target decode, radix selection, K8V5 pages of 16 tokens,
context 128, prefill chunk 64 and a shared pool of 1,024 tokens. The
four [fixed histories](panel.i32.txt) repeat at widths above four.
Each worker receives 32 fixed decode inputs. Both implementations must
match every greedy ID and the final BF16 score row. The five pairs per
width alternate the run order with warmed CUDA graphs. Timing includes
normal page allocations and returning the chosen IDs. Prefill, graph
capture and checks are outside the timer.

These rates give aggregate predictions per second across workers. The
control advances the same paged workers one by one. Speedup divides
median durations. The final column bounds all 25 serial/batched ratios
per row, allowing one nanosecond on each duration. These observations
do not measure HTTP throughput, speed relative to the old inexact kernel,
or latency for a single request.

| Weights | Workers | Serial | Batched | Speedup | All pairs |
|---|---:|---:|---:|---:|---:|
| [Qwen4 base](workers/batch-qwen4.txt) | 2 | 223.76 | 267.07 | 1.194× | >1.181× |
| [Qwen4 base](workers/batch-qwen4.txt) | 4 | 223.34 | 315.41 | 1.412× | >1.406× |
| [Qwen4 base](workers/batch-qwen4.txt) | 8 | 222.08 | 331.20 | 1.491× | >1.485× |
| [Unbound v1.4](workers/batch-unbound.txt) | 2 | 224.97 | 267.60 | 1.190× | >1.173× |
| [Unbound v1.4](workers/batch-unbound.txt) | 4 | 223.55 | 316.00 | 1.414× | >1.405× |
| [Unbound v1.4](workers/batch-unbound.txt) | 8 | 222.39 | 331.84 | 1.492× | >1.486× |
| [Swift](workers/batch-swift.txt) | 2 | 224.40 | 267.07 | 1.190× | >1.180× |
| [Swift](workers/batch-swift.txt) | 4 | 223.07 | 315.31 | 1.413× | >1.401× |
| [Swift](workers/batch-swift.txt) | 8 | 221.45 | 331.12 | 1.495× | >1.489× |
| [Swift dense W8](workers/batch-dense.txt) | 2 | 195.52 | 260.28 | 1.331× | >1.321× |
| [Swift dense W8](workers/batch-dense.txt) | 4 | 195.11 | 311.41 | 1.596× | >1.586× |
| [Swift dense W8](workers/batch-dense.txt) | 8 | 193.71 | 335.80 | 1.734× | >1.721× |

Before timing, each pack passed 1,462 comparisons of complete 248,320-score
BF16 rows against a standalone static worker. That is 34 positions
(prefix, 32 decode inputs, one serial continuation) at widths 2 through
8, plus eight paged workers running serially. Multiple comparisons use the
same predictions. The four packs use W4 experts. Base uses W4 PLE.
Unbound v1.4 and both Swift variants use W8 PLE. The dense W8 overlay
changes the attention and shared expert projections.

## Why the batch path changed

At `f714504`, the same fixed inputs at widths 2 and 4 changed 3 of
136 greedy IDs on [Unbound](workers/unbound-before.txt) and 4 of 136
on [dense Swift](workers/dense-before.txt) **at each width**. The static
and paged batches matched one another. The first differences after
batching were 14733 → 10562 and 8656 → 815, respectively. A single
paged worker matched a static worker. This isolates the drift to
batch arithmetic. Each row now uses the serial projection, router
and shared/routed expert reduction order.

The old Swift snapshot also failed the expected payload size at logical
position 37. Contiguous copies from a shared physical pool can read
another worker's pages. The [snapshot proof](../PagedSnapshot.lean) covers
the corrected gather and scatter for injective mappings, including a
partial final page and the scale tables. The serving path retains aligned
host prefixes when a shared pool is too small for all maximum contexts.
Idle workers in that case return their pages. A batch graph key includes
the allocation generation of each worker.

The [replay](../../qwen4/tests/test_paged_replay.cpp) checks 7 × 136
complete BF16 rows per pack against the indicated controls. It rotates
leaders and followers, crosses pages, restores a fragmented prefix at
different physical addresses, exercises an allocation failure, and
compares four continuations. It also exhausts the pool at the last
follower, reinitializes one worker at the same address and checks both
retry rows. All four passed with the same context and chunk settings,
a 512-token shared pool, and no draft.

[Base](workers/qwen4.txt) · [Unbound](workers/unbound.txt) · [Swift](workers/swift.txt) · [Swift dense W8](workers/dense.txt)

## DFlash and independent sampling

The [DFlash test](../../qwen4/tests/test_worker_dflash.cpp) reuses the same
two worker addresses with no drafter, one attached drafter, then two.
The workers share the Swift DFlash weights and 98,304-ID shortlist.
They have separate rings. The target is Swift with the dense overlay,
K8V5, chunk 64, context 128 and a 256-token pool. All three graph keys
were distinct. Each worker accepted both proposals and returned the
serial bonus ID. Swapping top-k between 20 and 300 after two sampled
decisions preserved the batch graph, per-request IDs and RNG states.
The [observations](workers/dflash.txt) cover 68 complete score rows,
eight RNG checks and six ring comparisons of 10,813,440 bytes each.
These calls exercise the model API directly. The HTTP server currently
batches only requests without active speculation.

## MTP proposal state

On the [old Unbound run](workers/mtp-before.txt), changing only stale
draft cache contents changed the BF16 score for ID 0 from 0x403d to
0x403a on the very first proposal, even though both chose 220. Target
prefill never wrote that MTP history. A correct verifier can hide the
fault by rejecting a bad draft.

The new [proposal policy](../DraftState.lean) starts a fresh layer-local
KV chain for each draft. It preserves absolute rotary positions and
keeps scratch apart from the committed hidden state. This intentionally
changes proposals. The [GPU test](../../qwen4/tests/test_mtp_state.cpp)
uses K8V5, radix, chunk 128, depth 4 and static capacity 2,064. It
compares different initial cache fillings and host restores at prompt
lengths 16 and 2,050, then checks restores at 16 and 17 in a four-page
pool. All six comparisons per pack matched at every draft step, covering
5,959,680 BF16 score pairs per pack.

After a deliberate capacity failure the retry emitted 1
target ID(s) on [Unbound](workers/mtp-unbound.txt) and 2 on
[base](workers/mtp-qwen4.txt), including the target correction or bonus.
Both matched serial decode and left two neighboring guard pages intact.
See the [timings](PERFORMANCE.md) for the effect on acceptance and speed.

The full-row and cache comparisons above run in the C++ probes. The
portable checks validate the emitted results and independently recompute
the timing bounds. They do not replay a GPU or establish general checkpoint
equivalence. These are the SHA-256 digests of the retained observations.

```
629bae2cd641b3d34baabaa1eeee37bd2afeb712e89f38593f9a7de0815c8806  unbound-before.txt
29530ae7868297243f36fae31e53edf526ceb0e1ea178429a97ae08fa2fa8619  dense-before.txt
de4dfb40fa048e1908e3f4670f7d7377670a8cbb64883fb82c9c1835a3dfe64d  mtp-before.txt
a339064f7631d256f1d2358c00d82aa795ee6cafd271ee007e3c0b41f3d91042  dflash.txt
53952b6bc510d7ea5dd13da33c1489ce3224c13d095aae646e83b257b8fbba72  qwen4.txt
bfc5012c4e6b40bb9043a0a9718302959e37c79d25072389c098aefa9966b7fb  batch-qwen4.txt
53952b6bc510d7ea5dd13da33c1489ce3224c13d095aae646e83b257b8fbba72  unbound.txt
26e4aa025e213fa79f3ac2d5cb0103381d93b1c737d56503cabadc2f4440ac0a  batch-unbound.txt
53952b6bc510d7ea5dd13da33c1489ce3224c13d095aae646e83b257b8fbba72  swift.txt
e743a2578e0560b56cc4483f0ce5bf89f79ba8739cf2fe55968d3236dd1faa1c  batch-swift.txt
6112bde9fae6e0acb3b1d52ab8bc7558d96aaecc41d672791d09601929176393  dense.txt
5f1220a8e01513aa0612ccb9141fb42c73ffb77ba83f858d9f95752482c8808e  batch-dense.txt
d394e0f553c8a492a27e72caaabdbb8e1011688e984592dadbbf0c54949e1a23  mtp-unbound.txt
156fc4ba33bf642f7bb7efa4af4a2f576b6fe2248ccebffb085d960467c2da71  mtp-qwen4.txt
```
