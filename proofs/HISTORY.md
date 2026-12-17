# Optimization history through 3b511d3

This inventory covers the 80 commits reachable from `3b511d3`, including
the two pre-import histories. Each row names the change and the contracts
to check in [COVERAGE.md](COVERAGE.md). For a before/after comparison use
the listed revision and its first parent. Baselines have no earlier in-tree
version. Imports preserve the second parent's code. Some revisions combine
several changes, so a commit timing alone cannot isolate an individual kernel.

The [historical comparisons](baselines/HISTORY-RESULTS.md) group the
results by cache precision, choice stability, exact score agreement and
elapsed time. They use 59 archived builds of the three target engines.

This is a historical index. The proof and test status in COVERAGE applies
to the current implementations. It does not certify every historical binary.
`record` marks baselines, imports, settings, fixes, deployment or evidence
without a separate equivalence claim. Measurements and deliberately changed
behaviors stay visible so they cannot be mistaken for lossless rewrites.

| Revision | Engine and change | Contracts |
|---|---|---|
| `0a349f0` | Qwen baseline and appliance | record |
| `8ac3c87` | Qwen Marlin repacking, tensor GEMMs | packing, arithmetic |
| `398112b` | Qwen INT8 KV, GPU rejection, prefix cache and concurrent HTTP | packing, sampling, memory, scheduling |
| `56b67e4` | Qwen paged sessions, chunk GDN, FlashAttention, GQA-6, MTP graphs | memory, arithmetic, speculation, scheduling |
| `86796fa` | Inkling baseline | record |
| `ddca28b` | Inkling Markov and router spill removal | selection, arithmetic |
| `8839f02` | Qwen FP16 MMA, compact recurrence, MTP, suffix, spill and budget | arithmetic, rollback, speculation, memory |
| `3381af5` | Inkling DSpark graphs, double buffering, sparse rejection | scheduling, memory, sampling, speculation |
| `ebec9d8` | Qwen thinking text handling | record |
| `41549fb` | Inkling grouped MoE prefill and split-K local attention | arithmetic, selection |
| `3077943` | Qwen rejection graphs, async prefix saves, suffix index | sampling, scheduling, memory, speculation |
| `3383599` | Inkling GPU Gumbel rejection, parallel reads, INT8 MMA | sampling, memory, arithmetic |
| `d57efb0` | Inkling vision baseline | record |
| `42b2405` | Inkling fused DSpark graph and greedy GPU argmax | scheduling, speculation, selection |
| `cee3323` | Qwen four slots, shared paged KV and GEMM batching | scheduling, memory, arithmetic |
| `721acc5` | Qwen active-mask decode graphs | scheduling |
| `b6d9b64` | Qwen batched MTP verification | speculation, scheduling, rollback |
| `8b8aa1e` | Qwen greedy and stochastic graph fusion, split-K buckets | speculation, scheduling, sampling, arithmetic |
| `7443958` | Qwen adaptive depth by active slot count | speculation, scheduling |
| `88ecfba` | Inkling FlashAttention prefill | arithmetic |
| `398a753` | Monorepo baseline | record |
| `7ab4058` | Qwen import | record |
| `ad736b0` | Inkling import | record |
| `e9c5826` | Ignore build output | record |
| `26a4f5d` | Inkling min-p policy change | sampling |
| `41704e3` | Inkling tool output and repetition policy | record |
| `8a499a1` | Parser and sampling fixes, Inkling EOS commit and Gumbel clamp | sampling, rollback, speculation |
| `5fbf69c` | Inkling WHT4 global KV, BF16 SWA and staging ring | packing, arithmetic, memory |
| `a074dcf` | Inkling LoRA merge at load | arithmetic, memory |
| `425d9eb` | Inkling image prefix hashes | memory |
| `e084ba7` | Qwen 256-dimension WHT4 KV | packing, arithmetic |
| `98b3631` | Qwen vision, M-RoPE and multimodal prefixes | memory, arithmetic |
| `140ea96` | Qwen shuffle LUT, vision MTP and LRU | packing, speculation, memory |
| `ffc24ed` | Shared codec and Inkling shuffle lookup | packing |
| `f7bb548` | Qwen4 native baseline and external Strata recipe | record |
| `c94ad23` | Strata linking evidence | record |
| `743931d` | Deployment and ABI checks | record |
| `260bb9b` | Qwen4 WMMA, HC fusion, split-K and grouped expert prefill | arithmetic, selection |
| `14da20b` | Qwen4 fused projections, HC and MoE, tiled GDN and split QSA | arithmetic, selection |
| `364e207` | Qwen4 container math flags | record |
| `67b5ba2` | Qwen4 sampling policy change | sampling |
| `86a565e` | Qwen and Inkling defaults and ABI flags | record |
| `cbbb21f` | Reasoning alias | record |
| `ba634eb` | Qwen4 DFlash 2 | speculation, rollback |
| `00a5cb8` | Qwen4 GDN and router fusion, GPU sampling | arithmetic, selection, sampling |
| `2093b92` | Qwen4 cooperative HC, GDN shared memory, sampled graphs, loading, LRU | arithmetic, sampling, scheduling, memory |
| `3eb2c44` | Documentation | record |
| `3f00280` | Qwen native DFlash 2 and verification | speculation, rollback, sampling, arithmetic |
| `24e8f58` | Qwen4 fused HC and router, hoisted dequant, sampled verification and suffix | arithmetic, selection, speculation, sampling |
| `4e76cc8` | Qwen4 MMA verification and on-the-fly drafter | arithmetic, speculation |
| `ee2f6fc` | Qwen4 early stop during verification | speculation, rollback |
| `9cf9fd2` | Qwen4 budget and replay checks | speculation, rollback, memory |
| `d56b1da` | Qwen4 parallel text serving and backpressure | scheduling |
| `113bcf3` | Qwen4 aligned cold snapshots | memory |
| `7b457c9` | Qwen4 LRU eviction tests | memory |
| `cbe8183` | Qwen4 cache eviction and qualification warmup | memory |
| `fdf7c56` | Qwen4 MoE and indexer prefill, resident prompt logits | arithmetic, selection, memory |
| `ab462db` | Qwen4 radix experiment and tie drift | selection |
| `9b4d3db` | Qwen4 stable radix and verification | selection, speculation |
| `5350d83` | Qwen4 idle worker reuse, GDN and expert decode | scheduling, memory, arithmetic |
| `279a4f6` | Qwen4 final expert fix and opt-in tensor prefill | selection, arithmetic |
| `e041619` | Qwen4 GDN replay and shorter proposal vocabulary | rollback, speculation |
| `78c773e` | Swift trace and quality comparison | record |
| `013e1c4` | Qwen4 appliance | record |
| `070f06d` | Clock and power telemetry | record |
| `f0f2b11` | Swift fused W8 and mixed expert decode | packing, arithmetic |
| `8fedab5` | Swift W8 and K8V5, dual-worker memory sharing | packing, arithmetic, memory, scheduling |
| `9f3e769` | Swift aligned reuse, W8 prefill and sparse scoring | memory, arithmetic, selection |
| `66dde35` | Swift shared DFlash drafter, adaptive depth and sampled replay | speculation, memory, scheduling, sampling |
| `365a0fa` | Swift context bounds and host prefix recovery | memory, rollback |
| `6f8c44a` | Swift grouped K8V5 unpack and parallel verification | packing, arithmetic, rollback |
| `68e0fee` | Swift packed top-16, draft attention and expert weight reuse | selection, arithmetic |
| `8104d8d` | Swift dual-request measurements | record |
| `ad3ce4f` | Swift streaming vision layers | memory, scheduling |
| `ce87479` | Qwen4 tensor prefill and batched multi-worker graphs | arithmetic, scheduling |
| `a55a69c` | Qwen vision tiling, Inkling vision, parallel convolutions and draft MMA | arithmetic, rollback, speculation |
| `fa42818` | Health probe and dual context evidence | record |
| `bff9d45` | Qwen4 integer DFlash keys | selection |
| `1a90a20` | Inkling DSpark attention reduction parity with serial decode | arithmetic, speculation |
| `3b511d3` | Qwen4 router fallback and handling of the single-token counter | arithmetic, selection |

## Follow-up controls and changes

The historical sweep above has a fixed endpoint so it remains reproducible.
The work that followed used separate controls.

- `d588014` added fixed-input observers, historical builds and forced
  rejection checks. See the [reproduction guide](baselines/README.md).
- `7849555` separated the reduction total from the array of warp partials.
  [Replaying the old kernels](baselines/PANEL-HISTORY.md#isolated-qwen-control)
  exposed nondeterministic reads. `bd7e938` paired two independent reductions.
  The [full-model comparison](baselines/PAIRED.md) uses the repaired scalar
  version as its baseline.
- `92f52f2` repaired Qwen3.8 tie selection. The
  [sampling contracts](COVERAGE.md#sampling) also cover cumulative
  probability, penalty history and the Inkling Gumbel endpoint.
- `a618e86` repaired [DSpark retirement](COVERAGE.md#speculation-and-rollback),
  staging, sampling and Inkling vision synchronization. `085c0df` unified
  Qwen4 candidate selection. `2eba30d` fixed Qwen3.8 [checkpoint
  ownership](COVERAGE.md#memory-and-scheduling), RNG and penalty history.
- `4b0d167` added [prefill](baselines/PREFILL.md) and historical
  controls. `b4d2ae7` checked the [DFlash key timings](baselines/PERFORMANCE.md)
  against actual kernel outputs. `33f09e6` preserved the image position
  offset during partial verification.
- `d6d4313` added [serial capture](baselines/CONTINUATIONS.md). `7b6fcae`
  and `f714504` addressed [QSA order and rank synchronization](baselines/SPARSE.md).
  `cd5c5e0` added probes for verifier, selector and worker state.
- `abbd9d6` repaired [paged snapshots, worker graphs, batched decode
  and MTP](baselines/WORKERS.md). The throughput control advances the same
  workers one at a time. The comparison to the previous implementation
  covers correctness.
- `5f94f42` added the algorithm proofs and dependency checks. `ffc148d`
  corrected [sampled Qwen3.8 DFlash](COVERAGE.md#sampling) and `beab25f`
  required an initialized target before attaching Qwen4 DFlash workers.
  See [DFlash and suffix](baselines/DRAFT.md) and the
  [worker controls](baselines/WORKERS.md).
- `6541cc2` added [checkpoint replay and timing certificates](baselines/README.md).
  `d3bafcc` pinned the Qwen3.8 BF16 observer and reduced replay memory.
  The [Unbound suffix test](baselines/UNBOUND-SUFFIX.md) separately
  checks feedback, generated IDs and final sampling state.
