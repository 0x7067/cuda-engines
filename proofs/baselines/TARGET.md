# Isolating Qwen3.8 target decode at 3f00280

The [whole revision](README.md#checking-a-new-change) changed several
paths together. This experiment switches only two launch decisions at
one token. All four configurations use one [instrumented build](target-control.patch)
per run. The control keeps the same allocator and paired-capable kernel.
Only the generic single-token dispatches are restored in configuration 0.

RTX 3090, 300 W, Terminal W4, BF16 KV, context 4,096. The [driver](target_control.cpp)
loads the target once in each of two windows and uses the same device
addresses in each window. It warms each configuration with a full score
capture. Each timing covers 128 forced decode steps with greedy selection
and return to the host, without drafting, graph replay or prefill.

| Configuration | Enabled optimizations | Median tokens/s |
|---|---|---:|
| 0 | Generic RMSNorm and separate projections | 44.58 |
| 1 | Cached RMSNorm only | 47.05 |
| 2 | Paired projections only | 45.01 |
| 3 | Both changes | 47.48 |

| Change | Median ratio | Strict bounds on all 64 ratios | Faster in same round |
|---|---:|---:|---:|
| 0 → 1 | 1.055× | (1.040, 1.075) | 8/8 |
| 0 → 2 | 1.010× | (0.996, 1.027) | 8/8 |
| 1 → 3 | 1.009× | (0.993, 1.023) | 8/8 |
| 2 → 3 | 1.055× | (1.039, 1.069) | 8/8 |
| 0 → 3 | 1.065× | (1.050, 1.083) | 8/8 |

Each configuration occupies every position once per window. Every ordered
pair occurs once consecutively within a round across the four rounds.
The second window reverses the entire order. The last column counts
rounds where the new duration is strictly smaller, allowing for timer
rounding. The ratio divides median durations. Its bounds compare every
old duration with every new one. These ratios reuse measurements.

All 40 sets of 132 IDs match the unmodified target. The eight warm-ups
also reproduce its four prefix and 128 decode score rows byte for byte.
The [Lean model](../Target5120.lean) proves preservation of the arithmetic
order under its assumptions and counts source reads and launches. A
source-level saving cannot guarantee a timing improvement. See the
[recordings](target/) and [reproduction guide](README.md#isolating-target-decode).
