# Historical target decode results

On the RTX 3090, **58 of 81** adjacent comparisons had
unchanged KV precision, stable and equal prefill and decode choices, and matching
digests for all captured decode scores. Of those, **14**
also ran faster in every comparison of the five old and five new
decode measurements. These are transitions between selected builds.
They can include several commits, and one commit can appear with
two cache formats. A no-op on the exercised path can pass parity.

| Series | Unstable IDs | KV changed | ID changed | Scores changed | Same captured scores | Also faster |
|---|---:|---:|---:|---:|---:|---:|
| Qwen4 BF16 | 0 | 0 | 7 | 0 | 18 | 2 |
| Qwen4 WHT4 | 0 | 0 | 7 | 0 | 18 | 5 |
| Qwen3.8 | 4 | 0 | 0 | 0 | 11 | 4 |
| Inkling | 0 | 1 | 2 | 2 | 11 | 3 |
| Total | 4 | 1 | 16 | 2 | 58 | 14 |

Assign each transition to the first applicable column, reading from
left to right. The last column is a subset of the preceding column.
Unstable means a warm-up or a timed repetition differed from the
captured IDs in either build. Otherwise a changed cache format takes
precedence over a changed ID. Identical greedy choices still allow
different score bytes.

## Faster with matching captured scores

| Series | From | To | Median ratio | Bounds over 25 ratios |
|---|---|---|---:|---:|
| Qwen4 BF16 | `9b4d3db` | `5350d83` | 1.019× | (1.011, 1.027) |
| Qwen4 BF16 | `f0f2b11` | `8fedab5` | 1.017× | (1.008, 1.024) |
| Qwen4 WHT4 | `ee2f6fc` | `d56b1da` | 1.004× | (1.001, 1.007) |
| Qwen4 WHT4 | `9b4d3db` | `5350d83` | 1.018× | (1.016, 1.021) |
| Qwen4 WHT4 | `f0f2b11` | `8fedab5` | 1.020× | (1.016, 1.027) |
| Qwen4 WHT4 | `66dde35` | `6f8c44a` | 1.008× | (1.005, 1.011) |
| Qwen4 WHT4 | `ce87479` | `1a90a20` | 1.006× | (1.001, 1.011) |
| Qwen3.8 | `cee3323` | `721acc5` | 1.016× | (1.012, 1.021) |
| Qwen3.8 | `b6d9b64` | `8b8aa1e` | 1.006× | (1.000, 1.009) |
| Qwen3.8 | `98b3631` | `140ea96` | 1.014× | (1.007, 1.018) |
| Qwen3.8 | `ffc24ed` | `3f00280` | 1.075× | (1.068, 1.083) |
| Inkling | `86796fa` | `ddca28b` | 1.005× | (1.003, 1.007) |
| Inkling | `3383599` | `d57efb0` | 1.013× | (1.011, 1.015) |
| Inkling | `a074dcf` | `425d9eb` | 1.005× | (1.001, 1.007) |

This screen uses a strict ratio above one, including the rounding
allowance on every duration. Even a very small difference qualifies.
The trials share observations and ran in separate windows. Frequency,
temperature and run order can change the ranking. Use the
[two-order gate](README.md#checking-a-new-change) before making a new
claim. That gate also checks prefill scores where available.

For example, Qwen4 WHT4 from `ce87479` to `1a90a20` shows a 0.6% gain.
The kernel and model sources did not change. In both builds the host
instructions and device instruction words in `kernels.o` and `model.o`
matched. A timing difference of this size can appear without a change
in those instructions. Other objects and the host environment can vary.

## Scope

[Qwen4](REVISIONS.md) has 26 builds in two cache modes on the base W4
pack. Each build has a prefill ID, 127 timed trace predictions, and
128 additional panel rows. [Qwen3.8 and Inkling](PANEL-HISTORY.md)
have 16 and 17 builds respectively on Terminal and Unbound v3. Each
has four prefill IDs and 128 decode rows. Only the prefill winner was
captured for these historical comparisons. The corrected historical
reruns and the cumulative comparisons are excluded from the counts.

The [summary checker](history_results.py) and the independent
[Lean check](CheckHistoryResults.lean) reconstruct both tables from
the recorded IDs, durations and score digests. The original
score matrices are needed to recompute all bytes using
`make check-revisions` and `make check-panels`. The tests here have no
draft, sampling, HTTP scheduling or image input. Use the
[generation](PERFORMANCE.md), [worker](WORKERS.md), [vision](VISION.md)
and [checkpoint](COMPARISONS.md) comparisons for those questions.
