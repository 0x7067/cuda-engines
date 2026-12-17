# Qwen3.8 DFlash and suffix generation

One 300 W RTX 3090, context 4,096, BF16 KV, host-mapped embeddings,
no MTP weights, prefix reuse off. The [driver](../../qwen/tests/bench_draft.cpp)
uses the four prompts in the [checkpoint replay](GREEDY.md) for each pack.
Both the target and the optional W4 DFlash weights are [pinned](packs.sha256).
All choices are compared with the saved serial CUDA histories.

In each [recording](draft/) the serial and DFlash engines run in separate
processes. This prevents CUDA graphs captured with one configuration
from entering the other. Both process orders are tested. Suffix lookup
alternates on and off inside each process. After one warm-up per
configuration, each trial generates 64 greedy IDs per prompt. It times
the last 63, for 252 tokens per trial. Rates use the median duration
of four trials per configuration. Bounds cover all 16 ratios per
comparison and include half a nanosecond of rounding per prompt.
The last two columns show accepted/proposed counts in timed trials.
A dash means no such proposals occurred.

| Pack | Path | Tokens/s | Median speedup | Strict bounds | DFlash | Suffix |
|---|---|---:|---:|---|---:|---:|
| pi | Serial | 49.43 | — | — | — | — |
| pi | Suffix | 50.25 | 1.017× | (1.009, 1.031) | — | 20/56 |
| pi | DFlash | 135.85 | 2.749× | (2.717, 2.795) | 748/1904 | — |
| pi | DFlash + suffix | 134.28 | 2.717× | (2.677, 2.758) | 732/1904 | 12/28 |
| terminal | Serial | 49.04 | — | — | — | — |
| terminal | Suffix | 49.83 | 1.016× | (1.002, 1.038) | — | 20/56 |
| terminal | DFlash | 150.24 | 3.064× | (3.040, 3.096) | 780/1708 | — |
| terminal | DFlash + suffix | 148.19 | 3.022× | (2.991, 3.051) | 772/1708 | 4/28 |
| cyber | Serial | 49.22 | — | — | — | — |
| cyber | Suffix | 50.06 | 1.017× | (1.004, 1.038) | — | 20/28 |
| cyber | DFlash | 148.80 | 3.023× | (2.992, 3.081) | 776/1736 | — |
| cyber | DFlash + suffix | 146.78 | 2.982× | (2.946, 3.039) | 760/1736 | 12/28 |

Each process also generates four untimed continuations with temperature
0.6 and top-k 1. This exercises sampling while forcing the target to
assign all probability to its first choice. No stochastic parity or
throughput guarantee for larger top-k follows. Across the three packs,
all 12,288 greedy IDs from the measured trials, 6,144 warm-up IDs and
3,072 sampled IDs match the serial target. Of the 12,288 greedy IDs,
192 came from prefill and 12,096 entered the decode timers.
See the [sampling contracts](../COVERAGE.md#sampling)
for the strict rejection comparison and the role of rounding.
