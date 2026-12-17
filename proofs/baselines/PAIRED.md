# Paired reductions in the target model

The baseline is [the scalar fix](../Reduction.lean) at
`7849555`. The candidate at `bd7e938` sums two quantities in the same
warp and block reductions. Each component keeps its original addition
order. Both builds use separate output storage, avoiding an earlier race.

These runs used the same RTX 3090 at 300 W, CUDA 13.2, context 4096,
Terminal AutoRound and Inkling Unbound v3, fixed inputs, fresh state and
no speculative decoding. Each model ran once to warm up and five times
for timing, then once to save scores. See [the panel protocol](PANEL-HISTORY.md).
We ran scalar then paired and repeated with the order reversed. The
indices `before` and `after` always denote scalar and paired respectively.

Each comparison requires all four end-of-prefill and 128 decode rows
to match byte for byte across both builds and both orders. This includes
all 248320 scores per Qwen position and all 200058 per Inkling position.
Hashes, per-row predictions, all times and strict bounds are stored
alongside this table. Ratios use baseline over candidate median times.
Parentheses bound every combination of the five repetitions per side,
allowing half a nanosecond of rounding per prompt.

| Engine | KV | Order | Prefill tok/s | Decode tok/s | Prefill ratio | Decode ratio |
|---|---|---|---:|---:|---:|---:|
| qwen | bf16 | scalar first | 548.32 → 543.16 | 48.09 → 47.74 | 0.991 (0.984, 0.996) | 0.993 (0.985, 1.000) |
| qwen | bf16 | paired first | 539.11 → 542.72 | 47.47 → 47.74 | 1.007 (1.004, 1.012) | 1.006 (1.001, 1.011) |
| inkling | wht4-swa-bf16 | scalar first | 211.74 → 211.52 | 89.40 → 89.76 | 0.999 (0.995, 1.003) | 1.004 (1.000, 1.005) |
| inkling | wht4-swa-bf16 | paired first | 211.92 → 212.65 | 89.38 → 90.19 | 1.003 (1.000, 1.008) | 1.009 (1.007, 1.012) |
