# Qwen3.8 and Inkling history

RTX 3090, 300 W, CUDA 13.2, one resident engine, context 4096, greedy
target only. Each build executes four fresh prefixes and 32 forced decode
steps per prefix. There are 144 prefill tokens in total for Qwen and 64 for
Inkling. Timing includes device argmax and waiting for each ID. Reset, page
reservation, model load and the separate full-logit capture are excluded.
Each build gets a warm-up and five repetitions. Ratios compare the preceding
listed build with the current build, using median durations. Parentheses
enclose all 25 measured pairs with half a nanosecond per prompt allowed
for rounding. The intervals are not statistical confidence intervals.

Qwen uses the same Terminal AutoRound tensors throughout. The first build
reads the source safetensors directly. Later builds read the Marlin QBIN.
Inkling uses the same Unbound v3 IBIN. The change from FP8 KV to WHT4
global and BF16 sliding-window KV deliberately changes precision. Where
cache modes or logits differ, speed alone cannot establish equivalence.

Repeats counts how many of the warm-up and five timed sequences agreed
with all 132 IDs during score capture. A value below 6/6 disqualifies
the build as a deterministic baseline. Its timings are diagnostic.
The next two parity columns compare the four prefill IDs and the 128
decode IDs. The third counts decode rows whose entire binary32 score
arrays agree byte for byte. Drivers use forward calls, with no HTTP,
prefix reuse, MTP or DSpark. An unchanged row on this short test does
not qualify an optimization of a path that the test did not exercise.

| Engine | Build | KV | Repeats | Prefix IDs | Decode IDs | Byte equal | Pre tok/s | Decode tok/s | Pre ratio | Decode ratio |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| qwen | `0a349f0` | bf16 | 3/6 | — | — | — | 313.17 | 43.81 | — | — |
| qwen | `8ac3c87` | bf16 | 3/6 | 4/4 | 127/128 | 0/128 | 512.41 | 45.29 | 1.636 (1.624, 1.643) | 1.034 (1.031, 1.036) |
| qwen | `398112b` | bf16 | 1/6 | 4/4 | 127/128 | 50/128 | 510.19 | 45.07 | 0.996 (0.992, 1.000) | 0.995 (0.992, 1.000) |
| qwen | `56b67e4` | bf16 | 0/6 | 4/4 | 127/128 | 0/128 | 562.13 | 44.58 | 1.102 (1.097, 1.109) | 0.989 (0.984, 0.994) |
| qwen | `8839f02` | bf16 | 6/6 | 4/4 | 127/128 | 0/128 | 536.76 | 44.56 | 0.955 (0.947, 0.966) | 1.000 (0.994, 1.007) |
| qwen | `3077943` | bf16 | 6/6 | 4/4 | 128/128 | 128/128 | 534.93 | 44.40 | 0.997 (0.987, 1.001) | 0.996 (0.991, 1.000) |
| qwen | `cee3323` | bf16 | 6/6 | 4/4 | 128/128 | 128/128 | 534.25 | 44.35 | 0.999 (0.997, 1.002) | 0.999 (0.997, 1.001) |
| qwen | `721acc5` | bf16 | 6/6 | 4/4 | 128/128 | 128/128 | 544.96 | 45.04 | 1.020 (1.016, 1.025) | 1.016 (1.012, 1.021) |
| qwen | `b6d9b64` | bf16 | 6/6 | 4/4 | 128/128 | 128/128 | 540.65 | 44.70 | 0.992 (0.986, 0.996) | 0.992 (0.987, 0.998) |
| qwen | `8b8aa1e` | bf16 | 6/6 | 4/4 | 128/128 | 128/128 | 543.62 | 44.96 | 1.005 (1.000, 1.010) | 1.006 (1.000, 1.009) |
| qwen | `7443958` | bf16 | 6/6 | 4/4 | 128/128 | 128/128 | 536.91 | 44.55 | 0.988 (0.984, 0.999) | 0.991 (0.987, 0.996) |
| qwen | `e084ba7` | bf16 | 6/6 | 4/4 | 128/128 | 128/128 | 536.60 | 44.49 | 0.999 (0.991, 1.003) | 0.999 (0.994, 1.003) |
| qwen | `98b3631` | bf16 | 6/6 | 4/4 | 128/128 | 128/128 | 535.00 | 44.38 | 0.997 (0.990, 1.001) | 0.998 (0.995, 1.001) |
| qwen | `140ea96` | bf16 | 6/6 | 4/4 | 128/128 | 128/128 | 544.46 | 45.01 | 1.018 (1.009, 1.024) | 1.014 (1.007, 1.018) |
| qwen | `ffc24ed` | bf16 | 6/6 | 4/4 | 128/128 | 128/128 | 536.99 | 44.47 | 0.986 (0.978, 0.993) | 0.988 (0.982, 0.997) |
| qwen | `3f00280` | bf16 | 6/6 | 4/4 | 128/128 | 128/128 | 543.63 | 47.82 | 1.012 (1.008, 1.020) | 1.075 (1.068, 1.083) |
| inkling | `86796fa` | fp8 | 6/6 | — | — | — | 241.80 | 75.82 | — | — |
| inkling | `ddca28b` | fp8 | 6/6 | 4/4 | 128/128 | 128/128 | 241.70 | 76.22 | 1.000 (0.993, 1.006) | 1.005 (1.003, 1.007) |
| inkling | `3381af5` | fp8 | 6/6 | 4/4 | 127/128 | 7/128 | 240.42 | 82.38 | 0.995 (0.989, 1.000) | 1.081 (1.079, 1.083) |
| inkling | `41549fb` | fp8 | 6/6 | 4/4 | 126/128 | 0/128 | 207.92 | 88.29 | 0.865 (0.861, 0.870) | 1.072 (1.069, 1.075) |
| inkling | `3383599` | fp8 | 6/6 | 4/4 | 128/128 | 128/128 | 208.23 | 88.29 | 1.002 (0.996, 1.004) | 1.000 (0.997, 1.002) |
| inkling | `d57efb0` | fp8 | 6/6 | 4/4 | 128/128 | 128/128 | 211.74 | 89.44 | 1.017 (1.014, 1.019) | 1.013 (1.011, 1.015) |
| inkling | `42b2405` | fp8 | 6/6 | 4/4 | 128/128 | 128/128 | 211.25 | 89.36 | 0.998 (0.994, 1.000) | 0.999 (0.997, 1.001) |
| inkling | `88ecfba` | fp8 | 6/6 | 4/4 | 128/128 | 64/128 | 211.53 | 89.61 | 1.001 (1.000, 1.007) | 1.003 (1.000, 1.005) |
| inkling | `26a4f5d` | fp8 | 6/6 | 4/4 | 128/128 | 128/128 | 210.96 | 89.38 | 0.997 (0.992, 1.000) | 0.997 (0.996, 1.000) |
| inkling | `41704e3` | fp8 | 6/6 | 4/4 | 128/128 | 128/128 | 211.17 | 89.43 | 1.001 (0.996, 1.004) | 1.001 (0.999, 1.002) |
| inkling | `8a499a1` | fp8 | 6/6 | 4/4 | 128/128 | 128/128 | 210.06 | 89.09 | 0.995 (0.994, 1.001) | 0.996 (0.995, 1.000) |
| inkling | `5fbf69c` | wht4-swa-bf16 | 6/6 | 4/4 | 124/128 | 0/128 | 211.65 | 89.39 | 1.008 (1.002, 1.010) | 1.003 (1.000, 1.005) |
| inkling | `a074dcf` | wht4-swa-bf16 | 6/6 | 4/4 | 128/128 | 128/128 | 210.82 | 88.97 | 0.996 (0.992, 0.999) | 0.995 (0.993, 0.999) |
| inkling | `425d9eb` | wht4-swa-bf16 | 6/6 | 4/4 | 128/128 | 128/128 | 211.13 | 89.41 | 1.001 (0.999, 1.006) | 1.005 (1.001, 1.007) |
| inkling | `ffc24ed` | wht4-swa-bf16 | 6/6 | 4/4 | 128/128 | 128/128 | 210.75 | 89.06 | 0.998 (0.994, 1.002) | 0.996 (0.995, 1.000) |
| inkling | `a55a69c` | wht4-swa-bf16 | 6/6 | 4/4 | 128/128 | 64/128 | 211.69 | 89.45 | 1.004 (1.000, 1.008) | 1.004 (1.001, 1.006) |
| inkling | `1a90a20` | wht4-swa-bf16 | 6/6 | 4/4 | 128/128 | 128/128 | 211.11 | 89.22 | 0.997 (0.993, 1.001) | 0.997 (0.995, 1.000) |

## Cumulative change

Inkling's comparison below includes the change of KV precision.

| Engine | Builds | Prefix IDs | Decode IDs | Byte equal | Pre ratio | Decode ratio |
|---|---|---:|---:|---:|---:|---:|
| qwen | `0a349f0` → `3f00280` | 4/4 | 128/128 | 0/128 | 1.736 (1.722, 1.742) | 1.091 (1.087, 1.096) |
| inkling | `86796fa` → `1a90a20` | 4/4 | 125/128 | 0/128 | 0.873 (0.868, 0.876) | 1.177 (1.173, 1.180) |

## Repeatability

These lists show the warm-up, five timed picks and untimed capture in
that order. Steps start at zero after each prefix. The inputs were
forced identically. A changed prediction never feeds the next step.

- qwen `0a349f0` changed at JSON step 30 (67, 67, 67, 56989, 67, 67, 67), arithmetic step 25 (494, 1439, 1439, 494, 1439, 494, 1439).
- qwen `8ac3c87` changed at JSON step 30 (56989, 67, 56989, 67, 56989, 67, 67), arithmetic step 25 (1439, 494, 494, 494, 494, 494, 494).
- qwen `398112b` changed at JSON step 30 (67, 56989, 67, 67, 67, 67, 56989), arithmetic step 25 (494, 494, 494, 1439, 494, 1439, 494).
- qwen `56b67e4` changed at JSON step 30 (67, 56989, 67, 67, 67, 56989, 67), arithmetic step 25 (1439, 1439, 1439, 1439, 1439, 1439, 494).

### Isolated Qwen control

These diagnostic builds use [a separate result cell](isolated.patch)
in the 128-thread sum and leave all other kernels unchanged. They use
the same driver, flags, Terminal weights and forced tokens as the series
above. Each must reproduce all four prefill choices and 128 decode
choices six times or the control is rejected. Compare the [repeat
records](isolated.txt) with [the original records](panels.txt).
These observations do not exclude other races.

The first comparison across the pack format change is between
`0a349f0-fixed` (original AutoRound files) and `8ac3c87-fixed` (Marlin
QBIN). For reproducibility the historical table above still reports
the unmodified, sometimes unstable builds. Below, each row compares
to its predecessor except the last, which compares the corrected first
build with the last unmodified target in the series.

| Control | Reference | Candidate | Repeats | Prefix IDs | Decode IDs | Byte equal | Pre tok/s | Decode tok/s | Pre ratio | Decode ratio |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| isolated | `0a349f0-fixed` | `8ac3c87-fixed` | 6/6 | 4/4 | 127/128 | 0/128 | 512.27 | 45.25 | 1.634 (1.628, 1.646) | 1.033 (1.031, 1.037) |
| isolated | `8ac3c87-fixed` | `398112b-fixed` | 6/6 | 4/4 | 127/128 | 109/128 | 513.73 | 45.37 | 1.003 (0.998, 1.007) | 1.003 (0.996, 1.006) |
| isolated | `398112b-fixed` | `56b67e4-fixed` | 6/6 | 4/4 | 127/128 | 0/128 | 565.47 | 44.64 | 1.101 (1.093, 1.105) | 0.984 (0.979, 0.990) |
| isolated | `0a349f0-fixed` | `3f00280` | 6/6 | 4/4 | 128/128 | 0/128 | 543.63 | 47.82 | 1.735 (1.725, 1.742) | 1.092 (1.087, 1.095) |
