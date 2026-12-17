# Swift's optional fast verifier changes predictions

On the RTX 3090, `--fast-verify` changed 4 of 6 greedy continuations.
The first 128 default IDs on each prompt agreed with [serial greedy
decoding](continuations.tokens). Code and counting also kept their IDs
with the option enabled. All six first decode score rows changed, including
those two. The prefill rows were identical.

| Prompt | First change, counting prefill as 1 | Default ID | Fast ID |
|---|---:|---:|---:|
| chat | 58 | 1892 | 13 |
| math | 62 | 1104 | 11 |
| pt | 18 | 3825 | 55822 |
| json | 64 | 16 | 17 |

Each pair uses identical input IDs through the previous decision. Both
winners are strict. For each first mismatch the default row also matched the
independently captured serial row byte for byte. The portable check verifies
all 248,320 scores on both sides of each mismatch. The full serial file
is required to repeat the third comparison.

With Swift W4, W8 PLE and the W8 dense overlay, K8V5 KV, radix QSA,
context 8,192, chunk 512, no MTP and four DFlash 2 proposals from a
98,304-ID shortlist, median throughput changed from **199.42
to 214.99 tokens/s** (1.078×). The inputs match but the
generated histories and verification counts differ, so this comparison
is ineligible for an exact speedup claim.

[test_fast_verify](../../qwen4/tests/test_fast_verify.cpp) warmed separate
CUDA graphs and checked the greedy winners of every returned row. Five
alternating pairs timed six prompts each, excluding prefill, graph capture
and full vocabulary readback. Each sample emitted 762 timed tokens and
reproduced that mode's own warm-up IDs. Default used 239 decode steps and
fast used 240. The [log](timings/fast-verify.txt) has SHA-256
`9f0dbf3a09f05ab24fbae6a207ece2239a8c9d0dcc605d98c699528998ea11fe`.
