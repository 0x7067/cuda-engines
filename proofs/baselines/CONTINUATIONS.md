# Greedy continuations on the original Qwen4 and Inkling checkpoints

The serial engine generated each history. Each accelerated method had
to reproduce those IDs. An independent instrumented serial replay had
to supply all scores and reproduce every winner. Counts below compare
those winners to CPU controls on the same history. A prefix of zero
means the first prediction differed. The CPU scored the forced CUDA
history. Interpreting the common prefix as a free-running CPU result
assumes causal evaluation with stable arithmetic across batch shapes
and prefix lengths. Ties use the lowest ID. This comparison measures prediction
agreement and says nothing about which choice is better.

- **Qwen4 base and Unbound v1.4** use greedy MTP depths 0–4, with
  K8V5, radix QSA and capacity 8192. The serial histories also match the
  recorded sequence hashes in the base and all three Unbound sweeps.
- **Swift** uses K8V5, capacity 262144 and the dense W8 overlay. The
  comparison checks target, suffix and DFlash on the six greedy workloads.
  The Qwen4 captures are separate from the [timings](PERFORMANCE.md).
  The BF16 and reconstructed controls use the same CPU implementation.
  Reconstruction rounds the decoded packed weights to BF16.
- **Inkling Unbound v3** uses WHT4 global and BF16 sliding-window caches
  at capacity 4096. The IDs come from all five [timed pairs](timings/final/inkling.txt).
  The original source contains NVFP4 and MXFP8 experts. The second control
  keeps the CPU hidden states and changes just the output head to the
  reconstructed INT8 values. CUDA also changes rounding, applies the
  global expert scales after reduction and weights the routed activation
  before W2. A difference from the head-only control cannot be attributed
  solely to the KV cache. The arithmetic stop is included.

The [runs](continuations.tokens) give prompts and complete generated IDs.
The [first-difference index](continuation-first.tsv) references both
score rows in the portable kit, with zero-based prompt and step indices.
See also [Qwen3.8](GREEDY.md) and [the shared fixed inputs](COMPARISONS.md).

| Pack | CPU control | Prompt | Common prefix | CPU / CUDA at first difference | Top-1 on CUDA history | Identical score rows |
|---|---|---|---:|---|---:|---:|
| qwen4 | bf16 | chat | 19/128 | 353 / 271 | 103/128 | 0/128 |
| qwen4 | bf16 | code | 13/128 | 10804 / 2892 | 110/128 | 0/128 |
| qwen4 | bf16 | math | 22/128 | 283 / 314 | 118/128 | 0/128 |
| qwen4 | reconstructed | chat | 20/128 | 40 / 77264 | 118/128 | 0/128 |
| qwen4 | reconstructed | code | 45/128 | 8771 / 11248 | 124/128 | 0/128 |
| qwen4 | reconstructed | math | 46/128 | 24876 / 3679 | 125/128 | 0/128 |
| unbound | bf16 | chat | 10/128 | 380 / 5861 | 102/128 | 0/128 |
| unbound | bf16 | code | 25/128 | 10597 / 13 | 105/128 | 0/128 |
| unbound | bf16 | math | 22/128 | 283 / 314 | 123/128 | 0/128 |
| unbound | reconstructed | chat | 44/128 | 5281 / 513 | 124/128 | 0/128 |
| unbound | reconstructed | code | 38/128 | 25605 / 6607 | 119/128 | 0/128 |
| unbound | reconstructed | math | 22/128 | 283 / 314 | 127/128 | 0/128 |
| swift | bf16 | chat | 2/192 | 16561 / 6587 | 176/192 | 0/192 |
| swift | bf16 | code | 16/192 | 449 / 264 | 186/192 | 0/192 |
| swift | bf16 | math | 69/192 | 15328 / 66424 | 188/192 | 0/192 |
| swift | bf16 | pt | 12/192 | 332 / 12 | 184/192 | 0/192 |
| swift | bf16 | json | 64/192 | 21 / 16 | 191/192 | 0/192 |
| swift | bf16 | count | 192/192 | — | 192/192 | 0/192 |
| swift | reconstructed-dense | chat | 25/192 | 1892 / 321 | 187/192 | 0/192 |
| swift | reconstructed-dense | code | 23/192 | 10597 / 10505 | 189/192 | 0/192 |
| swift | reconstructed-dense | math | 38/192 | 2542 / 220 | 190/192 | 0/192 |
| swift | reconstructed-dense | pt | 17/192 | 55822 / 3825 | 187/192 | 0/192 |
| swift | reconstructed-dense | json | 63/192 | 17 / 16 | 191/192 | 0/192 |
| swift | reconstructed-dense | count | 192/192 | — | 192/192 | 0/192 |
| inkling | source | python | 64/64 | — | 64/64 | 0/64 |
| inkling | source | portuguese | 54/64 | 149923 / 185382 | 63/64 | 0/64 |
| inkling | source | arithmetic | 39/39 | — | 39/39 | 0/39 |
| inkling | head8 | python | 64/64 | — | 64/64 | 0/64 |
| inkling | head8 | portuguese | 54/64 | 149923 / 185382 | 63/64 | 0/64 |
| inkling | head8 | arithmetic | 39/39 | — | 39/39 | 0/39 |
