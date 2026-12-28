# RTX 3090 performance scorecard · 28 December 2026

Inkling saved the most time on the four-prompt suite, **55.46 ms per
request**. Swift saved **19.02 ms** and Pi saved **31.80 ms**. For
Glimmer Turbo the clear win was extending four cached conversations,
**169.26 ms per extension**. Its single-slot controls showed no
consistent improvement.

## Before and after

Measured on `denguinho-server`, one RTX 3090 24 GiB at 300 W, SM86,
driver 595.112.07, CUDA 13.2.86. A uses the kernels from
`aefb968beb502caae567bf851a3cacacbcac1995`. B uses this revision's
kernels. Each row keeps the weights, precision, sampling settings and
input IDs fixed between A and B. Compare within a row. The models use
different tokenizers, weights and generation policies.

| Engine | Input tok/s | Output tok/s | Mean time, ms | Time saved | Wins |
|---|---:|---:|---:|---:|---:|
| [Inkling v3](inkling/README.md#attention-and-expert-scheduling) | 3,125.93 → 3,490.41 (+11.66%) | 133.80 → 139.26 (+4.08%) | 829.73 → 774.28 | **55.46 ms (6.68%)** | 16/16 |
| [Qwen4 Swift](qwen4/PERFORMANCE-3090.md#swift-prefill-and-verification-on-28-december) | 4,804.97 → 5,107.97 (+6.31%) | 277.22 → 283.37 (+2.22%) | 464.67 → 445.65 | **19.02 ms (4.09%)** | 16/16 |
| [Qwen3.8 Pi](qwen/README.md#w4-projection-wht4-attention-and-mtp) | 1,494.83 → 1,546.54 (+3.46%) | 120.19 → 121.65 (+1.21%) | 1,287.30 → 1,255.50 | **31.80 ms (2.47%)** | 16/16 |
| [Glimmer Turbo](glimmer/turbo/README.md#skipping-empty-cache-blocks), four cached slots | 1,514.77 → 1,615.92 (+6.68%) | One next token | 2,704.04 → 2,534.79 | **169.26 ms (6.26%)** | 8/8 |

Native engine time includes prefill and 64 greedy output tokens.
Glimmer's four-slot row measures prefill only. Each request extended
one slot by 4,096 tokens while the other three retained their prefixes.
Requests ran sequentially. The workload saved 2.71 seconds over 65,536
new tokens per version. These measurements exclude model loading,
tokenization, HTTP overhead and queueing. Throughput and time saved
use unrounded sums, so rounded endpoints can differ by 0.01.

### Where the time went

| Mean per request | Prefill, ms | Decode, ms | Prefill saved | Decode saved |
|---|---:|---:|---:|---:|
| Inkling | 351.42 → 314.72 | 478.32 → 459.56 | 36.70 ms | 18.76 ms |
| Swift | 237.41 → 223.33 | 227.26 → 222.33 | 14.08 ms | 4.93 ms |
| Pi | 763.13 → 737.61 | 524.17 → 517.88 | 25.52 ms | 6.28 ms |

Longer prompts benefited most. The 76-day aggregation task saved
109.31 ms on Inkling, 34.02 ms on Swift and 64.99 ms on Pi. On the short
Python task the savings were 19.32, 7.99 and 5.49 ms respectively.

| Workload | Inkling, ms | Swift, ms | Pi, ms |
|---|---:|---:|---:|
| 0 · Python LRU cache and tests | 453.96 → 434.65 | 244.69 → 236.71 | 750.49 → 744.99 |
| 1 · Aggregate 22 days of temperatures | 727.90 → 691.15 | 364.79 → 350.31 | 827.77 → 807.28 |
| 2 · Aggregate 76 days | 1,228.86 → 1,119.55 | 754.68 → 720.66 | 2,038.80 → 1,973.82 |
| 3 · Review [scripts/with-gpu](scripts/with-gpu) | 908.22 → 851.76 | 494.52 → 474.95 | 1,532.13 → 1,495.90 |
| 4 · Short Python task with speculation off | 570.37 → 558.67 | 331.12 → 327.13 | 1,190.57 → 1,182.20 |

Case 4 is a separate serial control. Output rates there changed from
122.51 to 122.68 tok/s on Inkling, 204.73 to 206.64 on Swift and 55.25 to
55.64 on Pi. The larger gains in the first table depend in part on
how many draft tokens the target accepts.

### Glimmer single-slot controls

| Uncached request | Pairs | Input tok/s | Output tok/s | Mean time, ms | Time change |
|---|---:|---:|---:|---:|---:|
| 17,309 in, 48 greedy out | 4 | 1,928.05 → 1,923.53 | 52.90 → 52.87 | 9,884.81 → 9,906.44 | 21.64 ms slower (+0.22%) |
| 190 in, 160 sampled out | 8 | 1,337.08 → 1,290.97 | 125.91 → 125.91 | 1,412.85 → 1,417.91 | 5.06 ms slower (+0.36%) |
| Same sampled request, separate repeat | 32 | 1,210.26 → 1,227.93 | 125.26 → 125.44 | 1,434.33 → 1,430.24 | 4.10 ms faster (−0.29%) |

The initial 3.45% short-prompt prefill loss prompted a longer repeat.
The repeat showed a 1.46% gain. All 40 pairs produced the same 160 IDs,
735 draft proposals and 110 accepted tokens per request. Neither run
changed mean request time by more than 0.4%.

## What changed

CUPTI kernel activity on the original builds directed the experiments
toward the most expensive operations. Isolated timings screened variants.
The scorecard above uses full-model times.

- **Inkling** now loads transposed K/V tiles with vector operations,
  keeps the 16-split local attention reduction, and groups routed
  expert work into smaller jobs. The normal 512-row chunks reuse spare
  bits in the existing sort buffer. Standalone calls with 8,192 or
  more rows keep full-width route indices.
- **Swift** pipelines the expert router, fuses mixing with the four
  Hyper-Connection gates on long prompts, and uses smaller W8 tiles
  for short tails. An eight-way comparison showed that narrowing full
  tiles could hurt long prompts. Verification reuses W8 inputs,
  schedules the GDN recurrence across warps, and interleaves routed and
  shared expert work.
- **Pi** unpacks W4 pairs together, unrolls split-K work and shares
  WHT4 cache reads across query heads. MTP fills all required KV rows
  and skips unused hidden outputs. A different W4 block order lost time
  on a real prompt despite good isolated results, so Pi kept its old order.
- **Glimmer Turbo** uses the first negative position in a completely
  empty 64-cell block to jump to the next possible match. Mixed blocks
  still check visibility. The change builds on the earlier Q4 unpack
  optimization, already present in A.

The weight files, KV formats and configured context limits stayed the
same. The changes add no persistent GPU buffers. Local release binary
sizes grew by 47.6 KiB for Pi, 256.5 KiB for Swift and 175.7 KiB for
Inkling. Their runtime library dependencies stayed the same. All four
builds require GLIBC symbols no newer than 2.38. No deployment or
serving configuration change was part of this measurement.

## Swift model loading

A separate follow-up measured the time to load a Swift weight pack
into a fresh process. On the same 3090, this took **32.16 s → 13.76 s**,
saving **18.40 s (57.21%)** in one matched pair. This saving applies
when loading the model, once per switch or startup. It is excluded from
the request times above.

The temporary host table now follows the Linux page policy. The
[load test](qwen4/PERFORMANCE-3090.md#swift-weight-loading-on-28-december)
recorded no memory compaction stalls during the second run. Both runs
produced the same 23 output hashes. Memory fragmentation and competing
disk traffic can change the size of the improvement.

## Measurement protocol

| Engine | Model and cache | Speculation |
|---|---|---|
| Inkling | Inkling-2-Mini-Unbound v3, NVFP4/MXFP8, 4,096 positions, WHT-KV4 + FP8 global, BF16 SWA, host cache off | DSpark, 7 drafts |
| Swift | Qwen4-35B-A3B, W4/PLE-W8 with Fable 5 dense W8 override, 8,192 positions, K8V5, radix QSA, chunks of 512 | DFlash 2 shortlist, adaptive up to 5 drafts |
| Pi | Qwen3.8-27B Pi, Marlin W4A16/W8A16, 4,096 positions, WHT4, prefix cache off | MTP-5, suffix off |
| Glimmer Turbo | Muse Glimmer 1.5 30B, clean Fable 5 LoRA, unified 1,048,576 positions, six slots, Q4_0 global and Q8_0 sliding KV, batch 1,536 and microbatch 512 | DFlash 2 tree of 32, maximum 15 drafts. Sampled controls used seed 42, temperature 1, top-p 0.95, top-k 64 and min-p 0 |

**Native runs.** The Qwen prompt sizes were 32, 764, 2,546 and 1,221
tokens. Inkling's chat template yielded 49, 689, 2,255 and 1,401.
Each model stayed resident with separate CUDA graphs for A and B.
The timing driver switched the affected launchers before capture.
Pi used the same host control loop for both versions and requested the
full MTP hidden output in A. This measures the effect of the compute
changes. Independent release binaries checked the complete code paths.

Both serial and speculative paths warmed each prompt and compared
actual token arrays. Each prompt then ran four balanced rounds of
four requests, alternating ABBA and BAAB and rotating prompt order.
Every measurement started from a fresh sequence. The driver rejected
changed IDs, draft counts, accepted counts or additional verifier graph
captures. There were 32 measured speculative requests per version per
engine and eight serial controls. A win means B took less total time
than A within that block. The rounds share a GPU and a model, so the
counts describe these workloads and do not establish statistical
significance for other prompts.

**Glimmer runs.** Each of four slots first processed 17,408 tokens.
The measured rounds extended each slot eight times to 50,176 tokens,
rotating slot order and alternating BAAB with ABBA. The long uncached
and short sampled controls used balanced pairs in a separate session.
A longer sampled repeat started a fresh server. Warmups are excluded.

**Rates.** Divide total tokens by total measured seconds, separately
for each phase. The Qwen engines return the first token at the end of
prefill, leaving 63 decode transitions. Inkling times generation of all
64 tokens. Glimmer uses the server's prompt and predicted token counts.
Time saved is the difference of mean durations divided by the original
mean for the percentage. These are warm engine measurements on this
card. The cross-model differences in the table mix different tasks,
formats and policies.

## Verification and records

- Clean RTX 3080 SM86 build and `make check`, all three self-tests,
  Pi GEMM tests and Inkling's 8,193-row CPU oracle passed. Tests cover
  exact partial GDN commits, WHT4 and sliding attention, routed slots,
  HC gates, router logits and MTP cache and final-row parity.
- On the RTX 3090, Pi matched all 12 standalone hashes across MTP,
  sampled suffix and DFlash 2. INT8 golden checks, WHT4 batch and prefix
  tests, tokenizer, loader and the BF16 vision smoke test passed.
- Swift's standalone suite reported 21 exact comparisons and matched all
  23 hashes between builds. Inkling matched all 102,429,696 bytes of
  FP32 logits over 128 positions and 200,058 vocabulary entries. Its five
  greedy DSpark cases and sampled checkpoint and cutoff checks passed.
- Glimmer passed `make check-glimmer-turbo` and the CUDA comparisons for
  both Q4 unpack and compact block skipping. The production build
  reproduced the paired runs' next token on all 36 slot checks, all 48 long-prompt
  greedy IDs and all 160 sampled IDs. These checks compare the same
  quantized weights between versions. They do not measure agreement
  with an unquantized checkpoint.

Read the raw measurements for [Inkling](proofs/baselines/sm86/2026-12-28/inkling.csv),
[Swift](proofs/baselines/sm86/2026-12-28/swift.csv),
[Pi](proofs/baselines/sm86/2026-12-28/pi.csv) and
[Glimmer](proofs/baselines/sm86/2026-12-28/glimmer.csv).
[The offline checker](proofs/baselines/sm86/2026-12-28/score.py)
validates the run order, counts and output digests and recomputes the
tables from the logged durations. It needs only Python 3.

```sh
python3 proofs/baselines/sm86/2026-12-28/score.py
```

For a new run, first build and check the matching source on AX.

```sh
bb ax run --hand gpu-box --timeout 900 'make CUDA_ROOT=$CUDA_ROOT all && make CUDA_ROOT=$CUDA_ROOT check && ./inkling/build/test_experts --large'
```

On the RTX 3090 host, run one model at a time with `scripts/with-gpu`.
The [23 December audit](PERFORMANCE-3090.md) records earlier workloads
with a different baseline. Its gains should be kept separate.
