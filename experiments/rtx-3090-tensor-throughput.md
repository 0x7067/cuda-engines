# RTX 3090 Tensor Core throughput in the CUDA engines

28 December 2026 · `denguinho-server` · `86eb34e` · CUDA 13.2 · SM86

**The 3090 sustained 109.75 TFLOP/s in BF16 at 300 W.** The register test
measured 1,019.94 BF16 operations per SM per clock with FP32 accumulation
on the existing 82 SMs. The higher rate is active. I kept the driver, kernel
module, clocks and power settings unchanged throughout. This run measures
the current configuration. A causal estimate of the speedup would require
a matched run on this same card with the earlier configuration.

**Start with Inkling’s expert projections.** They took 158.68 ms, or 61.2%
of its prefill kernel time. The NVFP4 gate/up projection alone took 96.47 ms.
Swift splits its time more evenly between W8 projections and routed experts.
Pi reads its packed weights so quickly during serial generation that memory
traffic leaves little room for arithmetic throughput alone to help.

## Local calibration

The same SM86 probe ran on the server and AX. Each launch verified one block
on each distinct SM, checked the arithmetic in every thread and read elapsed
cycles with `clock64()`. Each entry is the median of 62 per-launch SM medians.
A multiply-add counts as two operations. The 3080 provides a separate reference
for instruction rates. It has 68 SMs, a 320 W limit and driver 620.85.02.

| Inputs → accumulator | RTX 3090 operations/SM/clock | RTX 3080 operations/SM/clock |
|---|---:|---:|
| BF16 → FP32 | 1,019.94 | 512.00 |
| FP16 → FP32 | 1,019.94 | 512.00 |
| FP16 → FP16 | 994.00 | 994.01 |
| INT8 → INT32 | 2,039.88 | 2,039.89 |

The independent accumulator loops use register operands. The two cards
differ by 1.99× on both FP32-accumulating paths and agree within 0.01%
on both controls. All 248 timed 3090 launches covered 82 unique SMs.
I found no evidence of additional SMs.

| Server test | Median | Range | Median SM clock | Median board power |
|---|---:|---:|---:|---:|
| BF16 → FP32, 4096³ | 110.48 TFLOP/s | 106.72–111.73 | 1,590 MHz | 299.2 W |
| BF16 → FP32, 8192³ | **109.75 TFLOP/s** | 107.34–110.11 | 1,380 MHz | 299.6 W |
| FP16 → FP32, 4096³ | 111.33 TFLOP/s | 108.78–112.74 | 1,605 MHz | 286.0 W |
| FP16 → FP32, 8192³ | 110.88 TFLOP/s | 107.69–112.16 | 1,380 MHz | 298.9 W |
| Device copy, 256 MiB, read + write | 906.36 GB/s | 900.79–907.76 | — | — |

At 1,380 MHz the register rate scales to about 115.42 TFLOP/s across 82 SMs.
The 8192³ BF16 test reached **about 95%** of that estimate. The clock was
sampled every 100 ms, so this is an approximate comparison. The
[12 December calibration](../qwen4/experiments/c1-3090/THEORY.md#L3)
recorded 72.014 TFLOP/s for FP16 → FP32 at 4096³ and 907.16 GB/s for copies.
Its sampling method differed and it predates this boot.

The dense tests used cuBLAS with FP32 output, reduced-precision reduction
disabled and exact CPU spot checks at 64 positions per shape and pass.
CUDA events timed 12 batches per case, each with 192 calls at 4096³ or
32 calls at 8192³. After warmup I ran the cases in forward and reverse
order. The copy test used 22 batches of 25 copies.

## What the engines use

I matched CUPTI kernel names to compiled SM86 machine code. The table gives
the **share of summed GPU kernel time in kernels containing BF16 → FP32
instructions** (`HMMA.16816.F32.BF16`). These kernels also move data, unpack
weights and run other instructions. The percentages describe where time
went. They do not measure the fraction of cycles that Tensor Cores were busy.

| Engine | Serial prefill | Speculative prefill | Serial decode | Speculative decode |
|---|---:|---:|---:|---:|
| Qwen4 Swift | 85.38% | 85.50% | 0.45% | 8.47% |
| Inkling | 90.18% | 90.14% | 0.95% | 6.87% |
| Qwen3.8 Pi | 9.82% | 9.88% | 85.35% | 78.82% |

### Prefill bottlenecks

The following measurements use the two serial traces. Useful throughput
counts `2 × M × N × K` across the selected projections and divides by their
summed kernel duration. It excludes padded rows, padded columns and
dequantization work. The 8192³ dense result is a reference for scale.
Packed weights, different matrix shapes and sparse routing change the work.

| Kernel family | Calls per prompt | Mean GPU time | Share of prefill kernel time | Useful TFLOP/s |
|---|---:|---:|---:|---:|
| [Swift W8 projections](../qwen4/src/kernels.cu#L1283) | 764 | 59.86 ms | 33.88% | 60.72 |
| [Swift grouped W4 experts](../qwen4/src/kernels.cu#L7624) | 160 | 54.87 ms | 31.06% | 37.58 |
| [Inkling NVFP4 and MXFP8 experts](../inkling/src/kernels.cu#L2904) | 192 | 158.68 ms | 61.19% | 39.46 |
| [Inkling attention input projections](../inkling/src/bf16_gemm.cuh#L37) | 96 | 32.68 ms | 12.60% | 59.68 |
| Inkling attention output projections | 96 | 12.38 ms | 4.78% | 56.18 |
| [Pi W4 Marlin projections](../qwen/src/kernels.cu#L4197) | 256 | 538.17 ms | 85.12% | 92.58 |

**Inkling.** The [NVFP4 gate/up kernel](../inkling/src/kernels.cu#L4120)
accounted for 88 launches and 37.20% of all prefill kernel time. Its
speculative-run prefill took 95.66 ms in the same kernel. The first test
I would run is a comparison of useful rows versus padded rows per expert
at the actual routing distribution. Both engines route eight experts per
token. Inkling visits 48 layers with hidden width 2,304 and expert width
1,152. Swift visits 40 layers with widths 2,048 and 512. For each,
useful work is `2 × 1024 × 8 × 3 × hidden × expert width × visits`.

**Swift.** A separate replay fed the same synthetic values to the engine’s
W8 kernel and an already-expanded BF16 cuBLAS reference. All BF16 outputs
matched. Weighting ten shape medians by their actual 764 launch counts gave
57.98 ms for W8 and 45.98 ms for BF16. Both test orders favored BF16.
The [Hyper-Connection down projection](../qwen4/src/kernels.cu#L2194)
(`M=512, N=256, K=8192`) took 61.16 versus 31.40 µs per call.
Its 160 calls account for 4.76 ms of that 12.00 ms replay gap. They took
10.87 ms in the full serial prefill. Each launch used a 4 × 16 grid of
256-thread blocks. At most 64 of the 82 SMs can work on that launch.
Try a smaller output tile to create more blocks while preserving the
accumulation order. The reference excludes expansion cost and stores twice
as many weight bytes before scales. It does not predict a 12 ms engine gain.

**Pi.** Its main prefill kernel uses [FP16 accumulation](../qwen/src/kernels.cu#L4125)
inside the matrix instruction. During decode, the
[small-row kernel](../qwen/src/kernels.cu#L4734) uses BF16 → FP32 and reads
the large weight matrices. The [five target shapes](../qwen/src/kernels.cu#L5136-L5139)
contain 24,326,963,200 weights per target pass. With 4 bits per weight
and one 16-bit scale per group of 128, that is 12.544 GB per pass.

| Pi target W4 kernels | Passes | Weight and scale payload | Mean kernel time | Effective payload rate |
|---|---:|---:|---:|---:|
| Serial decode | 63 | 790.25 GB | 901.30 ms | 876.79 GB/s |
| MTP-5 verification | 18 | 225.78 GB | 263.47 ms | 856.98 GB/s |

The serial rate is 96.7% of the device-copy result. This strongly suggests
a bandwidth limit. These are logical bytes divided by time. Physical DRAM
counters would also reflect cache hits and traffic from other buffers.
Speculation reuses each weight pass across several positions.

## Greedy engine timings

Each request used a fresh sequence of 1,024 tokens and generated 64 IDs.
Prefill ends at the first output. Decode covers the remaining 63. Each
row gives the median of eight untraced runs after warmup. Total latency
is the median of each run’s combined time, excluding model load, prompt
tokenization and HTTP overhead. All runs used the same GPU configuration.
The mode comparison isolates speculation within each engine.

| Engine | Mode | Prefill tok/s | Decode tok/s | Median request | Request range |
|---|---|---:|---:|---:|---:|
| Swift | Serial | 5,623 | 203.35 | 491.93 ms | 489.61–495.13 ms |
| Swift | DFlash 2 | 5,653 | 382.31 | 345.62 ms | 342.99–349.23 ms |
| Inkling | Serial | 3,891 | 116.80 | 802.73 ms | 796.68–807.69 ms |
| Inkling | DSpark | 3,908 | 212.41 | 558.66 ms | 550.02–560.33 ms |
| Pi | Serial | 1,624 | 54.58 | 1,784.54 ms | 1,776.97–1,797.67 ms |
| Pi | MTP-5 | 1,612 | 145.80 | 1,066.55 ms | 1,060.72–1,076.57 ms |

| Engine and settings | Speculative steps | Drafts accepted / proposed | Output digest |
|---|---:|---:|---|
| Swift Qwen4-35B-A3B W4, PLE-W8, dense W8 override, 8,192 context, K8V5, radix QSA, 512-row chunks, DFlash 2 shortlist depth 5 | 19 | 44 / 95 | `ca3fe118e5a24f61` |
| Inkling-2-Mini-Unbound v3 NVFP4/MXFP8, 4,096 context, WHT-KV4 global, BF16 local, 512-row chunks, DSpark-7 | 13 | 51 / 91 | `a360b7e750ef7635` |
| Qwen3.8-27B Pi Marlin W4A16/W8A16, 4,096 context, WHT4, MTP-5, suffix off | 18 | 46 / 90 | `42af35b59bb0dbb4` |

I used one synthetic Python task with weather data, retaining the last
1,024 IDs after each native chat template. Inputs are identical across
modes within each engine. The sample cannot establish a general acceptance
rate or rank output quality across models. Swift and Inkling kept the
drafter attached for both modes. Swift counts all five proposals per
draft call, including candidates skipped by confidence gating. Inkling and
Pi can finish the last round on an accepted draft.

For each resident model I ran one warmup per mode, then `ABBA BAAB` twice
with A serial and B speculative. I enabled CUPTI only for a separate
`ABBA` pass. Each engine compared every output ID directly to its serial
warmup and checked the acceptance counts within each mode. **All 66 runs
matched** their engine’s reference. All 433,182 kernel records passed
timestamp, phase, count and classification checks with zero reported drops.
Traces are for attribution only. Timing comes from the 48 untraced trials.

AX’s RTX 3080 passed `make all` and `make check` before the 3090 run.
I ran the models sequentially under [the reservation wrapper](../scripts/with-gpu).
The peak sampled GPU temperature was 79 °C. After the run, Flux was active,
the deployment was ready, the health endpoint returned HTTP 200 and the
kernel log showed no new NVIDIA Xid events. No serving binary changed.

## GitHub evidence and hardware context

The server already reported the Tensor Core change at boot on 26 December.
Adding a published speedup to the [28 December scorecard](../PERFORMANCE-2026-12-28.md)
could count the same benefit twice.

### Two separate claims

- **Additional streaming multiprocessors (SMs).** The
  [RTX 4080 report](https://github.com/physicsdolphin/nv-uefi-unlocker/issues/237#issuecomment-8145507699)
  observed work on 78 distinct SMs, up from 76. The
  [maintainer’s 28 December Ampere findings](https://github.com/physicsdolphin/nv-uefi-unlocker/issues/169#issuecomment-8156464043)
  say that the sampled GA102 cards, including the 3090, lack the relevant
  Ada configuration. I found no verified 82-to-84 SM result for a retail 3090.
- **More work on the existing SMs.** The
  [instruction comparison](https://github.com/physicsdolphin/nv-uefi-unlocker/blob/main/docs/theoretical-uplift.en.md#L93-L101)
  identifies BF16, FP16 and TF32 Tensor Core operations that accumulate into
  FP32. FP16 accumulation and integer tensor operations already run at their
  normal full rate. Weight bit depth alone cannot tell us which path runs.

### What GitHub users measured

Each row compares the same workload within a report. All rows use one
24 GB RTX 3090 at 300 W. Rates are tokens/s unless marked otherwise.

| Workload | Stock | Higher Tensor Core rate | Difference |
|---|---:|---:|---:|
| [LawLab, 8192³ BF16 matrix multiply](https://github.com/pattalkslaw-del/rtx3090-ampere-unlock-model-benchmarks/blob/0d883e6fcc2228734ece3568cedbd18fb1521f8f/docs/full-experiment-report-20261028.md) | 68.21 TFLOP/s | 110.17 TFLOP/s | +61.5% |
| [vLLM, Qwen3.8-27B W4A16, ~6K prefill](https://github.com/Zagitta/gpu-unlock/issues/107) | 1,199 | 1,700 | +41.8% |
| Same vLLM run, 512 generated tokens | 80.7 | 82.6 | +2.4% |
| [llama.cpp, Qwen3.8-27B Q4_K_XL, 2,048-token prefill](https://github.com/pattalkslaw-del/rtx3090-ampere-unlock-model-benchmarks/blob/0d883e6fcc2228734ece3568cedbd18fb1521f8f/results/analysis.md) | 1,290.33 | 1,292.29 | +0.15% |
| Same llama.cpp run, 128 generated tokens | 39.76 | 39.72 | −0.10% |

The vLLM 0.30.0 report used Marlin, 4-bit KV, four MTP drafts and the median
of three fresh-prompt runs. Prefill energy fell from 0.246 to 0.173 J/token.
The author attributed the small decode difference to run variation. The report
does not establish identical output tokens.

**Power limits matter even for dense matrix tests.** A [three-card sweep](https://github.com/Zagitta/gpu-unlock/discussions/301)
measured BF16 gains of 41–56% at 300 W and 60–61% at 350 W. At 273 W,
[a separate Windows report](https://github.com/physicsdolphin/nv-uefi-unlocker/issues/159)
measured 64.23 → 96.38 TFLOP/s in BF16 while ordinary FP32 stayed at
22.38 TFLOP/s. These results help explain why the per-clock limit alone
predicts little about sustained performance.

I paired LawLab’s [stock](https://github.com/pattalkslaw-del/rtx3090-ampere-unlock-model-benchmarks/blob/0d883e6fcc2228734ece3568cedbd18fb1521f8f/results/stock.jsonl)
and [comparison](https://github.com/pattalkslaw-del/rtx3090-ampere-unlock-model-benchmarks/blob/0d883e6fcc2228734ece3568cedbd18fb1521f8f/results/unlocked.jsonl)
records by model ID and test length. The model and binary hashes, parameters
and power limits matched. The geometric mean of the 15 per-model rate ratios
gave **+0.21% for 2,048-token prefill and −0.28% for 128-token generation**.
There were three samples per case and one pass per configuration. In the
512-token test, 13 of 15 pairs had a coefficient of variation above 5%
in at least one configuration.

Two comparisons help explain why these numbers differ.

- **Precision.** On the same 350 W card at 8K, [Ornith-1.5-9B in llama.cpp](https://github.com/Zagitta/gpu-unlock/discussions/301)
  gained 35% prefill in BF16 and 2% in Q4. On a 3090 FE running Windows,
  [Strata’s Qwen4 IQ4_XS rows F and G](https://github.com/Niko1221/Strata/issues/9523)
  gained 12.5% and 14.6% on 9,576 and 76,482 synthetic input tokens.
  Sampled decode moved from 236.1 to 235.3 tokens/s. This is a different
  engine and precision from Swift, with only one fresh pass per input length.
- **Concurrency.** HyperQwen’s [stock](https://github.com/syv-ai/HyperQwen/issues/428#issuecomment-6575769625)
  and [comparison](https://github.com/syv-ai/HyperQwen/issues/427#issuecomment-6573791141)
  runs at 300 W used greedy DFlash2 with prefix caching at `f382342`.
  End-to-end throughput moved from 137.71 to 139.94 tokens/s for one request
  (+1.6%) and from 303.02 to 352.49 aggregate tokens/s for eight (+16.3%).
  The author published one run per configuration at this power limit.
  Tokens per step varied.

### Where the instruction matters in this checkout

| Engine | Code observed at `86eb34e` | Implication |
|---|---|---|
| Qwen4 Swift | [W8 projection](../qwen4/src/kernels.cu#L1257) and [grouped W4 experts](../qwen4/src/kernels.cu#L7624) issue [BF16 with FP32 accumulation](../qwen4/src/mma.cuh#L13). The [native grouped path](../qwen4/src/kernels.cu#L7887) starts at 32 rows. | Profile prompt chunks separately from [decode and verification](../qwen4/src/model.cu#L1109). |
| Inkling | [Grouped experts](../inkling/src/kernels.cu#L3039) use [BF16 matrix instructions](../common/bf16_tile.cuh#L22) for [eligible batches of 16+ tokens](../inkling/src/kernels.cu#L4116). | Measure grouped prefill. [Small BF16 projections](../inkling/src/kernels.cu#L378) use matrix-vector kernels. |
| Qwen3.8 Pi | [Large Marlin projections](../qwen/README.md#L138) accumulate in [FP16 inside the instruction](../qwen/src/kernels.cu#L4125), then combine groups in FP32. | The vLLM result cannot be applied directly. [Single-row reads](../PERFORMANCE-3090.md#L70) already reached 845–914 GB/s. |
| Glimmer Turbo | [U4 products](../glimmer/turbo/glimmer-turbo.patch#L5507) accumulate into integers. [LoRA](../glimmer/turbo/glimmer-lora.patch#L201) uses FP16 with FP32 accumulation. | Isolate LoRA time before predicting a gain for the whole engine. |

### Boot state and stability reports

On `denguinho-server`, the RTX 3090 reported 24 GiB, a 300 W limit, NVIDIA
open driver 595.112.07 and GSP enabled. The running kernel listed `gpu_unlock`
2.0.0 as live. Its 26 December boot entry reported success for the 3090.
Linux also logged a module signature verification warning. The module’s
`E` flag means [Linux loaded it without a verified signature](https://github.com/torvalds/linux/blob/v7.0/Documentation/admin-guide/module-signing.rst#L53-L61).
The timing results above independently establish the current rate.

One [stability report on driver 595.112.07](https://github.com/Zagitta/gpu-unlock/issues/407)
described five hard reboots in five trials when a second serving process
started a 120K prefill after the first process exited. The stock control
passed. That system paired a 3090 and 3090 Ti on X570 with the proprietary
kernel module. The cause remains unresolved. Our single-card server uses
the open module, and I found no NVIDIA Xid events in this boot’s kernel log.
