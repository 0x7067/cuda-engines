# RTX 3090 performance audit, 23 December 2026

The [28 December scorecard](PERFORMANCE-2026-12-28.md) measures the subsequent changes against `aefb968` on the same card. The workloads differ between audits.

Measured on denguinho-server, RTX 3090 24 GiB at a 300 W limit, driver 595.112.07, CUDA 13.2, SM86. The baseline is `0c01f5c`. The RTX 3080 was used for correctness and sanitizer checks only. No serving binaries were staged.

These are workload-specific measurements during development. The rows use the build at which each change was tested. The full text suite was not repeated after the last tokenizer, controller and vision edits. Load time, queueing, tokenization and network latency are excluded from kernel and model timings. Ratios across different models or precision modes are not meaningful.

| Workload | Original | Optimized | Change |
|---|---:|---:|---:|
| Qwen3.8 Pi, 2,048-token prefill | 1,704.8 ms | 1,287.95 ms | 24.5% less time |
| Same run, 128-token greedy DFlash 2 decode | 54.4 tok/s | 61.85 tok/s | 13.7% faster |
| Qwen4 Swift, 4,096-token prefill | 2,013.55 ms | 954.40 ms | 52.6% less time |
| Swift, 4,096 context, plain greedy decode | 191.5 tok/s | 191.4 tok/s | Flat |
| Swift, DFlash 2 with two drafts, chat | 198.7 tok/s | 243.8 tok/s | 22.7% faster |
| Same configuration, code | 268.8 tok/s | 331.6 tok/s | 23.4% faster |
| Same configuration, math | 263.8 tok/s | 323.9 tok/s | 22.8% faster |
| Inkling v3, one 512-token prefill chunk | 318.482 ms | 135.072 ms | 57.6% less time |
| Inkling target, 1 / 8 rows | 9.480 / 23.618 ms | 8.639 / 16.296 ms | 8.9% / 31.0% less time |
| Inkling DSpark, seven proposals | 5.540 ms | 2.098 ms | 62.1% less time |

## Workloads and checks

- **Qwen3.8** used Pi W4A16, WHT4, context 4,096, MTP off, DFlash 2 and seven proposals. The two measurements per build ran in original, optimized, optimized, original order. Prefills were 1,691.2, 1,285.4, 1,290.5 and 1,718.4 ms. The Marlin path reuses activation preparation, improves MMA utilization and splits long GQA reads. The draft path avoids copying retained KV on every commit. Separate continuation checks compared all 16 Pi cases in both orders.
- **Qwen4 Swift** used the W4/PLE-W8 pack, dense W8 override, K8V5, radix QSA, context 4,608, DFlash 2 shortlist and a 128-token generation limit. These are two suite runs, one per build. All 30 MTP and DFlash 2 comparisons reported EXACT against greedy and matched baseline output hashes. Sparse verification, restore and rollback also passed. Grouped expert GEMMs, W8 tile scheduling, sparse attention and parallel hyper-connections account for the main gains. Plain single-token decode remains an important limit.
- **Inkling** used v3 NVFP4/MXFP8, WHT-KV4 plus FP8, BF16 SWA, context 4,096, host KV disabled and DSpark enabled. The control uses the original compute kernels with the benchmark's graph capture and unwritten input gaps corrected. The table gives per-call profile timings. A separate 128-position trace matched all 102,429,696 bytes of FP32 logits. All 68 greedy and sampled cases matched IDs, acceptance and finish state. An earlier bidirectional generation test checked 100 ratios in each mode and found 1.070–1.101× serial and 1.291–1.320× DSpark throughput. That check covers its recorded build. Original BF16 checkpoint agreement was 166/167 for Inkling and 244/256 for Pi, distinct from parity between quantized builds.
- **Glimmer turbo** used Amuse, hybrid unified KV, Q8_0 K/V, shared context 1,048,576, three slots, DFlash tree size 32 and up to 15 drafts. Two paired comparisons improved sampled throughput from 165.307 to 174.682 and 167.354 to 176.997 tok/s. Each matched all 25 output digests. The sampled aggregate uses seeds 42–46, temperature 1, top-p 0.95, top-k 64 and excludes the first token, seed 0 and the separate long case. The 12,829-token long prompt remained near 7.5 seconds.

## Vision and host work

The GPU columns are median milliseconds for a 1080×1920 RGB gradient with real BF16 weights, two baseline repetitions and four Inkling or five Qwen optimized repetitions after warmup. CPU columns are separate uncached preprocessing medians over seven interleaved runs. Avoid summing these into a claimed HTTP latency.

| Encoder | CPU before | CPU after | GPU encode before | GPU encode after |
|---|---:|---:|---:|---:|
| Qwen3.8 | 50.25 | 12.19 | 280.91 | 154.22 |
| Qwen4 | 49.33 | 12.00 | 280.80 | 154.74 |
| Inkling | 12.33 | 2.69 | 126.05 | 80.66 |

All nine embedding buffers matched byte for byte at 256×256, 640×640 and 1080×1920. Shared BF16 projection tiles preserve each engine's rounding and activation rules. Qwen packs rotary heads directly, batches 512 queries and reuses scratch across nonoverlapping phases. At 4,032 patches its transient workspace fell from 143.35 to 110.25 MiB, excluding optional Qwen4 host-weight staging. Explicit rotary FMA order fixed a one-step BF16 mismatch that propagated through later layers. Inkling retains the original 32-key online softmax order. The CPU path limits helper threads and preserves image hashes.

Tokenization now uses a compact merge queue for long pieces. Differential checks covered 741,576 comparisons across the three tokenizers. Repeated 53,248-byte code inputs took about 0.76 / 0.81 / 0.70 ms versus 1.72 / 1.81 / 1.34 ms respectively. SSE output buffering is bounded and shutdown interrupts blocked clients. Active GPU prefill can still delay cancellation.

## Reproduction

Build and run synthetic tests first on the SM86 test host. The sanitizer target uses reduced cases for expensive kernels.

```sh
make CUDA_ROOT="$CUDA_ROOT" all && make CUDA_ROOT="$CUDA_ROOT" check
make CUDA_ROOT="$CUDA_ROOT" check-racecheck
./qwen4/build/test_vision_attention --bench
./inkling/build/test_vision_attention --bench
./qwen/build/test_marlin_w4 --bench-prefill
```

Build the same revision for the 3090. Set the paths below to the corresponding installed packs and tokenizers. The wrapper temporarily pauses live inference and restores it when each command exits. Run the commands sequentially.

```sh
scripts/with-gpu ./qwen/build/qwen-cuda --qbin "$PI" --ctx 4096 --kv-cache wht4 --mtp 0 --dflash2 "$PI_DRAFT" --bench
scripts/with-gpu ./qwen4/build/qwen4-cuda --qbin "$SWIFT" --tokenizer "$SWIFT_TOKENIZER" \
  --swift-dense-w8 "$DENSE" --ctx 4608 --kv-cache k8v5 --radix-qsa --mtp 0 \
  --dflash2 "$SWIFT_DRAFT" --dflash2-drafts 2 --dflash2-shortlist --bench-suite
scripts/with-gpu ./inkling/build/inkling-cuda --model "$INKLING" --tokenizer "$INKLING_TOKENIZER" \
  --max-model-len 4096 --host-kv-mb 0 --bench
```

See [Glimmer turbo](glimmer/turbo/README.md) for the separate build. For a live comparison use `bench_amuse.py --seeds 0 42 43 44 45 46 --long` and compare with `--reference` and `--check-sampled`. The [Lean coverage notes](proofs/COVERAGE.md) identify the arithmetic and layout properties checked and the GPU assumptions. Timings remain empirical.

## Limits and rejected experiments

Single-row Marlin reads reached roughly 845–914 GB/s on the measured shapes. Additional staging gave little benefit there. A fused Qwen attention experiment spilled at 4,096 keys and ran slower. Adaptive Inkling scale staging improved dispersed routes but regressed shared routes by up to 19%. Both were excluded. Qwen4 cold load time varied with page-cache pressure, and no startup improvement is claimed for it.
