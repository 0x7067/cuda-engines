# Native DFlash 2 on RTX 3090

The historical timing tables below predate the [sampled rejection
corrections](../proofs/COVERAGE.md#sampling). Acceptance now compares
the exact binary64 product of the two binary32 inputs to the target
mass. A true tie is rejected. Proposal sampling takes the first positive
crossing and falls back to the last positive candidate. Missing candidates
carry an invalid ID so they cannot shadow token 0. These changes can
alter sampled sequences, including at the same seed.

For the corrected build see the [greedy measurements](../proofs/baselines/DRAFT.md)
and [full reproduction steps](../proofs/baselines/README.md#qwen38).
The top-k 1 controls force a single possible output for each history.
They do not test the distribution at top-k 20.

The corrected [integration test](tests/test_dflash_integration.cpp)
on Terminal with context 262,144, WHT4 and four cache slots restored
5,055 of 5,062 prompt tokens after an intervening request. All 64
greedy output IDs matched the uncached request. With top-k 20, top-p
0.95 and presence penalty 1.5, three 64-token generations at temperatures
0.6, 0.9 and 0.6 accepted 50/98, 48/112 and 50/98 proposals. The test
checks range, length and draft activity in these sampled runs.

Implementation and measurements: 2026-12-09, `denguinho-server`, RTX 3090 24 GiB, 300 W power limit, CUDA 13.2, SM86, C++20, static CUDA runtime. Target: `/data/development/llama-serving/qwen-cuda/terminal-rsi-27b.qbin`. Drafter: `/data/models/qwen3.8/z-lab/Qwen3.8-27B-DFlash2`.

## Run

From the repository root:

```bash
qwen/build/qwen-cuda --pack-dflash2 \
  /data/models/qwen3.8/z-lab/Qwen3.8-27B-DFlash2 \
  /data/development/llama-serving/qwen-cuda/qwen3.8-27b-dflash2.dfbin

qwen/build/qwen-cuda \
  --qbin /data/development/llama-serving/qwen-cuda/terminal-rsi-27b.qbin \
  --dflash2 /data/development/llama-serving/qwen-cuda/qwen3.8-27b-dflash2.dfbin \
  --ctx 262144 --kv-cache wht4 --spec-suffix \
  --temp 0.6 --top-p 0.95 --top-k 20 --max-tokens 384 \
  --prompt 'Write a complete Python CLI tool using only stdlib that parses nginx access logs, computes p50/p95/p99 latency per endpoint, and outputs a formatted ASCII table.'
```

The same `--dflash2` flag works with `--serve`; a container can pass `/opt/qwen-cuda/qwen3.8-27b-dflash2.dfbin`. DFlash takes precedence over `--mtp` at startup, so MTP weights and buffers are omitted. DFlash requests currently execute serially through the existing request queue: the target and draft rings belong to one active sequence. Prefix caching still supports interleaved sessions. Existing MTP continuous batching remains available when DFlash is disabled.

No serving binary was staged and no Kubernetes deployment was restarted.

## Architecture and correctness

- All drafter linear weights except the candidate selector use symmetric W4 g128, FP16 scales, and the existing Marlin layout. QKV and gate/up projections are fused. Norms, convolution base kernels, and all three selector tensors stay BF16.
- Draft attention uses `is_causal=false`: every draft query sees all eight draft positions, including future positions, and the valid sliding-window target context. The per-query left boundary follows upstream's `query_position - key_position < sliding_window` mask.
- Taps are the post-layer outputs of zero-based layers `[5,19,33,47,61]`. In this engine the pending residual is added at the next layer's input, so capture happens after that addition at layer indices `[6,20,34,48,62]`, before using the normalized activation.
- The upstream [MLX DFlash 2 implementation](https://github.com/z-lab/dflash/blob/main/dflash/model_mlx.py) hooks those layers' outputs and computes full-vocabulary target-head logits before selecting its top 16. The existing `qwen4/src/dflash2.cu` does the same. Therefore this implementation uses the target's W8 Marlin head over the full vocabulary, then applies predecessor/successor reranking only to the selected 16. Scoring only 16 LM-head rows would lack the candidates required by this checkpoint's algorithm.
- Greedy proposals use selector argmax. Sampled proposals use the selector distribution at the requested temperature, retain sparse probabilities over 16 candidates, and use Leviathan acceptance `min(1,p/q)` and residual `max(p-q,0)` at the first rejection. Target top-p/top-k/min-p and penalties remain target-side; penalties include proposed prefix tokens separately for each verify row.
- Draft CUDA graphs read temperature, position, anchor, and random draws from device buffers. Target verification uses the existing graphs and exact compact GDN/conv commit. Only accepted target taps are committed to drafter context.
- Each prefix checkpoint retains all 41.2 MiB of draft KV rings in host memory. Reset, single-token fallback, forced reasoning closure, prefill, and verification update the same tap history.

## Target verification optimization (2026-12-09)

The optimized binary reaches **144.2 tok/s** on the same sampled nginx workload. Five alternating runs of the preserved original binary and the optimized binary give:

| Mode | Original median (range), tok/s | Optimized median (range), tok/s | Improvement |
|---|---:|---:|---:|
| DFlash 2 + suffix | 130.0 (128.8–131.4) | 144.2 (142.3–145.4) | 10.9% |
| MTP-5 + suffix | 115.6 (114.7–117.2) | 129.3 (128.7–130.9) | 11.9% |
| M=1, suffix disabled | 44.3 (43.8–44.5) | 48.3 (47.7–48.4) | 9.0% |
| `--mtp 0 --spec-suffix` | 46.6 (46.2–47.1) | 50.8 (50.5–51.3) | 9.0% |

Configuration remains RTX 3090 / 300 W, SM86, W4A16 target and W8A16 head, 262144 WHT4 context, host-mapped embeddings, text-only, 384 output tokens, seed 42, temperature 0.6, top-p 0.95, top-k 20. Each process starts fresh. DFlash acceptance remains **245/595**, suffix **46/56**; MTP remains **261/495**, suffix **17/42**, in every before/after run. These matched counts rule out an acceptance change as the source of the gain. The M=1 row deliberately disables suffix to measure only single-token target decoding; it is not the original 47.6 tok/s suffix-enabled configuration.

Raw logs and config: `dflash2-evidence/verify-opt-benchmark/`; the separate five-run suffix-enabled MTP-0 comparison is in `verify-opt-m1-suffix/`. Reproduce the paired comparison with:

```bash
python3 qwen/tests/bench_dflash2.py \
  --qbin /data/development/llama-serving/qwen-cuda/terminal-rsi-27b.qbin \
  --dflash2 /data/development/llama-serving/qwen-cuda/qwen3.8-27b-dflash2.dfbin \
  --runs 5 --baseline-binary /path/to/original/qwen-cuda --include-m1 \
  --output qwen/dflash2-evidence/verify-opt-benchmark
```

One additional paired run using only `QWEN_PROFILE` (no CUPTI) measures the following wall-clock stage averages. These are single-run diagnostics rather than the five-run throughput medians:

| Mode / stage | Original ms | Optimized ms |
|---|---:|---:|
| DFlash draft, averaged across all 93 steps including suffix steps | 3.00 | 3.06 |
| DFlash target verification + sampling | **27.43** | **24.25** |
| DFlash commit | 0.63 | 0.64 |
| MTP-5 draft | 3.62 | 3.23 |
| MTP-5 target verification + sampling | 26.27 | 23.41 |
| MTP-5 commit / sync | 0.37 / 1.00 | 0.38 / 0.90 |

Logs: `dflash2-evidence/verify-opt-stage-times/`. Draft and commit time were investigated, but the retained gains come primarily from verification and filtering. The original headline DFlash figures (2.98 / 27.15 / 0.63 ms) remain historical measurements below.

### Measured kernel breakdown

CUPTI activity timestamps, averaged over 93 T=8 verifications and 383 M=1 target steps; prefill is excluded. These are separate instrumented runs, not the throughput runs above. Times include the actual graph kernels, not isolated GEMM estimates. The small increases in unchanged GEMMs illustrate clock/thermal variation and instrumentation overhead; they are not claimed improvements.

| Work per target step | T=8 original ms | T=8 optimized ms | M=1 original ms | M=1 optimized ms |
|---|---:|---:|---:|---:|
| 48 W4 qkvz | 2.938 | 3.055 | 2.806 | 2.910 |
| 16 W4 qkv | 0.886 | 0.921 | 0.844 | 0.872 |
| 64 W4 out/o | 1.608 | 1.658 | 1.593 | 1.629 |
| 64 W4 gate/up | 7.567 | 7.854 | 7.138 | 7.367 |
| 64 W4 down | 3.841 | 3.972 | 3.718 | 3.823 |
| W8 lm_head | 1.443 | 1.446 | 1.357 | 1.361 |
| 192 split-K reductions | 0.418 | 0.453 | 0.358 | 0.378 |
| 48 GDN recurrence, including new prepare kernel | 2.510 | 2.232 | 0.523 | 0.542 |
| GDN a/b projections, 96 → 48 launches | 1.440 | 0.355 | 0.475 | 0.254 |
| 48 convolution + SiLU | 0.172 | 0.181 | 0.097 | 0.101 |
| 48 GDN output norm + gate | 0.108 | 0.112 | 0.085 | 0.089 |
| 16 WHT4 GQA attention + split reduction | 0.640 | 0.673 | 0.293 | 0.306 |
| 16 RoPE + KV writes | 0.076 | 0.080 | 0.065 | 0.069 |
| 128 residual/RMSNorm + initial RMSNorm | 1.831 | 0.396 | 1.874 | 0.388 |
| 64 SwiGLU | 0.140 | 0.160 | 0.106 | 0.112 |
| Embedding / argmax | 0.008 | 0.008 | 0.011 | 0.012 |
| Target graph kernel sum | **25.624** | **23.556** | **21.343** | **20.211** |
| Sampling, filtering, rejection outside target graph | **1.232** | **0.290** | **0.835** | **0.088** |

Subtracting the six linear-GEMM rows from the target kernel sum and adding sampling gives **8.575 → 4.941 ms**, a **42.4% reduction** in measured T=8 non-GEMM work. This is the directly traced counterpart of the earlier 8.86 ms estimate; the latter subtracted a separately measured GEMM estimate from wall time. Do not mix those measurement boundaries. Baseline penalties are disabled, so penalty-kernel time is zero. Softmax and rejection remain included in the sampling row; full-vocabulary target logits and the probability distribution are still computed.

### Changes and remaining limits

- Specialized 5120-wide RMSNorm keeps rounded BF16 residual values and weights in registers, eliminating the dependent global reload loop while retaining the original 256-thread reduction order.
- GDN a/b projections execute in one launch with independent row CTAs. Each dot product retains the original FMA/reduction order; small-M weight reuse previously left only 12 CTAs active per projection.
- T=2..8 GDN prepares normalized FP32 Q/K and decay/beta once, then uses four value rows per warp with register-resident state. Original warp sums, cross-warp addition order, BF16 rounding, and compact commit values are preserved exactly. Workspace is `T * 4192` floats borrowed from the idle MLP activation buffer; no allocation or graph mutation is added. M=1 keeps the original recurrent kernel. A first warp variant duplicated normalization and regressed to 4.02 ms; it was rejected. The Qwen4 shared-memory implementation uses a different state layout and sequential reduction contract, so copying it directly would not preserve Qwen parity.
- For `1 <= top_k <= 64` and vocabularies up to 262144, parallel radix selection reduces each 4096-token tile to 64 candidates, selects the global cutoff, and applies it in parallel. Probability ties select lower token IDs deterministically. Top-p includes equal-probability cutoff ties subject to top-k, matching the existing filter contract; zero mass falls back to token 0. Other sizes use the existing filter. This reuses the existing sampling scratch and does not change graph parameter handling.
- Convolution/SiLU, output norm/gating, and residual/RMSNorm were already fused. Further epilogue fusion can save only their remaining fractions of a millisecond; no change to Marlin's accumulation or split-K partitioning is retained.
- Split-K sweeps at M=1 and M=8 found only shape-dependent small gains (for example, qkvz M=8: split-2 0.0639 ms vs split-3 0.0600 ms; out/o: split-6 0.0274 ms vs split-8 0.0267 ms). Gate/up and down already favored their existing split choices. These synthetic repeated-weight timings are not end-to-end gains and changing splits changes rounding, so they were not promoted.
- DFlash draft graph work is essentially unchanged: 3.191 → 3.256 ms per draft invocation, including 1.440 → 1.442 ms for its full-vocabulary W8 head. The five attention kernels total 0.237 → 0.245 ms. All draft-kernel details are in the activity summaries.
- Commit GPU work remains approximately 0.34 ms for compact GDN state, 0.010 ms for convolution, and 0.24 ms for tap projection/norm/RoPE. GDN commit reads and writes about 302 MB per step, already approximately 888 GB/s. Removing the entire drafter would still leave the target's approximately 19 ms of linear GEMMs; a 2× total throughput gain is not supported by these measurements.

### Optimization validation and artifacts

`make all && make check`, `test_gemm`, `test_kernels`, and `qwen-cuda --self-test` pass. `verify_dflash2.py` reports **128/128 EXACT**. The original binary's greedy output also matches optimized M=1 **128/128 EXACT**, so parity is checked both across binaries and across decoding modes. New `test_decode_exact` compares the optimized norms, separate/paired projections, GDN outputs, FP32 state, and compact buffers bit-for-bit against the original kernels for T=1..8, both QKV strides, and compact/non-compact modes. Independent CPU sorting tests cover dense/tied/sparse/zero distributions, top-k 1/20/64, multiple top-p values, batched rows, and partial vocabulary tiles. No existing test expectations were relaxed.

All rebuilt kernels report **zero spill stores/loads**. New kernel register counts: RMSNorm 54, fused norm 62, paired projection 40, GDN prepare 22, GDN recurrent 48, radix selection 96. Highest GLIBC requirement remains **2.38**, with the same standard C/C++ dynamic dependencies and static CUDA runtime. No precision, weights, KV codec, context capacity, or serving configuration changed.

Evidence is under `dflash2-evidence/verify-opt-*`: paired benchmark logs, parity token IDs, before/after CUPTI CSVs and breakdown JSONs, rejected intermediate traces, build/PTXAS output, ABI inspection, and split-K sweep. `verify-opt-tools/` contains the standalone CUPTI collector and analysis scripts. The collector is loaded only for profiling and is not linked into `qwen-cuda`. It initializes the activity-record iterator to null; the summarizer rejects empty traces. The breakdown script groups timestamps in one pass rather than rescanning the entire trace per token. These checks avoid the empty-trace and quadratic-analysis delays encountered during this investigation.

No serving binary was staged and `deploy/llama` remains scaled to zero for review.

## Initial sampled nginx CLI comparison

The prompt in the command above is the exact prompt recovered from the original baseline session. Both modes use `--ctx 262144 --kv-cache wht4 --temp 0.6 --top-p 0.95 --top-k 20 --max-tokens 384 --spec-suffix`, seed 42, host-mapped embeddings, and no vision pack. Each run starts a fresh process. Decode throughput excludes initialization/prefill and counts 383 decoded tokens after the first token. Sampled outputs can differ because proposal distributions consume RNG differently; greedy parity is tested separately.

Five alternating runs per mode, no errors:

| Mode | Median tok/s | Range tok/s | Draft accepted/proposed | Suffix accepted/proposed | GPU memory after initialization |
|---|---:|---:|---:|---:|---:|
| MTP-5 + suffix | 117.1 | 116.7–117.9 | 261/495 (52.73%) | 17/42 | 19,739.1 MiB |
| DFlash 2 + suffix | 131.4 | 130.8–132.2 | 245/595 (41.18%) | 46/56 | 20,069.1 MiB |

Median improvement is **12.2%**. The higher later-position proposal count means the aggregate acceptance percentages are not directly comparable by themselves.

| Draft position | MTP-5 | DFlash 2 |
|---|---:|---:|
| 1 | 86/99 | 70/85 |
| 2 | 60/99 | 51/85 |
| 3 | 50/99 | 37/85 |
| 4 | 38/99 | 32/85 |
| 5 | 27/99 | 23/85 |
| 6 | — | 20/85 |
| 7 | — | 12/85 |

All five runs within each mode produced the same acceptance counts. Raw runs and configuration are under `dflash2-evidence/nginx/`; the repeatable harness is `tests/bench_dflash2.py`.

A separate profiled run of the final binary reproduced 131.5 vs 117.1 tok/s. DFlash averaged 2.98 ms drafting, 27.15 ms target verification plus sampling, and 0.63 ms commit across 93 steps; MTP averaged 3.59/25.88/0.36 ms plus 1.00 ms MTP sync across 105 steps. Target verification and sampling consume about 88% of DFlash step time. At this acceptance rate, removing drafting alone cannot double throughput. The generic profiler log retains its historical `MTP PROFILE` label for both modes. Profile logs are in `dflash2-evidence/nginx-profile/`.

## Built-in benchmark

`tests/bench_dflash2.py --bench --runs 5` runs four synthetic prompt lengths with 128 generated tokens, `temp=0.6`, `top_p=0.95`, `top_k=20`, 262K WHT4, and suffix enabled. The CLI now forwards its sampling filters into `--bench` and correctly labels WHT4 in the banner. Five alternating runs give:

| Prompt tokens | MTP median tok/s (range) | DFlash median tok/s (range) | MTP draft acceptance | DFlash draft acceptance |
|---|---:|---:|---:|---:|
| 128 | 120.8 (119.2–121.3) | 121.5 (120.0–122.3) | 90/165 | 9/126 |
| 512 | 129.5 (127.7–129.8) | 153.1 (151.7–154.7) | 26/85 | 5/63 |
| 1024 | 92.2 (91.0–92.6) | 95.8 (95.0–96.8) | 84/210 | 85/273 |
| 2048 | 52.1 (51.5–52.5) | 73.1 (72.6–74.1) | 36/355 | 79/343 |

The 128-token case has no clear gain outside run variation. The synthetic 128/512-token cases rely heavily on suffix speculation; their speed is not evidence of high DFlash acceptance. All per-position counts and prefill measurements are in `dflash2-evidence/bench/`.

## Validation and memory

- `make all && make check`, `qwen/build/qwen-cuda --self-test`: PASS in the final checkout.
- Exact nginx prompt, greedy, 128 output tokens: **128/128 token IDs EXACT**, baseline vs DFlash without suffix. One-run timings: 46.0 vs 98.1 tok/s. IDs and logs: `dflash2-evidence/nginx-parity/`.
- Separate duplicate-file CLI prompt: **128/128 EXACT**, 46.1 vs 189.6 tok/s in an initial one-run smoke test. This is a different workload and is not the headline comparison.
- Interleaved long-prefix integration: 5,062-token prompt, 5,055 cached tokens on restore, **64/64 EXACT** across a ring wrap. Sampled graph replay at temperatures 0.6, 0.9, and 0.6 with presence penalty passes.
- Final HTTP binary with vision resident: health, interleaved greedy prefix restore (534 cached tokens), two queued concurrent sampled requests, and SSE all pass via `tests/check_dflash_http.py`.
- Synthetic tests cover bidirectional attention, causal reference, query-specific window bounds, ring wrap, first rejection/residual, and all-accepted bonus distribution.
- Packed weights: **1,128.5 MiB**; draft rings: **41.2 MiB**. Skipping the unused MTP arena suffix saves **614 MiB** of target weight VRAM; loaded target weights fall from 13.53 to 12.93 GiB.
- With `/data/development/llama-serving/qwen-cuda/qwen3.8-vision.vbin` loaded, HTTP startup uses **20,949.1 MiB** at 262K WHT4 context, leaving about **3,174 MiB** visible CUDA free memory. This validates capacity with vision resident; the performance table uses text-only runs.
- All compiled DFlash kernels have zero spill loads/stores. The highest required GLIBC symbol version is **2.38**. Dynamic dependencies are standard C/C++ runtime components; there is no dynamic CUDA runtime, cuBLAS, Python, or PyTorch dependency.

Reproduce the full-model checks only with the GPU free:

```bash
python3 qwen/tests/verify_dflash2.py \
  --qbin /data/development/llama-serving/qwen-cuda/terminal-rsi-27b.qbin \
  --dflash2 /data/development/llama-serving/qwen-cuda/qwen3.8-27b-dflash2.dfbin
make -C qwen build/test_dflash_integration
qwen/build/test_dflash_integration \
  /data/development/llama-serving/qwen-cuda/terminal-rsi-27b.qbin \
  /data/development/llama-serving/qwen-cuda/qwen3.8-27b-dflash2.dfbin
python3 qwen/tests/bench_dflash2.py \
  --qbin /data/development/llama-serving/qwen-cuda/terminal-rsi-27b.qbin \
  --dflash2 /data/development/llama-serving/qwen-cuda/qwen3.8-27b-dflash2.dfbin
```

The parity and benchmark scripts default to the recovered baseline prompt and preserve raw output while streaming progress. This removes the prompt rediscovery and manual token comparison that cost time during this implementation. Rex jobs should use an explicit working directory and a retained named pane when their output must be inspected after completion; ephemeral `rex run --wait` panes do not retain captures.
