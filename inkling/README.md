# inkling-cuda-engine

[December 2026 RTX 3090 measurements, parity checks and reproduction commands](../PERFORMANCE-3090.md)

Zero-dependency native C++/CUDA inference engine for **Inkling-2-Mini-Unbound** (v3, `Inkling2LoopForConditionalGeneration`, 24 physical layers / 48 looped visits, 128-expert NVFP4/MXFP8 MoE, Block Attention Residuals, relative-bias FP8-KV GQA-3 attention with static/dynamic short convolutions, and DSpark 3-layer dense + folded Markov RNN speculative decoding) targeting **NVIDIA Ampere SM86 (RTX 3090)**.

## Attention and expert scheduling

In the [28 December comparison](../PERFORMANCE-2026-12-28.md), v3 with
greedy DSpark processed **3,125.9 → 3,490.4 input tokens/s** and
**133.8 → 139.3 output tokens/s**. The 2,255-token prompt with 64
output tokens took 1,119.6 ms, down from 1,228.9 ms. The 128-row
full-vocabulary logit panel matched byte for byte.

Prefill moves K/V tiles through shared memory with vectorized transfers
and transposed matrix loads. Grouped NVFP4 and MXFP8 experts use 32-
and 64-row jobs respectively. At 8,192 rows and above, route offsets
use the full-width representation. Run `inkling/build/test_experts --large`
to check the 8,193-row case against the CPU calculation.

## Earlier decode measurements on the v3 pack

Reusing each FP32 attention residual mixture and selecting eight experts
in a warp raised serial greedy decode from **88.90 to 101.61 tokens/s**
on a 300 W RTX 3090 with CUDA 13.2, context 4,096, WHT4 global KV and
BF16 sliding attention. DSpark rose from 76.29 to 79.17 in the same
three-prompt test. Serial remained faster. Both orders reproduced the
same 167 IDs per pass, including the arithmetic stop. The [matched
builds](../proofs/baselines/SPEEDUPS.md) also reproduced all 132
full-vocabulary rows from the separate forced-history test.
See [AttnRes](../proofs/AttnRes.lean) and [routing](../proofs/WarpRoute.lean)
for the assumptions behind the transformations.

## Screening AttnRes changes

The [GPU Lab Inkling experiment](https://github.com/Dyluhn/gpu-lab/blob/main/docs/RADIANCE_RESULTS.md#inkling-2-mini-decode)
used a different model build and GPU. We borrowed the practice of alternating
timed runs. Both checks below use native Inkling binaries and Python 3.11+
with no additional packages.

For two through five sources, each of the eight warps writes one partial
pair per source. A separate warp finishes each source using the same XOR
partners and zero padding as the serial implementation. Two block barriers
cover all sources. The softmax and mixture still consume them in order.

Inkling uses grouped reductions automatically at width 2304 for two to
five sources. Other shapes keep the generic kernel. On the 300 W RTX 3090
with CUDA 13.2,
the [119-launch graph](../proofs/baselines/attn-res/3090.txt) took
446.384 → 361.552 µs at T=1, 459.968 → 374.368 µs at T=8 and
2590.720 → 2343.824 µs at T=512 (medians). The AX RTX 3080 also
passed all three shapes with 1.227×, 1.226× and 1.057× speedups.

The [full-model comparison](../proofs/baselines/attn-res/greedy.json)
against `c03f3ae` used the v3 pack on the same 3090 with context 4096,
WHT-KV4+FP8 global KV, BF16 sliding attention and greedy decoding.
All IDs and serial logit hashes matched. DSpark acceptance was identical
across builds and rounds. Its timing advantage changed sign across run
orders, so the candidate failed the combined speed check.

| Policy | Baseline first (tok/s) | Candidate first (tok/s) |
|---|---:|---:|
| Serial | 120.62 → 122.01 | 119.37 → 121.23 |
| DSpark | 134.91 → 134.16 | 131.24 → 132.20 |

Both columns show baseline → candidate. The four process medians increased
in chronological order, so the first build in each pair had an advantage.

A [follow-up on the same 3090](../proofs/baselines/attn-res/dspark.csv)
kept one model resident and alternated warmed DSpark graphs on adjacent
requests. Grouped AttnRes won **32 of 32 three-prompt rounds** with a median
throughput gain of **0.409%**. The median saving was 4.999 ms per round,
close to the 4.965 ms predicted by 58 verification steps × 85.600 µs.
Two independent baseline graphs differed by a median 0.022% over 16 rounds.
Every request matched the saved IDs, finish reason and draft counts.

In the CSV, `other=1` is grouped and `other=2` is the second baseline.
`first=0` means baseline first. Prompt indices 0–2 denote Python, Portuguese
and arithmetic. For each pair index, sum each time column over all three
prompts and compute `100 * (base_ms / other_ms - 1)` before taking the
median for each comparison. This test isolated the decode graph and kept
prefill fixed. It informed the promotion after the separate-process check
above proved sensitive to timing drift.

On AX's RTX 3080, run the following after building and checking all engines
with the sandbox CUDA root. The test compares FP32 and BF16 bytes, warms
both graphs and times six alternating pairs of 119 launches. The command
returns success only when the slowest grouped sample beats the fastest
baseline for each of T=1, 8 and 512. Omit `--binary` to audit a saved capture.

```sh
python3 proofs/baselines/tune_attn_res.py /tmp/attn-res.txt --binary inkling/build/test_attn_res
```

On denguinho-server, build both drivers in fresh directories. Run from
the repository root with the candidate checked out.

```sh
out=$(mktemp -d)
mkdir "$out/base"
git archive c03f3ae common inkling | tar -x -C "$out/base"
make -C "$out/base/inkling" -j4 build/test_greedy
make -C inkling -j4 BUILD_DIR="$out/new" "$out/new/test_greedy"
scripts/with-gpu python3 scripts/compare_inkling.py \
    "$out/base/inkling/build/test_greedy" "$out/new/test_greedy" --out "$out/report.json"
```

The runner executes baseline, candidate, candidate, baseline sequentially.
For each process it measures five rounds of Python, Portuguese and arithmetic
prompts. Each round covers 164 decode transitions across the three prompts.
The report includes all timings, prompt and output IDs, and hashes of the
167 full-vocabulary FP32 rows replayed outside the timers. A pass requires
identical IDs and serial logits plus higher median aggregate throughput
for both serial and DSpark in both orders. The runner never installs a binary.

## Vision and prefill kernels

The 23-layer vision encoder runs bidirectional attention in tiles of 64 queries and 32 keys per head. On an RTX 3090 (300 W, CUDA 13.2), median synchronized encode time over five runs fell from 83.57 ms to 23.03 ms with resident BF16 weights and a 640×640 RGB gradient (1,024 patches plus CLS). Minimum cosine similarity across the 256 output rows was 0.99695 against the previous encoder. These measurements exclude preprocessing, weight loading and text generation. The live Qwen4 worker remained resident.

The December 16 [paired probe](../proofs/baselines/VISION.md) uses the
specified 640×640 repeating gradient and checkerboard on an exclusive 3090.
Five alternating pairs gave **83.969 → 22.615 ms** (3.71×) against
`ce87479`. The output changed. Minimum row cosine was **0.9899369**
between the kernels and **0.9828905** between the new encoder and the
upstream CUDA model. Both miss the 0.995 comparison threshold. The new
kernel rounds the online probabilities to BF16 for the value MMA.

For prefill chunks of at least 16 tokens without verification history, hidden and KV convolutions read the prior three taps in parallel and save the final three inputs in a separate kernel. DSpark uses Tensor Cores for aligned, uncapped INT8 draft projections with 5–8 rows. Softcapped target verification keeps single-token reduction order.

## DSpark parity on the v3 pack

An eight-row verification used eight local attention splits while serial decode used 16. On the prompt `What is 2 + 2? Answer with just the number.` the 23rd greedy token changed from 149923 to 150400. On a separate four-prompt forced panel, all 128 top picks agreed but **zero** full logit rows were identical. Both paths now use 16 splits, including the fallback when CUDA graph capture is unavailable.

[The Lean proof](../proofs/Attention.lean) covers the causal key partition, row mapping and scratch bounds. The GPU test checks the resulting BF16 values and all eight rollback lengths. With the real pack, the graph and eager paths at widths 1 and 8 now match byte for byte on 128 rows of 200,058 scores. All five greedy cases pass, including the stop and token budget tests.

On an RTX 3090 at 300 W, CUDA 13.2, context 4,096, global WHT-KV4, local BF16 and prefix reuse off, five alternating pairs gave median combined decode rates of 88.58 tok/s serial and 76.56 tok/s with DSpark. Arithmetic improved from 88.81 to 102.97 tok/s. Python and Portuguese slowed down. These rates exclude prefill and count generated tokens after the first. They apply to the tested prompts only.

The [repeat run](../proofs/baselines/PERFORMANCE.md) after the boundary
fixes measured 89.32 versus 76.81 tok/s overall and 89.56 versus 103.12
on arithmetic. The arithmetic speedup cleared 14% across all 25 comparisons
in this run. The original 15% lower bound failed on the repeat.
The [final capture](../proofs/baselines/timings/final/inkling.txt)
measured 89.26 versus 76.85 overall and 89.36 versus 103.41 on
arithmetic. The smallest arithmetic ratio was 1.14687×. The three
timed prompts produced 167 IDs per mode, including the arithmetic stop.
The [checkpoint replay](../proofs/baselines/CONTINUATIONS.md) compared
the 167 next-token choices to the original NVFP4/MXFP8 model and to
the same CPU hidden states with a reconstructed INT8 output head.
Each control disagreed on one Portuguese choice on the forced history.

The engine now checkpoints only consumed inputs at a stop, reasoning
cutoff, cancellation or context boundary. CUDA events protect reused
host buffers. The [sampling checks](../proofs/COVERAGE.md#sampling)
cover the Gumbel endpoint and deterministic ties. Host draws stop at
the emitted prefix. The fixes can change sampled output. After 16
interrupted generations the saved convolutions, draft taps and all 32
resumed rows of 200,058 logits matched the serial control byte for byte.

Run from the repository root. Use a new output path and an exclusive GPU for the full-model command.

```bash
make all && make check
make -C inkling build/test_greedy
inkling/build/test_greedy "$PACK" "$TOKENIZER" proofs/baselines/inkling.i32.txt "$OUT/native.panel" --bench
inkling/build/test_greedy "$PACK" "$TOKENIZER" --boundaries
```

## Architecture & Memory Budget (RTX 3090 24 GiB)

- **Single static binary** (`~2.6 MiB`, `-arch=sm_86 -cudart static`, zero external library dependencies beyond libc/libcuda).
- **Pre-packed single-arena `.ibin` format** (`--pack <hf_dir> <out.ibin>`):
  - **GPU arena (`16.60 GiB`)**:
    - 20 NVFP4 MoE layers (`layers 0..19`) with pre-scaled per-expert `amax / outer_scale_denominator`
    - 4 MXFP8 MoE layers (`layers 20..23`) with E8M0 block scales
    - Pre-stacked BF16 attention projections (`qkvr`, `wo_ud`, transposed `rel_logits_proj`), static/dynamic short convs, pre-scaled FP32 AttnRes & cross-pass loop queries, 4-stream rank-64 loop message controllers
    - Per-row symmetric INT8 `lm_head` (`442 MiB`)
    - DSpark 3-layer dense draft (per-row INT8) + FP64-folded Markov head (`fold_weight` INT8 + `fold_bias` FP32) + split `rnn_proj_step` / `rnn_proj_ctx`
  - **UVA pinned host arena (`981.6 MiB`, 0 VRAM)**: `embed.weight` (`883 MiB` BF16) + `markov_w1` (`98 MiB` BF16)
  - **Free VRAM (`~7.0 GiB`)**: 40 local SWA-1024 BF16 ring buffers (`240 MiB`) + paged Rademacher-signed WHT-KV4 global KV cache (`8.25 KiB/tok`) for all 8 global visits + FP8 global / BF16 local draft KV cache (`2.00 KiB/tok`) (fits full **524,288-token (512K)** context all-GPU!).
- **Key kernels (`src/kernels.cu`)**:
  - SM86 Tensor Core `mma.sync.aligned.m16n8k16` BF16 GEMM (prefill) + vectorized 128-bit BF16 GEMV (decode)
  - Expert-grouped NVFP4 & MXFP8 MoE (`w13 + fused softcapped SiTU`, `w2 + top-8 combine`) sharing one weight load across up to 8 tokens per expert
  - GQA-3 online FlashAttention with Rademacher-signed WHT-128 + 16-level Lloyd-Max WHT-KV4 global KV, exact BF16 local SWA-1024 KV, relative bias, split-K long-context decode, and fused `sigmoid(gate) * sigmoid(lse - sink)` epilogue. Single-token local decode assigns one query head per warp. DSpark verification shares KV across three query heads and keeps the same 16 splits.
  - Convolution state rollback for DSpark verification with greedy decoding or probabilistic rejection sampling
  - Host-RAM LRU multi-session prefix cache (`--host-kv-mb 12288`) with 64 MiB pipelined pinned staging ring, active-window-only SWA saving, and prompt-end checkpointing

## Build & Usage

```bash
make -j8 all tests
./build/inkling-cuda --pack /path/to/Inkling-2-Mini-Unbound-v3 /path/to/inkling-2-mini-unbound-v3.ibin
./build/inkling-cuda --model /path/to/inkling-2-mini-unbound-v3.ibin \
  --tokenizer /path/to/tokenizer.json \
  --host 127.0.0.1 --port 5804 --model-name inkling-2-mini-unbound \
  --max-model-len 524288 --reasoning-budget 4096 --host-kv-mb 12288
```
