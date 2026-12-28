# qwen-cuda-engine

[December 2026 RTX 3090 measurements, parity checks and reproduction commands](../PERFORMANCE-3090.md)

Top-k ties favor lower token IDs. Top-p retains all ties at the cutoff
within the selected set. The fallback for large or disabled top-k now
uses deterministic compaction and renormalization. Older builds could
select a different token set across identical runs. This changes some
sampled outputs. See [the tie controls](../proofs/COVERAGE.md#sampling).

## W4 projection, WHT4 attention and MTP

The [28 December comparison](../PERFORMANCE-2026-12-28.md) measured
**1,494.8 → 1,546.5 input tokens/s** and **120.2 → 121.6 output tokens/s**
on Pi with WHT4 and greedy MTP-5. Mean engine time fell by 31.8 ms
for the four prompts with 64 output tokens each.

Marlin unpacks both W4 nibbles together and unrolls split-K projections
in groups of four. WHT4 attention shares each KV read among three
query heads for two to eight rows with at least 16 splits. MTP fills
the cache without computing unused hidden states.
During a Marlin sync it finishes only the last hidden row, keeping the
full projection's reduction order and all retained KV rows.

## GDN preparation during verification

For two through eight rows, the prepared recurrent path now uses 17 thread
blocks per row. Sixteen normalize the query/key pairs once each, and one
evaluates all 48 independent decay and beta pairs. The old kernel launched
48 blocks per row and computed each normalization three times. Single-token
decode bypasses this preparation.

On AX's RTX 3080 (SM86, CUDA 13.2), six-row compact verification fell from
17.557 to 16.960 μs per layer for preparation plus recurrence. This synthetic
benchmark rotates six independent states over 48 calls per CUDA graph. In
ten alternating pairs for each shape (compact T=2,4,5,6,8 and state updates
T=2,8), the new graph won all 70 pairs. Output and compact or state buffers
matched byte for byte. The preparation kernel used 19 registers per thread
instead of 24 with zero spills. Reproduce from the repository root with
`make -C qwen build/test_decode_exact` followed by
`qwen/build/test_decode_exact --bench-prep`.

On the 300 W RTX 3090 with CUDA 13.2 the [same test](../proofs/baselines/sm86/prep.txt)
won 70 of 70 pairs. At six rows, median time fell from 16.480 to
15.979 µs. The [Pi comparison](../proofs/baselines/sm86/pi.csv) used
one resident W4A16 model, context 4096, WHT4, greedy MTP-5, no suffix
and no prefix reuse. Each round sums decode time over four prompts
with 64 output tokens each. All generated IDs matched serial greedy,
draft counts stayed fixed and no verifier graphs were recaptured.

The new kernel won 13 of 16 rounds, with a median throughput gain of
0.097% or 1.934 ms saved per round. The eight interleaved baseline
pairs differed by a median −0.003%. Individual prompt medians varied
by order (+0.203% baseline first and −0.045% candidate first).

A [balanced repeat](../proofs/baselines/sm86/pi-balanced.csv) ran
each prompt in both directions, ABBA or BAAB, summing the two
measurements per graph. The new path won seven of eight rounds
(median +0.092%, pooled +0.026%). Including both experiments with
equal weight per round, it won **20 of 24** with a median +0.092%
versus +0.006% for the control. This is a small aggregate effect.
Individual prompts still varied. In both files, `other=1` selects
the new path, `other=2` selects a second baseline graph, and
`first=0` starts with the baseline.

## Optimization checks

The [matched-build tests](../proofs/baselines/SPEEDUPS.md) compare
`e6c575f` and `0e42715` on a 300 W RTX 3090 with CUDA 13.2, BF16 KV
and context 4,096. On Pi, MTP-4 rose from **101.81 to 106.84 tokens/s**
with identical greedy choices and acceptance counts. Terminal MTP-4
rose from 119.84 to 126.38. With DFlash enabled, Pi rose from 134.28
to **143.59** and Terminal from 148.83 to **159.74 tokens/s**. Serial
timings overlapped. Each comparison holds the draft policy fixed across
builds.

The new [GDN](../proofs/GdnDot.lean) vectors keep the original FP32
reduction order. [W4 Marlin](../proofs/MarlinW4.lean) prepares activation
fragments once per group in the existing GQA workspace. [W8 Marlin](../proofs/MarlinW8.lean)
stages only the used half-tile for eligible short projections.

The [fixed-input comparison](../proofs/baselines/COMPARISONS.md)
separates changes in precision from changes in execution.
[Generation timings](../proofs/baselines/PERFORMANCE.md) compare MTP-4
with serial greedy decode on the **same** pack. The [checkpoint replay](../proofs/baselines/GREEDY.md)
checks the first point at which the original CPU model would choose a
different token on those same generations.

A [two-order target comparison](../proofs/baselines/README.md#checking-a-new-change)
measured 44.86 → 47.83 tok/s from `ffc24ed` to `3f00280` on Terminal,
with all 132 captured score rows equal. This measures eager decode
with BF16 KV and no drafts on a 300 W RTX 3090.

[Switching two kernels independently](../proofs/baselines/TARGET.md)
in the later build reproduced this gain. Generic RMSNorm and separate
GDN projections ran at 44.58 tok/s. Caching the 5,120-element input
for RMSNorm alone reached 47.05, pairing the projections alone reached
45.01 and combining them reached 47.48. The combined path exceeded a
5% gain across all 64 timing comparisons. Pairing alone won each matched
round, but its slowest run overlapped the control.

The batch scheduler now commits only the rows consumed before a stop,
cancellation or reasoning cutoff. It keeps the preceding MTP page
writable and applies penalties to each request's own history. Requests
for logprobs use the single-request path. A request may wait if its
maximum page use would exhaust the shared KV pool. When a queued peer
cannot join, the current solo request can keep drafting. At capacity a sole
owner can invalidate an older snapshot without making a scratch copy.
See the [memory model](../proofs/COVERAGE.md#memory-and-scheduling) and
[full-model tests](../proofs/baselines/README.md#qwen38).

Sampled MTP and suffix verification now include each consumed token
exactly once when computing penalties. A cumulative-probability draw
uses the first positive crossing. These changes correct sampling errors
and can change outputs. No throughput improvement is assumed for them.

DFlash now uses double precision for the acceptance product and excludes
zero-mass entries from the sampling fallback. See the [rejection
regressions](../proofs/COVERAGE.md#sampling) for cases where the older
comparison or sparse padding changed the result.
The [DFlash and suffix measurements](../proofs/baselines/DRAFT.md)
use the same serial target histories as the MTP comparison.

Minimal single-binary C++20 / CUDA (`sm_86`) inference engine and bootable Linux+NVIDIA appliance for **Qwen3.8-27B** hybrid models (Pi, Terminal-RSI and Cyber) on an NVIDIA RTX 3090 (24 GiB).

Zero Python, zero PyTorch, zero external runtime dependencies beyond the standard C/C++ runtime and the NVIDIA kernel/driver (`libcudart_static.a` linked statically, compatible with Ubuntu 24.04 `GLIBC_2.38` / `GLIBCXX_3.4.32`).

## Features & Architecture

- Vision projections use the shared 64×64 BF16 Tensor Core kernel with fused bias. On the RTX 3090, the 256×256 gradient in `tests/test_vision.cu` produced identical embeddings to revision `ce87479` with `qwen3.8-vision.vbin` (RMSE 0).
- **Models**: 64-layer hybrid Qwen3.5 (`48` Gated DeltaNet linear attention layers + `16` gated GQA full attention layers) + 1-layer MTP speculative drafter (`40,960` draft vocabulary, `--mtp 0..7`). Supports both pre-quantized MTP checkpoints (`qwen3.8-pi`) and checkpoints with `F16` `embed_tokens` scales + BF16 `mtp.*` tensors (`qwen3.8-27b-cyber` v2) via `--draft-vocab`.
- **Quantization, Paged KV & Host-RAM KV Spill (`172,032` tokens on 24 GiB)**:
  - AutoRound symmetric INT4 `g128` layer weights (`in_proj_qkvz`, `qkv_proj`, `gate_up_proj` fused & Marlin `16x64`-tiled in `.qbin` v2) and INT8 `g128` for `embed_tokens` (host UVA pinned), `lm_head`, and MTP (`--draft-vocab` slices `lm_head` -> `mtp.draft_lm_head` and quantizes BF16 `mtp.*` tensors + fuses `mtp.qkv`/`mtp.gate_up` during `--pack`).
  - Selectable `--kv-cache <bf16|int8|wht4>` backed by a 16-token **paged KV block pool** (`int8` uses per-head FP16 scales: `6.10 GiB` runtime VRAM at `ctx=172032`, `19.63 GiB` total VRAM).
  - **Host-RAM KV Spill** (`--host-kv-gb <F>`): lazy `512`-page pinned host-RAM slabs with async GPU gather/scatter page transfers so alternating long-context sessions spill cold pages instead of evicting and restore over PCIe DMA in ~`100 ms`.
  - Multi-threaded `.qbin` v2 loader (`posix_fadvise` + 4 parallel `pread`/H2D double-buffered streams overlapped with `embed_tokens`).
- **Execution, Prefill & Speculative Decoding**:
  - Full-rate `sm_86` FP16-accumulate `mma.sync.m16n8k16.f16` `BM=64, BN=128` 2-stage `cp.async` + L2-swizzled Marlin prefill kernels (`M > 32`) with per-row scaling, `ldmatrix.x4`, overlapped weight preloading, `100 KiB` shared memory carveout, and FP32 outer group accumulation; Tensor-Core MMA `bf16_linear` (`in_proj_a`/`in_proj_b`), chunkwise Tensor-Core **Gated DeltaNet** prefill, and GQA-6 grouped 12-warp **FlashAttention-2 paged prefill** up to `MAX_CHUNK=1024`.
  - Bit-exact `compact_gdn` + `compact_conv` speculative rollback (`max_abs=0`, dropping `576 MiB` of history VRAM), fused `mtp.qkv` + `mtp.gate_up`, variable `--mtp 0..7` (`MAX_SPEC_K=7`), graph-captured sampled MTP & `mtp_sync`, and optional hybrid suffix/n-gram speculation (`--spec-suffix`).
  - Batched GPU sampling pipeline (`temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty`, `presence_penalty`) with MTP rejection sampling and **reasoning budget** enforcement (`--reasoning-budget <N>` CLI default or per-request `reasoning_budget`, cleanly injecting `\n</think>\n\n`).
- **Serving & OpenAI Compatibility**:
  - Interactive multi-turn `--chat` REPL, single `--prompt`, `--bench`, `--verify-golden`.
  - Concurrent multi-threaded OpenAI HTTP/1.1 + SSE `--serve`: `/health`, `/healthz`, `/v1/models`, Prometheus `/metrics` (`vllm:*` + `qwen_cuda_*` counters & gauges), Bearer auth (`--api-key`), `logprobs` / `top_logprobs`, `response_format` (`json_object` / `json_schema`), `stop` sequences, `stream_options.include_usage`, `reasoning_effort: "none"`, streaming `<think>` (`reasoning_content`) splitter + budget enforcement, and `qwen3_xml` `tool_calls`.

## Build & Test

Native **DFlash 2 W4A16** is available through `--dflash2 <file.dfbin>`
for CLI and HTTP serving. The five-layer drafter uses bidirectional block
attention, post-layer target taps, CUDA graphs, sampled rejection and
prefix-ring snapshots. `--pack-dflash2 <hf_dir> <out.dfbin>` creates the
1,128.5 MiB pack. With greedy decoding, context 4,096 and BF16 KV,
[DFlash](../proofs/baselines/DRAFT.md) raised median decode throughput
from 49.43 to **135.85 tok/s** on Pi, 49.04 to **150.24** on Terminal
and 49.22 to **148.80** on Cyber v3. All four prompts on each pack
reproduced the saved serial IDs in both process orders. Adding suffix
lookup to DFlash reduced median throughput slightly on all three.
The older [sampled nginx comparison](DFLASH2.md) used 262K WHT4
context, suffix lookup and a different rejection implementation.

Requires the CUDA 13.2 toolchain path configured in [Makefile](Makefile) and `g++`:

```bash
make all
make tests
./build/test_tokenizer
./build/test_loader
./build/test_parsers
./build/test_gemm        # GPU GEMM correctness + microbenchmark on RTX 3090
./build/test_kernels     # GPU chunkwise GDN, FlashAttn, compact GDN/Conv, KV spill round-trip
./build/qwen-cuda --self-test
```

## Matched greedy controls

On 2026-12-16 we compared MTP depth 0 and 4 on the same pack and process. The RTX 3090 ran at a 300 W limit with CUDA 13.2, context 4,096, BF16 KV, W4A16 Marlin, W8 embeddings and head, no suffix or prefix reuse. Each mode ran one warm pass and five timed passes in alternating order over four prompts. Each pass generated 256 IDs and measured the 252 tokens after the first predictions. All ID sequences matched. These are median decode rates.

| Pack | Serial tok/s | MTP4 tok/s | Ratio | Accepted / proposed |
|---|---:|---:|---:|---:|
| Pi | 49.20 | 102.43 | 2.082× | 795 / 1,920 |
| Terminal-RSI | 48.78 | 120.32 | 2.467× | 875 / 1,620 |
| Cyber | 48.26 | 119.35 | 2.473× | 865 / 1,620 |

The [repeat measurements](../proofs/baselines/PERFORMANCE.md) gave
49.06 → 102.20 tok/s on Pi, 48.87 → 120.62 on Terminal and 49.08 → 121.11
on Cyber v3. A separate full-score serial replay matched all 7,680 IDs
from those trials, including the 120 prefill predictions. The decode
timers covered 7,560 tokens.

For each pack the verifier graphs and compact state commits also matched serial BF16 logits in 56 cases (364 full rows). We forced a mismatch at each proposal position and checked two more steps after each commit. Run `make -C qwen build/test_reference` from the repository root, then `qwen/build/test_reference "$PACK" --audit proofs/baselines/panel.i32.txt` after `make check` on an exclusive GPU.

These tests isolate speculative decoding. In the [source checkpoint comparisons](../proofs/baselines/COMPARISONS.md), the BF16-to-W4/W8 conversion can change both predictions and probabilities. `--verify-golden` checks the Pi vLLM fixtures, including the specified generation prefixes and a first-token log probability tolerance of 0.25 nats. The first-token check now fails the command on a mismatch or nonfinite value.

## Pack, Stage & Run

Pack checkpoints into `.qbin` v2 Marlin files (keep `.qbin` off the root NVMe OS SSD):

The file format version is separate from the checkpoint revision. The archived Cyber v2 example below produces a historical pack. Its embedding bytes already differ from the December serving file. The latter uses Cyber v3, whose calibrated W4 intermediate was unavailable. See the [baseline guide](../proofs/baselines/README.md) for the scope of the comparison.

```bash
# 1. Qwen3.8-27B-Pi
./build/qwen-cuda \
  --model /srv/llama-nvme/production-models/text/Qwen3.8-27B-pi-merged-W4A16-AutoRound \
  --pack /data/development/llama-serving/qwen-cuda/qwen3.8-pi.qbin

# 2. Qwen3.8-27B-Cyber v2 (auto-converts F16 embed scales -> BF16, quantizes BF16 mtp.* -> W8 + Marlin, slices mtp.draft_lm_head)
./build/qwen-cuda \
  --model /mnt/hdd/cyber-campaign-artifacts/legacy-serving-20261118/qwen3.8-27b-cyber-w4a16 \
  --draft-vocab /srv/llama-nvme/production-models/text/Qwen3.8-27B-pi-merged-W4A16-AutoRound/mtp_draft_vocab_ids.pt \
  --pack /data/development/model-cache/qwen3.8-27b-cyber-v2-archive.qbin
```

Atomically stage binary and `.qbin`s into `/data/development/llama-serving/qwen-cuda/`:

```bash
./scripts/stage.sh
```

Run verification, benchmarks, or daily OpenAI servers (`172K` INT8 KV + MTP-5 + `--spec-suffix` + `16 GiB` host KV spill):

```bash
# Pi token fixtures and first-token log probability at 172K INT8 KV
./build/qwen-cuda --qbin /data/development/llama-serving/qwen-cuda/qwen3.8-pi.qbin \
  --ctx 172032 --kv-cache int8 --mtp 4 --verify-golden

# Production OpenAI server: qwen3.8-pi
./build/qwen-cuda --qbin /data/development/llama-serving/qwen-cuda/qwen3.8-pi.qbin \
  --ctx 172032 --kv-cache int8 --mtp 5 --spec-suffix --host-kv-gb 16 \
  --default-temp 0.8 --default-max-tokens 16384 --served-model-name qwen3.8-pi \
  --serve --host 127.0.0.1 --port 8000

# Cyber (thinking + 512-token reasoning budget)
./build/qwen-cuda --qbin /data/development/llama-serving/qwen-cuda/qwen3.8-27b-cyber.qbin \
  --ctx 172032 --kv-cache int8 --mtp 5 --spec-suffix --think --reasoning-budget 512 \
  --host-kv-gb 16 --default-temp 0.8 --default-max-tokens 16384 \
  --served-model-name qwen3.8-27b-cyber --serve --host 127.0.0.1 --port 8001
```

## Verified RTX 3090 Results

- **Footprint**: `.qbin` v2 `14.75 GiB` (`13.53 GiB` VRAM weights, `1.20 GiB` UVA host embed); `ctx=172032, kv=int8` allocates `6.10 GiB` runtime VRAM (`19.63 GiB` total) and loads in `2.68–6.28 s`.
- **Kernel suite (`test_gemm` & `test_kernels`)**: `0` register spills across all kernels (`w4a16_marlin_prefill_kernel`: `120 regs`, `w8a16_marlin_prefill_kernel`: `128 regs`); W4 prefill GEMMs reach up to **`78.96 TFLOP/s`** (`qkv_proj M=512`), **`78.75 TFLOP/s`** (`out_proj M=512`), **`69.09 TFLOP/s`** (`gate_up_proj M=1024`), `W8 draft_lm_head` reaches **`63.76 TFLOP/s`** (`M=1024`), and Tensor-Core `BF16 in_proj_ab [48, 5120] M=1024` runs in **`0.075 ms`**. Projected linear GEMM time: `M=1: 17.74 ms`, `M=5: 18.48 ms`, `M=128: 103.85 ms`, `M=512: 372.73 ms`, `M=1024: 758.04 ms`. Chunkwise GDN `T=512` runs **`7.4x–7.6x`** faster than recurrent (`0.363 ms` vs `2.692 ms`); compact GDN/Conv1D rollback is bit-exact (`max_abs=0` across `keep=1..8`); FlashAttention-2 & GQA-6 paged kernels pass up to `T=1024` (`BF16 cos >= 0.999997`, `INT8 cos >= 0.999972`).
- **Qwen3.8-Pi**:
  - `--verify-golden`: 3/3 PASS under both `--kv-cache int8 --ctx 172032` (`python_fib`: **`170.2 tok/s`**, `draft=35/36`) and `--kv-cache bf16 --ctx 32768` (`python_fib`: **`170.9 tok/s`**).
  - `--bench` (`ctx=172032, kv=int8, mtp=4`): `pp=128` **`1070.1 tok/s`**, `pp=512` **`1231.9 tok/s`**, `pp=1024` **`1230.7 tok/s`**, `pp=2048` **`1207.2 tok/s`**; `tg=128` up to **`120.6 tok/s`**.
  - Paired `--mtp` + `--spec-suffix` (`ctx=172032, kv=int8, temp=0.8`): `--mtp 5 --spec-suffix` yields **`159.5 tok/s`** on high-overlap code edits (`suf=153/27`), **`115.6 tok/s`** on fresh C++20 code (`+4.3 tok/s` vs `mtp5`), and **`101.4 tok/s`** on technical prose (`+4.9 tok/s` vs `mtp5`).
  - Long-context HTTP & Host-KV spill: a **`23,627`-token** cold prompt hit **`28.12 s` TTFT (`840.4 tok/s`)**, with follow-up turn prefix hit at **`159.8 ms`**. Alternating two ~2.6K-token sessions under `ctx=4096 --host-kv-gb 16` across 2 rounds restored in **`98.1–105.7 ms`** (`INT8`) / **`120.1–128.4 ms`** (`BF16`) vs `2.27–2.44 s` cold with exact recall.
- **Qwen3.8-27B-Cyber v2**:
  - `--bench` (`ctx=172032, kv=int8, mtp=5`): `pp=128` **`1040.8 tok/s`**, `pp=512` **`1235.5 tok/s`**, `pp=1024` **`1232.7 tok/s`**, `pp=2048` **`1208.3 tok/s`**; `tg=128` up to **`110.5 tok/s`** (`pos 0` up to `81.0%`).
  - HTTP (`--think --reasoning-budget 512 --mtp 5 --spec-suffix --default-temp 0.8`): **`93.0 tok/s`** (`draft=556/1545`), per-request `reasoning_budget: 32` non-streaming & streaming cleanly inject `\n</think>\n\n`, `reasoning_effort: "none"` disables thinking, and streaming `qwen3_xml` `tool_calls` pass.

## Minimal Bootable Appliance

See [appliance/README.md](appliance/README.md) to build and boot `appliance/build/qwen-appliance.cpio.zst` (BusyBox + `qwen-cuda` + NVIDIA kernel/driver initramfs). Defaults to `--ctx 172032 --kv-cache int8 --mtp 5 --spec-suffix`.
