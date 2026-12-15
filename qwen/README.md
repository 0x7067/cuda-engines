# qwen-cuda-engine

Minimal single-binary C++20 / CUDA (`sm_86`) inference engine and bootable Linux+NVIDIA appliance for **Qwen3.8-27B** hybrid models (`qwen3.8-pi` and `qwen3.8-27b-cyber` v2) on an NVIDIA RTX 3090 (24 GiB).

Zero Python, zero PyTorch, zero external runtime dependencies beyond the standard C/C++ runtime and the NVIDIA kernel/driver (`libcudart_static.a` linked statically, compatible with Ubuntu 24.04 `GLIBC_2.38` / `GLIBCXX_3.4.32`).

## Features & Architecture

- Vision projections use the shared 64×64 BF16 Tensor Core kernel with fused bias. On the RTX 3090, the 256×256 gradient in `tests/test_vision.cu` produced identical embeddings to revision `ce87479` with `qwen3.8-vision.vbin` (RMSE 0).
- **Models**: 64-layer hybrid Qwen3.5 (`48` Gated DeltaNet linear attention layers + `16` gated GQA full attention layers) + 1-layer MTP speculative drafter (`40,960` draft vocabulary, `--mtp 0..7`). Supports both pre-quantized MTP checkpoints (`qwen3.8-pi`) and checkpoints with `F16` `embed_tokens` scales + BF16 `mtp.*` tensors (`qwen3.8-27b-cyber` v2) via `--draft-vocab`.
- **Quantization, Paged KV & Host-RAM KV Spill (`172,032` tokens on 24 GiB)**:
  - AutoRound symmetric INT4 `g128` layer weights (`in_proj_qkvz`, `qkv_proj`, `gate_up_proj` fused & Marlin `16x64`-tiled in `.qbin` v2) and INT8 `g128` for `embed_tokens` (host UVA pinned), `lm_head`, and MTP (`--draft-vocab` slices `lm_head` -> `mtp.draft_lm_head` and quantizes BF16 `mtp.*` tensors + fuses `mtp.qkv`/`mtp.gate_up` during `--pack`).
  - Selectable `--kv-cache <bf16|int8>` backed by a 16-token **paged KV block pool** (`int8` uses per-head FP16 scales: `6.10 GiB` runtime VRAM at `ctx=172032`, `19.63 GiB` total VRAM).
  - **Host-RAM KV Spill** (`--host-kv-gb <F>`): lazy `512`-page pinned host-RAM slabs with async GPU gather/scatter page transfers so alternating long-context sessions spill cold pages instead of evicting and restore over PCIe DMA in ~`100 ms`.
  - Multi-threaded `.qbin` v2 loader (`posix_fadvise` + 4 parallel `pread`/H2D double-buffered streams overlapped with `embed_tokens`).
- **Execution, Prefill & Speculative Decoding**:
  - Full-rate `sm_86` FP16-accumulate `mma.sync.m16n8k16.f16` `BM=64, BN=128` 2-stage `cp.async` + L2-swizzled Marlin prefill kernels (`M > 32`) with per-row scaling, `ldmatrix.x4`, overlapped weight preloading, `100 KiB` shared memory carveout, and FP32 outer group accumulation; Tensor-Core MMA `bf16_linear` (`in_proj_a`/`in_proj_b`), chunkwise Tensor-Core **Gated DeltaNet** prefill, and GQA-6 grouped 12-warp **FlashAttention-2 paged prefill** up to `MAX_CHUNK=1024`.
  - Bit-exact `compact_gdn` + `compact_conv` speculative rollback (`max_abs=0`, dropping `576 MiB` of history VRAM), fused `mtp.qkv` + `mtp.gate_up`, variable `--mtp 0..7` (`MAX_SPEC_K=7`), graph-captured sampled MTP & `mtp_sync`, and optional lossless hybrid suffix/n-gram speculation (`--spec-suffix`).
  - Batched GPU sampling pipeline (`temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty`, `presence_penalty`) with lossless Leviathan MTP rejection sampling and **reasoning budget** enforcement (`--reasoning-budget <N>` CLI default or per-request `reasoning_budget`, cleanly injecting `\n</think>\n\n`).
- **Serving & OpenAI Compatibility**:
  - Interactive multi-turn `--chat` REPL, single `--prompt`, `--bench`, `--verify-golden`.
  - Concurrent multi-threaded OpenAI HTTP/1.1 + SSE `--serve`: `/health`, `/healthz`, `/v1/models`, Prometheus `/metrics` (`vllm:*` + `qwen_cuda_*` counters & gauges), Bearer auth (`--api-key`), `logprobs` / `top_logprobs`, `response_format` (`json_object` / `json_schema`), `stop` sequences, `stream_options.include_usage`, `reasoning_effort: "none"`, streaming `<think>` (`reasoning_content`) splitter + budget enforcement, and `qwen3_xml` `tool_calls`.

## Build & Test

Native **DFlash 2 W4A16** is available through `--dflash2 <file.dfbin>` for CLI and HTTP serving. The 5-layer drafter uses bidirectional block attention, post-layer target taps, CUDA graphs, sampled rejection, and prefix-ring snapshots. `--pack-dflash2 <hf_dir> <out.dfbin>` creates the 1,128.5 MiB pack. On `terminal-rsi-27b`, the exact nginx CLI workload measures **131.4 tok/s median** against **117.1 tok/s** MTP-5, at 262K WHT4 context and `temp=0.6/top_p=0.95/top_k=20`, with suffix enabled (five alternating runs). See [DFLASH2.md](DFLASH2.md) for commands, acceptance, parity, memory, and serving limitations.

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

## Pack, Stage & Run

Pack checkpoints into `.qbin` v2 Marlin files (keep `.qbin` off the root NVMe OS SSD):

```bash
# 1. Qwen3.8-27B-Pi
./build/qwen-cuda \
  --model /srv/llama-nvme/production-models/text/Qwen3.8-27B-pi-merged-W4A16-AutoRound \
  --pack /data/development/llama-serving/qwen-cuda/qwen3.8-pi.qbin

# 2. Qwen3.8-27B-Cyber v2 (auto-converts F16 embed scales -> BF16, quantizes BF16 mtp.* -> W8 + Marlin, slices mtp.draft_lm_head)
./build/qwen-cuda \
  --model /mnt/hdd/cyber-campaign-artifacts/legacy-serving-20261118/qwen3.8-27b-cyber-w4a16 \
  --draft-vocab /srv/llama-nvme/production-models/text/Qwen3.8-27B-pi-merged-W4A16-AutoRound/mtp_draft_vocab_ids.pt \
  --pack /data/development/llama-serving/qwen-cuda/qwen3.8-27b-cyber.qbin
```

Atomically stage binary and `.qbin`s into `/data/development/llama-serving/qwen-cuda/`:

```bash
./scripts/stage.sh
```

Run verification, benchmarks, or daily OpenAI servers (`172K` INT8 KV + MTP-5 + lossless `--spec-suffix` + `16 GiB` host KV spill):

```bash
# Exact greedy token & logprob parity check at 172K INT8 KV
./build/qwen-cuda --qbin /data/development/llama-serving/qwen-cuda/qwen3.8-pi.qbin \
  --ctx 172032 --kv-cache int8 --mtp 4 --verify-golden

# Production OpenAI server: qwen3.8-pi
./build/qwen-cuda --qbin /data/development/llama-serving/qwen-cuda/qwen3.8-pi.qbin \
  --ctx 172032 --kv-cache int8 --mtp 5 --spec-suffix --host-kv-gb 16 \
  --default-temp 0.8 --default-max-tokens 16384 --served-model-name qwen3.8-pi \
  --serve --host 127.0.0.1 --port 8000

# Production OpenAI server: qwen3.8-27b-cyber v2 (thinking + 512-token reasoning budget)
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
