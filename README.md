# qwen-cuda-engine

Minimal single-binary C++20 / CUDA (`sm_86`) inference engine and bootable Linux+NVIDIA appliance for **Qwen3.8-27B-pi-merged-W4A16-AutoRound** (`qwen3.8-pi`) on an NVIDIA RTX 3090 (24 GiB).

Zero Python, zero PyTorch, zero external runtime dependencies beyond the standard C/C++ runtime and the NVIDIA kernel/driver (`libcudart_static.a` linked statically into a `2.4M` binary compatible with Ubuntu 24.04 `GLIBC_2.38` / `GLIBCXX_3.4.32`).

## Features & Architecture

- **Model**: 64-layer hybrid Qwen3.5 (`48` Gated DeltaNet linear attention layers + `16` gated GQA full attention layers) + 1-layer MTP-4 speculative drafter (`40,960` draft vocabulary).
- **Quantization & Context (`172,032` tokens on 24 GiB)**:
  - AutoRound symmetric INT4 `g128` layer weights (`in_proj_qkvz`, `qkv_proj`, `gate_up_proj` fused & Marlin `16x64`-tiled in `.qbin` v2) and INT8 `g128` for `embed_tokens` (host UVA pinned), `lm_head`, and MTP.
  - Selectable `--kv-cache <bf16|int8>` (`int8` uses per-head FP16 scales: `6.85 GiB` runtime VRAM at `ctx=172032`, `~20.38 GiB` total VRAM).
- **Execution & Sampling**:
  - Custom `sm_86` `mma.m16n8k16` Marlin W4A16/W8A16 Tensor Core kernels with deterministic Split-K, CUDA Graphs (`T=1` & `T=5`), and Split-KV FlashDecoding.
  - Full GPU sampling pipeline (`temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty`, `presence_penalty`) with **lossless Leviathan MTP-4 rejection sampling** for `temperature > 0`.
  - Multi-turn **prefix cache** (`--prefix-cache-slots`, host-pinned GDN/SSM checkpoints + live GPU KV reuse, system-turn boundary checkpoints).
- **Serving & Compatibility**:
  - Interactive multi-turn `--chat` REPL, single `--prompt`, `--bench`, `--verify-golden`.
  - Concurrent multi-threaded OpenAI HTTP/1.1 + SSE `--serve`: non-blocking `/health`, `/healthz`, `/v1/models`, Prometheus `/metrics`, `Transfer-Encoding: chunked`, Bearer auth (`--api-key`), client disconnect abort, `stop` sequences, `stream_options.include_usage`, Qwen3.5 full Jinja-parity chat template, streaming `<think>` (`reasoning_content`) splitter, and `qwen3_xml` tool call parser (`tools` + `tool_calls`).

## Build

Requires the CUDA 13.2 toolchain path configured in [Makefile](Makefile) and `g++`:

```bash
make all
make tests
./build/test_tokenizer
./build/test_loader
./build/test_parsers
./build/test_gemm        # GPU correctness + microbenchmark on RTX 3090
./build/qwen-cuda --self-test
```

## Pack & Run

Pack the safetensors directory into a `.qbin` v2 Marlin file (keep `.qbin` off the root NVMe OS SSD):

```bash
./build/qwen-cuda \
  --model /srv/llama-nvme/production-models/text/Qwen3.8-27B-pi-merged-W4A16-AutoRound \
  --pack qwen3.8-pi.qbin
```

Run verification, benchmarks, interactive REPL, or daily production OpenAI server (`172K` context + `int8` KV + MTP-4):

```bash
# Exact greedy token & logprob parity check at 172K INT8 KV
./build/qwen-cuda --qbin qwen3.8-pi.qbin --ctx 172032 --kv-cache int8 --verify-golden --mtp 4

# Interactive multi-turn terminal REPL
./build/qwen-cuda --qbin qwen3.8-pi.qbin --ctx 172032 --kv-cache int8 --mtp 4 --temp 0.8 --chat

# Production OpenAI-compatible HTTP + SSE server
./build/qwen-cuda --qbin qwen3.8-pi.qbin --ctx 172032 --kv-cache int8 --mtp 4 \
  --default-temp 0.8 --default-max-tokens 16384 --served-model-name qwen3.8-pi-cuda \
  --serve --host 127.0.0.1 --port 8000
```

## Verified RTX 3090 Results

- **Footprint & cold start**: `.qbin` v2 `15G` (`13.53 GiB` VRAM weights, `1.20 GiB` UVA host embed); `ctx=172032, kv=int8` allocates `6.85 GiB` runtime VRAM (`~20.38 GiB` total) and boots ready in **`4.67–4.80 s`**.
- **GEMM microbenchmarks (`test_gemm`)**: `0` register spills across all kernels; up to `883.6 GB/s` (`M=1`) / `877.3 GB/s` (`M=5`) on `lm_head`, `62.27 TFLOP/s` (`o_proj`, `M=512`), projecting `17.85 ms` (`M=1`) and `18.43 ms` (`M=5`) full-model linear GEMM time.
- **172K INT8 KV Golden parity**: All 3 golden suites pass under both `--kv-cache bf16` and `--ctx 172032 --kv-cache int8 --mtp 4` (`python_fib`: **`166.0 tok/s`**, `draft=35/36`; `gpu_warp`: `86.3 tok/s`).
- **MTP-4 Rejection Sampling (`temp=0.8`, `ctx=172032`, `kv=int8`)**: **`132.1 tok/s`** (`128` gen tokens on quicksort, `draft=97/124`, `verify_t5=24.52 ms`, `draft1-3=2.83 ms`, `prefill=51.8 ms`).
- **Prefix Caching (`2,633` tokens)**: Turn 1 `3982.4 ms` -> Turn 2 (`cached=2635` of `2655`) **`95.0 ms`**.
- **HTTP/SSE Server**: Concurrent `GET /health` during active SSE streaming max latency **`4.53 ms`**; verified `Transfer-Encoding: chunked`, `qwen3_xml` streaming/non-streaming `tool_calls`, `<think>` `reasoning_content`, `stop` sequences, `stream_options.include_usage`, and `/metrics`.

## Minimal Bootable Appliance

See [appliance/README.md](appliance/README.md) to build and boot `appliance/build/qwen-appliance.cpio.zst` (BusyBox + `qwen-cuda` + NVIDIA kernel/driver initramfs).
