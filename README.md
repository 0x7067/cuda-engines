# qwen-cuda-engine

Minimal single-binary C++20 / CUDA (`sm_86`) inference engine and bootable Linux+NVIDIA appliance for **Qwen3.8-27B-pi-merged-W4A16-AutoRound** (`qwen3.8-pi`) on an NVIDIA RTX 3090 (24 GiB).

Zero Python, zero PyTorch, zero external runtime dependencies beyond the standard C/C++ runtime and the NVIDIA kernel/driver (`libcudart_static.a` linked statically into a `2.7M` binary compatible with Ubuntu 24.04 `GLIBC_2.38` / `GLIBCXX_3.4.32`).

## Features & Architecture

- **Model**: 64-layer hybrid Qwen3.5 (`48` Gated DeltaNet linear attention layers + `16` gated GQA full attention layers) + 1-layer MTP-4 speculative drafter (`40,960` draft vocabulary).
- **Quantization, Paged KV & Context (`172,032` tokens on 24 GiB)**:
  - AutoRound symmetric INT4 `g128` layer weights (`in_proj_qkvz`, `qkv_proj`, `gate_up_proj` fused & Marlin `16x64`-tiled in `.qbin` v2) and INT8 `g128` for `embed_tokens` (host UVA pinned), `lm_head`, and MTP.
  - Selectable `--kv-cache <bf16|int8>` backed by a 16-token **paged KV block pool** (`int8` uses per-head FP16 scales: `6.55 GiB` runtime VRAM at `ctx=172032`, `~20.08 GiB` total VRAM).
  - Multi-threaded `.qbin` v2 loader (`posix_fadvise` + 4 parallel `pread`/H2D double-buffered streams overlapped with `embed_tokens`).
- **Execution & Sampling**:
  - Zero-deinterleave strided fused linear/attention dispatch, chunkwise `mma.m16n8k16` **Tensor-Core Gated DeltaNet** prefill (`7.7x` faster at `T=512`), `mma.m16n8k16` **FlashAttention-2 paged prefill** (`T > 8`), and **GQA-6 grouped paged Split-KV decode** (`T <= 8`, single KV load shared across 6 Q heads).
  - Custom `sm_86` Marlin W4A16/W8A16 Tensor Core kernels (with bit-trick INT8 unpacking) and **CUDA Graphs** across `T=1`, batched 3-step greedy MTP drafting, and `T=5` verification (`graph_t5_greedy_` & `graph_t5_sample_`).
  - Batched GPU sampling pipeline (`temperature`, `top_p`, `top_k` bit-exact uint32 bisection, `min_p`, `repetition_penalty`, `presence_penalty`) with **lossless Leviathan MTP-4 rejection sampling**.
  - **Multi-session paged prefix cache** (`--prefix-cache-slots`): seals KV pages per checkpoint with Copy-on-Write page protection and pinned-host GDN/SSM state snapshots so alternating conversations stay warm without evicting each other.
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
./build/test_gemm        # GPU GEMM correctness + microbenchmark on RTX 3090
./build/test_kernels     # GPU chunkwise GDN, paged GQA-6/FlashAttn, sampling checks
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

- **Footprint & cold start**: `.qbin` v2 `15G` (`13.53 GiB` VRAM weights, `1.20 GiB` UVA host embed); `ctx=172032, kv=int8` allocates `6.55 GiB` runtime VRAM (`~20.08 GiB` total) and loads `.qbin` in **`3.06–4.67 s`** (**`3.15–4.93 s`** ready).
- **Kernel suite (`test_kernels` & `test_gemm`)**: `0` register spills across all kernels; chunkwise GDN `T=512` runs **`7.7x`** faster than recurrent (`0.389 ms` vs `2.983 ms`); paged FlashAttention prefill & GQA-6 decode match CPU reference on shuffled block tables (`BF16 cos >= 0.999997`, `INT8 cos >= 0.999972`); `lm_head M=1` reaches **`882.8 GB/s`**.
- **172K INT8 KV Golden parity & long context**: All 3 golden suites pass under both `--kv-cache bf16` and `--ctx 172032 --kv-cache int8 --mtp 4` (`python_fib`: **`174.3 tok/s`**, `draft=35/36`; `gpu_warp`: `87.1 tok/s`). `--bench` prefill reaches **`954.1 tok/s`** (`pp=512`); a **`21,631`-token** HTTP prompt prefilled at `628.3 tok/s` (`34.43 s` TTFT) and decoded at **`74.0 tok/s`**.
- **MTP-4 Sampling (`temp=0.8`, `ctx=172032`, `kv=int8`)**: **`126.1 tok/s`** (`draft=94/132`, `draft1-3=2.67 ms`, `verify_t5=24.38 ms`, `prefill=51.7 ms`).
- **Multi-Session Paged Prefix Caching**: Session A Turn 1 (`3,053` tok, `3509.4 ms`) -> Session B Turn 1 (`3,303` tok, `3817.1 ms`) -> Session A Turn 2 hit **`3,055` cached tokens (`257.3 ms`)** -> Session B Turn 2 hit **`3,305` cached tokens (`232.5 ms`)**.
- **HTTP/SSE Server**: Verified `qwen3_xml` streaming/non-streaming `tool_calls` (`get_weather`), `<think>` `reasoning_content`, `stop` sequences, `stream_options.include_usage`, and Prometheus `/metrics`.

## Minimal Bootable Appliance

See [appliance/README.md](appliance/README.md) to build and boot `appliance/build/qwen-appliance.cpio.zst` (BusyBox + `qwen-cuda` + NVIDIA kernel/driver initramfs).
