# qwen-cuda-engine

Minimal single-binary C++20 / CUDA (`sm_86`) inference engine and bootable Linux+NVIDIA appliance for **Qwen3.8-27B-pi-merged-W4A16-AutoRound** (`qwen3.8-pi`) on an NVIDIA RTX 3090 (24 GiB).

Zero Python, zero PyTorch, zero external runtime dependencies beyond the standard C/C++ runtime and the NVIDIA kernel/driver (`libcudart_static.a` linked statically into a `~2M` binary).

## Architecture

- **Model**: 64-layer hybrid Qwen3.5 (`48` Gated DeltaNet linear attention layers + `16` gated GQA full attention layers) + 1-layer MTP-4 speculative drafter (`40,960` draft vocabulary).
- **Quantization**: AutoRound symmetric INT4 `g128` layer weights (fused `in_proj_qkvz`, `qkv_proj`, `gate_up_proj`) and INT8 `g128` for `embed_tokens` (host UVA pinned by default), `lm_head`, and MTP. `.qbin` v2 pre-repacks matrices (except `embed_tokens`) into warp-tiled Marlin `16x64` layouts with transposed FP16 scales for direct `mma.m16n8k16` execution.
- **Execution**: Custom `sm_86` kernels (`mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` Marlin W4A16 & W8A16 Tensor Core GEMV/GEMM with deterministic Split-K, swizzled v1 fallback GEMV, fused Gemma RMSNorm+residual, causal Conv1D + SiLU, recurrent Gated DeltaNet with MTP rollback history, Split-KV FlashDecoding gated GQA), plus CUDA Graph capture for `T=1` decode and `T=5` MTP verification.
- **Interface**: Interactive `--chat` REPL, single `--prompt`, `--bench`, `--verify-golden`, and OpenAI-compatible HTTP + SSE `--serve` (`/health`, `/v1/models`, `/v1/chat/completions`, `/v1/completions`).

## Build

Requires the CUDA 13.2 toolchain path configured in [Makefile](Makefile) and `g++`:

```bash
make all
make tests
./build/test_tokenizer
./build/test_loader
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

Run greedy verification, benchmarks, interactive REPL, or OpenAI HTTP/SSE server:

```bash
# Exact greedy token & logprob parity check vs vLLM golden outputs
./build/qwen-cuda --qbin qwen3.8-pi.qbin --verify-golden --mtp 4

# Throughput benchmark (MTP off / MTP-4)
./build/qwen-cuda --qbin qwen3.8-pi.qbin --bench --mtp 0
./build/qwen-cuda --qbin qwen3.8-pi.qbin --bench --mtp 4

# Interactive terminal REPL
./build/qwen-cuda --qbin qwen3.8-pi.qbin --mtp 4 --chat

# OpenAI-compatible HTTP + SSE server
./build/qwen-cuda --qbin qwen3.8-pi.qbin --mtp 4 --serve --host 127.0.0.1 --port 8000
```

## Verified RTX 3090 Results (Marlin `.qbin` v2)

- **Footprint & cold start**: `qwen3.8-pi.qbin` `15G` (`13.53 GiB` VRAM weights, `1.20 GiB` UVA host embed, `2.33 GiB` / `3.34 GiB` runtime buffers). Ready in `5.18–6.69 s`.
- **`test_gemm` microbenchmarks**: `0` register spills; up to `883.6 GB/s` at `M=1` / `877.3 GB/s` at `M=5` (`lm_head`), `824.2 GB/s` at `M=1` / `794.8 GB/s` at `M=5` (`gate_up_proj`), and `62.27 TFLOP/s` (`o_proj`, `M=512`); projected full-model linear GEMM time `17.85 ms` (`M=1`) and `18.43 ms` (`M=5`).
- **Golden parity (`--verify-golden`)**: All 3 golden suites (`math_2plus2`, `python_fib`, `gpu_warp`) pass under both `--mtp 0` and `--mtp 4`:
  - `--mtp 4` `python_fib`: **`172.9 tok/s`** (`draft=35/36`, `prefill=51.7 ms`)
  - `--mtp 4` `quicksort` (96 gen tok): **`159.3 tok/s`** (`verify_t5=24.20 ms`, `draft1-3=2.88 ms`, `prefill=50.6 ms`)
  - `--mtp 4` `gpu_warp`: **`87.3 tok/s`** (`draft=28/76`)
- **`--bench` (`ctx=32768`, synthetic prompts)**:
  - `--mtp 0`: prefill **`776.3 / 770.7 / 699.6 tok/s`** (`pp=128/512/2048`), decode `45.4 / 45.4 / 44.9 tok/s`.
  - `--mtp 4`: prefill `761.3 / 763.4 / 687.8 tok/s` (`pp=128/512/2048`), decode **`113.7 / 98.3 / 90.9 tok/s`**.

## Minimal Bootable Appliance

See [appliance/README.md](appliance/README.md) to build and boot `appliance/build/qwen-appliance.cpio.zst` (BusyBox + `qwen-cuda` + NVIDIA kernel/driver initramfs).

## Follow-up Optimization

- Prefill (`~776 tok/s` at `pp=512`) is now bounded by the sequential recurrent Gated DeltaNet scan (`48` layers × sequential `T` loop) rather than linear projections (`113.5 ms` projected at `M=128`); chunked/inter-token parallel WY Gated DeltaNet prefill is the next major prefill win.
