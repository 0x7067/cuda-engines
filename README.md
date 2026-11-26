# qwen-cuda-engine

Minimal single-binary C++20 / CUDA (`sm_86`) inference engine and bootable Linux+NVIDIA appliance for **Qwen3.8-27B-pi-merged-W4A16-AutoRound** (`qwen3.8-pi`) on an NVIDIA RTX 3090 (24 GiB).

Zero Python, zero PyTorch, zero external runtime dependencies beyond the standard C/C++ runtime and the NVIDIA kernel/driver (`libcudart_static.a` linked statically into the `1.9M` binary).

## Architecture

- **Model**: 64-layer hybrid Qwen3.5 (`48` Gated DeltaNet linear attention layers + `16` gated GQA full attention layers) + 1-layer MTP-4 speculative drafter (`40,960` draft vocabulary).
- **Quantization**: AutoRound symmetric INT4 `g128` layer weights (dequantized on the fly with fused `in_proj_qkvz`, `qkv_proj`, and `gate_up_proj` in `.qbin`) and INT8 `g128` for `embed_tokens` (host UVA pinned by default), `lm_head`, and MTP.
- **Execution**: Custom `sm_86` kernels (`w4a16` / `w8a16` bank-conflict-free swizzled GEMV & WMMA GEMM, fused RMSNorm+residual, causal Conv1D + SiLU, recurrent Gated DeltaNet with MTP rollback history, Split-KV FlashDecoding GQA), plus CUDA Graph capture for `T=1` decode and `T=5` MTP verification.
- **Interface**: Interactive `--chat` REPL, single `--prompt`, `--bench`, `--verify-golden`, and OpenAI-compatible HTTP + SSE `--serve` (`/health`, `/v1/models`, `/v1/chat/completions`, `/v1/completions`).

## Build

Requires the CUDA 13.2 toolchain path configured in [Makefile](Makefile) and `g++`:

```bash
make all
make tests
./build/test_tokenizer
./build/test_loader
./build/qwen-cuda --self-test
```

## Pack & Run

Pack the safetensors directory into a pre-fused binary `.qbin` (keep `.qbin` off the root NVMe OS SSD):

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

## Verified RTX 3090 Results

- **Binary**: `1.9M` (`build/qwen-cuda`), `.qbin`: `15G` (`13.53 GiB` VRAM weights, `1.20 GiB` UVA host embed, `2.33 GiB` / `3.34 GiB` runtime buffers).
- **Cold start**: `3.84 s` (`--mtp 0`) / `4.34 s` (`--mtp 4`) from `.qbin`.
- **Golden parity**: All 3 golden suites (`math_2plus2`, `python_fib`, `gpu_warp`) pass under both `--mtp 0` and `--mtp 4` (`python_fib`: `96.7 tok/s`, `draft=35/36`; `quicksort` 96-token decode: `90.4 tok/s`).
- **`--bench` (`ctx=32768`, synthetic prompts)**:
  - `--mtp 0`: prefill `529.5 / 535.4 / 500.6 tok/s` (`pp=128/512/2048`), decode `44.8 / 44.8 / 44.3 tok/s`.
  - `--mtp 4`: prefill `516.8 / 525.0 / 489.5 tok/s` (`pp=128/512/2048`), decode `57.4 / 55.8 / 62.7 tok/s`.

## Minimal Bootable Appliance

See [appliance/README.md](appliance/README.md) to build and boot `appliance/build/qwen-appliance.cpio.zst` (`117M` compressed BusyBox + `qwen-cuda` + NVIDIA kernel/driver initramfs; boots to userspace self-test in `1.02 s` under QEMU KVM dry-run).

## Follow-up Optimization

- `M=5` MTP verification (`verify_t5`) currently averages `46.01 ms`. Bringing `verify_t5` down toward the `~25 ms` DRAM-bandwidth floor requires a Marlin-style inline PTX `mma.m16n8k16` W4A16 kernel with tile-repacked weights in `.qbin`.
