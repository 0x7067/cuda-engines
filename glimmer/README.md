# Muse Glimmer 1.5 30B on the RTX 3090

This text server builds [llama.cpp at 075e6c75](https://github.com/ggml-org/llama.cpp/tree/075e6c75d97b12089026c8cfa78256ae3ba183da) for SM86 with static CUDA libraries, CUDA graphs, Flash Attention and one GPU slot. It uses [Meta’s matched QAT INT4 GGUFs](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/916bf4e6737f6e99751310a7d4c569f21da516aa). No vision projector is downloaded.

From the repository root, use Linux x86-64 with Git, CMake, a C++ compiler, CUDA 13.2, curl, dpkg-deb, aria2c and Python 3. Set `CUDA_ROOT` to override the toolkit path from qwen/Makefile. Allow 18 GB on the model volume.

```bash
make glimmer check-glimmer
python3 glimmer/fetch.py
# Unload other engines first. Verify the GPU is free.
nvidia-smi
make all && make check
python3 glimmer/engine.py serve
```

Use `http://127.0.0.1:18986/v1/chat/completions` with model `glimmer`. Stop the process before starting another profile and restore the previous service afterward. The binary is `glimmer/build/sm86/bin/llama-server`. The Python launcher only sets flags and checks free memory.

## Comparing profiles

```bash
python3 glimmer/engine.py bench --tokens 96 --repeats 2 --sweep 7 15 > glimmer/build/stock.jsonl
python3 glimmer/engine.py bench --chat --tokens 192 --repeats 1 --sweep 7 11 15 > glimmer/build/chat.jsonl
```

Each invocation loads the target alone first, then starts each DFlash-2 configuration sequentially. After warmup it defaults to three 128-token greedy completions per raw prompt with prompt reuse disabled and EOS ignored. JSON lines include token IDs, server timings, median decode rate and the first zero-based mismatch. The command fails on divergence or absent draft work. Compare within each invocation. Changing kernel selection can change the baseline itself.

## RTX 3090 measurements

On denguinho-server with CUDA 13.2, 24 GiB VRAM, 32,768 context, F16 K and V, one slot, greedy sampling and Flash Attention, the first command gave the following median decode rates in tokens/s. The two runs of each profile matched all 96 target token IDs per prompt. The copy task measures an unusually predictable sequence.

| Raw completion | Target only | DFlash-2 × 7 | DFlash-2 × 15 |
|---|---:|---:|---:|
| Python merge | 46.51 | 223.58 | 290.72 |
| Prose | 46.45 | 70.37 | 61.99 |
| Copy | 46.16 | 258.41 | 368.39 |

These measurements used upstream dispatch in a build with a disabled experimental override. Enabling the override to use few-row Q4_K MMQ from one column slowed target decode to 44 tokens/s and broke prose parity at index 26. The delivered build removes that override.

The second command used the delivered binary. Each cell shows decode tokens/s from one 192-token run, followed by the first differing token index (zero-based) where applicable.

| Templated prompt | Target | Draft 7 | Draft 11 | Draft 15 |
|---|---:|---:|---:|---:|
| LRU cache, 171 input tokens | 46.27 | 109.62 exact | 92.54 @58 | 86.44 @58 |
| Crash recovery, 171 | 46.18 | 84.05 @64 | 77.65 @64 | 74.09 @64 |
| Table, 13,468 | 45.32 | 137.04 @104 | 128.18 @104 | 149.62 @128 |

**All three DFlash-2 configurations failed greedy parity.** The chat benchmark correctly exits 1. Keep the default target-only profile for reproducible greedy work. For experimental throughput testing, use `python3 glimmer/engine.py serve --draft 7`. None of the divergent rates qualify as exact speedups. The table prompt took 9.49 seconds to prefill on the target alone (1,419 tokens/s).

The server passed the serving container's dynamic symbol check and an OpenAI chat arithmetic smoke test with draft 15. The build pins two libm references to the x86-64 GLIBC_2.2.5 ABI to avoid a GLIBC_2.43 requirement from the host linker.
