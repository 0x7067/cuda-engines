# Muse Glimmer 1.5 30B on the RTX 3090

This text server builds [llama.cpp at 075e6c75](https://github.com/ggml-org/llama.cpp/tree/075e6c75d97b12089026c8cfa78256ae3ba183da) for SM86 with static CUDA libraries, CUDA graphs, Flash Attention and up to eight shared slots. It uses [Meta’s matched QAT INT4 GGUFs](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/916bf4e6737f6e99751310a7d4c569f21da516aa). No vision projector is downloaded.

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

## OpenUncensored on one SM86 GPU

Run the [published edit](https://huggingface.co/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored/tree/c3dfca9ffb812d77a89ea5976565de8da79242dc) on Meta's INT4 target. This applies the 104 unit-strength directions before the attention and MLP post norms. Quantization means outputs can differ from the BF16 checkpoint. Leave out `--uncensored` for stock weights. After building and fetching as above, with the GPU free, run

```bash
python3 glimmer/edit.py
python3 glimmer/engine.py serve --uncensored --slots 8 --ctx 1048576 --kv q4_0
```

The server reads GLIMMER_EDIT once during eager warmup. Use only the verified packed file with this model on CUDA0. GLIMMER_SPLIT=1 enables the two-kernel reference for comparison. Restart the process to change profiles. Stream long requests. All slots share the KV budget including output, and preemption may require recomputation.

On denguinho-server, the original INT4 target with these shared settings and no edit retrieved three random codes exactly through CLIProxy at 1,046,248 prompt tokens (145 cached) with 136 generated tokens, greedy, no truncation, 362.48 prompt and 6.45 decode tokens/s. Eight shorter independent greedy requests returned their own codes at 234.33 aggregate output tokens/s including prefill. These are separate workloads.

### Validating the fusion

```bash
lean -DwarningAsError=true proofs/Glimmer.lean  # Lean 4.19
nvcc -arch=sm_86 -std=c++20 -use_fast_math -O3 --ptxas-options=-v -Xcompiler=-fno-math-errno -cudart static glimmer/test_writer.cu -o glimmer/build/test_writer
glimmer/build/test_writer /data/development/model-cache/glimmer/edit-3dad515a57dd.f32
```

[Lean proof](../proofs/Glimmer.lean) checks the index mapping and the schedule under the same arithmetic and reduction order. A single-token forward pass saves 104 launches and 5,537,792 logical intermediate bytes. The proof does not verify the compiler or predict latency.

RTX 3090, CUDA 13.2, no concurrent inference, FP32, median of seven CUDA event intervals over 104 writers after two warmups per variant. Split and fused outputs matched bitwise and agreed with FP64 within 1e-5. Fused uses 64 registers with zero spills. This microbenchmark excludes KV cache, sampling and other model operations.

| Rows | Split ms | Fused ms | Speedup |
|---:|---:|---:|---:|
| 1 | 0.6533 | 0.3911 | 1.67× |
| 8 | 0.6636 | 0.3994 | 1.66× |
| 512 | 6.9253 | 3.3966 | 2.04× |

## Decode profile comparisons

Keep target-only serving for both profiles. On denguinho-server's RTX 3090
(300 W, SM86 build b16ba4329bc6), the runs below used Flash Attention,
Q4_0 K and V, eight shared slots, 1,048,576 context and one active sequence.
The benchmark warms each server, disables prompt reuse, ignores EOS and checks
all greedy token IDs against the first target run. Rates are median decode
tokens/s over two runs, excluding prefill. The first mismatch uses zero-based
positions. Different clocks across sequential runs can affect small differences.

After building and fetching weights, run the commands with an idle GPU.
When scaling down a deployment, wait for the old pod to disappear before
checking VRAM. Deployment status can report success before CUDA exits.
Omit `--uncensored` to test stock. Exit 1 indicates a mismatch or a
speculative profile with no drafts in the entire run.

```bash
python3 glimmer/decode.py --uncensored --tokens 192 --repeats 2 > glimmer/build/open-repeat.jsonl
python3 glimmer/decode.py --uncensored --profiles backend ngram threads --prompts code prose copy python design --tokens 128 --repeats 2 > glimmer/build/open.jsonl
```

The 16-token lookup and 16-token draft gave these 192-token results.

| Profile | Prompt | Target | Drafting | First difference |
|---|---|---:|---:|---|
| Uncensored | Sequence copy | 45.41 | 245.10 | Exact |
| Uncensored | Python chat | 45.11 | 44.18 | 139 |
| Uncensored | Design chat | 44.61 | 44.07 | 32 |
| Uncensored | Source edit | 44.19 | 60.29 | 110 |
| Stock | Sequence copy | 44.41 | 44.52 | Exact, no drafts |
| Stock | Python chat | 44.37 | 44.66 | 118 |
| Stock | Design chat | 44.44 | 44.48 | 31 |
| Stock | Source edit | 44.15 | 56.12 | 61 |

Raw code and prose matched with no drafts on either profile. The uncensored
copy run accepted 165 of 165 drafts per repeat. The design task accepted only
one of 16 per repeat. At 128 tokens, backend sampling matched all five prompts
on both models but showed no consistent gain. Two CPU threads with full polling
also failed to improve the uncensored baseline. A five-token lookup with
six-token drafts diverged on both chat prompts on each model.

[The lookup proof](../proofs/GlimmerLookup.lean) explains why the discarded
four-token lookup with a three-token cap never proposed anything in
[the pinned implementation](https://github.com/ggml-org/llama.cpp/blob/075e6c75d97b12089026c8cfa78256ae3ba183da/common/ngram-map.cpp).
[The verification proof](../proofs/Speculative.lean) assumes serial-equivalent
target predictions. The observed divergences rule out relying on that
assumption for these runs.
