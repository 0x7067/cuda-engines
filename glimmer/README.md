# Muse Glimmer 1.5 30B on the RTX 3090

Both live Muse aliases use [patched vLLM](vllm/README.md) with sampling,
automatic tools, strict JSON schemas and prefix caching. Stock supports
734,208 total tokens and OpenUncensored supports 733,696.

## Strata reference

Build [resident Strata](strata/README.md) with `make glimmer`. Both Muse
profiles use one packed INT4 target with DFlash-2 across eight streams.
Greedy text, stop sequences and automatic function calls run natively.
The worker supports eight 65,536-position lanes or a single exclusive
1,048,576-position lane, with 16 positions reserved for verification.
The [OpenUncensored retrieval test](strata/README.md#million-token-retrieval) passed on a 3090. Sampling,
strict structured output and oversized requests return HTTP 400.

[Prefix reuse](strata/README.md#prefix-reuse-and-edited-projections) cut a
65,665-token follow-up from 54.25 s to 2.75 s on OpenUncensored. This
requires compatible input on the same worker and layout. A fresh
65,537-token request still took about 53 seconds.

The [seven-prompt decode comparison](strata/README.md#resident-decode-comparison) measured
197.4 tok/s stock (+4.5%) and 175.8 tok/s OpenUncensored (+2.7%) with
exact serial parity.

## GGUF benchmark reference

This text server builds [llama.cpp at 075e6c75](https://github.com/ggml-org/llama.cpp/tree/075e6c75d97b12089026c8cfa78256ae3ba183da) for SM86 with static CUDA libraries, CUDA graphs, Flash Attention and up to eight shared slots. It uses [Meta’s matched QAT INT4 GGUFs](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/916bf4e6737f6e99751310a7d4c569f21da516aa). No vision projector is downloaded.

From the repository root, use Linux x86-64 with Git, CMake, a C++ compiler, CUDA 13.2, curl, dpkg-deb, aria2c and Python 3. Set `CUDA_ROOT` to override the toolkit path from qwen/Makefile. Allow 18 GB on the model volume.

```bash
make glimmer-gguf check-glimmer
python3 glimmer/fetch.py
# Unload other engines first. Verify the GPU is free.
nvidia-smi
make all && make check
python3 glimmer/engine.py serve
```

Use `http://127.0.0.1:18986/v1/chat/completions` with model `glimmer`. Stop the process before starting another profile and restore the previous service afterward. The binary is `glimmer/build/sm86/bin/llama-server`. The Python launcher only sets flags and checks free memory.

See [four simultaneous sessions](FOUR.md) for experimental CUDA verifiers, adaptive drafting, shared-context tests and the two different greedy references.

The [Strata comparison](STRATA.md) covers packed INT4 on the same card, including independent CUDA streams and a longer-context trial. The two targets differed in 13 of 14 token streams. Both answered all 20 short questions correctly on each profile. The [matched-prefix comparison](STRATA.md#what-the-token-differences-mean) separates numeric drift from speculative parity and final-answer quality.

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

The GGUF backend keeps target-only serving for both profiles. On denguinho-server's RTX 3090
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

## Two-token DFlash on SM86

An opt-in diagnostic build changes small Q4_0 Flash Attention batches to use
the one-query vector kernel. It scores the KV split as one query, then
launches the whole verifier batch. In the unified cache a sliding-window
list can contain keys that only earlier queries need. The kernel skips
masked leading entries and checks that all dropped trailing entries are
masked before realigning a 2,048-key window. The two-token draft cap keeps
the verifier at three queries or fewer. The four-token prompt checkpoint
retains its original dispatch. No draft weights were trained on the edit.

On denguinho-server, RTX 3090 24 GiB, 300 W limit, CUDA 13.2, Q4_K target,
Q4_0 KV, Flash Attention, 1,048,576 shared context and eight configured
slots, the following are decode tokens/s for **one active request**.
Each trial used 256 greedy tokens, ignored EOS, disabled prompt reuse and
ran once after warmup. All 14 comparisons matched every generated ID.
The longest prompt used 13,468 tokens. The 1M pool size is a capacity setting.

| Prompt | Stock | Stock DF2 | Uncensored | Uncensored DF2 |
|---|---:|---:|---:|---:|
| Long table | 35.36 | 50.15 | 35.31 | 50.51 |
| Edit | 44.12 | 69.40 | 43.88 | 68.60 |
| Python | 44.55 | 60.79 | 44.41 | 58.35 |
| Design | 44.37 | 58.55 | 44.38 | 56.54 |
| Code | 44.59 | 74.45 | 44.25 | 77.15 |
| Prose | 44.59 | 55.11 | 44.18 | 53.80 |
| Copy | 44.51 | 77.77 | 44.11 | 80.44 |

[Lean](../proofs/GlimmerRows.lean) proves the split scheduling identity for
fixed padding and occupancy, plus the bounds and visibility conditions for
the sliding window. The [log checker](../proofs/glimmer/CheckGlimmer.lean) trusts
data acquisition and checks the paired IDs and integer microsecond durations
in [stock](results/window-stock.jsonl) and [edited](results/window-open.jsonl)
logs. Total decode times were 41.629 → 28.639 s and 41.835 → 28.861 s.
These checks do not establish universal floating-point parity or a latency guarantee.

```bash
lean -DwarningAsError=true proofs/GlimmerRows.lean
lean -DwarningAsError=true --run proofs/glimmer/CheckGlimmer.lean glimmer/results/window-{stock,open}.jsonl
# Build after fetching the target, draft and edit as above. Use an idle GPU.
GLIMMER_DIAGNOSTICS=1 make glimmer-gguf
make check-glimmer
python3 -B glimmer/decode.py --pair --profiles df2 --tokens 256 --repeats 1 --prompts long edit python design code prose copy
python3 -B glimmer/decode.py --pair --profiles df2 --tokens 256 --repeats 1 --prompts long edit python design code prose copy --uncensored
python3 -B glimmer/verify_rows.py glimmer/build/rows --uncensored
python3 -B glimmer/verify_pool.py --uncensored
python3 -B glimmer/verify_pool.py --uncensored --solo
```

The row diagnostic disables prompt checkpoints for both sides to isolate
decode. Its indices are zero-based. It records synthetic token IDs and top
scores before rollback. Keep GLIMMER_TRACE off for user traffic. The wider
experimental matrix override disables few-row MMQ up to width eight. The
diagnostic build also fixes generic Q4_K MMVQ to four warps for widths
five to eight. A normal `make glimmer-gguf` removes both diagnostic patches.

Eight simultaneous 96-token uncensored requests yielded 265.6 aggregate
wall-clock tokens/s target-only and 321.1 with unrestricted DF2. Three
DF2 outputs differed from the corresponding pooled controls. With
`--solo`, the server skipped all proposals during overlap, matched all eight
pooled controls, and resumed drafting on the following isolated request.
That run measured 249.4 versus 268.5 target-only. Three pooled controls
differed from isolated greedy outputs in both trials, so both pool checks
intentionally exit nonzero. The GGUF pool keeps target-only decode.

For a local experiment with the guard enabled, run the following after the
diagnostic build with the GPU free. Omit `--uncensored` for stock. The guard
only starts drafts on isolated greedy requests. It keeps the draft model in
VRAM even during overlap. The stock and edited variants must run sequentially.

```bash
python3 -B glimmer/engine.py serve --slots 8 --kv q4_0 --ctx 1048576 --pair --uncensored
```

A separate uncensored Python run crossed the sliding-window boundary during
generation. All 2,304 greedy IDs matched at 57.31 versus 41.48 tokens/s.
The launcher also matched the saved 256-token Python control and proposed
234 draft tokens. The original million-token retrieval result applies only
to the target-only GGUF configuration.
