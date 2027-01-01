# Muse Glimmer 1.5 30B on the RTX 3090

See [Muse on llamAmpere](ampere/README.md) for Stock and Uncensored, and
[Glimmer turbo](turbo/README.md) for the 1M Amuse profile.
The [300K comparison](quality/README.md) measures stock and uncensored
Glimmer against BF16 and tests single-client and concurrent serving.

## 384K serving

Both historical aliases ran the same llama.cpp server on denguinho-server.
`muse-glimmer-1.5-30b-uncensored` additionally loads 104 OpenUncensored
projections. Three slots share 393,216 tokens including generation.
The server uses Flash Attention, Q4_0 keys and values, 2,048-token
batches and 512-token microbatches. The matched Muse DFlash 2 model
proposes up to seven tokens per step for sampled requests.

The [serving patch](prefix.patch) adds a checkpoint 32 tokens before
the end of the prompt. A changed final question can reuse that prefix
when the four-token checkpoint is too late. On stock the 1,712-token
follow-up reused 1,679 tokens instead of 1,195. Time to first streamed
delta fell from 473 ms to 190 ms in this single-request test.

Temperature-zero requests skip proposals. Without that guard all four
128-token greedy stock outputs differed from the target-only controls.
`engine.py bench` sets `GLIMMER_GREEDY_BENCH` only in the benchmark child
to measure unguarded drafting. Keep that variable unset in serving.
Diagnostic CUDA experiments use the older 075e6c75 source in a separate
build tree. The previous [vLLM measurements](vllm/README.md) used
different KV precision, kernels and templates.

### RTX 3090 results, 2026-12-21

Release `glimmer-cuda-98814cf04363` on CUDA 13.2, SM86, one active
client. Rates exclude prompt processing and the first token. Sampled
decode uses temperature 1, top-p 0.95, top-k 64, min-p 0 and seeds 42
and 43. Each profile ran six 512-token coding cases and two 768-token
reasoning cases. Greedy checks compare four 128-token outputs per
profile against a separate target-only process.

| Profile | Coding tok/s | Reasoning tok/s | Greedy tok/s | Greedy matches |
| --- | ---: | ---: | ---: | ---: |
| [Stock](results/gguf-384k/stock.json) | 100.2 | 85.2 | 45.0 | 4/4 |
| [OpenUncensored](results/gguf-384k/edit.json) | 88.1 | 85.1 | 42.9 | 4/4 |

Sampled streaming, automatic tools and strict JSON schema passed on
both aliases. The three slots share one cache. Multi-client throughput
and greedy equivalence under overlapping requests remain unverified.

Both profiles returned all three ledger codes in order. The first
request reused only 145 template tokens. The sampled repeat reused
392,703 of 392,704 tokens. These are different decoding modes, so the
elapsed times reflect both cache reuse and drafting.

| Profile | First retrieval, greedy | Cached repeat, sampled | Sampled decode tok/s | Draft tokens accepted |
| --- | ---: | ---: | ---: | ---: |
| Stock | 540.112 s | 1.539 s | 89.4 | 94/168 |
| OpenUncensored | 539.695 s | 1.325 s | 79.7 | 68/140 |

The boundary requests each processed all 393,215 inputs and produced
one token. With context shifting disabled, llama.cpp flags the stop at
the exact limit as truncated. Neither retrieval response was truncated.

### Release checks

Build and fetch as below. Run `python3 glimmer/edit.py` for the edited
profile. The read-only serving mount contains the verified target
`muse-base-ded20b3bb3e9.gguf`, adapter `fable-lora-88e595b7f7a0.gguf`,
draft `dflash-f60ab6dee108.gguf` and `edit-3dad515a57dd.f32`. The older
`target-ded20b3bb3e9.gguf` is a Fable merge and does not match its name. Keep linked cache files immutable.
`bash glimmer/stage.sh` prints the content-addressed container path.
Check `ldd -r` and `--version` inside the serving image before loading
one profile at a time with the GitOps command. Verify the alias and
`meta.n_ctx` via `/v1/models` on port 5902.

```sh
python3 glimmer/check_live.py http://127.0.0.1:5902 "$MODEL" --require-draft --require-cache
python3 glimmer/bench_gguf.py
python3 glimmer/check_context.py http://127.0.0.1:5902 --require-draft --check-limit
```

The coding sweep uses the same prompts and seeds as the earlier vLLM
tests. Run `bench_gguf.py --control` separately without a draft model or
speculation flags. Compare the four seed-zero hashes by task. The context
test searches for three codes near the start, middle and end of 392,704
tokens. It repeats the request with sampling and then reuses the ledger
to check 393,215 input tokens plus one output. A single ledger does not
measure general long-context accuracy.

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

This text server builds [llama.cpp at 7eac9b58](https://github.com/ggml-org/llama.cpp/tree/7eac9b583139229f67dffd2c5d50f007d6ced695) for SM86 with static CUDA libraries, CUDA graphs, Flash Attention and up to eight shared slots. It uses [Meta’s matched QAT INT4 GGUFs](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/916bf4e6737f6e99751310a7d4c569f21da516aa). No vision projector is downloaded.

From the repository root, use Linux x86-64 with Git, CMake, a C++ compiler, CUDA 13.2, curl, dpkg-deb, aria2c and Python 3. Set `CUDA_ROOT` to override the toolkit path from qwen/Makefile. Allow 18 GB on the model volume.

```bash
make glimmer-gguf check-glimmer
python3 glimmer/fetch.py
make all && make check
scripts/with-gpu python3 glimmer/engine.py serve --ctx 393216 --kv q4_0 --slots 3 --draft 7
```

Use `http://127.0.0.1:18986/v1/chat/completions` with model `glimmer`. Stop the process before starting another profile. `scripts/with-gpu` restores the previous service when it exits. The binary is `glimmer/build/llama-server`. The Python launcher only sets flags and checks free memory.

See [four simultaneous sessions](FOUR.md) for experimental CUDA verifiers, adaptive drafting, shared-context tests and the two different greedy references.

The [Strata comparison](STRATA.md) covers packed INT4 on the same card, including independent CUDA streams and a longer-context trial. The two targets differed in 13 of 14 token streams. Both answered all 20 short questions correctly on each profile. The [matched-prefix comparison](STRATA.md#what-the-token-differences-mean) separates numeric drift from speculative parity and final-answer quality.

## Comparing profiles

```bash
python3 glimmer/engine.py bench --tokens 96 --repeats 2 --sweep 7 15 > glimmer/build/stock.jsonl
python3 glimmer/engine.py bench --chat --tokens 192 --repeats 1 --sweep 7 11 15 > glimmer/build/chat.jsonl
```

Each invocation loads the target alone first, then starts each DFlash-2 configuration sequentially. After warmup it defaults to three 128-token greedy completions per raw prompt with prompt reuse disabled and EOS ignored. JSON lines include token IDs, server timings, median decode rate and the first zero-based mismatch. The command fails on divergence or absent draft work. Compare within each invocation. Changing kernel selection can change the baseline itself.

## Historical RTX 3090 measurements at 075e6c75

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

This earlier GGUF deployment used target-only serving for both profiles. On denguinho-server's RTX 3090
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
