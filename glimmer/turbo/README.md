# Glimmer turbo for SM86

[December 2026 RTX 3090 measurements, parity checks and reproduction commands](../../PERFORMANCE-3090.md)

The three upstream patches are vendored unchanged from
[NevermindNilas/glimmer-turbo](https://github.com/NevermindNilas/glimmer-turbo/tree/37769c21b5dd7a5bb2115a127153a37ac525bb2d/patches)
at `37769c21b5dd7a5bb2115a127153a37ac525bb2d` for
[llama.cpp](https://github.com/ggml-org/llama.cpp/tree/e922afc6eaafefa3aafe1ef5a806643171b46841)
at `e922afc6eaafefa3aafe1ef5a806643171b46841`.

Run `make glimmer-turbo` from the repository root. The build applies
`glimmer-turbo.patch`, `glimmer-w8-attn.patch`, `glimmer-mask-free-attn.patch`,
then the local `glimmer-turbo-plus.patch`, `glimmer-q4-attn.patch`,
`glimmer-u4-prefill.patch`, `../prefix.patch`, `../writer.patch`,
`glimmer-serving.patch`, `glimmer-lora.patch`, `glimmer-load.patch`,
`glimmer-conc.patch`, `glimmer-muse-parser.patch`,
`glimmer-prefill-fast.patch`, `glimmer-q4-unpack.patch`, and
`glimmer-kv-skip.patch`.
It publishes `glimmer/build/llama-server-turbo` separately from the default build.
Diagnostic kernels are incompatible with turbo. Use
`GLIMMER_TURBO=1 bash glimmer/stage.sh` to stage the verified binary.

* For Muse OpenUncensored only, set `GLIMMER_EDIT` to the OpenUncensored edit file at runtime.
* DFlash-2 trees can use a unified cache when only one slot is processing.
  Verification stays in one microbatch. Set `LLAMA_TREE_CHECK=1` to check
  the committed sequence for duplicate or missing positions.
* Set `GLIMMER_HYBRID_KV=1` at startup to use Q4_0 for global keys and
  values in the split SWA cache. Sliding-window layers retain the requested
  types, for example `-ctk q8_0 -ctv q8_0`. The cache logs both choices.
  Leave the variable unset for upstream precision.

* Pass a fine-tune with `--lora` on the original quantized weights instead of
  merging it. See [Runtime adapters](#runtime-adapters).

## Runtime adapters

`glimmer-lora.patch` adds one F16 adapter (even rank up to 32) to the Q4_U
matmuls. Two small tensor core kernels compute the low-rank delta from the
activations the matmul already quantized, and the matmul adds it before its
activation function, so every fusion still applies. Other adapters, several at
once and rank-1 F32 adapters use the generic nodes, which are slower.

Merging the Fable adapter into the INT4 weights loses it. The rounding error of
the merged file is 14 to 49 times the size of the adapter's own change, and
rounding to the 4-bit grid removes the change entirely. Mean absolute log
probability differences between the fused and the generic path were about 0.01,
against about 0.05 for leaving the adapter out. Three of four greedy digests
were identical.

RTX 3090, 2026-12-25, hybrid 1M KV, three slots, 15 drafts, 32-node trees. Runs
alternated merged, adapter, adapter, merged with seeds 42 to 46 sampled and
seed 0 greedy. Both runs of each profile produced the same digests.

| Muse with Fable | Merged weights | Original weights and `--lora` |
|---|---:|---:|
| Sampled tok/s | 129.2 to 131.3 | 162.3 to 162.4 |
| Greedy tok/s | 46.2 | 52.6 |
| 12,829-token prefill tok/s | 1,365 | 1,525 to 1,536 |
| Decode after it, tok/s | 207 | 291 to 297 |
| GPU memory | 22,498 MiB | 21,666 MiB |

Single runs with seed 42: Amuse went from 124.5 to 160.5 tok/s and Muse
OpenUncensored (`GLIMMER_EDIT` with the adapter) from 129.4 to 152.4. Without
an adapter the original Muse weights reach about 174 tok/s.

### Converting and composing Thinkingless LoRAs

[`lora_compose.py`](lora_compose.py) converts HuggingFace PEFT safetensors LoRAs
(such as [`Ash-Eriga/Muse-Glimmer-1.5-30B-Thinkingless`](https://huggingface.co/Ash-Eriga/Muse-Glimmer-1.5-30B-Thinkingless),
a rank-1 BF16 edit across 10 `o_proj` layers plus `L51.self_attn.gate_proj`) into
even-rank F16 GGUF adapters and algebraically composes multiple adapters into a
single fused-`Q4_U` GGUF (`rank <= 32`, even). When ranks differ across layers
(e.g., `r16` untouched `fable5-clean-lora` layers and `r18` composed layers),
it pads fused projection groups (`blk.51.attn_{q,k,v,gate}`) to a shared rank to
satisfy `u4_same_rank` and writes `adapter.lora.alpha = 0.0` so `llama.cpp`
applies exact scale `1.0` per tensor without rescaling untouched F16 weights.

```bash
python3 -B glimmer/turbo/lora_compose.py \
  /data/development/model-cache/glimmer/thinkingless/thinkingless_lora.safetensors \
  -o /data/development/model-cache/glimmer/thinkingless/thinkingless-r2-f16.gguf \
  --name "Muse Glimmer 1.5 Thinkingless LoRA (r2 F16)"

python3 -B glimmer/turbo/lora_compose.py \
  /data/development/llama-serving/glimmer-cuda/fable5-clean-lora-710dabfa2190.gguf \
  /data/development/model-cache/glimmer/thinkingless/thinkingless_lora.safetensors \
  -o /data/development/model-cache/glimmer/thinkingless/fable5-thinkingless-r18-f16.gguf \
  --name "Muse Glimmer 1.5 Fable 5 Clean + Thinkingless Composed LoRA (r16/r18 F16)"
```

RTX 3090 (300 W), 2026-12-30, `glimmer-cuda-b98407d5d5cf`, `muse-base-ded20b3bb3e9.gguf`
+ `dflash-f60ab6dee108.gguf` (15 drafts, 32-node trees), 1M unified hybrid KV
(`GLIMMER_HYBRID_KV=1`, `GLIMMER_MASK_FREE=1`, `-ctk q8_0 -ctv q8_0 -np 6 -b 1536 -ub 512`).
Speed uses `bench_amuse.py` (`seed 0` greedy 4×64 tok; `seeds 42, 43` sampled 4×384 tok
at `temp=1, top_p=0.95, top_k=64`; `long` 12.8K prompt + 128 tok). Reasoning uses 8
verifiable math/logic/algorithm tasks (`temp=0.6, top_p=0.95, seed=42, max_tokens=6144`):

| Profile | Greedy tok/s | Sampled tok/s | 12.8K prefill → decode | VRAM (MiB) | `high` (8 tasks) | `xhigh` (8 tasks) |
|---|---:|---:|---:|---:|---:|---:|
| `base` | 57.78 | 164.24 | 1,490 → 288.5 | 21,896 | 8/8 · 11,936t (48.3 s) | 8/8 · 14,606t (62.4 s) |
| `thinkingless` (`r2` fused) | 58.99 | 168.84 | 1,513 → 334.2 | 21,912 | 8/8 · 8,431t (**−29.4%**, 30.1 s) | 8/8 · 9,150t (**−37.4%**, 36.4 s) |
| `control` (orth. `r2` fused) | 59.97 | 176.97 | 1,647 → 422.3 | 21,922 | 8/8 · 12,408t (+4.0%, 45.7 s) | 8/8 · 13,642t (−6.6%, 52.4 s) |
| `fable5` (`r16` fused) | 54.21 | 136.80 | 2,014 → 177.6 | 22,140 | 8/8 · 9,783t (41.8 s) | 8/8 · 13,691t (60.0 s) |
| `fable5+thinkingless` (`r16/r18` fused) | 54.66 | 144.76 | 1,999 → 238.0 | 22,140 | 8/8 · 9,460t (−3.3%, 38.4 s) | 8/8 · 9,262t (**−32.3%**, 34.3 s) |
| `fable5` + `thinkingless` (2 `--lora`, unfused) | 42.47 | 110.55 | 1,369 → 168.4 | 22,250 | — | — |

Composing into one fused adapter preserves full `fable5` speed (+28.7% greedy,
+30.9% sampled, +46.0% 12.8K prefill vs passing two `--lora` flags) with zero
extra VRAM (2/4 64-token greedy digests matched the generic 2-LoRA path, matching
the expected quantized-activation LoRA noise floor). On `fable5+thinkingless` at
`high`, 7 of 8 tasks shrank by 13.5%–43.9% (`7,356 → 5,595` tokens, −23.9%),
partially offset by one sampled outlier on `physics_logic` (`2,427 → 3,865` at
`high`, vs `5,404 → 2,189` / −59.5% at `xhigh`).

## Amuse Glummer 30B v1

Select `local/amuse-glummer-30b-v1` in CLIProxy. The text-only route allows
32,768 output tokens within a shared 1,048,576-token window. The target and
DFlash-2 assistant are native Amuse weights repacked with
[`repack_fractional_q4_gguf.py`](repack_fractional_q4_gguf.py). Leave
`GLIMMER_EDIT` unset. Only the separate Muse OpenUncensored route uses it.

On denguinho-server, run `make check` on AX first, then use
`scripts/with-gpu` around the server and benchmark together. Run
`python3 glimmer/turbo/bench_amuse.py --seeds 0 42 43 44 45 46 --long` against
the isolated server on loopback port 18999. Seed zero hashes 64 greedy
token IDs per prompt with drafting disabled. Positive seeds generate
384 tokens per prompt at temperature 1, top-p 0.95, top-k 64 and min-p 0.
The benchmark disables prompt reuse, ignores EOS and divides decode
steps (excluding the first token) by total server decode time across code, editing, JSON and prose.
The previous SSE measurement used time after the first visible delta
and allowed early stops, so compare profiles within the same harness.

Save the baseline JSONL output and pass `--reference baseline.jsonl` to
the candidate run. It fails on a missing or mismatched greedy digest.
Sampled sequences can change when tree growth changes the order of draws.

### RTX 3090, 2026-12-23

Release `84ca641ba519`, target `a2d6632c5459`, assistant `4a2d08822882`.
One active request, three slots, unified 1M KV (global Q4_0, sliding Q8_0),
batch 1536, microbatch 512, 15 draft tokens and a 32-node tree cap.
Both runs used `GLIMMER_HYBRID_KV=1` and `GLIMMER_MASK_FREE=1`.

| SPEC_TREE_GROW | Sampled tok/s, 5 seeds | 12,829-token prefill tok/s | Subsequent decode tok/s |
|---|---:|---:|---:|
| 0.01,0.5,0.8,0.1 | 167.27 | 1,709 | 204.8 |
| 0.01,0.05,0.1,0.1 | 168.26 | 1,704 | 190.2 |

Greedy parity was EXACT across all 256 IDs. The wider tree won three
seeds and lost two. The long case used only seed 42 and 128 output tokens.
Keep the original thresholds given the small aggregate difference and
slower long case.

For prefill-heavy offline work, `-b 2048 -ub 1024` cut the long prompt
from 7.51 to 7.31 seconds (1,755 tok/s). It used 22,890 MiB after the
run versus 21,616 MiB and subsequent decode fell to 185.2 tok/s with
different sampled output. Increasing just the batch to 4096 yielded
1,707 tok/s and used 21,940 MiB. Both alternatives matched the baseline
greedy and seed-42 digests for all four short prompts. These are single
runs. Keep `-b 1536 -ub 512` for the shared service.

### Long-context prefill and disk prompt cache (RTX 3090, 2026-12-26)

`glimmer-prefill-fast.patch` enables mask-free `smallops` attention under
`--kv-unified` for single-sequence batches, adds native `Q4_0` Tensor Core
attention (`smallops_qkv<true>` + `smallops_attn_maskfree<W, true, true>`)
with block-level `kv_pos` skipping, fuses `lora.b` into the `u4_mul_mat`
epilogue (with cuBLAS FP16 `lora.a * x` on prefill), enables `P=2` 8-bit
`ncg=8` prefill activations (`GLIMMER_U4_PREFILL_P2`, default on; decode stays
`P=3`), and hashes `GLIMMER_EDIT` into the `--cache-disk` compatibility key.

RTX 3090 (300 W), Muse 30B + `fable5-clean-lora` + DFlash-2 (15 drafts,
32-node trees), 1M unified hybrid KV (`GLIMMER_HYBRID_KV=1`,
`GLIMMER_MASK_FREE=1`), `-np 6 -b 1536 -ub 512`:

| Workload | Baseline (`22f92cc932f2`) | `glimmer-prefill-fast` | Change |
|---|---:|---:|---:|
| 12,829-token cold prefill | 8.26 s (1,554 tok/s) | 6.37 s (2,014 tok/s) | +29.6% |
| 131,056-token cold prefill | 109.8 s (1,194 tok/s) | 84.5 s (1,552 tok/s) | +29.9% |
| 215,512-token cold prefill | 212.7 s (1,013 tok/s) | 162.6 s (1,325 tok/s) | +30.8% |
| 215,516-token resume (`--cache-disk`) | 213.9 s (cold) | 2.50 s (1.12 s flush) | 85× |
| Greedy decode (`seed 0`, 4 tasks) | 53.0 tok/s | 55.7 tok/s | +5.1% |
| Sampled decode (`seeds 42–46`, 4 tasks) | 141.9 tok/s (seed 42) | 141.8 tok/s (5-seed avg) | Flat |
| 12.8K post-prefill decode | 198.0 tok/s | 201.9 tok/s | +2.0% |

3 of 4 greedy `seed 0` digests (`code`, `edit`, `json`) matched baseline
bit-for-bit, 131K needle retrieval was exact, and `--cache-disk` reload matched
greedy output bit-for-bit.

Paired logit-distribution audit (RTX 3090, baseline `22f92cc932f2` vs fixed
`glimmer-prefill-fast` after replacing `__hfma2(1024+q, d, -1032*d)` with exact
`__hmul2(__hsub2(1024+q, 1032), d)` in `so_unpack_rows_q4` to eliminate FP16
catastrophic cancellation):
- 8 short chat prompts: `8/8` top-1 exact, `KL_mean = 0.00001` (`0.00000` with `P=3`).
- 8 real code/prose prompts (`1K`–`76.6K` tokens): `8/8` top-1 exact, `100%` top-5
  overlap, `KL_mean = 0.00425` (`1K`–`4K`) and `0.01972` (`8K`–`76.6K`); at `76.6K`,
  default `P2+Q8` (`KL = 0.0666`) and `P3+Q16` (`KL = 0.0564`) sit at the baseline's
  own 12-bit vs 16-bit activation noise floor (`BASE_U4_16BIT` `KL = 0.0469`).
- `RAW_NEXT_TOKEN` NLL (`7` in-top-64 targets): `1.2869` (baseline) vs `1.2866` (`P3+Q16`),
  `1.2722` (`P3+Q8`), `1.2518` (`P2+Q8`).
- `tool_choice=auto` (`5` tasks including parallel calls and 16K context): `5/5` exact match.
- `W=8` vs `W=4` and `GLIMMER_MASK_FREE=1` vs `0` are bit-identical (`ΔKL = 0.00000`).

### Q4_0 tile unpack

Each group of eight lanes now writes a fixed 32-value block across eight
adjacent rows. The K and V strides advance four 32-bit words modulo 32,
so the eight 16-byte stores cover each shared-memory bank once. Every
warp handles blocks of the same parity and takes the same alignment
branch. Both query precisions retain the same unpack arithmetic.

After building turbo, set `CUDA_ROOT` to the CUDA 13.2 toolkit and run
`bash glimmer/turbo/test_q4_unpack.sh` from the repository root. The
script accepts the path of a prepared `ggml/src/ggml-cuda` header directory
as its first argument. It applies or reverses only the unpack patch in a
temporary directory. The test compares the partial outputs and softmax
metadata byte for byte on synthetic causal attention before and after
timing. It alternates the two variants for two warm-up pairs and 11
measured pairs of eight launches each.

AX RTX 3080, SM86, mask-free Q4_0 KV. Median microseconds per attention
launch, baseline → grouped. All ten cases matched exactly. The compiler
used 248–255 registers per thread with zero spills.

| Query rows | KV cells | Rows per block | 8-bit Q | 16-bit Q |
|---:|---:|---:|---:|---:|
| 1 | 2048 | 4 | 6.272 → 6.144 | 6.272 → 6.128 |
| 16 | 2048 | 4 | 19.568 → 18.656 | 20.052 → 19.444 |
| 16 | 16384 | 8 | 112.000 → 106.516 | 116.560 → 113.612 |
| 32 | 131072 | 8 | 1508.992 → 1429.248 | 1713.280 → 1663.872 |
| 512 | 16384 | 8 | 1805.412 → 1697.660 | 2160.096 → 2094.760 |

Sample ranges overlapped at one row and at 32 rows with 8-bit Q. The
other seven cases improved even comparing the slowest grouped sample
to the fastest baseline. The timings exclude projections, the final
combine step and the rest of the model.

On the [300 W RTX 3090](../../proofs/baselines/sm86/unpack.txt) with
CUDA 13.2, 512 rows at 16,384 cells took 1631.616 → 1538.560 µs
with 8-bit queries and 1938.928 → 1870.848 µs with 16-bit queries.
All ten cases matched byte for byte.

The [resident server tests](../../proofs/baselines/sm86/glimmer.csv)
used Muse 30B with the Fable 5 clean LoRA, six slots, 1,048,576 tokens
of unified KV (global Q4_0, sliding Q8_0), mask-free attention,
batch 1536 and microbatch 512. Variant 0 is the baseline. The server
used separate graph caches and alternated the order within each pair.
At 17,309 uncached tokens, prefill lost four of four pairs (median
throughput −0.157%). The 48 greedy output IDs matched. On the short
code prompt, sampled DFlash 2 decode (15 drafts, 32 nodes, seed 42)
won five of eight pairs (+0.167%). All 160 IDs matched across runs.
A clean candidate binary reproduced both sequences twice.

The `extend` test appended 4,096 tokens at a time to two independent
32,768-token prefixes, up to 65,536 tokens. Six of eight pairs improved
(median +0.910%), but order mattered. The median was −0.298% with the
baseline first and +1.669% with the candidate first.

The `four` repeat used four independent slots starting at 17,408 tokens.
At each length the server processed the same 4,096 fresh tokens four
times, alternating ABBA and BAAB between rounds. Pair zero warmed the
slots and is excluded from both extension tests. The new mapping won
seven of eight rounds through 50,176 tokens. Median paired throughput
rose **1.208%** (+1.307% with baseline on the outside and +1.208%
with candidate on the outside). Pooled throughput also rose 1.208%.
Each slot processed exactly 4,096 new tokens per measured request.
The single greedy next token matched at every length in both tests.
Turbo builds use this mapping for Q4_0 attention. The measured benefit
is clearest when extending a long cached prompt.

## Skipping empty cache blocks

With mask-free attention, the first position in a completely empty
64-cell block now encodes the next potentially occupied block. The
position stays negative. A partial block still gets a visibility check,
and a jump stops at the current split boundary. This uses the existing
position buffer and leaves the K/V formats unchanged.

The [28 December scorecard](../../PERFORMANCE-2026-12-28.md) compares
against `aefb968`, which already includes the Q4_0 unpack change. On
the 300 W RTX 3090, four independent slots extending cached prompts
rose from **1,514.8 to 1,615.9 prompt tokens/s** pooled, winning all
eight rounds. Each 4,096-token extension saved about 169 ms on average.
Single-slot long prefill changed by −0.23%. The short sampled request
took 5.1 ms longer across eight pairs, then 4.1 ms less across 32
additional pairs. Sampled DFlash 2 decode was flat. The benefit depends
on how many cells belong to other slots.

Run `bash glimmer/turbo/test_q4_unpack.sh --kv-skip` after the turbo
build to compare the actual position encoder, attention values and
softmax metadata against the previous layout.
