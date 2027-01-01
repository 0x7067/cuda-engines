# cuda-engines

[30 December inference reliability audit](INFERENCE-AUDIT-2026-12-30.md) · [28 December RTX 3090 scorecard and paired measurements](PERFORMANCE-2026-12-28.md) · [23 December audit](PERFORMANCE-3090.md)

Custom **SM86 (NVIDIA RTX 3090, 24 GiB)** C++20 / CUDA inference engines for local self-hosted models. Each core engine compiles to a single statically-linked binary (`-cudart static`) with zero Python or PyTorch runtime dependencies and an OpenAI-compatible HTTP/SSE server.

[NemoChonk Nano 95B-A7B](nemochonk/README.md) runs on this 3090 with
a **262,144-token** default context on GSQ-RCO IQ2_XXS. The patched
Strata NCX engine with DMTP5 time-slices **three active text sessions**
on one model. Three simultaneous greedy HTTP code streams matched their
isolated outputs at **208.17 tok/s combined**, including reasoning tokens.
Native single-request decode with BF16 KV measured **207.21 tok/s** greedy
and **189.56 tok/s** sampled. Three mixed native requests delivered
**174.83 tok/s** combined. A 260,259-token retrieval completed in 87.18 s
while two code streams finished in 14.43 s and 14.33 s from retrieval start.
A [separate 32K contention test](nemochonk/README.md#30-december-ncx-measurements)
reduced median expert reload time at the first yield from 247 to 153 ms
by sizing prefill scratch for the scheduled round.
[Stage 5 verification](nemochonk/README.md#stage-5-verification-on-the-rtx-3090)
then raised single-request DMTP5 throughput from 223.20 to **234.07 tok/s**
greedy and 206.59 to **218.94 tok/s** sampled in a matched comparison.
In a [separate Stage 6 comparison](nemochonk/README.md#stage-6-gdp-verification-on-the-rtx-3090),
sharing GDP verifier work raised greedy throughput from 238.54 to
**242.47 tok/s** and sampled throughput from 215.63 to **217.20 tok/s**.
All 160 generations matched serial decoding.
[Stage 7](nemochonk/README.md#stage-7-dmtp5-on-the-rtx-3090) cut sampled
draft waits by **13.4%**. Throughput was effectively flat at 216.75 versus
217.24 tok/s across 12,288 tokens per path.

For short requests, [opt-in continuous batching](nemochonk/THREE-SESSIONS.md)
with the SM86 `cp.async` INT8/BF16 Tensor Core trunk, unified 40-layer CUDA
graph, and batched DMTP5 reached **334.52 tok/s aggregate** (**368.77 tok/s**
all three streaming) at `width=3`, **328.28 tok/s** (**369.11** live) at
`width=2`, and **293.99 tok/s** (**321.04** live) at `width=1` on three mixed
native streams (balanced ABBA/BAAB vs time-slicing: +79.0% at `width=3`,
+81.4% at `width=2`, +62.3% at `width=1`), and **377.31 tok/s** across three
concurrent HTTP code streams (`NCX_PACKED=3`, **369.39 tok/s** at `NCX_PACKED=2`)
with prefix caching off. This path is limited
to 2,048 tokens per client including the requested output. All three widths
matched [every FP32 logit](nemochonk/THREE-SESSIONS.md#lean-proof-and-full-logit-check)
at all 768 tested output positions per width (603,979,776 exact comparisons).
The standalone GGUF build adds CUDA expert staging and
specialized hyperconnection kernels for Unsloth, GSQ and AtomicChat.
Both builds are opt-in.

In the [28 December comparison](PERFORMANCE-2026-12-28.md), mean time
for a prompt and 64 greedy output tokens fell **6.68% on Inkling**,
**4.09% on Swift** and **2.47% on Pi**. Each engine reproduced its
serial output. Glimmer Turbo saved **169 ms** per 4,096-token extension
with four cached slots. Single-slot results were flat.
In a separate [Swift model load test](qwen4/PERFORMANCE-3090.md#swift-weight-loading-on-28-december),
the same 3090 loaded the weights in **13.76 s**, down from **32.16 s**.

The [Muse Glimmer profiles](glimmer/ampere/README.md) share one 5.0 bpw ATX base. Stock runs without adapters and Uncensored adds the AtomicChat LoRA. Each has a 307,200-token pool and four slots. [Amuse Glummer](glimmer/turbo/README.md) uses Turbo with 1,048,576 tokens across six slots.

The [Muse Glimmer 300K trials](glimmer/quality/README.md) compare stock and AtomicChat-edited models with BF16 on the RTX 3090. They cover quantization, DFlash, context retrieval and concurrent requests.

[Historical Muse DFlash-2 coding benchmarks](glimmer/vllm/README.md#dflash-2-coding-sweep-2026-12-21) cover both vLLM profiles with drafting off and lengths 7, 11 and 15. The [adaptive FP8 trial at 512K](glimmer/vllm/README.md#sm86-adaptive-fp8-trial-at-512k) ran on SM86. No speculative setting passed all greedy parity checks.

See also [Muse Glimmer 1.5 30B](glimmer/README.md) on SM86, including [earlier vLLM results](glimmer/vllm/README.md), the OpenUncensored projection, [two-token DFlash trials](glimmer/README.md#two-token-dflash-on-sm86), [decode comparisons](glimmer/README.md#decode-profile-comparisons), [four-session verification](glimmer/FOUR.md), the [Strata single-GPU benchmark](glimmer/STRATA.md) and [Strata-only eight-stream serving](glimmer/strata/README.md) built with `make glimmer`. The [exclusive 1M layout](glimmer/strata/README.md#million-token-retrieval) recovered all three codes on OpenUncensored. A subsequent [global attention microbenchmark](glimmer/strata/README.md#wide-prefill-attention) measured 1.32× at 1M positions with 520 MiB less scratch. [Prefix reuse](glimmer/strata/README.md#prefix-reuse-and-edited-projections) reduced a changed 65,665-token request from 54.25 s to 2.75 s with all 104 output IDs unchanged. The [seven-prompt decode comparison](glimmer/strata/README.md#resident-decode-comparison) measured 197.4 tok/s stock (+4.5%) and 175.8 tok/s OpenUncensored (+2.7%) with exact serial parity.

All three encoders share [tiled BF16 vision projections](common/vision_linear.cuh). The optimized encoders matched their previous embeddings byte for byte on 256×256, 640×640 and 1080×1920 gradient inputs. [Inkling](inkling/README.md) uses fused vision attention and parallel short convolutions during prefill.

All three HTTP servers answer `GET /` and `GET /health` with HTTP 200 and `{"status":"ok"}` for llama-swap startup. Run `python3 common/check_preload.py PORT` on the native server's loopback interface to check both routes and the 404 fallback.

The [Inkling AttnRes tuning run](inkling/README.md#screening-attnres-changes)
cut the 3090 single-row kernel schedule by 19% with exact outputs. Serial
decode improved 1.15–1.56%. In 32 paired rounds on one resident model, grouped AttnRes
improved greedy DSpark throughput by a median 0.41%. Inkling now uses it
for all two- through five-source projections at the model’s hidden width.

In an earlier test on the same 300 W RTX 3090, paired greedy decode improved by a median
**0.277%** for [Qwen4 Swift with DFlash 2](qwen4/PERFORMANCE-3090.md#small-batch-hyper-connection-normalization)
and **0.092%** for [Qwen3.8 Pi with MTP-5](qwen/README.md#gdn-preparation-during-verification).
Both comparisons kept the model resident and reproduced serial token
IDs. In [Glimmer turbo](glimmer/turbo/README.md#q4_0-tile-unpack),
prefill throughput rose **1.208%** for 4,096-token extensions of long
cached prompts and fell **0.157%** on a 17,309-token uncached prompt.

## Which speedups preserve the result?

The [optimization inventory](proofs/HISTORY.md) links the changes to
[Lean contracts, implementation tests and remaining gaps](proofs/COVERAGE.md).
Use a fixed checkpoint, tokenizer, prompt and cache precision to test a
kernel change. Compare the packed weights to the original checkpoint in a
separate run. Those comparisons can give different answers.

The [new matched builds](proofs/baselines/SPEEDUPS.md) keep the generation
policy fixed across revisions. On the 300 W RTX 3090, greedy Inkling
serial decode rose from **88.90 to 101.61 tokens/s**, Unbound v1.4 serial
from **221.86 to 231.80** and Pi MTP-4 from **101.81 to 106.84**.
With DFlash enabled on both builds, Pi rose from 134.28 to 143.59 and
Terminal from 148.83 to 159.74 tokens/s. Each improved in both run
orders with identical generated IDs. Pi and Terminal serial timings
overlapped. The report includes every timing, the checkpoint
disagreements and [individual kernel results](proofs/baselines/KERNEL_SPEEDUPS.md).
Lean checks the transformation contracts and arithmetic on those readings.
The GPU comparisons check the compiled implementations on the stated inputs.

Of [81 historical comparisons](proofs/baselines/HISTORY-RESULTS.md),
58 kept stable, identical top choices and matching decode score digests at
the same KV precision. Fourteen were faster across all 25 original timing
pairs. [Repeating those 14 in both orders](proofs/baselines/REPEATS.md)
left **four** faster across all 100 ratios, including **two** with a
strict gain above 1%. Each result covers the path and prompts exercised
by the test. In a [separate Terminal control](proofs/baselines/TARGET.md),
cached RMSNorm and paired projections together raised greedy target decode
from 44.58 to 47.48 tokens/s at context 4,096 with BF16 KV.

On the 300 W RTX 3090, Qwen3.8 reproduced all serial greedy IDs on four
prompts per pack with BF16 KV and context 4,096. Each sweep used its own
serial baseline. The gains below use median decode times.

| Qwen3.8 pack | [MTP-4 recheck](proofs/baselines/PERFORMANCE.md) | [DFlash 2](proofs/baselines/DRAFT.md) | Serial → DFlash tokens/s | DFlash lower bound over all 16 ratios |
|---|---:|---:|---:|---:|
| Pi | 2.083× | 2.749× | 49.43 → 135.85 | >2.717× |
| Terminal | 2.468× | 3.064× | 49.04 → 150.24 | >3.040× |
| Cyber v3 | 2.468× | 3.023× | 49.22 → 148.80 | >2.992× |

The lower bounds cover the recorded runs in both process orders.
Qwen4 Unbound MTP slowed down on the three-prompt aggregate.
In a separate [Unbound v1.4 K8V5 suffix test](proofs/baselines/UNBOUND-SUFFIX.md),
serial decode reached 223.73 tokens/s and suffix lookup reached 219.82.
All greedy IDs, sampled IDs and final RNG states matched their controls.
See [timings and reproduction steps](proofs/baselines/README.md).

The [generation comparisons](proofs/baselines/GREEDY.md) give the
first disagreement with a checkpoint on those exact histories. In the
Qwen3.8 run the CPU controls agreed on **733 of 768** next-token choices.
Every prompt had at least one difference. Pi's original merged BF16 file
was unavailable, so its control reconstructs the merge from the pinned
base and adapter. The [Qwen4 and Inkling
results](proofs/baselines/CONTINUATIONS.md) use the same method.

Qwen4 now uses serial arithmetic in [worker batches](proofs/baselines/WORKERS.md),
copies the logical prefix when restoring paged KV, and keeps MTP scratch
separate from target state. Use default verification for exact greedy
tests. The optional [fast verifier](proofs/baselines/FAST-VERIFY.md)
changed four of six Swift continuations.

There is a strict counterexample to full equivalence with the original
weights. On Swift trace row 52 the BF16 checkpoint picks **1698** and the
mixed W4/W8 weights pick **6851**, even with both runs using the same
Transformers CPU code. Lean checks all 248,320 scores in each captured
row. See [text comparisons](proofs/baselines/COMPARISONS.md) and
[vision results](proofs/baselines/VISION.md). These measurements do not
establish task accuracy.

For another change, [record both run orders](proofs/baselines/README.md#checking-a-new-change)
and run `make check-pair`. It rechecks the inputs and score bytes, then
compares ten times per build against a stated threshold. By default the
two builds must reproduce every score byte. For recognized packs it also
reports agreement with the checkpoint. Set `SOURCE_PARITY=top1` to require
every forced decode choice to match that checkpoint. Use a new
`PROOF_OUT=/tmp/Change.lean` to keep the kernel-checked numbers and IDs.
Recheck just those statements with
`make check-certificate CERTIFICATE=/tmp/Change.lean`.
Run `make check-evidence` for the offline
proofs, recorded measurements and regression tests. Run `make check-portable`
with the numerical fixtures to check original score rows and strict
counterexamples as well.

## Summary of Verified RTX 3090 Results

All measurements below are from an NVIDIA RTX 3090 (24 GiB, 300 W power limit, CUDA 13.2).

| Engine | Target Model(s) | Precision & KV Cache | Max All-GPU Context | Prefill (Peak) | Decode (`T=1` / Spec) | Cold Load | Live VRAM |
|---|---|---|---:|---:|---:|---:|---:|
| [`qwen4-cuda`](qwen4/) | **Qwen4-35B-A3B** | W4A16/W8A16 + WHT-KV4 / INT8 / BF16 | **256K** (`262,144`) | **1,399 tok/s** (`pp=1024`) | **217.5 tok/s** (`ctx=128`, no spec)<br>**235–292 tok/s** (native DFlash 2) | **6.7–9.6 s** | **19.9 GiB** (`20,422 MiB`) |
| [`qwen-cuda`](qwen/) | **Qwen3.8-27B** (`pi`, `cyber` v2) | W4A16/W8A16 Marlin + WHT-KV4 / INT8 | **256K** (WHT-KV4)<br>**172K** (INT8) | **1,236 tok/s** (`pp=512`) | **101–160 tok/s** (MTP-5 + suffix)<br>**167–174 tok/s** (with image) | **2.7–6.3 s** | **19.6 GiB** (`172K` INT8) |
| [`inkling-cuda`](inkling/) | **Inkling-2-Mini-Unbound** v3 | NVFP4/MXFP8 MoE + WHT-KV4 + BF16 SWA | **512K** (`524,288`) | **1,458 tok/s** (`pp=512`) | **88.0 tok/s** (target `T=1`, `11.36 ms`)<br>DSpark 7-spec (`4.13 ms` draft) | — | **21.7 GiB** (`512K` full) |

---

## Detailed Results

### 1. `qwen4-cuda` (`qwen4/`) — Qwen4-35B-A3B

Custom engine for Qwen4-35B-A3B (40-layer hybrid GDN + QSA sparse attention, 256-expert MoE + shared expert, Hyper-Connections, host-mapped PLE embeddings, native BF16 vision, multi-slot host-RAM LRU prefix cache, and optional MTP / native DFlash 2 speculative decoding).

For [Swift](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B) or [Swift Heretic](https://huggingface.co/OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic), select [one overlay at startup](qwen4/PERFORMANCE-3090.md#selecting-swift-or-swift-heretic) on the 24 GiB RTX 3090. [The launcher](qwen4/swift.sh) serves two 262,144-token workers with W4 routed experts, W8 attention and shared projections, W8 PLE, INT8 keys and 5-bit values. It uses the checkpoint's tokenizer, `xhigh` reasoning, deterministic radix selection and prefix reuse. Both workers share one target and [one DFlash 2 drafter](qwen4/PERFORMANCE-3090.md#swift-dflash-2). The drafter proposes five tokens and its confidence decides how many are verified, which together with faster drafter kernels gained 13% over the previous release with identical text. Drafting pauses when it stops paying off. The primary worker accepts inline images and streams the shared Qwen4 BF16 encoder from host RAM.

Swift keeps the trained eight routed experts. The [routing study](qwen4/experiments/swift-routing/README.md) compares eight and sixteen on 120 questions and 24 Python programming tasks. See the [live serving measurements](qwen4/PERFORMANCE-3090.md#swift-through-llama-swap) for concurrent latency, throughput and prefix reuse.

Both Swift profiles passed [full-model greedy parity checks](qwen4/PERFORMANCE-3090.md#swift-pair-verification-on-2026-12-19) against their respective serial baselines.

The [weight and cache comparison](qwen4/experiments/swift-gptq/README.md#weight-and-kv-sweep-on-2026-12-12) covers one coding trace and a four-prompt KV panel. [Earlier W8 decode measurements](qwen4/PERFORMANCE-3090.md#swift-w8-decode-fusion) used shorter windows and INT8 KV. The [optional Python expression helper](qwen4/swift_trace.py) improved exact matches from 35/48 to 43/48 on one list-processing template.

For current Unbound serving results and the cold versus repeated prompt benchmark, see [RTX 3090 measurements](qwen4/PERFORMANCE-3090.md). With `--reuse-prefix --mtp 0`, this build keeps both an exact retry and a whole-chunk prefix on each GPU worker (about 124 MiB per worker for long prompts, plus 21 MiB with DFlash 2). The primary also keeps complete 512-token checkpoints in the host LRU. Sampling runs anew for each request. Before the expert routing fix, alternating two 401-token prompts with 32-token answers fell from 439.4 to 144.5 ms per request. Fresh greedy decode reached 216.3 tok/s at 128 tokens.

#### Historical Optimization Campaign Progression (`qwen4-35b-a3b-w4.qbin`, `--mtp 0`, greedy)

| Benchmark | Original | Pre-campaign (`743931d`) | Round 1 (`260bb9b`) | Round 2 (`14da20b`) | Latest (`2093b92`, WHT-KV4) | Total Speedup |
|---|---:|---:|---:|---:|---:|---:|
| Prefill `pp=128` | — | 420.3 tok/s | 1,121.2 tok/s | **1,167.3 tok/s** | — | **2.78×** |
| Prefill `pp=1024` | — | 415.7 tok/s | 1,236.0 tok/s | **1,399.4 tok/s** | — | **3.37×** |
| Prefill `pp=4096` | 384.9 tok/s | 393.4 tok/s | 1,134.3 tok/s | **1,274.4 tok/s** | — | **3.31×** |
| Decode `ctx=128` | 91.3 tok/s | 133.5 tok/s | 178.8 tok/s | 199.6 tok/s | **217.5 tok/s** (`4.60 ms/tok`, `219.0` chat) | **2.38×** |
| Decode `ctx=4096` | 40.4 tok/s | 103.1 tok/s | 161.3 tok/s | 180.1 tok/s | **191.3 tok/s** (`5.23 ms/tok`) | **4.74×** |
| Cold `.qbin` load (`27.8 GiB`) | ~18–22 s | ~18–22 s | ~18–22 s | ~18–22 s | **6.7–9.6 s** (`11.89 s` full swap) | **~2.6×** |

Key wins in `2093b92` & `00a5cb8`:
- **Cooperative-grid Hyper-Connection fusion** (`hc_full_m1_coop`, `-160` launches/tok) + fused GDN/QSA/router decode kernels.
- **Shared-memory GDN recurrence** (`gated_deltanet_recurrent_m1_norm_fast_kernel`): **2.19×** faster in isolation (`15.2 → 6.9 µs`).
- **Dedicated sampled CUDA Graph** with device-resident sampling params: live `llama-swap` sampled decode hits **`184.8–189.9 tok/s`** (`seed`-deterministic) vs **`196.5 tok/s`** greedy.
- **Historical unaligned host-RAM LRU prefix cache** (16 slots / 2048 MiB, 0 extra VRAM): shared ~1.1K system prompt drops from `1.006 s` to **`0.111 s`** (**9× faster**, `1104/1123` cached); interleaved multi-tab restore takes **`0.128 s`** (`1131/1151` cached).
- **Synthetic correctness** on RTX 3090, CUDA 13.2, context 256, four layers and greedy decode. MTP-3 matched all 12 baseline tokens and snapshot restore reproduced identical continuation logits in every KV mode. Maximum absolute logit differences against single-shot prefill were 0.01367 / 0.01562 / 0.03711 for token-by-token input and 0.01172 / 0.01355 / 0.03516 for split input (BF16 / INT8 / WHT4 respectively). Both comparisons use a 0.05 tolerance.

#### Native SM86 DFlash 2 Speculative Decoding (`qwen4-cuda`, W4A16)

Native 5-layer BF16 DFlash 2 drafter (`qwen4/src/dflash2.cu`) with CUDA-graphed draft + templated multi-token verification (`ba634eb`):

| Workload (`qwen4-cuda`, W4A16) | `mtp=0` Baseline | DFlash 2 (`draft=4`) | DFlash 2 (`draft=7`) | Parity |
|---|---:|---:|---:|---|
| Code (`128 tok`) | 195.2 tok/s | **235.0 tok/s** (`4.41 tok/step`) | 233.0 tok/s (`6.10 tok/step`) | **EXACT** |
| Math (`128 tok`) | 195.0 tok/s | **207.4 tok/s** (`3.88 tok/step`) | 197.1 tok/s (`5.12 tok/step`) | **EXACT** |
| Counting (`256 tok`, 262K WHT4 + vision) | ~195 tok/s | — | **292.0 tok/s** (`8.00 tok/step`) | **EXACT** |
| Chat / prose (`95 tok`) | **195.9 tok/s** | 122.0 tok/s (auto-bypassed in HTTP) | 89.0 tok/s | **EXACT** |

> The original W4A16 profile kept DFlash 2 off because verification cost outweighed acceptance on general and sampled prose. The Swift measurements above use a different verifier and draft depth.

#### Reference Experiment: Strata + DFlash 2 (IQ3_XXS, `qwen4/strata/`)

A separate lower-precision experiment using patched Strata + Unsloth `UD-IQ3_XXS` + DFlash 2 (`--spec 6`, INT8 KV) is documented in [qwen4/PERFORMANCE-3090.md](qwen4/PERFORMANCE-3090.md) and [qwen4/strata/README.md](qwen4/strata/README.md) (not an equal-quality comparison to W4A16):

| Workload (Strata `UD-IQ3_XXS` + DFlash 2) | Decode tok/s | Notes |
|---|---:|---|
| Validated visible counting (`800 tok`, 3 runs) | **446.7 / 462.3 / 461.7** | median **461.7 tok/s**; live API **449–460 tok/s** |
| Python sorted-list merge (`125 tok`) | **380.1** | syntax-checked, exact vs no-draft |
| Prose after `588` / `6,766` / `31,547` prompt tokens | **195.3 / 181.8 / 155.2** | `512` output tokens |

---

### 2. `qwen-cuda` (`qwen/`) — Qwen3.8-27B (Pi, Terminal RSI and Cyber)

The prefill numbers for Cyber v2 below and in the summary are historical.
The December checkpoint and equivalence controls use Cyber v3. Both packs
use file format v2.

Native W4A16 DFlash 2 now supports `terminal-rsi-27b`: on the RTX 3090 with `--ctx 262144 --kv-cache wht4`, the sampled nginx CLI benchmark reaches **131.4 tok/s median** versus **117.1 tok/s** for MTP-5 (five alternating runs, suffix enabled). Greedy 128-token IDs match exactly. See [DFlash 2 implementation, validation, and measurements](qwen/DFLASH2.md).

64-layer hybrid Gated DeltaNet (`48`) + gated GQA (`16`) engine with W4A16/W8A16 Marlin GEMMs, 1-layer MTP (`--mtp 0..7`) + verified suffix proposals (`--spec-suffix`), paged INT8 (`172K`) / WHT-KV4 (`256K`) KV cache, host-RAM KV spill, and native BF16 vision with interleaved M-RoPE. See [qwen/README.md](qwen/README.md) for full details.

| Workload (`qwen-cuda`) | Result | Notes |
|---|---:|---|
| Prefill `pp=128 / 512 / 1024 / 2048` (`qwen3.8-pi`, INT8 KV) | **1,070 / 1,232 / 1,231 / 1,207 tok/s** | `qwen3.8-27b-cyber` v2: `1,041 / 1,236 / 1,233 / 1,208 tok/s` |
| `--verify-golden` (`python_fib`, `ctx=172K` INT8 / `32K` BF16) | **170.2 / 170.9 tok/s** | 3/3 PASS (`draft=35/36`) |
| Sampled decode (`mtp=5 --spec-suffix`, `temp=0.8`) | **159.5 / 115.6 / 101.4 tok/s** | high-overlap edits / fresh C++20 / technical prose |
| `16K` text-only WHT-KV4 (cold / cached, post-`140ea96`) | **117.8 / 123.5 tok/s** (`0.30 s` TTFT) | **3.0×** speedup after eliminating constant-cache LUT serialization |
| With-image multimodal WHT-KV4 + MTP-5 (cold / cached) | **167.3 / 173.7 tok/s** (`0.21 s` TTFT) | **3.9–4.1×** speedup; vision cosine sim `>= 0.9976` vs PyTorch |
| Long-context `23,627`-token prompt + Host-KV spill | **840.4 tok/s** (`28.12 s` TTFT) | `159.8 ms` prefix hit; host-RAM spill restore `98–106 ms` (INT8) |
| Peak Marlin kernel throughput (`test_gemm`) | **78.96 TFLOP/s** (W4), **63.76 TFLOP/s** (W8) | `0` register spills; chunkwise GDN **7.4–7.6×** faster than recurrent |

---

### 3. `inkling-cuda` (`inkling/`) — Inkling-2-Mini-Unbound v3

24 physical layers / 48 looped visits, 128-expert NVFP4/MXFP8 MoE, Block Attention Residuals, relative-bias GQA-3 attention, DSpark 3-layer dense + folded Markov RNN speculative decoding, load-time LoRA merge (`--lora`), and native BF16 vision. See [inkling/README.md](inkling/README.md) for full details.

| Metric (`inkling-cuda`, RTX 3090) | Old (FP8 KV) | Current (WHT-KV4 + BF16 SWA + FP8 draft) | Delta |
|---|---:|---:|---|
| Max live all-GPU context | `262,144` (256K) | **`524,288` (512K)** | **2.0×** |
| Global KV footprint | `5.00 GiB` @ 256K (`20.0 KiB/tok`) | **`5.13 GiB` @ 512K (`10.25 KiB/tok`)** | **~1.95× denser** |
| Target `T=1` decode | `17.50 ms` (`57.1 tok/s`) | **`11.36 ms` (`88.0 tok/s`)** | **+54% faster** |
| Target `T=8` verify | `28.56 ms` | **`28.34 ms`** | parity |
| DSpark `draft_propose` (7 spec) | `4.17 ms` | **`4.13 ms`** | parity |
| Prefill `T=512` | `348.1 ms` | **`351.2 ms`** (`~1,458 tok/s`) | parity |
| 16K WHT-KV4 attention kernel (`test_kernels`) | — | **`0.428 ms/layer`** | register-shuffle `common/wht4.cuh` |
| Host-RAM LRU restore (`64 MiB` pinned ring) | — | **`448/448` cached tokens** | exact recall |

---

## Shared Primitives (`common/`)

- [`common/wht4.cuh`](common/wht4.cuh) — Single source of truth for the Rademacher-signed Walsh-Hadamard 4-bit Lloyd-Max KV codec (128-dim and 256-dim). Uses warp-register `__shfl_sync` lookups (`wht4_load_lut_reg` + `wht4_dequant_nibble`) instead of `__constant__` indexing to avoid up to 16× constant-cache broadcast serialization. Enforced across all engines by `make check-static`.

- [Shared JSON](common/json.hpp) serves all three engines. [Qwen parsers](common/qwen_parsers.hpp) handle stop sequences, reasoning and XML tool calls. See the [architecture audit](ARCHITECTURE.md) for the request lifecycle, verification boundaries and remaining work.

Qwen4 supports `--serve --mtp 0 --parallel-text` for two concurrent text requests with shared weights and independent full-context state. Images use the primary worker. Each worker can replay its own exact prompt or a complete 512-token boundary, including its DFlash state when enabled. The primary also has a host cache. Slow SSE readers can buffer 256 KiB beyond the socket buffer before cancellation.

Qwen4 checks the encoded prompt before opening an SSE stream. A prompt that fills or exceeds the context receives HTTP 400. A larger completion request is clipped to the remaining space.

## Build & Verification

```bash
make all       # build all three engines (qwen-cuda, qwen4-cuda, inkling-cuda)
make qwen      # build qwen/build/qwen-cuda
make qwen4     # build qwen4/build/qwen4-cuda
make inkling   # build inkling/build/inkling-cuda
make tests     # build all test binaries
make check     # run static checks + core CPU/GPU tests + qwen4 --self-test
make check-proofs    # Lean 4.19.0 proofs, axiom audit and recorded timing bounds
make check-evidence  # also check the measurements, Python tests and production Marlin layout
```

### Qwen4 Quick Checks

Compare greedy parity and decode rates with and without MTP on an idle GPU:

```bash
bash qwen4/tests/compare_mtp.sh /path/to/model.qbin /path/to/tokenizer-compat/tokenizer.json
```

Verify prefix reuse on a private `--serve --mtp 0 --reuse-prefix` instance. The test evicts the host snapshot pool. Pass the configured slot count after the port if it differs from 16.

```bash
python3 qwen4/tests/check_live_prefix.py PORT
```

> Leave `--reuse-prefix` / prefix caching off on untrusted multi-tenant servers, as cache-hit timing reveals whether a prefix was previously processed.

### Checking DFlash optimizations

Run `make check-proofs` with elan or pass `LEAN=/absolute/path/to/lean`
for Lean 4.19.0. The [proofs](proofs/Qwen4DraftKey.lean) use the Lean
standard library. Keep the reference and candidate definitions in sync
with the CUDA functions when changing the packed key. Run `make all &&
make check` for the exhaustive device comparison and CPU top-16 checks,
then `./qwen4/build/test_kernels --bench-keys` for the
[RTX 3090 comparison](qwen4/PERFORMANCE-3090.md#integer-dflash-keys).
