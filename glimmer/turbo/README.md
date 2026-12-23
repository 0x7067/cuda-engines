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
`glimmer-u4-prefill.patch`, `../prefix.patch` and `../writer.patch`.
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
