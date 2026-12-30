# Inference reliability audit · 30 December 2026

The review covered 50 questions across five engine families. Source review
identified cases for experiments. Only reproduced failures or direct code
paths with a clear contract led to changes.

## Live baseline

The RTX 3090 ran one profile at a time through llama-swap. Every profile
returned OK on a short request, accepted a sampled request, repeated its
greedy output while serving a second request, and stopped the second request
at one completion token. For the stream comparison, the client reconstructed
content and reasoning and compared those fields, finish reason and both token
counts against the JSON response. It also checked UTF-8, usage and completion.

| Family | Live profiles | Streaming before the changes |
| --- | --- | --- |
| Qwen3.8 | Pi, Cyber, Terminal RSI | 3 of 3 matched |
| Qwen4 | Base, Swift, Swift Heretic | 3 of 3 matched |
| Inkling | Mini Unbound, Mini Unbound Pi | Both sent usage on the finish event |
| Glimmer | Muse, Muse Uncensored, Amuse | 3 of 3 matched |
| NemoChonk | Nano, Nano Heretic | 2 of 2 matched |

A match measures transport consistency. Cyber translated part of the multilingual
copy prompt and Amuse spent the 96-token budget on reasoning. Neither case
indicates lost bytes. Sampled outputs were checked for valid responses and
token counts only.

## NemoChonk Nano 95B-A7B

Both profiles serve the same GSQ-RCO IQ2_XXS pack with BF16 KV and a DMTP5
draft model on SM86. Heretic adds an NCX_EDIT projection. Check the target
and draft independently against [the download manifest](nemochonk/model.sh).
Check the edit digest as well as the executable. The runtime size check alone
cannot distinguish two different packs of equal length.

With the patched Strata tree present, `make check-nemochonk` also exercises
[batched draft kernels](nemochonk/test_batch_mtp.cu), [the packed verification
path](nemochonk/test_packed_gdp.cu) and, on the deployed Stage 7 revision, draft fusion.
Without that tree it covers the downloader, slots, gather, hyper-connections,
R4 and the edit projection. For live verification, compare isolated greedy
answers against two groups of three concurrent streams in different orders.
Use unequal lengths so slots retire independently. Follow with a prompt over
2,048 tokens and repeat the first short prompt to check the fallback and return.

The two image and five OCR profiles outside the native chat engines also
returned HTTP 200 from their individual upstream health routes. These checks
cover startup and routing only.

## Findings and regression coverage

- **Generation limits and SSE.** The three native servers now prefer a numeric
  `max_completion_tokens` with fallback to `max_tokens`. Pi can use the final
  available context position. Invalid empty prompts fail before generation.
  Inkling now follows the [streaming API](https://developers.openai.com/api/reference/resources/chat/subresources/completions/streaming-events/)
  by sending requested usage in a separate empty-choice chunk before `[DONE]`.
  The shared UTF-8 decoder handles characters split across tokens and replaces
  incomplete byte sequences at the end of output.
- **Tools.** The native parsers respect disabled tools and single-call mode.
  The Qwen parser waits for a complete function before sending its header
  when the token limit interrupts XML. Inkling handles empty arguments and
  arguments before names. See [Qwen parser cases](qwen4/tests/test_parsers.cpp)
  and [Inkling HTTP cases](inkling/tests/test_http_errors.cpp).
- **GPU selection.** An all-NaN routing row produced expert 256 in a 256-expert
  Qwen4 layer. The [router tests](qwen4/tests/test_router.cu) now cover valid
  distinct expert IDs, deterministic ties and finite normalization even at
  infinity. Pi's argmax sentinel could beat real BF16 logits below −1e38.
  [Sampling replay](qwen/tests/test_sampling_replay.cu) covers those values.
- **Adapters and loading.** Inkling and Glimmer use each projection's rank
  and distinguish [standard and rank-stabilized PEFT scaling](https://huggingface.co/docs/peft/en/package_reference/lora).
  Unsupported variants fail explicitly. Inkling checks tensor extents, copy
  errors, kernel status and complete pair counts. NemoChonk preserves corrupt
  complete downloads separately so retries can start over.
- **Measurement.** [Campaign fixtures](scripts/test_reliability_campaign.py)
  reject truncated streams, invalid usage and false restart passes after a
  pod replacement. Exact greedy comparisons are separate from answer checks.

## How to verify

On the SM86 test GPU run `make all && make check`, then
`make check-glimmer check-nemochonk`. Run `make check-glimmer-http` in an
environment with aiohttp. Run `python3 -B glimmer/turbo/test_lora_compose.py`
and `python3 -B glimmer/turbo/test_bench_amuse.py`. Check each release binary
with `qwen4/strata/check_container_abi.sh` before changing its immutable pin.
After rollout repeat the live comparison with seed 42 and temperature zero,
ending with Swift warm.

## Evidence limits

The review also covered speculative rollback, prefix identity, sliding windows,
quantized layouts, graph reuse, sampling, vision placement, cancellation,
admission, VRAM planning and swap recovery. Synthetic tests exercise selected
boundaries. The live smoke test does not establish maximum-context stability,
full-model speculative versus serial parity, visual quality, fairness under
saturation or sustained throughput. In particular, the Pi server has no
explicit bound on pending requests. Capacity and queue deadlines need a
workload-specific load test. Bare function text inside reasoning is ambiguous
and should not automatically be treated as an executable instruction.
