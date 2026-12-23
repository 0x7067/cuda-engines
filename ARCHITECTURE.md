# Inference engine audit and design

Scope covers the three native engines at `ee2f6fc`, with deeper review of Qwen4 generation, cache verification and serving. This is a design and correctness review. It establishes no author intent. Appliance packaging, Strata and full-model throughput are outside the measurements here.

## Findings and changes

| Finding | Consequence | Change |
|---|---|---|
| Three JSON implementations and two nearly identical Qwen parser stacks | Fixes require multiple edits and can diverge | One JSON representation in `common/json.hpp` and one Qwen grammar in `common/qwen_parsers.hpp`. Small namespace adapters preserve existing callers. |
| Stop matching retained the longest stop length minus one byte | A four-byte emoji with stop `STOP` could send one invalid byte followed by three more. Unrelated text was delayed. | Buffer only a suffix that could start a marker. Stop at the first completed match, preferring the longest simultaneous match. |
| Qwen4 flushed residual text into the buffered answer alone and ignored recovered tool arguments in the final streaming delta | Streaming clients could lose text and receive an incomplete call | `ChatResponse` sends ordinary and final events through the same sink. The SSE path no longer retains a second copy of the entire response. |
| The CLI and HTTP server independently counted accepted drafts in three branches each | A verify step could run past the requested generation or reasoning boundary. A full prompt could start a successful stream before capacity was checked. | Validate encoded prompt size, cap completion length and reserve the pending token before drafting. Each frontend consumes accepted drafts in one place. |
| Snapshot testing conflated split prefill rounding with restoration | A restore regression could pass inside the logit tolerance | Compare the same continuation with and without restore byte for byte, then compare split and single prefill separately. |
| Parser test targets omitted parser headers | Incremental checks could execute a stale test | Track the local and shared headers in each test target. |

## Design from first principles

The unit of correctness is one request. The GPU produces a sequence of committed tokens and a pending prediction. The client sees a possibly shorter sequence after stop filtering. A cache entry identifies the actual committed state. These lengths have different owners and can differ even during ordinary greedy decode.

1. **Admission** encodes the complete prompt, including image positions, before acknowledging a stream. It computes the available completion length from the allocated context. Qwen4 rejects a prompt that leaves no room and clips a larger requested generation to fit.
2. **Execution** owns model weights, graph lifetimes, sampling and cache state. Speculation proposes work within the remaining budget. The final prediction is still pending. A reusable checkpoint must contain the same IDs and use the same prefill chunk boundaries as a cold request.
3. **Presentation** consumes decoded UTF-8 and emits reasoning, content and tool events. End of generation drains stop, reasoning and tool buffers in order. A transport decides how to serialize events. Keeping this layer CPU-only makes every split position testable without weights.
4. **Verification** separates exact token sequences, identical state replay, tolerated numeric rounding and performance. A faster benchmark is only comparable at the same precision, context, sampling settings and workload.

Share common data contracts where they actually agree. Keep Inkling's token protocol, Qwen's concurrent scheduler, and Qwen4's GDN, PLE and sparse attention state model-specific. A common virtual model class would still need to expose these different lifetimes. The available evidence does not justify replacing the SM86 kernels or changing pack formats.

## Worker ownership and streaming

The production two-worker patch previously lived in the deployment repository at `optimization/qwen4-parallel/parallel-text.patch`. Its GDN completion counters, second model state and text routing are now part of the engine. Build this revision directly without applying that patch.

Each request leases one model. A text request prefers an idle worker with an exact prompt, then the longest reusable prefix. A resident match wins a tie with the host LRU. Short misses alternate between idle workers. The primary handles images. Each worker has its own CUDA stream, GDN counters and model state. The workers share weights and a tokenizer. Only the primary holds host snapshots. The lease ends when inference completes, before final socket delivery.

A production-weight replay of the same follow-up diverged after restoring 727 tokens of a 749-token prompt. Matching IDs alone did not reproduce the cold prefill computation. The host LRU stores complete prefill chunks (512 tokens in the server), always leaving at least one prompt token to compute logits. It never reuses decode state. A host hit may require more than one chunk of prefill if the snapshot budget limits its length. The cache test evicts the host LRU before asserting a cold comparison.

With text prefix reuse enabled, each worker can retain an exact prompt and the last complete 512-token prefix on the GPU. Completed compressed keys and prompt KV stay in place because generation appends after the prompt. A device copy preserves recurrent state, PLE history and index tails. The exact entry also saves the last hidden state and logits before sampling. An identical token sequence can restore these and the position on the same stream, then sample again with the new parameters. A reset or host restore invalidates the entries. Images bypass this path. Each entry costs about 62 MiB at 30 linear layers regardless of context length.

Swift shares the immutable DFlash 2 weights and mapped selector tables across both streams. Each worker owns its draft scratch, tapped features and rolling BF16 KV. GPU entries and host snapshots include the 10.3 MiB draft ring. The request starts with a fresh acceptance history. Two proposals use one three-row target pass. The verifier commits only the accepted prefix and consumes random numbers only through the first rejection or the bonus token.

The request thread attempts nonblocking sends while generating. It retains at most 256 KiB of unsent bytes beyond the socket buffer, in order. Exceeding that limit cancels generation and closes the connection without a success marker. A stream that finishes generation with buffered bytes has five seconds to drain after releasing its worker. Buffered JSON responses also release the worker before writing.

`make check` exercises partial writes, cancellation and two synthetic WHT4 workers with stalled sockets. A third request must complete before either reader resumes. For a private full-model comparison, run `python3 qwen4/tests/check_serving.py PORT REFERENCE.json --record` on the control and repeat without `--record` on the candidate. The check compares decoded text, finish reasons and token counts. It does not compare token IDs.

## Qwen4 connection admission and timing

The accept loop reserves one permit per connection before starting a client thread. `--max-inflight` defaults to 64 and must be at least 1. All routes share the limit. Excess connections receive HTTP 429 with a JSON error and close immediately. Header and body reads time out after 30 seconds of inactivity. The permit lasts through socket close, while the GPU worker becomes available before the final stream drain.

Each completed chat handler writes one `chat_complete` JSON line to stderr. `waiting` counts requests waiting for a worker at acquisition attempt, including this request if blocked. `queue_ms` measures time blocked for a worker. `ttft_ms` measures time from handler entry after HTTP input through the first non-EOS completion token, including queueing and prefill. It is null when no completion token was generated. These measurements exclude network delivery and leave JSON and SSE responses unchanged.

## Remaining work ranked by impact

1. Measure Qwen4 queue time, first-token latency and rejection rates under sustained load.
2. Qwen4's token-ID response parser is tested separately from the text grammar used by HTTP. Before changing the live protocol, replay real tokenizer fixtures for literal tags, reasoning transitions, bare functions and tool arguments in both transports. Inkling's HTTP handler also lacks the Qwen text-stop option. Its control-token grammar needs separate tests.
3. Real-weight validation should replay the same prompt corpus with greedy, MTP, suffix and DFlash 2, including the last eight positions of context. Compare emitted IDs and the next request after cache restore. Record graph capture time separately from steady-state decode. Synthetic MTP parity alone cannot establish full-model parity or throughput.

## Qualification on 2026-12-11

The RTX 3090 ran Qwen4 Unbound W4A16 with W8 PLE, WHT4 KV, 262,144 configured context, two workers, vision loaded, suffix speculation, MTP disabled, temperature zero and reasoning off. Four prompts produced 512 total completion tokens. The control was `52ee2e605d55` and the candidate was `e2395629192f`. Serial throughput including prefill was 181.34 and 185.24 tok/s respectively. Four concurrent streams delivered 216.39 and 215.67 tok/s respectively. These single runs establish no speedup. All four decoded answers, finish reasons and token counts matched.

On the 727-token orchard prompt the candidate reused 512 tokens in 198 ms versus 620 ms cold. The earlier unaligned candidate reused 704 tokens in 42 ms but failed the subsequent 32-token replay. The aligned build matched verified cold output for that follow-up and a longer 1,024-token checkpoint. The run exercised short prompts with full context allocated. It did not fill the context or establish token-ID parity between suffix and non-speculative generation.
