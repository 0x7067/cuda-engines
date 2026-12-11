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
2. **Execution** owns model weights, graph lifetimes, sampling and cache state. Speculation proposes work within the remaining budget. The final prediction is still pending. Only consumed IDs can identify a reusable prefix. Discard reuse when a stopped batch advanced beyond known history.
3. **Presentation** consumes decoded UTF-8 and emits reasoning, content and tool events. End of generation drains stop, reasoning and tool buffers in order. A transport decides how to serialize events. Keeping this layer CPU-only makes every split position testable without weights.
4. **Verification** separates exact token sequences, identical state replay, tolerated numeric rounding and performance. A faster benchmark is only comparable at the same precision, context, sampling settings and workload.

Share common data contracts where they actually agree. Keep Inkling's token protocol, Qwen's concurrent scheduler, and Qwen4's GDN, PLE and sparse attention state model-specific. A common virtual model class would still need to expose these different lifetimes. The available evidence does not justify replacing the SM86 kernels or changing pack formats.

## Remaining work ranked by impact

1. Qwen4 still sends SSE data while holding `gpu_mu` and creates a detached thread per client. A slow reader can delay unrelated requests. Measure queue time and first-token latency under concurrent clients, then move writes to bounded queues with cancellation on disconnect or overflow. Test a stalled reader alongside a short prompt and verify cache reuse after cancellation.
2. Qwen4's token-ID response parser is tested separately from the text grammar used by HTTP. Before changing the live protocol, replay real tokenizer fixtures for literal tags, reasoning transitions, bare functions and tool arguments in both transports. Inkling's HTTP handler also lacks the Qwen text-stop option. Its control-token grammar needs separate tests.
3. Real-weight validation should replay the same prompt corpus with greedy, MTP, suffix and DFlash 2, including the last eight positions of context. Compare emitted IDs and the next request after cache restore. Record graph capture time separately from steady-state decode. Synthetic MTP parity alone cannot establish full-model parity or throughput.
