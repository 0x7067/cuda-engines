# Muse INT4 KV trial on RTX 3090

The objective was to keep BF16 for the 39 sliding-window layers and pack
only the 13 global layers. This trial uses vLLM's per-head INT4 with
Hadamard rotation and asymmetric quantization. The
[llama.cpp experiment](https://www.reddit.com/r/LocalLLaMA/comments/1ypfqdi/muse_glimmer_15_q4_kv_cache_is_basically_free/)
used different formats. Its quality measurements do not transfer to this run.

## Page allocation

Unmodified vLLM requested 52.55 GiB of KV memory for 1,048,576 tokens
with 5.13 GiB available. The global layer needs 272 bytes per token
including inline scales. A draft attention layer needs 4,096 bytes.
The largest page was not an integer multiple of the global page, so the
allocator padded the global pages without increasing their token count.

The isolated [planner](muse_pages.py) uses equal 278,528-byte pages.
Each page holds 1,024 global tokens, 256 sliding tokens or 64 draft
tokens. Global pages fill exactly. The bounded window pages use 262,144
bytes of payload. The stock worker started with a 5.14 GiB KV budget.
That confirms allocation only. We stopped the 1,048,064-token stock
prompt after about 22 minutes without a response. The edited worker
was tested with shorter prompts only.

## Reproduction

Run in a disposable serving environment after GPU preflight, one model
at a time. Keep production's target, optional edit, seven DFlash tokens,
three sequences and 2,048-token prefill chunks. From glimmer/vllm run

```sh
runtime=/opt/glimmer-cuda/vllm-40c460a7d0c04018
overlay=$(mktemp -d)
python3 overlay.py "$runtime/local/lib/python3.14/dist-packages/vllm" "$overlay" --int4
```

In a temporary launcher copy set `here` to that runtime and export
`PYTHONPATH` to the overlay after the launcher's environment reset.
Replace the KV type with `int4_per_token_head`, keep
`--kv-cache-dtype-skip-layers sliding_window`, and add
`--attention-backend TRITON_ATTN --seed 0`. Pass the alias and 1048576
as the launch arguments. Run the following with MODEL set to the alias.

```sh
python3 check.py http://127.0.0.1:5902 "$MODEL" --require-cache
python3 retrieve.py "$MODEL" 4096
python3 bench.py 7 --context 1048576
python3 retrieve.py "$MODEL" 65536
```

The retrieval test reserves 512 tokens for output and checks the final
three codes from the start, middle and end of the ledger. Times exclude
prompt construction and tokenization. Restore serving after the trial.

## Results on 2026-12-21

Both profiles passed sampled streaming, strict schema, automatic tools,
prefix reuse and three-code retrieval at 4K and 64K. Each 64K request
used 65,024 uncached prompt tokens and generated 104 tokens greedily.
The [short sampled sweep](../results/vllm/int4.jsonl) uses the same
tasks and seeds as the FP8 sweep.

| Profile | 64K retrieval | Coding tok/s | Reasoning tok/s | First follow-up delta |
| --- | ---: | ---: | ---: | ---: |
| Stock | 60.296 s | 118.4 | 97.8 | 502 ms |
| OpenUncensored | 60.684 s | 106.4 | 98.7 | 510 ms |

INT4 reused 1,024 of 1,712 follow-up tokens. The earlier FP8 setup
reused 1,536 and took 179 ms on OpenUncensored. Page size and attention
backend both changed. These runs establish neither equivalent model
quality nor exact speculative parity. Keep INT4 experimental.
