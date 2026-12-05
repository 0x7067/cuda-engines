# cuda-engines

Custom SM86 (RTX 3090) C++/CUDA inference engines for local self-hosted models.

- `qwen/` — `qwen-cuda`: W4A16/W8A16 Marlin + GDN/GQA + 172K paged INT8 KV + 4-slot continuous batching with adaptive batched MTP speculative decoding (`qwen3.8-pi`, `qwen3.8-cyber`).
- `qwen4/` — `qwen4-cuda`: Qwen4-35B-A3B with a packed QBN4 model, host-mapped embeddings and optional MTP speculative decoding.
- `inkling/` — `inkling-cuda`: NVFP4/MXFP8 Tensor Core grouped MoE + SM86 FlashAttention-2 prefill + 256K FP8 KV + single-graph DSpark speculative decoding + native BF16 ViT vision encoder (`inkling-2-mini-unbound`).

## Build

```bash
make all       # build all engines
make qwen      # build qwen/build/qwen-cuda
make qwen4     # build qwen4/build/qwen4-cuda
make inkling   # build inkling/build/inkling-cuda
make tests     # build test binaries
```

To compare greedy text and decode rates with and without speculative decoding
on a free GPU, use a QBN4 packed with MTP weights and the matching tokenizer:

```bash
bash qwen4/tests/compare_mtp.sh /path/to/model.qbin /path/to/tokenizer-compat/tokenizer.json
```

For a single-user text chat server, add `--serve --mtp 0 --reuse-prefix` to
the normal Qwen4 model and tokenizer arguments. A follow-up skips prefill only
when its token IDs extend the exact live state of the previous request. Edited
history, removed reasoning, or re-tokenized output may miss; image requests
always reset state. This is not a multi-session checkpoint cache. Inspect
`usage.prompt_tokens_details.cached_tokens` on non-streamed responses, or run
`python3 qwen4/tests/check_live_prefix.py PORT` against an idle local server.
Leave reuse off on shared servers; hit timing reveals whether a prefix was used.
