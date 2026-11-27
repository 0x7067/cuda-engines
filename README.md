# cuda-engines

Custom SM86 (RTX 3090) C++/CUDA inference engines for local self-hosted models.

- `qwen/` — `qwen-cuda`: W4A16/W8A16 Marlin + GDN/GQA + 172K paged INT8 KV + 4-slot continuous batching with adaptive batched MTP speculative decoding (`qwen3.8-pi`, `qwen3.8-cyber`).
- `inkling/` — `inkling-cuda`: NVFP4/MXFP8 Tensor Core grouped MoE + SM86 FlashAttention-2 prefill + 256K FP8 KV + single-graph DSpark speculative decoding + native BF16 ViT vision encoder (`inkling-2-mini-unbound`).

## Build

```bash
make all       # build both engines
make qwen      # build qwen/build/qwen-cuda
make inkling   # build inkling/build/inkling-cuda
make tests     # build inkling unit tests
```
