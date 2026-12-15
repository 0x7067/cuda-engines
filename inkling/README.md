# inkling-cuda-engine

Zero-dependency native C++/CUDA inference engine for **Inkling-2-Mini-Unbound** (v3, `Inkling2LoopForConditionalGeneration`, 24 physical layers / 48 looped visits, 128-expert NVFP4/MXFP8 MoE, Block Attention Residuals, relative-bias FP8-KV GQA-3 attention with static/dynamic short convolutions, and DSpark 3-layer dense + folded Markov RNN speculative decoding) targeting **NVIDIA Ampere SM86 (RTX 3090)**.

## Vision and prefill kernels

The 23-layer vision encoder runs bidirectional attention in tiles of 64 queries and 32 keys per head. On an RTX 3090 (300 W, CUDA 13.2), median synchronized encode time over five runs fell from 83.57 ms to 23.03 ms with resident BF16 weights and a 640×640 RGB gradient (1,024 patches plus CLS). Minimum cosine similarity across the 256 output rows was 0.99695 against the previous encoder. These measurements exclude preprocessing, weight loading and text generation. The live Qwen4 worker remained resident.

For prefill chunks of at least 16 tokens without verification history, hidden and KV convolutions read the prior three taps in parallel and save the final three inputs in a separate kernel. DSpark uses Tensor Cores for aligned, uncapped INT8 draft projections with 5–8 rows. Softcapped target verification keeps single-token reduction order.

## Architecture & Memory Budget (RTX 3090 24 GiB)

- **Single static binary** (`~2.6 MiB`, `-arch=sm_86 -cudart static`, zero external library dependencies beyond libc/libcuda).
- **Pre-packed single-arena `.ibin` format** (`--pack <hf_dir> <out.ibin>`):
  - **GPU arena (`16.60 GiB`)**:
    - 20 NVFP4 MoE layers (`layers 0..19`) with pre-scaled per-expert `amax / outer_scale_denominator`
    - 4 MXFP8 MoE layers (`layers 20..23`) with E8M0 block scales
    - Pre-stacked BF16 attention projections (`qkvr`, `wo_ud`, transposed `rel_logits_proj`), static/dynamic short convs, pre-scaled FP32 AttnRes & cross-pass loop queries, 4-stream rank-64 loop message controllers
    - Per-row symmetric INT8 `lm_head` (`442 MiB`)
    - DSpark 3-layer dense draft (per-row INT8) + FP64-folded Markov head (`fold_weight` INT8 + `fold_bias` FP32) + split `rnn_proj_step` / `rnn_proj_ctx`
  - **UVA pinned host arena (`981.6 MiB`, 0 VRAM)**: `embed.weight` (`883 MiB` BF16) + `markov_w1` (`98 MiB` BF16)
  - **Free VRAM (`~7.0 GiB`)**: 40 local SWA-1024 BF16 ring buffers (`240 MiB`) + paged Rademacher-signed WHT-KV4 global KV cache (`8.25 KiB/tok`) for all 8 global visits + FP8 global / BF16 local draft KV cache (`2.00 KiB/tok`) (fits full **524,288-token (512K)** context all-GPU!).
- **Key kernels (`src/kernels.cu`)**:
  - SM86 Tensor Core `mma.sync.aligned.m16n8k16` BF16 GEMM (prefill) + vectorized 128-bit BF16 GEMV (decode)
  - Expert-grouped NVFP4 & MXFP8 MoE (`w13 + fused softcapped SiTU`, `w2 + top-8 combine`) sharing one weight load across up to 8 tokens per expert
  - GQA-3-in-one-warp online FlashAttention with Rademacher-signed WHT-128 + 16-level Lloyd-Max WHT-KV4 global KV, exact BF16 local SWA-1024 KV, relative bias, split-K long-context decode, and fused `sigmoid(gate) * sigmoid(lse - sink)` epilogue
  - Zero-cost exact conv-state verify history rollback for DSpark speculative decoding (supports both greedy and lossless probabilistic rejection sampling)
  - Host-RAM LRU multi-session prefix cache (`--host-kv-mb 12288`) with 64 MiB pipelined pinned staging ring, active-window-only SWA saving, and prompt-end checkpointing

## Build & Usage

```bash
make -j8 all tests
./build/inkling-cuda --pack /path/to/Inkling-2-Mini-Unbound-v3 /path/to/inkling-2-mini-unbound-v3.ibin
./build/inkling-cuda --model /path/to/inkling-2-mini-unbound-v3.ibin \
  --tokenizer /path/to/tokenizer.json \
  --host 127.0.0.1 --port 5804 --model-name inkling-2-mini-unbound \
  --max-model-len 524288 --reasoning-budget 4096 --host-kv-mb 12288
```
