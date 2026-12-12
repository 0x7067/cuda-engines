# Short-context single-token roof, not a suffix-speculation prediction

On the reserved RTX 3090 at 300 W: 907.16 GB/s sustained D2D read+write (256 MiB copies), 72.014 TFLOP/s FP16 tensor GEMM with FP32 accumulation (4096³). CUDA events, 25 iterations/sample, median of six post-warmup samples. No CPU governor change.

QBN4 entry table excluding host UVA and MTP: 1.163 GB dense weights, 0.517 GB head, 16.609 GB packed routed experts including scales. 8 of 256 active. One short-context non-spec step reads roughly 2.198 GB: 907.16/2.198 ≈ 413 tok/s. This optimistic streaming model omits KV/state, host lookup, launch and compute cost. No-suffix achieved ~49% of this estimate. Do not apply it as a hard roof for suffix speculation or long context. Config: `configs/roof.json`, upstream `scripts/ceiling.py`.

Approximate prefill model: 3B active params, 10 attention layers, 16 heads × 256 dims, 50% of measured GEMM throughput: ~5.7K tok/s at 4K, ~4.1K at 32K. Not a measured engine limit: hybrid sparse attention and quantized grouped GEMMs differ from the calibration.
