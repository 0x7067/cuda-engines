# Swift prefill isolation

All runs use the same Swift W4 and PLE W8 pack, without the extra W8
dense weights or speculation. The same driver runs with radix QSA, a
512-token context and a chunk limit of 128 on one RTX 3090, CUDA 13.2.

- `ad3ce4f` is the parent. Its files reproduce the [December 12 scores](swift-archive.sha256).
- `ce87479` changed both GDN and expert computation at 32 or more tokens.
- `recurrent` is the same build with just the [GDN dispatch changed](recurrent.patch).
- `routes` changes just the [expert dispatch](routes.patch) to use the previous kernels.
- `both` applies the two changes together. All other kernels stay at `ce87479`.
- `latest` uses the target at `92f52f2`. Its bytes reproduce the [current Swift controls](controls.sha256).

The trace runs one input at a time. The panel uses prefixes of 32, 44,
32 and 36 tokens then measures 32 forced steps per prompt. All builds
generated the same input IDs. KL is mean KL(reference ‖ candidate) in nats.
The perplexity ratio uses the same forced targets. These are measurements
on one small test set.

| Cache | Reference | Candidate | Input | Top-1 | Identical rows | KL | PPL ratio |
|---|---|---|---|---:|---:|---:|---:|
| kv-k8v5 | ad3ce4f | ce87479 | trace | 127/127 | 127/127 | 0.0000000 | 1.00000 |
| kv-k8v5 | ad3ce4f | recurrent | trace | 127/127 | 127/127 | 0.0000000 | 1.00000 |
| kv-k8v5 | ad3ce4f | routes | trace | 127/127 | 127/127 | 0.0000000 | 1.00000 |
| kv-k8v5 | ad3ce4f | both | trace | 127/127 | 127/127 | 0.0000000 | 1.00000 |
| kv-k8v5 | recurrent | ce87479 | trace | 127/127 | 127/127 | 0.0000000 | 1.00000 |
| kv-k8v5 | routes | ce87479 | trace | 127/127 | 127/127 | 0.0000000 | 1.00000 |
| kv-k8v5 | ce87479 | latest | trace | 127/127 | 127/127 | 0.0000000 | 1.00000 |
| kv-k8v5 | ad3ce4f | ce87479 | panel | 122/128 | 0/128 | 0.0239792 | 1.05076 |
| kv-k8v5 | ad3ce4f | recurrent | panel | 125/128 | 0/128 | 0.0132308 | 1.01406 |
| kv-k8v5 | ad3ce4f | routes | panel | 120/128 | 0/128 | 0.0130981 | 1.03456 |
| kv-k8v5 | ad3ce4f | both | panel | 128/128 | 128/128 | 0.0000000 | 1.00000 |
| kv-k8v5 | recurrent | ce87479 | panel | 121/128 | 0/128 | 0.0186410 | 1.03619 |
| kv-k8v5 | routes | ce87479 | panel | 120/128 | 0/128 | 0.0305894 | 1.01566 |
| kv-k8v5 | ce87479 | latest | panel | 128/128 | 128/128 | 0.0000000 | 1.00000 |
| kv-bf16 | ad3ce4f | ce87479 | trace | 127/127 | 127/127 | 0.0000000 | 1.00000 |
| kv-bf16 | ad3ce4f | recurrent | trace | 127/127 | 127/127 | 0.0000000 | 1.00000 |
| kv-bf16 | ad3ce4f | routes | trace | 127/127 | 127/127 | 0.0000000 | 1.00000 |
| kv-bf16 | ad3ce4f | both | trace | 127/127 | 127/127 | 0.0000000 | 1.00000 |
| kv-bf16 | recurrent | ce87479 | trace | 127/127 | 127/127 | 0.0000000 | 1.00000 |
| kv-bf16 | routes | ce87479 | trace | 127/127 | 127/127 | 0.0000000 | 1.00000 |
| kv-bf16 | ce87479 | latest | trace | 127/127 | 127/127 | 0.0000000 | 1.00000 |
| kv-bf16 | ad3ce4f | ce87479 | panel | 123/128 | 0/128 | 0.0128650 | 1.00371 |
| kv-bf16 | ad3ce4f | recurrent | panel | 124/128 | 0/128 | 0.0105102 | 0.99794 |
| kv-bf16 | ad3ce4f | routes | panel | 123/128 | 0/128 | 0.0136831 | 1.00840 |
| kv-bf16 | ad3ce4f | both | panel | 128/128 | 128/128 | 0.0000000 | 1.00000 |
| kv-bf16 | recurrent | ce87479 | panel | 123/128 | 0/128 | 0.0111189 | 1.00579 |
| kv-bf16 | routes | ce87479 | panel | 124/128 | 0/128 | 0.0105971 | 0.99535 |
| kv-bf16 | ce87479 | latest | panel | 128/128 | 128/128 | 0.0000000 | 1.00000 |
