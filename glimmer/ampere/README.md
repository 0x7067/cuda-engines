# Muse Glimmer on llamAmpere

Both Muse profiles use the [ATX AI5 5.0 bpw target and 2.0 bpw DFlash 2
draft](../quality/README.md#reproduction). Stock loads no adapters.
Uncensored adds the standalone AtomicChat rank-1 LoRA at scale 1. Neither
loads Fable or the OpenUncensored projection. The 3090 runs one profile
at a time. Amuse Glummer uses a separate [Turbo build](../turbo/README.md).

Each model shares 307,200 tokens across four slots. Budget for the reply
and all other active prompts. A full-window request needs exclusive use.
The earlier [long tests](../quality/README.md#cold-long-context-retrieval)
used the upstream server. This build was tested on short interactive prompts.

## Why patch the server?

Upstream DFlash changed some greedy outputs. [greedy.patch](greedy.patch)
disables drafts and speculative samplers for temperature zero. Greedy
requests also skip prompt reuse and run outside joint batches to preserve
the cold target's computation. This trades repeated prompt speed and mixed
batch throughput for reproducibility. Sampled requests can reuse prefixes,
batch together and use exact speculative acceptance with mode bias disabled.
Sampling can still produce different sequences for the same seed.

## RTX 3090, 300 W, January 1, 2027

With four slots, the upstream server declines tree verification unless
`LLAMA_SPEC_XTREE_MU=1`. The 32-token tail checkpoint allows reuse when
the final question changes. Each row used the guarded server, 4 GiB RAM
prompt cache, disk cache off, SJ-KVaRN 4/4 global KV and F16 sliding KV.
The first row requested trees without enabling multi-user trees.

| Uncensored settings | Median sampled tok/s | Follow-up cached / 1,701 | First delta |
|---|---:|---:|---:|
| Baseline | 73.7 | 0 | 1,073 ms |
| Tail checkpoint | 73.8 | 1,668 | 145 ms |
| Tail, omit `--spec-tree` | 82.1 | 1,668 | 147 ms |
| Tail, multi-user trees | 92.2 | 1,668 | 143 ms |

Speed pools four cold 256-token decodes per seed, then takes the median
of seeds 42–44. Temperature 1, top-k 64, top-p 0.95, min-p 0. Follow-up
times are individual streaming observations. This comparison measures
tuning within AI5. The [earlier INT4 trial](../quality/README.md)
had faster sampled single-client decode at lower fidelity to BF16.

| Profile | Greedy tok/s | Sampled tok/s | Four clients combined, tok/s | Slowest first token, s |
|---|---:|---:|---:|---:|
| Stock | 41.3 | 87.4 | 185.7 | 1.00 |
| Uncensored | 41.6 | 92.2 | 168.3 | 1.04 |

Greedy pools the four 128-token requests. Four-client results include
prefill and streaming, from the first request to the last response. Each
column for concurrent work is the median of three rounds. All four streams
overlapped and accepted drafts. See the [recorded measurements](../results/ampere/).

Both profiles matched all four cold greedy token sequences from their
target-only controls. [Mixed requests](mixed.py) repeated that test with a
simultaneous sampled client, alternating which client started first and
reusing slots across temperatures. The API checks cover streaming, follow-up
prefix reuse, structured output and automatic tool calls.

## Build, stage and verify

Use a fresh source tree at
[346ccb588](https://github.com/JakeATX/llamAmpere/tree/346ccb588e52620ac14975abb83277d360adaebe)
and the matching [v0.9.6.6 Linux CUDA 12 server release](https://github.com/JakeATX/llamAmpere/releases/tag/v0.9.6.6).
Build on AX with Clang. Only the server implementation changes. The
release provides the CUDA kernels, runtime and executable. The UI is
disabled. Stage on denguinho-server with the cache and release on the same
filesystem as the serving directory. The script verifies upstream hashes,
hard-links the data and publishes a new runtime directory. Keep the source
files read-only in use. Replace files by renaming new copies into place.

```bash
bash glimmer/ampere/build.sh "$SRC" "$RELEASE" "$OUT"
sha256sum "$OUT/libllama-server-impl.so"
bash glimmer/ampere/stage.sh "$CACHE" "$RELEASE" "$OUT/libllama-server-impl.so"
```

The tested implementation SHA-256 is
`e9ee3b677ed1ba818b47ff558d2b7f43b6d4e908802dcbb169aac2b7c4f337ec`.
Run the repository checks before using the GPU. Use the
[frozen prompts](../quality/README.md#reproduction), a new results directory
and the same target for the control and candidate. Repeat with
`GLIMMER_ADAPTER` exported for the Uncensored arm.

```bash
root=/data/development/llama-serving/glimmer-cuda
server=$root/llamampere-e9ee3b677ed1/llama-server
target=$root/muse-atx-10fae0d0d9e3.gguf
draft=$root/muse-atx-dflash-4482be585f16.gguf
unset GLIMMER_ADAPTER MIXED_CONTROL
# For Uncensored only
# export GLIMMER_ADAPTER=$root/atomicchat-lora-1afe79501740.gguf
export MUSE_SERVING=1 CTX=307200 SLOTS=4 CACHE_MIB=4096
scripts/with-gpu bash glimmer/quality/serve.sh "$server" "$target" none "$FIXTURES" "$RUN/control" --control
export MIXED_CONTROL="$RUN/control/result.jsonl"
scripts/with-gpu bash glimmer/quality/serve.sh "$server" "$target" "$draft" "$FIXTURES" "$RUN/test" --speed --parallel
python3 -B glimmer/quality/report.py glimmer/results/ampere/{speed,control,parallel}-*.jsonl
```
