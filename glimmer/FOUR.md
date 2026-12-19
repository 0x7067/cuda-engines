# Four simultaneous Glimmer sessions on SM86

Use one server for four independent sequences. The model weights are resident once.
Four requests with two drafts each form a 12-row verifier step. Each sequence
keeps its own history, draft acceptances and output. The 1,048,576 Q4_0 KV cells
are a shared budget for prompts and generated tokens.

## Run locally

Use the [pinned target and draft](README.md) and, for OpenUncensored, the verified
edit. Start from the repository root with the 3090 free. Run one server at a time.
The two invocations below are alternatives.

```bash
make all && make check
GLIMMER_DIAGNOSTICS=1 make glimmer
make check-glimmer
bash glimmer/build_four_tests.sh
glimmer/build/test_four_mmvq
glimmer/build/test_four_tensor 12 --all
glimmer/build/test_four_select
glimmer/build/test_four_conv
python3 -B glimmer/engine.py serve --four legacy
# After stopping the first server
python3 -B glimmer/engine.py serve --four tensor --uncensored
```

Both profiles use loopback port 18986. Omit `--uncensored` for the original
model. Plain `make glimmer` restores the regular serving build. The deployed
eight-slot model routes continue to run the original target-only binary.

## What changes

* **Legacy** matches the single-row Q4_K matrix-vector lane assignments and
  accumulation order. It shares weights among verifier columns. The integer
  tensor core path packs eight-column groups plus a four-column tail. It
  reconstructs the two eight-byte dot products per lane before applying scales.
  The loader checks every Q4_K header for the required QAT layout.
* **Tensor** uses the few-column tensor core reduction for every generated
  row, including isolated single-token decode. This changes FP32 rounding.
  Compare outputs with its own isolated target-only run. It can choose different
  tokens from CLIProxy even at temperature zero. Both paths use the same model
  precision and preserve separate prompt processing.
* **Scheduling** reserves a target row per client and caps the common draft
  depth by the shortest remaining allowance, context headroom and row budget.
  The adaptive mode tracks acceptance per request using an integer moving
  average. At 24 rows it can promote a batch to five drafts when the mean is
  at least 184/256, every request reaches 128/256, and all histories are shorter
  than 8,192 tokens. A mean below 72/256 caps the depth at one. A full batch
  at depth three uses 16 rows. Sampling and unsupported modes have fallbacks.
* **Other switches** let benchmarks reuse the ordered live KV prefix, build
  causal masks by interval, separate DFlash injection scheduling, fuse two
  FP32 convolution taps, and return the unique greedy winner per row from
  CUDA. Ties, masked winners, nonfinite logits and unsupported samplers use
  dense scores. The standalone tests cover FP32 bits and signed zeros.

## Reproduce the measurements

`four.py` warms each server and generates an isolated greedy reference for
every prompt. Four streaming clients then start at a barrier and pin separate
slots. Each run records all token IDs and monotonic client timestamps. The
suite reuses a loaded model across three prompt sets, keeping prompt caching
off. Choose a new output directory for each configuration. Add `--uncensored`
to repeat for the edit. Use `--reference-binary` on legacy to supply the
deployed target-only binary. The default reference uses the current build.

Wall throughput counts all outputs from first submission through last response.
Aggregate decode excludes the four first tokens, starts at the earliest first
token and ends at the last response. The slowest stream measures each client's
own first-token-to-end interval and takes the minimum rate. Lean recomputes
overlap, timing ratios and token equality from the captures. It trusts the
recorded model configuration, IDs and timestamps. [Scheduling and layout
proofs](../proofs/GlimmerFour.lean) and [selection proofs](../proofs/GlimmerSelect.lean)
cover their mathematical models. CUDA equivalence and timing are empirical.

The long test constructs four distinct ledgers, each with three secret codes at
the beginning, middle and end. It loads 259,936 prompt tokens per slot, then
submits the final 64 tokens of all four questions together. It scores only the
final answers. The full production run checks retrieval and residency. Use
`--compare-serial` for a separate cached-prefix replay on shorter test cases.

## Full shared-context result

The original deployed binary `b16ba4329bc6` was loaded locally with eight
configured slots, four active, temperature zero, flash attention, Q4_0 keys
and values and a 1,048,576-token unified pool. The 1,040,000 input tokens
leave room for four 512-token output allowances and 6,528 spare cells.
All answers stopped at EOS. The two invocations ran sequentially.

| Model | Cold staging | Codes in order | Four-way overlap | Output IDs | Query wall tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Stock](results/four/context-stock.json) | 1,266.03 s | 12/12 | 13.63 s | 380 | 22.10 |
| [OpenUncensored](results/four/context-open.json) | 1,271.82 s | 12/12 | 12.94 s | 341 | 23.25 |

Query wall throughput includes the final 64 prompt tokens of work per client
in elapsed time. Cold staging is excluded. These two runs establish retrieval
on the production engine. They do not measure speculative decode at that length.

```bash
target=/data/development/llama-serving/glimmer-cuda/glimmer-cuda-b16ba4329bc6
python3 -B glimmer/context_four.py --binary "$target" --slots 8 --full
python3 -B glimmer/context_four.py --binary "$target" --slots 8 --full --uncensored
```

## Short-prompt verifier results

The diagnostic server digest begins with `a5634e0e0ef6`. The fixed serving
profiles `--four legacy` and `--four tensor` both use three drafts.
`--four adaptive` uses the same tensor reduction with a 24-row ceiling. All
three enable the QAT checks, interval masks, compact greedy selection,
projection plan and convolution. They are experimental. Use the standard build
for regular service.

The following recipe loads each profile once per model. A suite directory can
contain a `corpora.txt` listing prompt sets to include. The default is sort,
mixed and chat. This run focused the production comparison on sorting.

```bash
set -e
target=/data/development/llama-serving/glimmer-cuda/glimmer-cuda-b16ba4329bc6
out=$(mktemp -d glimmer/build/compare.XXXXXX)
mkdir "$out/legacy"
printf 'sort\n' > "$out/legacy/corpora.txt"
common=(--tokens 128 --uniform --select --mask --plan --conv --fast-host)
for model in stock open; do
    flags=()
    if [[ "$model" == open ]]; then flags=(--uncensored); fi
    python3 -B glimmer/four.py "${flags[@]}" "${common[@]}" --backend tall \
        --suite "$out/tensor" --profiles pool four1 four2 four3 auto24
    python3 -B glimmer/four.py "${flags[@]}" "${common[@]}" --backend legacy --imma \
        --reference-binary "$target" --suite "$out/legacy" --profiles aligned four1 four2 four3 auto16
done
make check-glimmer-four
```

The Make target checks the committed captures. To check new measurements, use
`lean --run proofs/glimmer/CheckGlimmerFour.lean "$out"/*/*.jsonl`. Add
`-- --require four3 60 --faster-than pool` before the file arguments to enforce
the slowest-stream threshold and aggregate decode improvement for the tensor
sorting and chat captures.

One run per cell, four independent streams, 128 generated tokens each.
The table gives **minimum client tokens/s** across all four streams. Target
means the aligned target-only run in the same backend. The final column
shows **aggregate decode** for three drafts. Each run has its own timing
interval. See [tensor](results/four/tensor) and [legacy](results/four/legacy)
for the client times and token arrays.

| Backend | Model | Prompts | Target | 1 draft | 2 drafts | 3 drafts | Adaptive | 3 draft total |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| legacy | stock | sort | 35.87 | 47.64 | 49.32 | 54.85 | 54.76 | 217.05 |
| legacy | open | sort | 34.59 | 47.07 | 50.31 | 55.79 | 56.02 | 220.71 |
| tensor | stock | sort | 38.33 | 61.98 | 75.28 | 90.41 | 91.27 | 355.43 |
| tensor | open | sort | 37.70 | 61.57 | 77.41 | 90.46 | 94.13 | 355.58 |
| tensor | stock | chat | 37.32 | 51.22 | 56.76 | 60.93 | 60.68 | 243.71 |
| tensor | open | chat | 37.01 | 52.64 | 57.74 | 62.43 | 61.59 | 249.70 |
| tensor | stock | mixed | 38.75 | 52.57 | 56.63 | 57.88 | 58.27 | 231.53 |
| tensor | open | mixed | 38.23 | 52.10 | 55.39 | 57.47 | 56.10 | 222.74 |

For sorting, the adaptive tensor path delivered 365.08 stock and 369.72
edited aggregate decode tok/s. It helped less on mixed prompts. Fixed depth
three reached 60 tok/s on all four tensor streams for sorting and chat.
It missed on mixed prompts and on the legacy comparisons. Use a repeated
representative workload before selecting a deployment policy.

**Reference matters.** Every tensor comparison uses the isolated tensor
target. On identical sorting prompts, three of four isolated outputs changed
relative to the deployed reference for each model. The first differences
were at zero-based positions 13, 74, 13 on stock and 6, 78, 41 on the edit.
The legacy comparisons use isolated outputs from the deployed binary and
the same four-slot settings. The deployed service itself keeps eight slots.

The synthetic CUDA run compared the 12-column verifier against single-column
MMVQ across five matrix shapes. It also checked integer tensor core widths
8 and 12–16, all 224 tensor cases across widths 1–24, 192 selection rows,
and 2,662,400 FP32 convolution values. There were no reported register spills
in these standalone builds. For 12 rows, the isolated selection benchmark
measured 25.46 µs for compact winners and 998.19 µs for dense readback.
The end-to-end rates above include the rest of the decoder.

The grouped KV attention prototypes were excluded because the GPU comparison
found FP32 differences. Long-context speed and speculative parity at 260,000
tokens per slot have yet to be established for the experimental binary.
