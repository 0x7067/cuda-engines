# Swift Qwen4 calibration experiment

This offline comparison measures how quantization changes the next-token distribution.
It uses the original BF16 Swift text weights and the existing native W4A16 pack.
No server or production weight file is modified.

## Comparing against the published weights

The [December controls](../../../proofs/baselines/README.md) replay the
same 127 positions and four independent 32-token answers from pinned IDs.
They also reconstruct the native pack on CPU. That comparison holds the
decoder implementation fixed while changing the weights. It identified
a strict winner change at row 52, including for the dense W8 overlay.
Use `make check-row SWIFT_CONTROL_DIR=/path/to/witness` at the repository
root to check the three captured rows with Lean. Use
`python3 qwen4/experiments/swift-gptq/baseline.py "$SWIFT_EVAL_DIR"`
to verify the older four-file capture against its hashes and count
positions whose top-1 margin exceeds the span of the logit errors.

## Read the last run

Start with `make -C qwen4 swift-quality` in a Python environment with NumPy.
This reads all four cached logit files without downloading weights or using
the GPU. Set `SWIFT_EVAL_DIR` to select another completed run and `PYTHON`
to select the interpreter. The scores reflect the cached run, even if the
engine or checkpoint has since changed.

On `denguinho-server` the system Python includes NumPy. To read both
cached comparisons without installing packages, run
`make -C qwen4 swift-sweep-report swift-quality PYTHON=/usr/bin/python3`.

## Scope

* `reference.py` uses Transformers' eager decoder on CPU, loads one layer at a time,
  and gathers only the PLE rows requested by the batch. It saves each layer's MoE
  input and the final BF16 model logits, converted to FP32 for scoring.
* Four separate 128-token slices of repository sources supply 512 calibration
  positions. A fifth sequence contains a fixed xhigh coding question and a
  hand-written response prefix. Each sequence starts with fresh state. Only
  the first four enter the Hessian. The 128-token held-out sequence ends at a
  Python function signature. The comparison scores all 127 next-token positions
  and the 78 positions following the opening `<think>` marker separately.
* `calibrate.py` uses independent 128-column Gram matrices, diagonal damping
  of 5% of the mean diagonal, and Cholesky GPTQ error feedback within each
  group. It preserves the native amax/7 FP16 scales and offset-binary nibbles.
  The shared expert uses its BF16 gate/up weights in FP32 to construct
  calibration inputs for the down projection. Its reconstruction diagnostic
  uses FP32 math on BF16 weights and inputs, before the shared expert gate.
* `routed.py` applies the same algorithm to all 256 routed experts' gate/up
  matrices in each layer. Each layer pools the pre-router inputs across experts.
  A route-specific Hessian would have only 16 examples per expert on average
  in this small batch. Routed down projections, attention, W8 PLE and the
  output head retain the original packing. The tiled CPU implementation
  in `routed.cpp` is tested against the PyTorch algorithm.
* `score_swift` teacher-forces one token at a time, resets state between
  variants and overwrites only in-process CUDA allocations. The combined
  candidate includes the shared changes. No sampling or speculative decoding
  occurs. Differences from Transformers include kernel arithmetic and KV
  precision. Only the native-to-native comparison isolates the weight change.
* `compare.py` reports mean KL(reference || native) in nats, top-1 agreement
  with lowest-index ties, teacher-forced perplexity and its ratio to BF16.
  A single short trace cannot establish task accuracy, long-context behavior,
  throughput or a deployment recommendation.

## Reproduce

Use Python 3.12 with CPU PyTorch 2.15.0, Transformers 5.27.1 and NumPy.
Run from the repository root on the SM86 build host. Keep all outputs under
the model cache. Supply Swift BF16 safetensors, tokenizer-compat and config
from revision `b4be5d497ee6c2ac6312aa32f88fdfead364422e` under
`/data/development/model-cache/swift-qwen4`. The launcher can skip source
downloads when the pack already exists. Budget 106 GiB for a complete source
checkout, 11 GiB for outputs and 38 GiB for the baseline pack, in addition
to system reserves. Use a fresh output directory per run.

```bash
make all && make check
make -C qwen4 build/routed.so build/score_swift
exp=qwen4/experiments/swift-gptq
cache=/data/development/model-cache
out=$cache/swift-eval
python "$exp/test_calibration.py"
python "$exp/reference.py" "$out"
python "$exp/calibrate.py" "$out"
OMP_NUM_THREADS=4 python "$exp/routed.py" "$out"
# Reserve the 3090 exclusively and unload the serving model before scoring.
nvidia-smi
python3 qwen4/swift_memory.py && \
  qwen4/build/score_swift "$cache/qwen4/swift-qwen4-35b-a3b-w4-ple-w8.qbin" "$out" --routed
# Restore the previously loaded model after the scorer exits.
python "$exp/compare.py" "$out" --routed
```

For limited disk space, use `reference.py --stop 3` with only shards 1–12
(including both files numbered 11) and 31–33. After layer 2 completes, the
11 PLE-only files named `model-00001-of-00033` through `model-00011-of-00033`
are no longer needed. Resume with `--start 3` and the remaining shards.
Both reference and routed commands accept half-open layer ranges. Keep the
same checkout and checkpoint when resuming. Retain the shared expert weights
in shards 20, 28 and 31–33 until shared calibration finishes. To run only the shared
experiment, skip routed.py and omit both `--routed` flags.

## RTX 3090 result on 2026-12-12

RTX 3090 at 300 W, CUDA 13.2, SM86, W4A16 Swift with W8 PLE, WHT4 KV,
radix selection, context capacity 512, teacher forcing with greedy top-1.
The BF16 reference ran on CPU. This is a lossy weight comparison. The test
of the two GPTQ packers produced identical bytes on the synthetic fixture.

| Scored tokens | Model | Mean KL ↓ | Top-1 matches ↑ | Perplexity | PPL / BF16 |
|---|---|---:|---:|---:|---:|
| Response | BF16 | 0 | 78/78 | 9.8831 | 1 |
| Response | Original | 0.25239 | 62/78 | 9.1957 | 0.9304 |
| Response | Shared GPTQ | 0.26634 | 62/78 | 8.8484 | 0.8953 |
| Response | Shared + routed gate/up GPTQ | 0.24876 | 65/78 | 8.9922 | 0.9099 |
| Entire trace | BF16 | 0 | 127/127 | 47.8426 | 1 |
| Entire trace | Original | 0.28538 | 96/127 | 51.2319 | 1.0708 |
| Entire trace | Shared GPTQ | 0.30023 | 95/127 | 48.1208 | 1.0058 |
| Entire trace | Shared + routed gate/up GPTQ | 0.31063 | 101/127 | 46.7734 | 0.9777 |

Shared expert reconstruction error (sum of squared errors divided by sum
of squared reference outputs across layers) fell from 0.06114 to 0.04300.
That did not improve shared-only KL. The combined candidate gained three
response matches but increased KL across the entire trace. The serving pack therefore omits these GPTQ changes. Perplexity here measures how much probability each
model assigned to this specific hand-written sequence. A value below the
BF16 reference does not establish better generation quality.

The input SHA-256 is `14f81889f3414992e8da9fa3fedd64a1050dcec4b5b9d784853ca327da56cb99`
for `tokens.i32`. With cached logits, rerun just `compare.py` to avoid the
checkpoint transfer and model loads.

## Weight and KV sweep on 2026-12-12

Use `make -C qwen4 swift-sweep-report` with NumPy to read cached results.
For kernel changes, start with the read-only check against the previous
INT8, WHT4, K8V4 and K8V5 dense results. It checks all 248,320 FP32 logits at each
of 127 positions per cache and stops on the first differing row. Use
the same input trace and pack as the saved run. For a 24 GiB GPU use
`--qualify` in place of `--check-dense` to also check the two 262,144-token
K8V5 workers, prompt replay and both graph types in the same process.
Use `--qualify "$cache/qwen4-dflash2"` to test the Swift serving policy.
It loads the target once, checks greedy and seeded sampling against both
plain and suffix decoding, then validates independent DFlash rings across
exact, aligned and host restores on the two workers. Run the checks below
from the repository root with the variables defined above.

```sh
make all && make check
make -C qwen4 build/sweep_swift
# Reserve the GPU and unload the serving model before loading Swift.
python3 qwen4/swift_memory.py && \
  qwen4/build/sweep_swift "$cache/qwen4/swift-qwen4-35b-a3b-w4-ple-w8.qbin" "$out" \
    "$cache/swift-qwen4/tokenizer-compat/tokenizer.json" --check-dense
# Restore the previous serving model.
```

For a fresh run, use the paths and BF16 trace above. The dense overlay
is reused when its SHA-256 matches the pinned result at the default source path.
Use `--rebuild` to force regeneration. A fresh overlay needs the index and safetensors shards 19, 20, 27, 28, 31, 32 and 33
of the same revision. It can also read individual BF16 tensor exports from
the first four of those shards. Only use this overlay with the matching Swift
pack. The loader checks format and shapes but cannot identify the checkpoint.

```sh
make all && make check
make -C qwen4 build/sweep_swift
python "$exp/dense.py" "$out"
# Reserve the GPU as above. Omit --long to skip the retrieval probes.
python3 qwen4/swift_memory.py && \
  qwen4/build/sweep_swift "$cache/qwen4/swift-qwen4-35b-a3b-w4-ple-w8.qbin" "$out" \
    "$cache/swift-qwen4/tokenizer-compat/tokenizer.json" --long
# Restore the previous serving model after the run.
make -C qwen4 swift-sweep-report
```

Dense W8 promotes GDN QKV, Z and output, QSA Q/K/V and output, and shared
expert gate/up/down from BF16 source weights using symmetric int8 with one
FP16 scale per 128 weights. The routed experts remain W4, the PLE and index
projection remain W8. The offline sweep keeps the original W4 allocations for ablations and adds
one 1,361 MiB overlay. The serving loader replaces those W4 projections
during load and shares one set of active weights between both workers. W8 also replaces some fused
kernels, so differences include arithmetic and dispatch changes. This sweep
uses the original routed weights without the experimental GPTQ edits.

RTX 3090 at 300 W, CUDA 13.2, radix QSA, capacity 512, one worker, no drafts
or sampling. Median of three 128-token forced decode runs after a 128-token
prefill. These timings precede [W8 decode fusion](../../PERFORMANCE-3090.md#swift-w8-decode-fusion). KL in nats and greedy matches compare the 78 response positions
with the CPU BF16 trace. Perplexity scores the hand-written continuation.

| Projections | KV | tok/s | KL ↓ | Matches / 78 | PPL |
|---|---|---:|---:|---:|---:|
| Original | BF16 | 219.9 | 0.27039 | 60 | 9.8448 |
| Original | INT8 | 219.8 | 0.25609 | 65 | 9.8105 |
| Original | WHT4 | 217.7 | 0.25239 | 62 | 9.1957 |
| Original | K8V4 | 218.6 | 0.25560 | 62 | 9.4845 |
| Original | K8V5 | 218.2 | 0.25928 | 62 | 9.8774 |
| Shared W8 | WHT4 | 196.0 | 0.27611 | 65 | 10.5000 |
| GDN W8 | WHT4 | 188.6 | 0.26291 | 58 | 9.3759 |
| QSA W8 | WHT4 | 207.5 | 0.25226 | 62 | 9.5919 |
| Dense W8 | WHT4 | 165.6 | 0.15512 | 69 | 8.6025 |
| Dense W8 | INT8 | 167.0 | 0.14086 | 69 | 9.5323 |
| Dense W8 | K8V4 | 165.7 | 0.17527 | 65 | 10.1826 |
| Dense W8 | K8V5 | 166.2 | 0.12730 | 67 | 9.9541 |

### Isolating KV precision

Hold native W4 weights fixed and compare against BF16 KV. Four short prompts
with reasoning off contribute 32 forced response positions each. K8V4 uses
INT8 keys and rotated Lloyd-Max WHT4 values. K8V5 uses INT8 keys and rotated
uniform signed 5-bit values with a per-head scale. Cache estimates include
the BF16 sparse index and scales for 262,144 positions per worker, excluding
fixed state and scratch. All use MTP 0.

| KV | MiB | Code KL | JSON KL | Portuguese KL | Math KL | Mean KL | Matches / 128 |
|---|---:|---:|---:|---:|---:|---:|---:|
| BF16 | 5280 | 0 | 0 | 0 | 0 | 0 | 128 |
| INT8 | 2740 | .00501 | .03072 | .00794 | .01162 | .01382 | 122 |
| WHT4 | 1460 | .00809 | .05823 | .01407 | .03673 | .02928 | 119 |
| K8V4 | 2100 | .00477 | .03234 | .01919 | .02049 | .01920 | 120 |
| K8V5 | 2260 | .00440 | .02056 | .00508 | .02073 | .01269 | 123 |

The single-match advantage for K8V5 over INT8 is inconclusive. INT8 had
higher agreement on the dense W8 coding trace and lower math KL with W4.
The [community Qwen4 KV comparison](https://www.reddit.com/r/LocalLLM/comments/1yfjnrk/kv_precision_comparison_qwen4_35b_a3b_q4_k_xl/)
also favored Q8 on modified RustingStrata. Its Q4 and NVFP4 implementations
differ from this engine's WHT4.

### Long synthetic recall

One W4 worker at 262,144 capacity, greedy, no speculation. At each step
append a different six-digit code followed by distractor records. Query
the newest code, then restore the document before appending more records.
The last probe therefore spans about 131K tokens of separation. Throughput
covers only the newly appended chunk. Each mode returned the correct digits
at every length. K8V4 used Markdown bold at the middle length, violating
the six-digits-only format. This is a smoke test with one document.

| Total tokens before question | Expected | WHT4 input tok/s | K8V4 input tok/s |
|---:|---:|---:|---:|
| 32,612 | 799584 | 1144.7 | 1157.4 |
| 130,932 | 198336 | 1012.1 | 1004.6 |
| 262,005 | 296672 | 835.8 | 823.4 |
