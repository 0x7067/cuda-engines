# Reproducing the comparisons

Use three controls for a new optimization.

- Compare the original tensors with the exact conversion shipped in the pack.
- With the effective weights held fixed, compare the reference implementation
  with the candidate. Repeat with speculation disabled and enabled.
- Measure the same work on the GPU, even when parity fails. A fast result
  with changed output must be reported separately.

The [proof guide](../COVERAGE.md) lists each theorem's assumptions. Lean
checks mathematical properties of the algorithms, the recorded winners
and inequalities on the recorded times. The actual CUDA instructions,
compiler, device, timer and capture code remain outside the proof.

The [SM86 comparison](SPEEDUPS.md) holds the generation policy fixed
across builds. It includes fresh generations, forced-history logit
comparisons and the original checkpoint decisions. The [kernel measurements](KERNEL_SPEEDUPS.md)
cover the smaller synthetic cases. Both sets of logs are pinned in
[speedups.sha256](speedups.sha256) and enter `make check-proofs`.

## What matched the source

The inputs are the exact files in the linked SHA-256 manifests. Original
means the checkpoint for that particular fine-tune, before our packer.
Inkling already contains NVFP4 and MXFP8. Pi needs a reconstructed
adapter merge. All counts below use the same forced tokens. They count
agreement with the checkpoint's top-1 prediction, which can itself be wrong.

| Model and source revision | Native target comparison | Matching winners |
|---|---|---:|
| [Qwen3.8-27B](pi-base.sha256) `37561816e66b5b9153b1b64c10968c18c1e6f4a0` and [Pi adapter](pi-adapter.sha256) `3cad999e2b9ec72fea8d802cc286e4502adfa082` | [Pi AutoRound](pi.sha256), BF16 KV | 239/255 |
| [Terminal-RSI-27B](terminal-base.sha256) `dcee3ff8a4e59c8c852852f0cbdbe708e5ecd276` | [Terminal AutoRound](terminal.sha256), BF16 KV | 232/255 |
| [Cyber v3](cyber-base.sha256) `fb8b92b433716ddf222e09654bf1862a4e749e06` | Marlin W4/W8, BF16 KV | 230/255 |
| [Qwen4-35B-A3B](qwen4.sha256) `849378c8db0d4537b7c6731738147378729d8920` | Base W4, BF16 KV | 207/255 |
| [Qwen4 Unbound](unbound.sha256) `51d1db697eb4613ba5aa478d485f0df0feb06190` | v1.4 W4 and PLE W8, BF16 KV | 217/255 |
| [Swift](swift.sha256) `b4be5d497ee6c2ac6312aa32f88fdfead364422e` | W4 and PLE W8, BF16 KV | 205/255 |
| Same Swift source | Added W8 dense overlay, BF16 KV | 219/255 |
| Same Swift source | Added W8 dense overlay, K8V5 | 221/255 |
| [Inkling-2-Mini-Unbound v3](inkling.sha256) `14d5c3e1ced6140d2f150feb74e4c60f65be7bf5` | INT8 head, WHT4 global KV, BF16 sliding window | 124/128 |

See [all comparisons](COMPARISONS.md) for identical score rows, mean
KL divergence and the perplexity ratio on the forced continuations.
A [strict counterexample](DISAGREEMENTS.md) is enough to reject a universal
claim. It says nothing about which output a user would prefer.

### Swift trace row 52

| Same prefix, same vocabulary | Best token | Best score | Runner-up token | Highest other score |
|---|---:|---:|---:|---:|
| BF16 on CPU | 1698 | 18.625 | 13792 | 18 |
| Mixed W4/W8 reconstructed on CPU | 6851 | 18.125 | 10033 | 17.75 |
| Mixed W4/W8 with K8V5 on the 3090 | 6851 | 18.5 | 1698 | 18.375 |

The two CPU runs use the same Transformers code, full causal attention
and no speculative decoding. Reconstructing the converted weights alone
is sufficient to change the winner. Each number in this example is
checked against all 248,320 scores using exact integer arithmetic in
[Reference.lean](../Reference.lean). The extra numerical variation on
CUDA includes the cache codec and arithmetic differences.

The [Swift theorem](CheckWitness.lean) computes over all 744,960
binary32 values in these three rows. A [second theorem](CheckPairs.lean)
checks all 91 [strict disagreements](DISAGREEMENTS.md), including
both attained runner-up scores, across 44,615,096 values. Those pairs
include checkpoint, KV and historical build comparisons. Each file is
read as little-endian integer literals. [WordCap](../WordCap.lean)
proves that the integer operations check every field without carries
between adjacent scores. A separate scalar traversal checks the same
files. The SHA-256 pins and the byte readers connect the files to the
proofs. The kernel verifies the mathematical statements about the literals.

The [generation theorem](../Generation.lean) checks 54 comparisons,
covering both the original CPU control and the converted control for
27 prompt and pack combinations. It proves the reported prefix is the
longest matching prefix and every recorded run emits exactly the serial
IDs. For fixed prompts any deterministic score on those emitted IDs
is therefore unchanged from serial. That result does not score the
model's answers or establish how it will perform on other prompts.

## Quick checks

Run from the repository root with Lean 4.19.0 (`lean` and `leanc`),
GNU Make, Bash, a C++20 compiler, Python 3.11+ and NumPy. If needed,
pass `LEAN=/path/to/bin/lean` to Make. These checks run offline
without weights or a GPU.

```bash
make check-evidence
make check-history
python3 proofs/baselines/timing.py --report | diff -u proofs/baselines/PERFORMANCE.md -
```

`check-evidence` combines `check-static`, `check-proofs`, `check-baselines`
and `check-bindings`. It checks the Lean theorems and their dependencies,
recorded timing bounds and winner lists, Python regression tests, the
[performance table](PERFORMANCE.md) and C++ Marlin coordinates against
Lean. It compiles the [score reader](CheckRows.lean) and tests it on
[intact and damaged files](check_stream.py). The reader keeps one row
per input and compares the same bytes it used to check each winner.
It rejects a missing or extra byte, a nonfinite logit and a changed
losing score under the byte contract, even a change from +0 to −0.
The [fast score reader](../FastScores.lean) orders finite binary32
words using unsigned integers. Lean proves the result agrees with
the [exact reference](../Trace.lean) on every input. Byte-identical
pairs with equal proposed indices need only one winner scan.
`make check-speedup-rows SPEEDUP_DIR=/path/to/scores` replays both
orders of the fixed histories, the four serial continuations, the
two long prompts and the sparse verifier traces from the separate
[score archive](SPEEDUPS.md#reproduce-the-checks). The sparse trace
stores 11 rows of 248,320 little-endian BF16 words, 11 sampled
little-endian i32 IDs and one little-endian u64 RNG state per mode.
The order is K8V5, BF16, INT8, WHT4 and K8V4. The [observer](../../qwen4/tests/test_sparse_verifier.cpp)
writes it with `--record FILE` after the usual positional arguments.

`check-history` needs Git history through `3b511d3`. It maps all
80 commits in the [inventory](../HISTORY.md) and checks the distinct
versions of `model.cu`, `kernels.cu` and `weights.cu` against Git blobs.

### Checking the timing arithmetic in the Lean kernel

Use `make check-proofs PROOF_OUT=/tmp/Measurements.lean` with a new
output path to save the checked examples. Without this option Make
checks the same examples in a temporary directory. Each statement in
the file contains the actual integers read from the timing logs.
The [certificate](../Timing.lean) uses kernel reduction to check the
strict inequality on those integers. Its conclusion applies to any
equal positive workload, subject to the stated rounding allowance.
An interval has two statements. The inverse comparison bounds the
opposite endpoint. A lower bound below one can describe a slowdown.

For example, `Timing.Bound xs ys 105 100 10 4` requires ten samples
in each list. It compares every duration in `xs` with every duration
in `ys`, allowing half a printed unit for each of four summands on
both sides. A proof gives a ratio strictly above 1.05 for all 100
pairs. `Timing.Aggregate` instead handles rounded per-prompt rates.
For captures with saved IDs, `Timing.Compared` combines a bound with
equality of the recorded prediction vectors to one reference. Its last
field, `perVector`, says how many timing samples share each vector.
It is one for the [Qwen3.8 generation rechecks](timings/recheck/),
[draft trials](DRAFT.md), [Unbound suffix replay](UNBOUND-SUFFIX.md),
[Terminal dispatch tests](TARGET.md) and the
final Inkling sweep. The historical observers print one vector per
build and order, checking five timed repeats internally. The second
statement on each [historical repeat](REPEATS.md) uses one archived
score vector per build for ten measurements. Both recording orders
must match the same archived score digest.

`Timing.AgainstSource` adds a separate CPU checkpoint vector and a
count of matching predictions. For every recorded vector in both runs
it proves the **same positions** match the checkpoint. This also proves
that the differences from the checkpoint were already present in the
reference. See [Qwen3.8](GREEDY.md) and [Inkling](CONTINUATIONS.md) for
the forced histories. Exact agreement at all positions would require
the match count to equal the vector width.

The proof checks arithmetic. The recorder, inputs, GPU, clock and
workload matching remain separate trust assumptions.

To recheck a saved file using just GNU Make, Bash, Lean and the Python
standard library, run the following from the repository root.

```bash
make check-certificate CERTIFICATE=/tmp/Measurements.lean
make check-certificate CERTIFICATE=/tmp/MyChange.lean CERTIFICATE_SHA256="$expected_digest"
```

The [reader](certificate.py) extracts closed numerical arguments,
discards the comments and reconstructs each proof using the local
definitions. The Lean kernel checks every statement that is present.
Use an independently retained SHA-256 digest to check the entire file,
including the order and labels. Without one, dropping a whole statement
and its label leaves a smaller set of claims. Rerun `check-pair` with the
original captures to verify the inputs, build hashes and score bytes.

`timing.py` prints the original measurements by default. `--report`
regenerates the table including the [rechecks](timings/recheck/).
`--check-report` checks the same table during `make check-baselines`.
Use `--suite NAME --data FILE` for a fresh run. Adding
`--require-speedup 'Pi MTP4'` to the Pi timing command checks its median
rate. The candidate gate below applies the stricter all-pairs test.

### Portable evidence

In the extracted bundle, run `make check-portable` from the root
to run `check-evidence` and the numerical checks below. The
bundle omits model weights and uses no GPU. To run from a checkout,
pass `EVIDENCE=/absolute/path/to/evidence`.

Set `EVIDENCE` to the extracted evidence directory. These targets check
three complete score vectors for Swift row 52, the CPU and CUDA rows at
the first greedy divergence of each generation, 91 strict disagreements
(including both runner-up scores), 40 Swift prefill rows with 320 timings,
18 embedding comparisons from 12 BF16 files, 2,240 sparse attention rows,
260 long-prompt score rows, [four fast-verifier counterexamples](FAST-VERIFY.md),
[repeated historical prefix scores](REPEATS.md) and all 132 rows
of the representative [Terminal dispatch capture](TARGET.md).
A passing check reproduces
the measured results, including the 11 vision comparisons below 0.995.

```bash
make check-row SWIFT_CONTROL_DIR="$EVIDENCE/swift"
make check-generation-rows FIRST_DIR="$EVIDENCE/first" \
    CONTINUATION_FIRST_DIR="$EVIDENCE/moe" FAST_DIR="$EVIDENCE/fast"
make check-disagreements ROW_DIR="$EVIDENCE/strict"
make check-prefill-rows PREFILL_DIR="$EVIDENCE/prefill"
make check-vision VISION_DIR="$EVIDENCE/vision"
make check-sparse SPARSE_DIR="$EVIDENCE/sparse"
make check-qsa-decode QSA_DECODE_DIR="$EVIDENCE/qsa-decode"
make check-repeat-rows REPEAT_DIR="$EVIDENCE/repeats"
make check-dispatch-rows DISPATCH_DIR="$EVIDENCE/dispatch"
```

`check-generation-rows` runs `check-first`, `check-continuation-first`
and `check-fast`, then checks a [kernel proof](CheckFirst.lean) over
21,659,112 binary32 values. Nine of the 80 rows in the first two sets
have a tied maximum. [FirstChoice](../FirstChoice.lean) checks that
no lower ID attains the maximum. The four fast-verifier differences
have strict winners on both sides.

### Full recordings

Set `RUN` to the existing capture root, with a directory for each model.
Each Qwen trace contains 127 little-endian binary32 rows. A panel has four
independent prompts in order — Python, JSON, Portuguese and arithmetic.
Prefill ends one token before the end of each prompt. The next 32 forced
inputs start with its last token and predict the last 32 IDs on that line.
The Qwen vocabulary has 248,320 entries. Inkling uses its own 200,058-token
vocabulary and panel. [Input hashes](panels.sha256) pin every sequence.
The winner uses lowest-ID tie breaking. Byte comparisons include signed
zeros. Non-finite scores fail verification.

```bash
make check-controls CONTROL_DIR="$RUN"
make check-witness SWIFT_CONTROL_DIR="$RUN/swift"
make check-revisions REVISION_DIR="$RUN/archive/revisions"
make check-panels PANEL_DIR="$RUN/archive/targets"
make check-paired PAIRED_DIR="$RUN/archive"
make check-swift-history SWIFT_HISTORY_DIR="$RUN/archive/swift-history"
make check-prefill PREFILL_DIR="$RUN/archive/prefill"
make check-greedy GENERATION_DIR="$RUN/archive/refresh"
make check-continuations CONTINUATION_DIR="$RUN/archive/post"
```

| Capture | Score rows | Other checks |
|---|---:|---|
| [Source and packed controls](COMPARISONS.md) | 11,094 | 87 files, 135 comparisons |
| [Qwen4 history](REVISIONS.md) | 13,260 | 26 builds, 25 distinct targets, 2 KV modes, 104 timing bounds |
| [Qwen3.8 and Inkling history](PANEL-HISTORY.md) | 4,736 | 16 Qwen builds, 17 Inkling builds, 4 isolated Qwen controls, 74 bounds |
| [Paired reductions](PAIRED.md) | 1,056 | Both orders, 4 prefill and 128 decode rows per capture, 8 bounds |
| [Swift history](SWIFT-HISTORY.md) | 3,060 | 6 builds, 2 KV modes, 28 comparisons |
| [Swift prefill](PREFILL.md) | 40 | 30 bounds and 16 trace and panel file hashes in addition to the portable checks |
| [Greedy generation](GREEDY.md) | 2,304 | 9 files, 24 CPU comparisons and 7,680 IDs from measured trials, including 120 prefill predictions |
| [Qwen4 and Inkling continuations](CONTINUATIONS.md) | 6,261 | 12 files, 30 CPU comparisons and 8,966 generated IDs |

To recover the portable disagreement rows, choose a new `FRESH_ROWS`
directory under an existing parent. The last input is the six-build
Swift history.

```bash
python3 proofs/baselines/disagreements.py "$FRESH_ROWS" --extract \
  "$RUN" "$RUN/archive/revisions" "$RUN/archive/targets" "$RUN/archive/swift-history"
make check-disagreements ROW_DIR="$FRESH_ROWS"
```

The full checks walk every indexed score row in Lean. `check-witness`
extracts row 52 from three complete Swift traces. Targets with pinned
timings require the original clock readings. Use the `--record` commands
below to write fresh results for review. Keep the pinned files intact.

## Weight audit

Start a new capture in Bash. Use absolute paths and keep the variables
and functions below in the same shell. Set `DEV` to the parent of
`model-cache` and `llama-serving` (on `denguinho-server`, `/data/development`).
Set the source variables passed to `check_source` to the corresponding
local checkpoint directories. Each manifest is relative to its own
directory. The [pack list](packs.sha256) is relative to `DEV`. Compare
both before replay. No checker executes checkpoint code or unpickles
the draft vocabulary.

```bash
set -euo pipefail
P=$PWD/proofs/baselines
PANEL="$P/panel.i32.txt"
Q="$DEV/llama-serving/qwen-cuda"
I="$DEV/llama-serving/inkling-cuda"
C="$DEV/model-cache/qwen4"
Q4="$DEV/llama-serving/qwen4-cuda"
PI_BIN="$Q/qwen3.8-pi.qbin"
TERM_BIN="$Q/terminal-rsi-27b.qbin"
CYBER_BIN="$Q/qwen3.8-27b-cyber.qbin"
BASE_BIN="$C/qwen4-35b-a3b-w4.qbin"
UNBOUND_BIN="$C/qwen4-35b-a3b-unbound-v1.4-w4-ple-w8.qbin"
SWIFT_BIN="$C/swift-qwen4-35b-a3b-w4-ple-w8.qbin"
INK_BIN="$I/inkling-2-mini-unbound-v3.ibin"
VOCAB="$PI_W4/mtp_draft_vocab_ids.pt"

(cd "$DEV" && sha256sum -c "$P/packs.sha256")
check_source() { (cd "$1" && sha256sum -c "$P/$2.sha256"); }
check_source "$PI_BASE" pi-base
check_source "$PI_ADAPTER" pi-adapter
check_source "$PI_W4" pi
check_source "$TERMINAL" terminal-base
check_source "$TERM_W4" terminal
check_source "$CYBER" cyber-base
check_source "$BASE" qwen4
check_source "$UNBOUND" unbound
check_source "$SWIFT" swift
check_source "$INK" inkling
check_source "$DFLASH" dflash
```

Keep packs and model caches under `"$DEV/model-cache"` or
`"$DEV/llama-serving"`. Never put them on the root OS disk or duplicate a
pack for timing. Check free space against the node's reclaim threshold
and other consumers before allocating a run. The 15% example below only
budgets pending writes for the 87 controls on each filesystem. Increase
it as needed. Allow extra space for sources, compiled objects and fixtures.

| Files | Additional space in decimal GB, rounded up |
|---|---:|
| 87 controls | 10.95 |
| Swift W8 overlay | 1.43 |
| Build history including isolated, paired and Swift runs | 21.45 |
| Swift prefill | 2.07 |
| Greedy generation | 2.29 |
| Qwen4 and Inkling continuations, including first differences | 6.25 |
| Sparse, long-prompt and approximate verifier fixtures | 0.38 |
| A new Qwen4 comparison in both orders | 2.04 |

```bash
df -h "$DEV/model-cache"
RUN=$(mktemp -d "$DEV/model-cache/replay.XXXXXXXX")
BUILDS="$RUN/builds"
ARCH="$RUN/archive"
LOG="$RUN/timings"
G="$ARCH/refresh"
POST="$ARCH/post"
mkdir -p "$BUILDS" "$G" "$LOG" "$RUN/proposals" "$POST"/{inkling,swift,qwen4,unbound}
python3 "$P/controls.py" "$RUN" --prepare --reserve-percent 15
python3 qwen4/experiments/swift-gptq/dense.py "$RUN/swift" --root "$SWIFT"
python3 qwen4/experiments/swift-gptq/dense.py "$RUN/swift" --check
python3 "$P/check_pack.py" "$PI_W4" "$PI_BIN" --draft-ids "$VOCAB"
python3 "$P/check_pack.py" "$TERM_W4" "$TERM_BIN" --draft-ids "$VOCAB"
python3 "$P/check_pack.py" "$BASE" "$BASE_BIN"
python3 "$P/check_pack.py" "$UNBOUND" "$UNBOUND_BIN"
python3 "$P/check_pack.py" "$SWIFT" "$SWIFT_BIN" --dense "$RUN/swift/dense.w8"
python3 "$P/check_pack.py" "$INK" "$INK_BIN"
python3 "$P/check_extras.py" "$INK" --dspark "$INK_BIN" \
  --vision "$I/inkling-2-mini-unbound-v3.vbin"
python3 "$P/check_extras.py" "$PI_BASE" --vision "$Q/qwen3.8-vision.vbin"
python3 "$P/check_extras.py" "$BASE" --vision "$Q4/qwen4-35b-a3b-vision.vbin"
python3 "$P/check_extras.py" "$DFLASH" --dflash "$Q/qwen3.8-27b-dflash2.dfbin"
```

- Pi and Terminal each matched 985 entries (15,823,285,248 payload
  bytes) including the draft. The packed Marlin layout is compared
  to its actual AutoRound source. The calibration is lossy.
  The CPU AutoRound control reads embedding scales in their stored
  type. Where that type is FP16, the engine rounds the scales to BF16
  before multiplication. This difference is part of the comparison.
- Pi's original merged BF16 file was unavailable. The CPU control
  rebuilds it from 256 LoRA pairs. It evaluates `W + 2·B·A` in FP32
  and rounds to BF16, with rank 32 and alpha 64. The materialized
  historical merge may have rounded differently.
- Cyber v3 has a BF16 source and native pack. The calibrated W4
  intermediate available in older archives belongs to v2. It fails an
  embedding comparison. [Cyber reconstruction](qwen_native.py) verified
  473 raw, W8 and MTP entries. It compares 512 calibrated W4 entries
  numerically. 24,008,462,025 of 24,326,963,200 reconstructed BF16
  values differed from source, with maximum absolute difference 0.296875.
  There is no exact conversion claim for those entries.
- The Qwen4 audit checked 1,529 entries including MTP against 1,133
  tensors per checkpoint, plus Swift's separate W8 overlay. Base has
  29,828,561,688 payload bytes. Swift and Unbound have 40,068,791,064
  each. Codes, scales and permutations match the conversion. For base,
  54,793,092,859 of 54,933,520,384 reconstructed W4 values changed
  and 1,393,627,946 of 1,404,829,696 W8 values changed. All three PLE
  lookup buffers in each source match its configuration exactly.
- Inkling matched 534 target entries (18,427,003,136 bytes), plus 59
  DSpark entries (426,164,032 bytes). The source head is quantized to
  INT8. The 20,384,317,440 NVFP4 and 4,076,863,488 MXFP8 products
  all fit BF16 exactly, with E8M0 scale codes 113–118. Accumulation
  order is a separate question. The auxiliary audit checked 66 Qwen3.8 DFlash entries and
  333, 333 and 422 vision tensors for Qwen3.8, Qwen4 and Inkling.
  The Qwen4 DFlash source is pinned separately in the pack list.

## CPU checkpoints and packed controls

The captures used Python 3.12, NumPy 2.5.5, PyTorch 2.15.0 and
Transformers 5.27.1, with local safetensors. Check the model and
transformers revisions before interpreting differences. External
libraries, BF16 reduction order, attention implementations and
thread counts can affect the scores. Run one large replay at a time.
The pack audits and result checkers also ran with NumPy 2.3.5.

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python3 "$P/pi_replay.py" "$PI_BASE" "$RUN/pi" --adapter "$PI_ADAPTER"
python3 "$P/pi_replay.py" "$PI_BASE" "$RUN/pi" --autoround "$PI_W4"
python3 "$P/pi_replay.py" "$TERMINAL" "$RUN/terminal" --bf16
python3 "$P/pi_replay.py" "$TERMINAL" "$RUN/terminal" --autoround "$TERM_W4"
python3 "$P/pi_replay.py" "$CYBER" "$RUN/cyber" --bf16
python3 "$P/pi_replay.py" "$CYBER" "$RUN/cyber" --pack "$CYBER_BIN" --draft-ids "$VOCAB"
python3 "$P/replay.py" "$BASE" "$RUN/qwen4"
python3 "$P/replay.py" "$BASE" "$RUN/qwen4" --pack "$BASE_BIN"
python3 "$P/replay.py" "$UNBOUND" "$RUN/unbound"
python3 "$P/replay.py" "$UNBOUND" "$RUN/unbound" --pack "$UNBOUND_BIN"
python3 "$P/replay.py" "$SWIFT" "$RUN/swift"
python3 "$P/replay.py" "$SWIFT" "$RUN/swift" --pack "$SWIFT_BIN"
python3 "$P/replay.py" "$SWIFT" "$RUN/swift" --pack "$SWIFT_BIN" --dense "$RUN/swift/dense.w8"
python3 "$P/inkling_replay.py" "$INK" "$INK_BIN" "$RUN/inkling"
```

## Real GPU comparisons

Use one exclusive RTX 3090 with CUDA 13.2. On `denguinho-server` arrange
an idle window, confirm `apps/llama` has unloaded the model and check
`nvidia-smi` before every load. Never run two full models at once. The
helper below checks for compute processes. It cannot reserve the GPU or
prevent the service from reloading. Stop if the GPU becomes busy. Restore
and verify Unbound v1.4 at the end of **each** window, including on error.
None of these scripts administer Kubernetes. Build the probes ahead of
time and run `make check` before loading any full model.

```bash
run_exclusive() {
    local processes
    processes=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader) || return 1
    if [[ -n $processes ]]; then
        printf 'GPU busy, compute PIDs %s\n' "$processes" >&2
        return 1
    fi
    nvidia-smi --query-gpu=name,memory.free,power.limit --format=csv >&2 || return 1
    "$@"
}
make all
make -C qwen build/test_reference build/test_dflash_integration build/bench_draft
make -C qwen4 build/sweep_swift build/test_verifier build/test_sparse_replay \
    build/test_sparse_verifier build/bench_qsa_decode build/test_mtp_state \
    build/test_paged_replay build/bench_batch_decode build/test_fast_verify build/bench_qsa_select \
    build/test_worker_dflash build/bench_suffix
make -C inkling build/test_greedy
qwen4/build/sweep_swift --panel-ids "$Q4/tokenizer.json" | diff -u "$PANEL" -
nvidia-smi
run_exclusive make check
run_exclusive make check-racecheck  # set SANITIZER=/path/to/compute-sanitizer if needed
```

### Qwen3.8

`--trace-greedy` writes the forced BF16 KV scores and a separate
`serial.greedy` from four free-running prompts. Use `--trace-only` in
its place if skipping generation. They share output names. `--codecs`
adds INT8 and WHT4. `--audit` independently exercises rollback and
times five alternating pairs with MTP disabled and at depth four. It
prints 40 generated sequences per pack, including the first prediction.
Decode timing excludes the first prediction on each prompt.

```bash
QTEST=qwen/build/test_reference
for name in pi terminal cyber; do
    case $name in
        pi) pack=$PI_BIN ;;
        terminal) pack=$TERM_BIN ;;
        cyber) pack=$CYBER_BIN ;;
    esac
    run_exclusive "$QTEST" "$pack" "$RUN/$name" "$PANEL" --trace-greedy
    mkdir "$G/$name"
    ln "$RUN/$name/tokens.i32" "$RUN/$name/native.panel" "$RUN/$name/serial.greedy" "$G/$name/"
    run_exclusive "$QTEST" "$pack" "$RUN/$name" "$PANEL" --codecs \
        | tee "$LOG/$name-codecs.log"
    run_exclusive "$QTEST" "$pack" --audit "$PANEL" | tee "$LOG/$name.log"
    grep '^generated ' "$LOG/$name.log" > "$LOG/$name.tokens"
    grep -E '^(Qwen (pair=|greedy EXACT,)|median tokens/s )' "$LOG/$name.log" > "$LOG/$name.txt"
    python3 "$P/timing.py" --suite "$name" --data "$LOG/$name.txt"
done
for k in 0 4; do
    run_exclusive qwen/build/qwen-cuda --qbin "$PI_BIN" --ctx 32768 --kv-cache bf16 \
        --mtp "$k" --verify-golden
done
run_exclusive qwen/build/test_dflash_integration "$TERM_BIN" "$Q/qwen3.8-27b-dflash2.dfbin"
for cache in bf16 int8 wht4; do
    run_exclusive qwen/build/test_batch_retirement "$TERM_BIN" "$PANEL" "$cache"
done
```

The Pi golden fixtures check known answers and a first-token log
probability tolerance. Full-vocabulary checks use the captured rows.
The batch tests use a separate 4,096-token engine with eight prefix
slots and a small host spill pool. They compare retired checkpoint bytes
and resumed tokens for two to four requests. They also test full pools,
mixed MTP settings, penalties, queued logprobs and a forced restore
failure. The mixed host and GPU restore scenarios run in BF16 KV.

For the [DFlash and suffix controls](DRAFT.md), start a fresh process
when changing drafters. Keep the two process orders in separate files.
Each command checks its own generations. The report also compares
every ID to the saved serial CUDA histories in [greedy.tsv](greedy.tsv).

```bash
mkdir "$LOG/draft"
for name in pi terminal cyber; do
    case $name in
        pi) pack=$PI_BIN ;;
        terminal) pack=$TERM_BIN ;;
        cyber) pack=$CYBER_BIN ;;
    esac
    for order in forward reverse; do
        model="$Q/qwen3.8-27b-dflash2.dfbin"
        arms=(- "$model")
        if [[ $order == reverse ]]; then arms=("$model" -); fi
        for arm in "${arms[@]}"; do
            run_exclusive qwen/build/bench_draft "$pack" "$PANEL" "$arm" "$order" \
                | grep -E '^(choices |draft (forward|reverse) )' >> "$LOG/draft/$name-$order.txt"
        done
    done
done
python3 "$P/draft.py" --data "$LOG/draft"
```

### Inkling

The first five cases use `pair=0`. Keep them in the log and select
only the 15 measured pairs for the timing checker. `--boundaries` covers
the model API's zero-output request, context reserve, cancellation,
reasoning cutoffs and two explicit stop tokens. For each of 16 nonempty
cases the test compares the committed convolutions and four draft taps,
then continues twice without resetting. All 32 rows of 200,058 scores
matched byte for byte. A separate sampled test compares `top_k=1` with
greedy and checks a fixed seed twice on each of the host and GPU paths.

```bash
run_exclusive inkling/build/test_greedy "$INK_BIN" "$INK/tokenizer.json" \
    "$P/inkling.i32.txt" "$RUN/inkling/native.panel" --bench --continuations "$POST/inkling" \
    | tee "$LOG/inkling.log"
grep -E '^(python|portuguese|arithmetic) EXACT greedy=.* pair=[1-5] ' \
    "$LOG/inkling.log" > "$LOG/inkling.txt"
python3 "$P/timing.py" --suite inkling --data "$LOG/inkling.txt"
run_exclusive inkling/build/test_greedy "$INK_BIN" "$INK/tokenizer.json" --boundaries
```

### Qwen4

The [Unbound suffix probe](UNBOUND-SUFFIX.md) uses two static workers
and one active request. The final pass compares seeded sampling with
and without suffix lookup. Retain the raw records even for a slowdown.

```bash
run_exclusive qwen4/build/bench_suffix "$UNBOUND_BIN" "$P/continuations.tokens" \
    | grep -E '^(suffix_trial |suffix_parity )' > "$LOG/unbound-suffix.txt"
python3 "$P/unbound_suffix.py" --data "$LOG/unbound-suffix.txt"
```

The sweep records K8V5 and BF16 scores. The verifier adds INT8, WHT4
and K8V4. Run Swift with and without its extra W8 dense weights.
For a single-load recheck, replace the sweep and both verifier
invocations for a given pack with `test_verifier PACK PANEL [dense.w8]
--all-kv EVAL_DIR` using a fresh directory containing `tokens.i32`.
That run captures and tests all five cache formats.

```bash
for name in qwen4 unbound swift; do
    case $name in
        qwen4) pack=$BASE_BIN ;;
        unbound) pack=$UNBOUND_BIN ;;
        swift) pack=$SWIFT_BIN ;;
    esac
    run_exclusive qwen4/build/sweep_swift "$pack" "$RUN/$name" "$Q4/tokenizer.json" --trace
    run_exclusive qwen4/build/test_verifier "$pack" "$PANEL" | tee "$LOG/$name.log"
    run_exclusive qwen4/build/test_verifier "$pack" "$PANEL" --codecs "$RUN/$name" \
        | tee "$LOG/$name-codecs.log"
done
run_exclusive qwen4/build/sweep_swift "$SWIFT_BIN" "$RUN/swift" "$Q4/tokenizer.json" --trace-dense
run_exclusive qwen4/build/test_verifier "$SWIFT_BIN" "$PANEL" "$RUN/swift/dense.w8" \
    | tee "$LOG/swift-dense8.log"
run_exclusive qwen4/build/test_verifier "$SWIFT_BIN" "$PANEL" "$RUN/swift/dense.w8" \
    --codecs "$RUN/swift" | tee "$LOG/swift-dense8-codecs.log"
```

Compare the [verifier log](verifiers.txt) across both Qwen families.
Each of 29 configurations checks 56 cases and 364 BF16 rows, including
full acceptance, forced rollback and two subsequent tokens. Keep these
checks separate from end-to-end generation.

```bash
for name in pi terminal cyber qwen4 unbound swift swift-dense8; do
    awk -v name="$name" -v mode=bf16 '
        /^kv-(int8|wht4) 127 / { mode = substr($1, 4) }
        /^Qwen4 .* Radix QSA / { mode = $2 }
        /^Verifier widths / { print name, mode, $0 }
    ' "$LOG/$name.log" "$LOG/$name-codecs.log"
done | LC_ALL=C sort > "$LOG/verifiers.txt"
diff -u "$P/verifiers.txt" "$LOG/verifiers.txt"
```

### Workers, sparse attention and proposal history

Run each command only in an exclusive GPU window. The [paged worker
checks](WORKERS.md) use the four fixed histories. The [sparse
checks](SPARSE.md) first generate a 2,050-token code prompt that also
drives the MTP state probe. The resulting `prompt.i32` is a flat,
little-endian array, distinct from the text panel. The deliberate pool
exhaustions are expected. Check the exit status and final retry result.

```bash
SP="$ARCH/new-sparse"
run_exclusive qwen4/build/test_sparse_replay "$UNBOUND_BIN" "$RUN/unbound" "$SP" "$Q4/tokenizer.json" \
    | tee "$LOG/sparse.log"
for name in qwen4 unbound swift dense; do
    extra=()
    case $name in
        qwen4) pack=$BASE_BIN ;;
        unbound) pack=$UNBOUND_BIN ;;
        swift) pack=$SWIFT_BIN ;;
        dense) pack=$SWIFT_BIN; extra=("$RUN/swift/dense.w8") ;;
    esac
    run_exclusive qwen4/build/test_paged_replay "$pack" "$PANEL" "${extra[@]}" --snapshots \
        2>&1 | tee "$LOG/pages-$name.log"
    run_exclusive qwen4/build/bench_batch_decode "$pack" "$PANEL" "${extra[@]}" \
        | tee "$LOG/batch-$name.log"
    run_exclusive qwen4/build/test_sparse_verifier "$pack" "$SP/code/prompt.i32" "${extra[@]}" \
        | tee "$LOG/sparse-$name.log"
    if [[ $name == qwen4 || $name == unbound ]]; then
        run_exclusive qwen4/build/test_mtp_state "$pack" "$SP/code/prompt.i32" \
            2>&1 | tee "$LOG/mtp-$name.log"
    fi
done
run_exclusive qwen4/build/bench_qsa_select | tee "$LOG/qsa.txt"
qwen4/build/test_sparse_replay --long-prompts "$Q4/tokenizer.json" "$ARCH/long-inputs"
mkdir "$ARCH/qsa-decode"
for n in 4096 16384; do
    run_exclusive qwen4/build/bench_qsa_decode "$UNBOUND_BIN" "$ARCH/long-inputs/$n.i32" \
        "$ARCH/qsa-decode/$n" | tee "$LOG/qsa-$n.log"
done
```

The committed negative observations used the probes in `cd5c5e0` with
the earlier engine. Do not run a stale batch graph after replacing a
worker. The final test checks that the old graph is ineligible **before**
submitting another batch. The [worker report](WORKERS.md) is regenerated
from the observation lines with `python3 "$P/workers.py" --report`.

### Qwen4 and Inkling greedy continuations

Use the Inkling output from the preceding `--bench --continuations` run.
The serial control writes a full FP32 score row for each emitted token
by widening the BF16 bits. No packed model is copied.

```bash
DF2="$DEV/model-cache/qwen4-dflash2"
run_exclusive qwen4/build/test_worker_dflash "$SWIFT_BIN" "$PANEL" "$RUN/swift/dense.w8" "$DF2"
for name in qwen4 unbound swift; do
    gpu=()
    cpu=()
    case $name in
        qwen4) pack=$BASE_BIN; src=$BASE ;;
        unbound) pack=$UNBOUND_BIN; src=$UNBOUND ;;
        swift) pack=$SWIFT_BIN; src=$SWIFT
               gpu=("$RUN/swift/dense.w8" "$DF2"); cpu=(--dense "$RUN/swift/dense.w8") ;;
    esac
    run_exclusive qwen4/build/sweep_swift "$pack" "$POST/$name" "$Q4/tokenizer.json" \
        --continuations "${gpu[@]}"
    python3 "$P/replay.py" "$src" "$POST/$name" --continuations "$name"
    python3 "$P/replay.py" "$src" "$POST/$name" --continuations "$name" --pack "$pack" "${cpu[@]}"
done
python3 "$P/inkling_replay.py" "$INK" "$INK_BIN" "$POST/inkling" --continuations
python3 "$P/compare_continuations.py" "$POST" --record "$RUN/proposals/moe"
diff -u "$P/continuations.tokens" "$RUN/proposals/moe/continuations.tokens"
make check-continuations CONTINUATION_DIR="$POST"
make check-continuation-first CONTINUATION_FIRST_DIR="$RUN/proposals/moe/first"
```

The optional [fast verifier](FAST-VERIFY.md) compares the first 128 IDs
of each Swift run. Its exit status checks that each implementation
repeats its own result. The cross-implementation differences are measured
explicitly. Check the four strict witnesses against the serial scores.

```bash
run_exclusive qwen4/build/test_fast_verify "$SWIFT_BIN" "$RUN/swift/dense.w8" "$DF2" \
    "$RUN/proposals/moe/continuations.tokens" "$ARCH/fast" | tee "$LOG/fast.log"
python3 "$P/fast_verify.py" --rows "$ARCH/fast" --serial "$POST/swift/serial.decode"
make check-fast FAST_DIR="$ARCH/fast"
```

### Generation and kernel timings

The legacy Swift qualification sweep reads WHT4 as `dense8.f32`. Add a
relative link to the corresponding `dense8-wht4.f32` trace and check
the reference hashes before running it.

```bash
(
    cd "$RUN/swift"
    ln -s dense8-wht4.f32 dense8.f32
    awk '$2 == "tokens.i32" || $2 == "dense.w8" || $2 ~ /^dense8.*[.]f32$/' \
        "$P/swift-native.sha256" "$P/swift-eval.sha256" | sha256sum -c -
)
run_exclusive qwen4/build/sweep_swift "$SWIFT_BIN" "$RUN/swift" "$Q4/tokenizer.json" \
    --qualify "$DEV/model-cache/qwen4-dflash2" | tee "$LOG/swift-qualify.log"
grep -E 'suffix EXACT|IDs \+ RNG EXACT' "$LOG/swift-qualify.log" > "$LOG/swift.txt"
for name in unbound qwen4; do
    pack=$UNBOUND_BIN
    if [[ $name == qwen4 ]]; then pack=$BASE_BIN; fi
    run_exclusive qwen4/build/qwen4-cuda --qbin "$pack" --tokenizer "$Q4/tokenizer.json" \
        --ctx 8192 --kv-cache k8v5 --radix-qsa --bench-suite | tee "$LOG/$name-suite.log"
    sed -n 's/^[[:space:]]*\(MTP .*depth=.*\)/\1/p' "$LOG/$name-suite.log" > "$LOG/$name.txt"
done
run_exclusive qwen4/build/test_kernels --bench-keys \
    | grep -E '^(DFlash 2 draft |key_sample |vocab=)' > "$LOG/keys.txt"
run_exclusive qwen/build/test_decode_exact --bench-pairs \
    | grep -E '^(Paired sums vs separate,|threads=)' > "$LOG/paired.txt"
for name in swift unbound qwen4 keys paired; do
    python3 "$P/timing.py" --suite "$name" --data "$LOG/$name.txt"
done
```

### CPU replay of the generated tokens

Release the GPU and restore serving first. Each CPU run sees the same
prompt and the serial CUDA continuation. The histories coincide through
the first different choice. Later rows measure agreement on the forced
CUDA history. The six replays cover two sets of weights per pack.

```bash
python3 "$P/pi_replay.py" "$PI_BASE" "$G/pi" --greedy --adapter "$PI_ADAPTER"
python3 "$P/pi_replay.py" "$PI_BASE" "$G/pi" --greedy --autoround "$PI_W4"
python3 "$P/pi_replay.py" "$TERMINAL" "$G/terminal" --greedy --bf16
python3 "$P/pi_replay.py" "$TERMINAL" "$G/terminal" --greedy --autoround "$TERM_W4"
python3 "$P/pi_replay.py" "$CYBER" "$G/cyber" --greedy --bf16
python3 "$P/pi_replay.py" "$CYBER" "$G/cyber" --greedy --pack "$CYBER_BIN" --draft-ids "$VOCAB"
python3 "$P/results.py" "$RUN" --record "$RUN/proposals/controls"
python3 "$P/greedy.py" "$G" --timings "$LOG" --record "$RUN/proposals/greedy"
```

`--timings` must name the directory with this run's `pi.tokens`,
`terminal.tokens` and `cyber.tokens` when recording. Compare the fresh
IDs directly against the saved recheck as a separate reproducibility
test. The Make targets check the pinned scores and run Lean.

```bash
for name in pi terminal cyber; do
    cmp "$LOG/$name.tokens" "$P/timings/recheck/$name.tokens"
done
make check-greedy GENERATION_DIR="$G"
make check-first FIRST_DIR="$RUN/proposals/greedy/first"
make check-controls CONTROL_DIR="$RUN"
make check-witness SWIFT_CONTROL_DIR="$RUN/swift"
```

## Vision

Build the same probe against the vision ABI at `ce87479` and `a55a69c`.
Generate the deterministic gradient fixtures with CPU and CUDA PyTorch.
Run the CPU step first. Use a fresh exclusive window for the CUDA
reference and probes, following the GPU checks above.

```bash
for tag in ce87479 a55a69c; do
    mkdir "$BUILDS/vision-$tag"
    git archive "$tag" common qwen inkling qwen4 | tar -x -C "$BUILDS/vision-$tag"
    bash "$P/build_vision.sh" "$BUILDS/vision-$tag" "$BUILDS/probe-$tag"
done

vision_fixtures() {
    local device=$1
    shift
    mkdir -p "$RUN/vision/$device"
    "$@" python3 qwen/tests/vision_reference.py "$PI_BASE" --device "$device" \
        --save "$RUN/vision/$device/qwen.bf16"
    "$@" python3 qwen/tests/vision_reference.py "$BASE" --device "$device" \
        --save "$RUN/vision/$device/qwen4.bf16"
    "$@" python3 qwen/tests/vision_reference.py "$INK" --device "$device" \
        --save "$RUN/vision/$device/inkling.bf16"
}
vision_fixtures cpu
run_exclusive make check
vision_fixtures cuda run_exclusive
run_exclusive python3 "$P/vision_pair.py" "$BUILDS/probe-ce87479" "$BUILDS/probe-a55a69c" \
    "$RUN/vision/pair" "$RUN/vision/cpu" "$Q/qwen3.8-vision.vbin" \
    "$Q4/qwen4-35b-a3b-vision.vbin" "$I/inkling-2-mini-unbound-v3.vbin" \
    --require-exact qwen qwen4 | tee "$LOG/vision.txt"
python3 "$P/timing.py" --suite vision --data "$LOG/vision.txt"
make check-vision VISION_DIR="$RUN/vision"
```

The timing command reads the fresh probes. `check-vision` compares
the captured embedding hashes and metrics with the pinned files.

[Vision results](VISION.md) preserve the 0.995 minimum row cosine
threshold. Qwen3.8 passes against both upstream runs. Qwen4's old and
new encoders agree byte for byte with each other and both miss that
threshold. The CPU and CUDA upstream references themselves have minimum
row cosine 0.6721016. Inkling's optimized embeddings changed and also
miss the threshold. Passing individual projection tests does not guarantee
equivalence of the whole encoder.

## Replaying Git revisions

The [revision list](revisions.list) names every tested commit.
See the [combined results](HISTORY-RESULTS.md) for the classification
of each series and the transitions that passed the timing screen. All
of those transitions have [two-order repeats](REPEATS.md).
[History checks](history.py) use identities of the target translation
units. Two Qwen4 snapshots share those units. Changes to headers,
compiler flags, HTTP code, specialized draft paths and appliance or
vision code can require additional controls.

For the shared Qwen4 target sources at `ce87479` and `1a90a20`, we
compared host `.text` and the device section names and instruction
words separately. The commands below produce four equal pairs of
digests after building the two revisions. They omit relocation data,
other sections, other translation units and the final link.

```bash
CUDA_ROOT=${CUDA_ROOT:-$(awk '$1=="CUDA_ROOT" {print $3; exit}' qwen4/Makefile)}
for tag in ce87479 1a90a20; do
    for obj in "$BUILDS/qwen4-$tag"/qwen4/build/{kernels,model}.o; do
        objcopy -O binary -j .text "$obj" /dev/stdout | sha256sum
        "$CUDA_ROOT/bin/cuobjdump" -elf "$obj" |
            awk '/^\.text\./ {keep=1; print}
                 /^\./ && !/^\.text\./ {keep=0}
                 keep && /^0x/ {print}' | sha256sum
    done
done
```

Build the 59 listed snapshots ahead of the GPU window. The script
exports the selected Git tree and builds it with an external observer.
It adds the host math compatibility flag for older sources. Only the
Qwen3.8 and Inkling observer translation units use `-fno-access-control`.
The four extra Qwen builds use [the isolated patch](isolated.patch) to
give reduction results separate storage. Keep them in their own
directories and label the measurements `-fixed`.

```bash
REV="$ARCH/revisions"
TARGET="$ARCH/targets"
mkdir -p "$TARGET/qwen" "$TARGET/inkling"
python3 "$P/revisions.py" "$REV" --prepare
while read -r engine revision; do
    tag=${revision:0:7}
    bash "$P/build_revision.sh" "$revision" "$BUILDS/$engine-$tag" "$engine"
done < "$P/revisions.list"
isolated=(0a349f0 8ac3c87 398112b 56b67e4)
for tag in "${isolated[@]}"; do
    bash "$P/build_revision.sh" "$tag" "$BUILDS/qwen-$tag-fixed" qwen --isolate-result
done
```

Both `0a349f0` builds read the original Terminal AutoRound directory
`TERM_W4`. Every other Qwen3.8 observer reads `TERM_BIN`. Pass the
tokenizer path for Inkling and a literal dash for Qwen. The original
`--archive` runs retain any changed sequences for diagnosis. A mismatch
on an isolated run stops the replay. Use the GPU guardrails above for
each capture window.

```bash
capture_panel() {
    local engine=$1 build=$2 stem=$3 pack tokenizer panel
    shift 3
    case $engine in
        qwen)
            pack=$TERM_BIN
            case $build in 0a349f0|0a349f0-fixed) pack=$TERM_W4 ;; esac
            tokenizer=-
            panel=$PANEL ;;
        inkling)
            pack=$INK_BIN
            tokenizer="$INK/tokenizer.json"
            panel="$P/inkling.i32.txt" ;;
        *) return 2 ;;
    esac
    run_exclusive "$BUILDS/$engine-$build/$engine/build/revision" \
        "$pack" "$tokenizer" "$panel" "$stem.panel" "$@" \
        | grep -E '^(panel|repeat|captured) ' > "$stem.txt"
}

run_exclusive make check
while read -r engine revision; do
    tag=${revision:0:7}
    if [[ $engine == qwen4 ]]; then
        run_exclusive "$BUILDS/qwen4-$tag/qwen4/build/revision" \
            "$BASE_BIN" "$PANEL" "$REV/$tag" \
            | grep -E '^(bf16|wht4) ' > "$REV/$tag/run.txt"
    else
        capture_panel "$engine" "$tag" "$TARGET/$engine/$tag" --archive
    fi
done < "$P/revisions.list"
for tag in "${isolated[@]}"; do
    capture_panel qwen "$tag-fixed" "$TARGET/qwen/$tag-fixed"
done
python3 "$P/revisions.py" "$REV" --record "$RUN/proposals/revisions"
python3 "$P/panels.py" "$TARGET" --record "$RUN/proposals/panels"
```

### Paired reductions

[Paired reductions](PAIRED.md) compare scalar `7849555` with paired
`bd7e938` in both orders. The names `before` and `after` identify the
build, independent of execution order. `--prefix` saves the four
end-of-prefill rows alongside each decode panel. The checker requires
all scores for the same engine to agree byte for byte across the four
captures.

```bash
for engine in qwen inkling; do
    for tag in 7849555 bd7e938; do
        bash "$P/build_revision.sh" "$tag" "$BUILDS/$engine-$tag" "$engine"
    done
done
run_exclusive make check
for engine in qwen inkling; do
    mkdir -p "$ARCH/paired/$engine" "$ARCH/paired-reverse/$engine"
    capture_panel "$engine" 7849555 "$ARCH/paired/$engine/before" --prefix
    capture_panel "$engine" bd7e938 "$ARCH/paired/$engine/after" --prefix
    capture_panel "$engine" bd7e938 "$ARCH/paired-reverse/$engine/after" --prefix
    capture_panel "$engine" 7849555 "$ARCH/paired-reverse/$engine/before" --prefix
done
python3 "$P/paired.py" "$ARCH" --record "$RUN/proposals/paired"
```

### Swift prefill controls

The [Swift history](SWIFT-HISTORY.md) changes two branches in the same
commit. Its panel uses 32 to 44 prefix tokens, long enough to invoke
chunkwise GDN and grouped MMA expert kernels. All six builds use the
`92f52f2` observer and the Swift pack **without** the extra dense overlay.
The `latest` label always means that revision in this history.

```bash
SH="$ARCH/swift-history"
mkdir "$SH"
swift_tags=(ad3ce4f ce87479 recurrent routes both latest)
for tag in "${swift_tags[@]}"; do
    bash "$P/build_swift.sh" "$tag" "$BUILDS/swift-$tag"
    mkdir "$SH/$tag"
    cp "$RUN/swift/tokens.i32" "$SH/$tag/"
    "$BUILDS/swift-$tag/qwen4/build/sweep_swift" --panel-ids "$Q4/tokenizer.json" \
        | diff -u "$PANEL" -
done
run_exclusive make check
for tag in "${swift_tags[@]}"; do
    observer="$BUILDS/swift-$tag/qwen4/build/sweep_swift"
    run_exclusive "$observer" "$SWIFT_BIN" "$SH/$tag" "$Q4/tokenizer.json" --trace
done
python3 "$P/swift_history.py" "$SH" --record "$RUN/proposals/swift-history"
make check-swift-history SWIFT_HISTORY_DIR="$SH"
```

The [single-executable experiment](PREFILL.md) toggles the same
policies in the current verifier, using radix QSA, context 512 and
chunk size 128. It requires the pinned `tokens.i32` at the capture
root. It creates fresh `bf16` and `k8v5` directories.

```bash
PREFILL="$ARCH/prefill"
mkdir "$PREFILL"
cp "$RUN/swift/tokens.i32" "$PREFILL/"
run_exclusive qwen4/build/test_verifier "$SWIFT_BIN" "$PANEL" --prefill-bf16 "$PREFILL"
run_exclusive qwen4/build/test_verifier "$SWIFT_BIN" "$PANEL" --prefill-k8v5 "$PREFILL"
python3 "$P/prefill.py" "$PREFILL" --record "$RUN/proposals/prefill"
```

`both` disables both optimizations. `recurrent` disables chunkwise GDN,
`routes` disables MMA experts and `latest` enables both. Each policy
runs eight times at lengths 31, 32, 44, 64 and 128 in each KV mode.
Each interval covers all 64 timing pairs. The length-31 rows must
agree byte for byte below the dispatch threshold. Recording also
checks all 16 trace and panel files against the six-build history.

## Checking a new change

Choose two distinct immutable revisions supported by the same observer,
native pack and cache mode. The example remeasures a historical Qwen4
pair. Replace the revisions and agree on the claim before measuring a
new change. Keep the build trees for offline verification.
For this step alone, set `P`, `RUN`, `BUILDS` and your pack path,
create the two parent directories and define `run_exclusive` as above.
You can skip the checkpoint replays and historical builds when testing
a change that uses a verified, unchanged pack.

```bash
BEFORE=9b4d3db
AFTER=5350d83
engine=qwen4
bash "$P/build_revision.sh" "$BEFORE" "$BUILDS/old" "$engine"
bash "$P/build_revision.sh" "$AFTER" "$BUILDS/new" "$engine"
inputs=("$engine" "$BASE_BIN" "$BUILDS/old" "$BUILDS/new")
run_exclusive python3 "$P/record_change.py" "$RUN/forward" "${inputs[@]}"
run_exclusive python3 "$P/record_change.py" "$RUN/reverse" "${inputs[@]}" --reverse
```

For Qwen3.8, build with `engine=qwen` and substitute `"$TERM_BIN"` for
`"$BASE_BIN"`. The [observer](panel_target.hpp) requests BF16 KV
explicitly on versions with a cache selector. For the two older loaders
it checks the BF16-only signatures at compile time. The observer object
remained byte-identical across the 16 recorded Qwen3.8 revisions when
this selection was made explicit.
For Inkling use `engine=inkling`, `"$INK_BIN"` and append
`--tokenizer "$INK/tokenizer.json"` to `inputs`.

Each recording needs a fresh directory and one unloaded RTX 3090 with
at least 23,500 MiB free. The recorder runs `make check` before loading
the models sequentially and saves hashes, engine, commits, GPU details
and order in `capture.json`. It rejects the isolated builds. Restore
serving before running the offline checks.

```bash
make check-pair CHANGE_DIR="$RUN/forward" REVERSE_DIR="$RUN/reverse" \
    PACK="$BASE_BIN" BEFORE_BUILD="$BUILDS/old" AFTER_BUILD="$BUILDS/new" \
    ENGINE="$engine" MODE=wht4 STAGE=decode PARITY=bytes NUM=101 DEN=100
```

Change `PACK` and `MODE` to match the recorded engine.
For Inkling also pass `TOKENIZER="$INK/tokenizer.json"`.
For a [generation experiment](SPEEDUPS.md#checking-another-build),
`make check-score-pair` takes the same paths, engine and mode. It checks
every prefix and decode score byte for that mode in both orders with
the compiled Lean reader. Omit the threshold, certificate and source
options. This target makes no timing claim. Use `make check-generation-pair`
to test the actual decoding policy from the four generation logs.

For the fixed-history throughput claim, use `make check-pair` as above.
This target runs `--verify-pair` to check both manifests against the pack, tokenizer if
needed, panel pins, executables and recorded outputs. It checks that
the GPU configurations agree and that each build reproduced its own
score bytes across orders. Matching timing logs or a duplicated vector
of five times for the selected stage fail the two-order check.
Use `--verify` to check a single forward
run or `--verify --reverse` for a single reverse run. The recorder
trusts the build machine and the exported source trees. A manifest
detects changed files but cannot prove which source built a binary.

It then runs the numerical gate on **both** orders with the same settings,
including comparisons across the two recording windows. A fresh run
can fail the example's threshold even if the historical run cleared it.
To keep the numerical proof for this particular pair, add
`PROOF_OUT=/tmp/MyChange.lean` with a fresh path. The proof covers
the combined timing observations and prediction vectors. Keep the two capture directories as
evidence for the input, parity and measurement claims.

| ENGINE | MODE | Prompt capture | Decode capture |
|---|---|---:|---:|
| qwen4 | bf16 or wht4 | 1 | 127 trace and 128 panel |
| qwen | bf16 | 4 | 128 panel |
| inkling | wht4-swa-bf16 or historical fp8 | 4 | 128 panel |

For a [known pack](packs.sha256), the joint check selects the source
checkpoint by SHA-256 and reports the number of matches to its
[saved winners](winners.tsv). It checks the decode rows above in both
orders and both builds. Qwen4's additional 128 panel rows are captured
outside the timed loop. The checkpoint comparison excludes the separate
prefill predictions. The serial and candidate scores still have to pass
the requested `PARITY` contract.

Use `SOURCE_PARITY=top1` to require every one of those decode choices
to agree with the checkpoint control as well. For Pi the control is a
[reconstructed BF16 adapter merge](#weight-audit). The original merged
file was unavailable and may have rounded differently. The rule also rejects an
unknown pack. The default `SOURCE_PARITY=report` prints disagreements or
reports a missing baseline, so you can test a rewrite on weights already
known to have changed predictions. Neither setting measures the GPU
speed of the CPU checkpoint. Run `make check-controls` on the full
recordings to revalidate the source winner lists against all scores.

`STAGE` selects prefill or decode for timing. The default gate
requires a strict ratio above one. Set `NUM` and `DEN` to demand a
specific larger ratio, as in the 1.01× example. Every one of the
100 pairings of ten old and ten new times must clear that bound after
accounting for timer rounding. This is a statement about the recorded
measurements. The 100 ratios share observations.
The test uses the same forced inputs, checks the timed IDs against
the scores, then runs Lean over the raw rows. The default `bytes`
contract rejects a changed non-winning score, including a sign change
at zero. An explicit `PARITY=top1` claim permits score changes. The
prefill gate requires prefix logits. Older decode-only pairs without
any prefix files can check decode alone. For manual captures run the
same observers with `--prefix`. Keep the directory layout produced
by [the recorder](record_change.py). For an existing single capture,
`make check-candidate CHANGE_DIR="$RUN/forward" ENGINE=qwen4 MODE=wht4`
checks the scores and 25 ratios without build trees. It omits provenance
and comparisons across runs.

The [recorded example](candidate/) used `9b4d3db` and `5350d83` on one
300 W RTX 3090 with the same base W4 pack. All 127 trace, 128 panel and
one prefill score rows matched byte for byte per KV mode in both orders.
For WHT4, the ratio of median decode times was 1.0195× and all 100
ratios exceeded 1.01. For BF16 KV the median ratio was 1.0201×, but
the smallest ratio was 1.00425×. **The 1% BF16 claim failed.**
The weaker 1.004× bound in `check-proofs` describes those observations
after the fact. Prefill medians were slightly slower with either KV mode.
The small checked-in example contains timings, token IDs and hashes.
Rechecking full score bytes requires the original captures or a new run.

On [Terminal](candidate/terminal/) at `ffc24ed` and `3f00280`, all
four prefill and 128 decode rows matched in both orders. Median decode
rose from 44.86 to 47.83 tokens/s. The 100 ratios cleared both 1.01× and
1.05×. Prefill did not show a consistent improvement. These are eager
target calls with argmax and a return to the host, BF16 KV and context
4,096. The DFlash path added in that revision was inactive.

A positive result only applies to the code paths exercised. For instance
the Qwen4 fixed-input driver does not measure a speculative speedup.
Use the full generation and rollback tests too. For precision changes
report the error distribution, strict counterexamples and task-specific
quality results before drawing quality conclusions.

### Rechecking every historical hit

The [repeat recordings](candidate/) use the same procedure with each
pair in [REPEATS.md](REPEATS.md). Use the Terminal W4 pack for Qwen3.8,
the base W4 pack for Qwen4 and the v3 pack and tokenizer for Inkling.
The Inkling pairs starting at `86796fa` and `3383599` use FP8 KV.
The one starting at `a074dcf` uses WHT4 and BF16 sliding-window KV.
To check the original raw outputs, organize each pair under
`$RAW/<from>-<to>/{forward,reverse}` with seven-digit commit prefixes.
Cache modes share one recording on Qwen4.

```bash
python3 "$P/repeats.py" --raw "$RAW" --record "$FRESH"
make check-repeat-rows REPEAT_DIR="$FRESH/prefixes"
```

The first command verifies every captured output against its pinned
manifest and extracts prefill witnesses into a fresh directory. Full
decode scores already have matching hashes in the historical checks.
Independently recorded trials have new timings and should use
`make check-pair` with their own pack and build directories.

### Isolating target decode

This [four-configuration control](TARGET.md) only supports Qwen3.8
revision `3f00280`. The build script applies [two switches](target-control.patch)
to the exported kernel source and marks the resulting build as modified.
`record_change.py` rejects it as a historical baseline. Set `RAW` to
a fresh directory for this experiment. Keep the two orders in separate
exclusive windows. Recheck GPU ownership immediately before each run.

```bash
set -euo pipefail
bash "$P/build_revision.sh" 3f00280 "$BUILDS/dispatch" qwen --target-control
mkdir "$RAW"
for direction in forward reverse; do
    run_exclusive "$BUILDS/dispatch/qwen/build/revision" "$TERM_BIN" \
        "$P/panel.i32.txt" "$RAW/$direction" "$direction" |
        grep '^target round ' > "$RAW/$direction.txt"
done
python3 "$P/target_control.py" --raw "$RAW" --record "$FRESH"
make check-dispatch-rows DISPATCH_DIR="$RAW/forward"
```

The recorder checks all 16 score files against the unmodified build,
including four prefill and 128 decode rows per configuration and order.
It stores the observed times and report for review in a new directory.
The portable sample keeps one copy of the two distinct files.
