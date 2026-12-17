# Matched inference builds on one RTX 3090

Inkling gained **14.3%** on serial greedy decode and Unbound v1.4 gained
**4.5%**. With DFlash enabled on both builds, Pi gained **6.9%** and
Terminal **7.3%**. The generated IDs matched the serial controls on every
measured pass. The Qwen3.8 serial measurements overlap. The tables include
the first Pi experiment, where changing only the recurrent kernel did
not produce a consistent improvement.

These numbers compare the same decoding policy before and after an
implementation change. For the separate effect of turning speculation
on, see [DFlash](DRAFT.md) and [suffix lookup](UNBOUND-SUFFIX.md).

## Generated continuations

The two order columns give baseline and candidate tokens/s. In forward
order the baseline process ran first. In reverse order the candidate
process ran first. The pooled rates divide the same number of decode
transitions by the median of **all durations** on each build. For an
even sample the median is the mean of the middle two times. The ratio
uses the original durations, before rounding any rate for display.

The open interval contains every baseline duration divided by every
candidate duration, including comparisons across orders. A lower bound
of 1.030 means the slowest candidate beat the fastest baseline by more
than 3% in this sample. A range crossing 1 gives no consistent win.
These are arithmetic bounds on recorded observations, without a
confidence level or a guarantee about a future run.

| Pack | Policy | Forward tok/s | Reverse tok/s | Pooled tok/s | Ratio | All ratios |
|---|---|---:|---:|---:|---:|---:|
| Inkling | Serial | 89.55 → 101.69 | 88.26 → 101.48 | 88.90 → 101.61 | 1.143× | (1.128, 1.160) |
| Inkling | DSpark | 76.98 → 79.33 | 75.50 → 79.10 | 76.29 → 79.17 | 1.038× | (1.025, 1.057) |
| Unbound v1.4 | Serial | 222.93 → 233.36 | 219.38 → 230.36 | 221.86 → 231.80 | 1.045× | (1.030, 1.071) |
| Unbound v1.4 | Suffix | 219.17 → 228.66 | 215.70 → 225.50 | 217.83 → 226.97 | 1.042× | (1.026, 1.070) |
| Pi GDN only | Serial | 49.17 → 48.62 | 49.05 → 49.10 | 49.14 → 48.95 | 0.996× | (0.981, 1.014) |
| Pi GDN only | MTP4 | 102.40 → 103.18 | 102.23 → 104.07 | 102.29 → 103.46 | 1.011× | (0.996, 1.031) |
| Pi | Serial | 49.10 → 48.74 | 48.54 → 48.65 | 48.93 → 48.74 | 0.996× | (0.985, 1.010) |
| Pi | MTP4 | 102.29 → 106.89 | 101.19 → 106.71 | 101.81 → 106.84 | 1.049× | (1.039, 1.064) |
| Terminal | Serial | 48.11 → 48.59 | 48.65 → 48.62 | 48.58 → 48.61 | 1.001× | (0.990, 1.016) |
| Terminal | MTP4 | 118.73 → 126.33 | 120.25 → 126.47 | 119.84 → 126.38 | 1.055× | (1.043, 1.070) |
| Pi | DFlash | 135.90 → 144.16 | 132.62 → 142.87 | 134.28 → 143.59 | 1.069× | (1.049, 1.089) |
| Pi | DFlash + suffix | 134.13 → 142.41 | 130.87 → 140.92 | 132.44 → 141.59 | 1.069× | (1.049, 1.090) |
| Terminal | DFlash | 150.68 → 160.22 | 147.17 → 159.17 | 148.83 → 159.74 | 1.073× | (1.054, 1.090) |
| Terminal | DFlash + suffix | 148.43 → 157.93 | 144.85 → 156.78 | 146.52 → 157.32 | 1.074× | (1.053, 1.093) |

### Setup

One RTX 3090, 24 GiB, 300 W, driver 595.91.07, CUDA 13.2, SM86,
C++20, static CUDA runtime. One resident engine at a time. Each
generation test used a fresh process on the same [pinned weights](packs.sha256)
as its control. The [observer hashes](speedups/observers.sha256)
identify the executables. Timing excludes loading, HTTP, text
tokenization and model prefill. The rate counts transitions after
the first prediction. The drivers can still time picking or emitting
that first ID, initializing suffix lookup, sampling bookkeeping and
verification or rollback. Context capacity and actual prompt length
are different quantities.

| Pack | Baseline | Candidate | Generation workload per timed pass | Pairs compared per policy |
|---|---|---|---|---:|
| Inkling v3 | `e6c575f` | `7674193` | 164 transitions, 167 choices | 10 × 10 |
| Unbound v1.4 | `e6c575f` | `c8c3f80` | 381 transitions, 384 choices | 12 × 12 |
| Pi GDN only | `e6c575f` | `06bd011` | 252 transitions, 256 choices | 10 × 10 |
| Pi and Terminal | `e6c575f` | `0e42715` | 252 transitions, 256 choices | 10 × 10 for serial and MTP-4, 4 × 4 for the DFlash policies |

- [Inkling](../../inkling/tests/test_greedy.cpp) uses NVFP4/MXFP8,
  global WHT4 KV, sliding BF16 attention and context 4,096. Five
  pairs follow the short controls in each process. Python and Portuguese
  each emit 64 IDs, arithmetic stops at 39. The [recordings](speedups/inkling/)
  include the captured IDs from the driver. Serial was faster than
  DSpark on this workload.
- [Unbound](../../qwen4/tests/bench_suffix.cpp) uses W4 with W8 PLE,
  K8V5, binary selection, two static workers, one active, capacity
  262,144 and chunk 512.
  Chat, code and math each emit 128 IDs. After warm-up, six pairs
  alternate the two greedy policies. The separate sampling pass uses
  temperature 1, top-k 20, top-p 0.95 and seed 42. The [logs](speedups/unbound/)
  match the archived proposals, acceptances, sampled IDs and final RNG
  states. These short prompts stay inside the dense prefix.
- [Pi and Terminal](../../qwen/tests/test_reference.cpp) use Marlin
  W4/W8, BF16 KV and context 4,096. Four prompts each emit 64 IDs.
  In five alternating pairs Pi accepts 795/1,920 MTP drafts and
  Terminal accepts 875/1,620. Each process also checks 56 verification
  and rollback cases, including two continuation rows per case.
- [DFlash](../../qwen/tests/bench_draft.cpp) runs without MTP, using
  the same W4 drafter and BF16 target cache in each build. Each
  process warms both policies and measures two pairs in opposite
  orders. The extra top-k 1 sampling trial exercises the code with
  a single possible choice. It contributes no timed observation.
  All draft and suffix counters reproduce the [earlier controls](draft/).

The timing arithmetic allows a half nanosecond per rounded reading.
Inkling sums three readings, Pi and Terminal MTP print one total,
and DFlash sums four. Unbound sums three truncated readings and allows
a full nanosecond per reading. No allowance here models power drift,
other system activity or scheduling noise.

## Longer Unbound prompts

With the default binary selector, the new build gained **3.8%** after
4,096 prompt tokens and **3.5%** after 16,384. With `--radix-qsa`
enabled in both builds, it gained **4.5%** and **4.2%** respectively.
Both lengths exercise sparse attention from
the first timed step. Each line compares `e6c575f` with `c8c3f80` using
the same selector. The [earlier selector comparison](PERFORMANCE.md)
measures a different change.

| Prefix tokens | Selector | Forward tok/s | Reverse tok/s | Pooled tok/s | Ratio | All 100 ratios |
|---:|---|---:|---:|---:|---:|---:|
| 4,096 | Binary | 202.70 → 209.64 | 202.17 → 210.51 | 202.48 → 210.15 | 1.038× | (1.022, 1.054) |
| 4,096 | Radix | 206.92 → 215.31 | 205.99 → 215.98 | 206.48 → 215.87 | 1.045× | (1.034, 1.058) |
| 16,384 | Binary | 194.34 → 201.64 | 196.13 → 202.09 | 195.13 → 201.88 | 1.035× | (1.022, 1.045) |
| 16,384 | Radix | 205.89 → 215.29 | 207.31 → 215.01 | 206.43 → 215.14 | 1.042× | (1.028, 1.049) |

The [driver](../../qwen4/tests/bench_qsa_decode.cpp) loads Unbound v1.4
W4 with W8 PLE, K8V5, chunk 512 and capacity equal to the prefix length
plus 64. One sequence runs greedy decode without drafting. It captures
separate graphs, checks their kernel differences and records 65 winners
and all their scores per selector. Every [timed pass](speedups/long/)
restores its prefix before timing 64 transitions and checks the same
IDs. Each process alternates selector order for five pairs. Each
length runs in both build orders. The bounds allow one nanosecond
per truncated duration.

The prompts and both sets of scores match the [prior digests](qsa-decode.sha256)
in each build and order. Across the two lengths that covers 130 rows
or 32,281,600 FP32 scores per selector, build and order. The timing
excludes the score copies used for this comparison. These two prompt
lengths have no CPU checkpoint comparison here.

## Fixed histories and complete vocabulary scores

The [recordings](speedups/panels/) use separate drivers with speculation
off. Each records one warm-up and five timed repeats per build and
order. The fixed next input cannot change after a prediction difference.
The final untimed replay saves FP32 score rows, including the prefix
winner. In each order, all **908 paired rows**, or **219,103,976**
scores, matched byte for byte. The same files also matched across orders.
That comparison is within a cache format and pack.

| Pack | KV format | Stage | Pooled tok/s | Ratio | All 100 ratios |
|---|---|---|---:|---:|---:|
| Inkling | wht4-swa-bf16 | prefill | 213.16 → 215.52 | 1.011× | (1.005, 1.015) |
| Inkling | wht4-swa-bf16 | decode | 90.37 → 103.44 | 1.145× | (1.140, 1.148) |
| Unbound v1.4 | bf16 | prefill | 1419.42 → 1409.63 | 0.993× | (0.922, 1.017) |
| Unbound v1.4 | bf16 | decode | 218.34 → 228.78 | 1.048× | (1.036, 1.063) |
| Unbound v1.4 | wht4 | prefill | 1411.62 → 1408.74 | 0.998× | (0.929, 1.007) |
| Unbound v1.4 | wht4 | decode | 214.93 → 225.61 | 1.050× | (1.030, 1.058) |
| Pi | bf16 | prefill | 531.51 → 535.59 | 1.008× | (0.962, 1.035) |
| Pi | bf16 | decode | 46.78 → 47.09 | 1.007× | (0.990, 1.022) |
| Terminal | bf16 | prefill | 536.72 → 536.92 | 1.000× | (0.983, 1.016) |
| Terminal | bf16 | decode | 47.33 → 47.13 | 0.996× | (0.984, 1.007) |

The [Qwen4 driver](revision.cpp) uses capacity 512 and chunk 128.
It times one 128-token prefill and an independent 127-step trace.
The 256 saved rows per mode include one prefill row, 127 trace rows
and a separate 128-row panel. The [other driver](panel.cpp) uses
capacity 4,096. Across four prompts, it times 144 prefix tokens on
Qwen3.8 or 64 on Inkling, followed by 128 decode steps. It saves four
prefix rows and 128 decode rows per build. The score checks include
all alternatives, ties and signed zeros.

### What matched the source

The baseline is the previous implementation with exactly the same
effective weights. The second reference is the [CPU checkpoint replay](COMPARISONS.md)
on the same histories. Every new build agrees and disagrees with the
CPU reference at the same positions as the baseline. The [generation](greedy.tsv)
and [continuation](continuations.tsv) panels differ from the fixed
[score panel](winners.tsv). Prefix winners have no corresponding CPU
row in the fixed panel and are excluded from its counts.

For the generated histories, separate serial replays saved **1,063 rows**
per build, totaling **255,904,406** FP32 scores. Every byte matched its
paired build and the archived serial digest. These rows cover the
histories in the table. They do not measure the internal scores of
speculative passes, which check emitted IDs and verifier behavior.
Unbound's [serial replay](../../qwen4/experiments/swift-gptq/sweep.cpp)
uses radix selection, K8V5 and capacity 8,192. It reproduces the same
short histories as the two-worker timing test at capacity 262,144.

| Pack | Source replay | Generated history top-1 | Fixed decode top-1 |
|---|---|---:|---:|
| Inkling | Published NVFP4/MXFP8 checkpoint | 166/167 | 124/128 |
| Unbound v1.4 | BF16 | 330/384 | 217/255 BF16 KV, 215/255 WHT4 KV |
| Pi | BF16 reconstructed from the base and adapter | 244/256 | 124/128 |
| Terminal | BF16 | 242/256 | 122/128 |

The historical merged Pi checkpoint was unavailable. These comparisons
reuse the pinned [source observations](GREEDY.md) and [continuation
controls](CONTINUATIONS.md). The CPU predicts on the GPU history even
after a disagreement. This establishes the measured implementation
parity within each pack. The counts cannot establish equality to the
original weights on all inputs or a model-wide accuracy guarantee.

## What changed

The [proof guide](../COVERAGE.md) spells out the assumptions. The
[synthetic kernel report](KERNEL_SPEEDUPS.md) separates the cost of
each operation from whole-model results.

- **Inkling** caches the nine attention residual values per thread
  across normalization. [AttnRes](../AttnRes.lean) counts 451,584
  fewer mixture FMAs and 1,921,536 fewer source reads per target
  token. [WarpRoute](../WarpRoute.lean) relates the new warp winners
  to the old expert scans in both MoE engines.
- **Qwen4** skips indexer query work and shares the ordered prefix
  through length 2,051. It continues compressing keys. For a short
  decode with all ten layers eligible, [DensePrefix](../DensePrefix.lean)
  removes 29 launches and 10 MiB of requested W8 data. [Position](../Position.lean)
  proves a commit of at most three tail keys leaves the same live cache.
  [RadixRank](../RadixRank.lean) proves cutoff selection and early exit
  with stable emission. [GdnM1](../GdnM1.lean) removes 3,840 completion
  atomics per step. [MoeDecode](../MoeDecode.lean) covers the changed
  coefficient and channel indexing. It requires expert IDs 0–255.
  The pre-existing all-invalid router sentinel 256 lies outside that
  contract.
- **Qwen3.8** pairs state loads and preserves the FP32 operation tree
  in [GDN](../GdnDot.lean). [W4](../MarlinW4.lean) prepares activation
  fragments and corrections once per group, preserving the split sums.
  [W8](../MarlinW8.lean) stages only the required half-tile for eligible
  short unsplit batches. Three further single-row W4 experiments stayed
  out of the engine. Predicated reads alone and compact predicated
  storage lost time. Sharing a compact zero row gained about 0.5% at
  the median with overlapping times.

Counts describe source operations and requested bytes. The proof assumes
the indicated layouts, synchronization and unchanged arithmetic primitives.
It does not verify CUDA compilation, device execution or physical clocks.
The compiled comparisons test those implementations on specific inputs.

## Regression checks on the same card

Both the baseline and candidate passed `make all` and `make check`.
The reported timings exclude the checks in this section.

- The CPU Marlin layout test matched Lean on 8,192 W4 codes, 8,192 W8
  codes and 64 scales. The DSpark rejection test passed 64 boundaries.
  All 13 Compute Sanitizer race checks reported zero hazards. Five
  memcheck runs covered Qwen3.8 decode, W4 and W8, Qwen4 GDN and MoE.
  They reported zero errors.
- The SM86 assembler reported zero spill loads and stores in the changed
  hot kernels. Registers per thread ranged from 54 to 80 for Inkling
  AttnRes, with 33 for its router. Qwen3.8 used 48 or 56 for warp GDN,
  18 for W4 preparation, 52 or 96 for the W4 split or unsplit kernel
  and 42 for the short W8 kernel. Qwen4 used 168 for one-block GDN,
  36 for warp routing and 38 or 46 for the radix selector.
- Both builds reproduced the [pinned greedy scores](greedy.sha256) on
  Pi and Terminal and the [serial continuations](continuations.sha256)
  on Inkling and Unbound. Pi passed the three golden fixtures at MTP depths zero
  and four. Those fixtures allow a tolerance for the first token's log
  probability. The archived score comparisons require exact bytes.
  Terminal matched the saved INT8 and WHT4 logit files. All 56 verifier
  cases per format and the BF16, INT8 and WHT4 batch retirement controls
  passed. WHT4 DFlash with capacity 262,144 recovered 5,055 of 5,062
  prompt tokens from the cache and reproduced 64 of 64 generated IDs.
- On Unbound, K8V5 at capacity 8,192 gave exact greedy parity for
  three prompts at all five MTP depths from zero to four. Paged
  batches, state restoration, partial reservations and retries passed.
  Four sparse replays matched the [saved post-fix rows](sparse.sha256).
- The [sparse verifier](../../qwen4/tests/test_sparse_verifier.cpp)
  crossed the first sparse position from a 2,050-token prefix at
  capacity 4,096. It ran 35 acceptance cases at widths 2 through 8
  in each of BF16, INT8, WHT4, K8V4 and K8V5. Sampling used seed
  42, temperature 1, top-p 0.95, alternating top-k 20 and 40 and
  varying presence penalties. Each 27,315,460-byte trace contains
  the cold BF16 rows, sampled IDs and final RNG states. Before and
  after matched byte for byte on both Unbound and Swift with the W8
  overlay. The [binary traces](speedups/boundary.sha256) use the same
  code prompt as the [archived verifier](sparse/verifier.txt). In each
  build they cover 110 cold rows, or 27,315,200 BF16 scores.
  The checker widens each BF16 word by appending 16 low zero bits and
  checks the greedy winner, including ties. It binds the [110 sampled
  choices](speedups/boundary.tsv) and ten RNG pairs to the two files
  per pack. Sampling uses the same forced greedy input history even
  when the sampled choice differs. Swift also passed the two-worker DFlash test and reproduced
  all 1,152 archived serial score rows with the standard verifier.
- The optional Swift [fast verifier](FAST-VERIFY.md) still changed
  four of six continuations. The saved disagreement rows reproduced
  exactly. All speedup claims above exclude this approximate option.

## Reproduce the checks

With Lean 4.19, Python 3.11 or later and NumPy, run from the repository
root. Use a new path for each saved certificate.

```bash
make check-baselines
make check-proofs PROOF_OUT=/tmp/Measurements.lean
make check-certificate CERTIFICATE=/tmp/Measurements.lean
make check-bindings
```

[CheckSpeedups](CheckSpeedups.lean) reads the original generation logs.
[CheckDurations](CheckDurations.lean) checks the long prompts against
the earlier ID lists and the new timings in both orders.
[CheckChange](CheckChange.lean) reads the fixed-history timings and
row indices. [Timing](../Timing.lean) checks strict inequalities in
both directions and proves the sorting and rounding used for rates.
[Generation](../Generation.lean) checks 12 new and three archived
suffix pairs, plus ten pairs from the sparse boundary. Each pair
requires identical sampled IDs and a final RNG state consistent with
the recorded number of draws from seed 42. The [independent Python reader](speedups.py)
regenerates all three performance tables. The [manifest](speedups.sha256) pins the
logs, observer hashes, score indices and capture metadata. The separate
score archive can be replayed with
`make check-speedup-rows SPEEDUP_DIR=/path/to/scores`. This verifies
both orders against their manifests, the serial generation replays,
longer prompts and sparse verifier traces against their digests. The compiled Lean
reader checks the proposed winners and every score byte in each pair.
The Git checkout alone contains the indices and digests.

For fresh timings use the [GPU precautions and builds](README.md#real-gpu-comparisons)
for both revisions. Use the same compiler, GPU, power limit, prompts,
pack and settings. Run `make all && make check` first. Run one process
at a time on the unloaded card and restore serving afterward. Keep
the baseline and candidate in separate build directories. The optional
`--record` observer in [test_sparse_verifier](../../qwen4/tests/test_sparse_verifier.cpp)
was also compiled against the baseline to export the same sparse rows.
The short-prompt generation drivers are unchanged. The long-prompt
driver uses the new sparse greedy graph handles outside the timed loop.

### Checking another build

Record two orders with [record_change.py](README.md#checking-a-new-change).
Use `make check-score-pair` to verify the native pack, observer binaries,
both revisions, timed IDs and complete score files for one cache format.
This check is independent of the speed of serial decode. For example,
after recording a Pi or Terminal pair, use

```bash
make check-score-pair ENGINE=qwen MODE=bf16 PACK="$MODEL" \
    BEFORE_BUILD="$BUILDS/old" AFTER_BUILD="$BUILDS/new" \
    CHANGE_DIR="$RUN/forward" REVERSE_DIR="$RUN/reverse"
```

To claim a fixed-history speedup, run `make check-pair` with the same
arguments and a threshold. This stricter timing test fails on the
overlapping Pi and Terminal serial samples, even though their score
checks pass and their speculative decode improves.

To measure a generation policy, run the experiment from the table
below. Name the four files in chronological
order `forward-before.txt`, `forward-after.txt`, `reverse-after.txt`
and `reverse-before.txt`. Use the same pinned inputs for every file.

| EXPERIMENT | POLICY choices | How to obtain each file |
|---|---|---|
| `inkling` | `serial`, `dspark` | Run `test_greedy IBIN TOKENIZER --bench --continuations DIR` and append the fresh `DIR/runs.txt` to stdout. |
| `unbound` | `serial`, `suffix` | Run `bench_suffix QBIN proofs/baselines/continuations.tokens` and keep lines starting with `suffix_`. |
| `pi`, `terminal` | `serial`, `mtp4` | Use the entire stdout of `test_reference QBIN --audit proofs/baselines/panel.i32.txt`. |
| `pi-draft`, `terminal-draft` | `dflash`, `dflash-suffix` | Run `bench_draft QBIN proofs/baselines/panel.i32.txt DFBIN ORDER` with `forward` or `reverse`. Keep the `choices` and `draft` lines. |

For example, verify the archived Pi DFlash lower bound with the same
gate used for a fresh set of four logs.

```bash
make check-generation-pair EXPERIMENT=pi-draft POLICY=dflash \
    CHANGE_DIR=proofs/baselines/speedups/pi-draft NUM=1049 DEN=1000 \
    PROOF_OUT=/tmp/PiDFlash.lean
```

Generation logs cover `PARITY=top1`, `SOURCE_PARITY=report` and
`STAGE=decode` only. For complete score rows use `check-score-pair`
on the accompanying fixed histories. For a strict source comparison
use `check-pair SOURCE_PARITY=top1` with a verified pack.
The default threshold is 1. Every measured ratio in the selected
policy must strictly exceed the threshold. Both policies must pass the
ID and schedule checks. Raising the example to `NUM=1050` fails. The
log checker cannot recover machine or weight identity from text alone.
Keep the full recording and hashes with a new result.
