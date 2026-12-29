# Which transformations preserve the result?

Three different baselines answer three different questions.

1. **What changed in the weights?** Check the source revision and tensor bytes.
   Reconstruct the conversion from the source. Compare every stored code
   and scale. A correct W4 conversion can still change a prediction.
2. **Did the faster implementation reproduce its control?** Freeze the
   effective weights, tokenizer, inputs, positions, KV format, sampling
   parameters and RNG. Compare a serial reference with the new path.
   Check scores, selections, stopping and the state used by the next step.
3. **Did it save time?** Time the same work on the same device. Include
   the cost of drafting, rollback and transfers. Report regressions as well
   as wins. A proof of fewer target calls cannot determine GPU elapsed time.

See the [source and runtime comparisons](baselines/COMPARISONS.md),
[matched builds](baselines/SPEEDUPS.md), [kernel measurements](baselines/KERNEL_SPEEDUPS.md),
[Qwen3.8 generations](baselines/GREEDY.md), [Qwen4 and Inkling generations](baselines/CONTINUATIONS.md),
[Qwen3.8 DFlash and suffix](baselines/DRAFT.md),
[Unbound suffix lookup](baselines/UNBOUND-SUFFIX.md),
[sparse attention](baselines/SPARSE.md), [paired timings](baselines/PERFORMANCE.md),
[repeated comparisons](baselines/REPEATS.md), [Terminal kernel controls](baselines/TARGET.md),
[worker throughput and cache isolation](baselines/WORKERS.md),
[fast verification](baselines/FAST-VERIFY.md),
[strict disagreements](baselines/DISAGREEMENTS.md),
[Qwen4 builds](baselines/REVISIONS.md), [Qwen3.8 and Inkling builds](baselines/PANEL-HISTORY.md),
[Swift mixed precision](baselines/SWIFT-HISTORY.md), [prefill boundaries](baselines/PREFILL.md),
[vision](baselines/VISION.md) and [instructions to reproduce the evidence](baselines/README.md).

## Reading the claims

The [history](HISTORY.md) groups changes by the contracts below. A theorem
applies to its stated model and preconditions. Source inspection, compiled
tests and real captures connect the model to implementations. No extraction
or refinement proof from compiled CUDA to Lean is assumed. In particular a
successful sample cannot establish parity for every prompt, context, image,
seed, concurrency level or checkpoint. Same top-1 permits score differences.
Even equality of every stored logit in these tests leaves untested inputs.

Run `make check-evidence` with Lean 4.19.0, a C++20 compiler, Python and
NumPy. [Check.lean](Check.lean) checks dependencies of theorems in every
top-level proof module and fails for an unimported module. It permits only
the usual `propext`, `Classical.choice` and `Quot.sound` axioms. The proofs
use no native-decision axiom, admitted goals or external math library.
The executable checkers still depend on the Lean compiler, runtime, byte
reader and authentic capture files. Python computes floating metrics and
hashes. The Lean kernel proves properties of the pure checks. It does not
attest to the clocks, integrity of the build machine or source of the files.

## NemoChonk batching

[NemoPacked](NemoPacked.lean) proves width-one state and score equivalence
for distinct slots, the recurrence count and break-even condition, cached
argmax sampling equivalence, coalesced 16-row R4 and Q8_0 warp-staging
bijections, fixed-schedule Tensor Core row-invariance across `M = 1..16`,
device-resident packed DSA equivalence, fused RMSNorm + BF16 TC row
equivalence, async expert-plan and async GDP-commit overlap exactness and
latency bounds, and lossless speculative verification (`verify_drafts_exact`).
It bounds the gain on the [matched three-client runs](../nemochonk/THREE-SESSIONS.md#lean-proof-and-full-logit-check)
from rounded ABBA/BAAB rates (`>42.8%` and `>48.0%` on the prior baseline;
`>62.1%` at `width=1`, `>81.2%` at `width=2`, and `>78.8%` at `width=3` on
the current SM86 TC + unified graph + batched DMTP5 build). The CUDA
603,979,776-element FP32 logit comparison is a separate runtime test.

## Packing

- [Packing](Packing.lean) proves Marlin W4 and W8 local coordinate recovery,
  word and subword limits, signed byte rebiasing, scale addressing, low-word
  WHT4 packing and all eight K8V5 codes. The K8V5 proof checks one field at
  any writer/reader pair and composes the fields using distributivity. The
  shuffle lemma assumes a full participating warp with the correct table in
  each register. It permits arbitrary table values.
- [Marlin](Marlin.lean) lifts the coordinates to full matrices with
  row counts divisible by 16 and column counts divisible by 128. Every
  source code and scale has one destination and vice versa. It checks
  the original lane expressions, rebiasing, packed word extraction,
  worker intervals and equality after the same per-code dequantization.
  It assumes disjoint, correctly sized and aligned little-endian buffers,
  representable C++ arithmetic and successful execution. GEMM accumulation
  is a separate operation.
- [Marlin test](../qwen/tests/test_marlin_layout.cpp) consumes
  [Lean-generated coordinates](baselines/Vectors.lean). The CUDA tests
  exercise the actual codec layouts and packed loads. `make check-static`
  guards against reintroducing divergent direct constant-table indexing.
  [Pack checks](baselines/check_pack.py) independently decode source tensors,
  permutations, scales, gate ordering and mixed precisions. The input to a
  lossless repack claim is the **same quantized representation**.
- [Quantization](Quantization.lean) bounds nearest rounding on an exact grid
  with explicit clipping and gives a W4 collision and changed winner. FP32
  scale reciprocals must choose the same bin for this ideal bound to apply.
  The pack auditor checks the actual conversion rule. Reconstruction of
  released weights into BF16 is a numerical control.
- [Experts](Experts.lean) verifies Inkling's packed loads, signed zero,
  finite NVFP4 products with their local scales, and the exact MXFP8
  scale interval that works for *every* finite weight. Outside E8M0
  codes 3–246 the particular products matter. The [audit](baselines/check_pack.py)
  checks the source scales and weights including all 24,461,180,928
  products in this pack. The global scale is a separate operation.
  The grouped FMA and W2 combine results assume the same token routing,
  products and accumulation order. A counterexample shows why moving a
  scale through the dot product can change the rounded result even when
  expansion to BF16 is exact. MMA accumulation is a separate question.

## Arithmetic

- [Inkling AttnRes](AttnRes.lean) proves that storing each thread's nine
  FP32 mixtures through the RMS reduction returns the same raw FP32 and
  normalized BF16 results for the 2,304-wide kernel. The 119-call target
  schedule avoids 451,584 mixture FMAs and 1,921,536 BF16 source reads
  per token. Those are source operations. The [test](../inkling/tests/test_attn_res.cu)
  covers the fallback width as well.
- [GdnDot](GdnDot.lean) maps Qwen3.8 state cells to pairs, preserving the
  order of operations in normalization, both dot products and recurrent
  updates. The short path uses the MLP workspace before the MLP runs.
  For each prepared row, 16 blocks normalize query/key pairs and one
  block writes all 48 decay and beta pairs. The proof checks coverage
  of the 4,192 floats and the bounds on both sets of writes.
  [GdnM1](GdnM1.lean) proves Qwen4's one-block head returns the same
  state and normalized output as the four-block schedule. Across 30
  layers this drops 3,840 completion atomics per single-token step.
  See the [Qwen3.8](../qwen/tests/test_decode_exact.cu) and
  [Qwen4](../qwen4/tests/test_gdn_m1.cu) byte comparisons.
- [Marlin W4](MarlinW4.lean) proves input-fragment and correction-sum
  equality for five shapes, including padding, split boundaries and
  stream-ordered reuse. For the transposed 8 × 16 decode tile it also
  checks operand placement, unique output ownership, scale and store
  addresses, and the order of the eight inner products in a group.
  The final implication assumes an individual rounded MMA dot product
  is unchanged when exchanging its operands. The SM86 comparison tests
  that assumption on the sampled inputs. [Marlin W8](MarlinW8.lean) proves the short
  unsplit path copies every consumed operand, including zeros, while
  halving scheduled shared writes. Both contracts require identical
  weight bits and MMA, scale, conversion and reduction operations.
  Marlin input rows require 16-byte alignment even on the original
  loader. Projections sharing the split-K buffer must be serialized.
  The [W4](../qwen/tests/test_marlin_w4.cu) and
  [W8](../qwen/tests/test_marlin_w8.cu) tests include fallback paths.
- [Algebra](Algebra.lean) proves adapter fusion by exchanging finite
  contractions. [Gated](Gated.lean) proves the triangular Gated DeltaNet
  chunk solution, uniqueness, final state and composition under exact
  arithmetic. [WY](WY.lean) proves that the in-place triangular inversion,
  transformed keys and values, causal outputs and state update compute
  that same serial result, including partially filled 64-row chunks.
  Keys, queries and gates must agree before the transformation. It assumes
  proper synchronization. The scan over log gates requires the exponential
  law. The [prefill cases](baselines/PREFILL.md) show why these identities
  alone cannot establish equality after low-precision matrix products.
  [Online](Online.lean) proves rescaled split attention with the exact
  exponential shift law, including empty and permuted splits. A separate
  theorem gives per-channel equality even for rounded steps when their
  order and inputs match. Arbitrarily regrouping FP32 sums is unsafe.
- [Arithmetic](Arithmetic.lean) proves the signed Walsh–Hadamard inverse,
  scaled dot products and linear combinations for any power-of-two size,
  including the 128- and 256-dimensional paths. The per-term and dot error
  bounds require actual input and rounding errors. The transform laws do
  not survive arbitrary codebook quantization. [Reference](Reference.lean)
  gives sufficient logit-margin tests. There is no certified end-to-end
  error budget through all model layers.
- [Fusion](Fusion.lean) checks half-warp partners, row and stream indices,
  grid-stride ownership and the barrier needed before an aliased write.
  [Routing](Routing.lean) models the two expert grouping passes, offsets,
  scatter and combination in fixed token-slot order under serialized
  atomic updates. This assumes equal per-slot values. It leaves the
  rounded expert matrix products to the [prefill comparison](baselines/PREFILL.md).
  [Binary32](Binary32.lean) gives a round-to-nearest-even
  cancellation example that switches the winning expert. The CUDA test
  covers the cooperative and fallback router, single-token counter and
  alias cases. The counter path formerly chose a different reduction tree.
- [Reduction](Reduction.lean) proves that projecting a pair after the
  five XOR exchanges and the block reduction gives exactly the two
  independent results, even for non-associative arithmetic. The model
  assumes active lanes, aligned barriers and the same operations. It
  gives a concrete overwrite of a total stored in partial slot zero
  and shows why a separate total survives any order of next-call
  partial writes. `make check-racecheck` exercises the affected CUDA
  paths under Compute Sanitizer. See the [two full-model run orders](baselines/PAIRED.md)
  and the [isolated repair](baselines/PANEL-HISTORY.md#isolated-qwen-control).
- [Target5120](Target5120.lean) checks two Qwen3.8 changes in `3f00280`.
  The RMSNorm specialization keeps the lane order and BF16 residual
  rounding. It eliminates 660,480 BF16 rereads per target token across
  129 normalizations. Combining GDN projections A and B retains the
  unique writers and per-lane accumulation order at one token. It
  replaces 96 launches with 48 and preserves the number of thread blocks.
  Both proofs assume matching floating-point operations, contraction,
  barriers, alignment and disjoint buffers except for the residual
  update. These counts concern the source. Actual DRAM traffic depends
  on code generation and caching.
- [Tiles](Tiles.lean) checks the [vision projection](../common/vision_linear.cuh)
  schedules with 64 × 64, 96 × 128 and 128 × 128 blocks and respective
  warp widths of 16, 32 and 64. It checks unique writers, packed stores,
  vector load ownership, padded and XOR shared addresses, `ldmatrix` word
  coordinates, distinct slots in the three-stage pipeline and the order
  of 16-wide MMA steps. This assumes aligned buffers, N and K divisible
  by 16, correct asynchronous copies and barriers, and matching instruction
  semantics. When K mod 32 is 16, the zero-padded last step must preserve
  the actual accumulator.
  The five output cases preserve the original operation order. Qwen adds
  bias before BF16 rounding and applies tanh GELU to the rounded MLP input.
  Inkling rounds before adding V or MLP bias and feeds the FP32 sum to erf
  GELU in the MLP. The proof assumes identical conversions, additions and
  activation functions. It excludes Inkling's small GEMV and unaligned
  output fallback, and the encoders' separate merger GELU. The
  [CUDA test](../qwen4/tests/test_vision_linear.cu) compares 321 projection
  cases against WMMA and separate output passes.
  Tiles also checks masked attention coordinates. Historical
  [vision controls](baselines/VISION.md) compare whole encoders and the
  upstream CPU and GPU implementations separately. Qwen4 missed the 0.995
  cosine cutoff on both revisions. Inkling changed embeddings. Accumulated
  numerical drift remains empirical.
- [Vision](Vision.lean) checks cosine thresholds and minimum values by
  integer inner products on the recorded BF16 words. Cauchy–Schwarz gives
  a necessary condition for a vector to have cosine at least 0.995 with
  two references. Their mutual cosine must be at least 0.98005. For 13
  of 64 Qwen4 rows the upstream CPU and CUDA embeddings fail that test.
  No nonzero finite BF16 output could pass against both. This leaves open
  which reference to use. Separately the Inkling LayerNorm test caught a
  shared-buffer read racing the next write even with identical outputs.

## Selection

- [WarpRoute](WarpRoute.lean) relates the warp winner and repeated
  masking to the original scans on binary32 score bits, including equal
  values, signed zeros, infinities and NaNs. Weight arithmetic remains
  ordered. [MoeDecode](MoeDecode.lean) covers paired W4 coefficients,
  gate slices and ownership of W8 shared channels. The MoE contract
  requires valid expert IDs. The original Qwen4 selector can produce
  sentinel 256 when no eligible score remains, outside the 0–255 input
  range of the downstream kernels. This work preserves that behavior.
  See [Inkling](../inkling/tests/test_route.cu) and
  [Qwen4](../qwen4/tests/test_router.cu) routing and the
  [MoE test](../qwen4/tests/test_moe_decode.cu).
- [DensePrefix](DensePrefix.lean) proves that through length 2,051 the
  complete blocks plus the tail select the entire prefix in order.
  All ten QSA layers can reuse that selection and skip query projection,
  normalization and scoring. The key path must still run. The graph
  selection proof allows arbitrary jumps across the boundary. The
  [sparse verifier](../qwen4/tests/test_sparse_verifier.cpp) checks
  restored, sampled, verified and resumed rows with five cache formats.
- [Draft](Qwen4DraftKey.lean) models the reference, direct and bounded BF16
  key expressions, including signed zero, the negative sentinel, infinities,
  NaNs, index complement and the second-stage slot. Integer identities
  prove eligibility, order, padding, recovery and both rewrites for all
  16-bit scores and local IDs. The reference assumes exact BF16 widening.
  The exhaustive [GPU test](../qwen4/tests/test_kernels.cu) ties these
  bit operations to the actual implementation.
- [Selection](Selection.lean) covers associative argmax, local candidates,
  radix bucket rank and stable ties. [TopK](TopK.lean) proves repeated max
  selection and composition for distinct positive keys with zero padding.
  Its slice and scratch bounds cover the two-stage draft shortlist.
  Respect each kernel's tie rule. A valid mask, distinct indices and
  sufficient capacity are conditions on the caller. See
  [reduction tests](../qwen4/tests/test_decode_reductions.cu).
- [Sparse](Sparse.lean) proves the QSA binary and four-byte radix searches
  agree on the ordered result, including valid zero ties, invalid scores
  and the live tail. It relates both to the historical radix order on
  finite nonnegative keys with positive zero. The former atomic writer
  preserved the selected score multiset but could change membership at a
  tie. Even without ties its emission order could change the GQA sum.
  [Actual Unbound replays](baselines/SPARSE.md) show the effect on a chat
  completion. The proof assumes the same input scores and properly
  synchronized histogram counts and scans. [RadixRank](RadixRank.lean)
  covers the eight-warp histogram scan, rank selection, shortened
  comparisons after a singleton prefix and ordered tie output. The
  block barrier that publishes warp totals also separates rank reads
  from the next update. The [test](../qwen4/tests/test_qsa_selection.cu)
  exercises the ordered results through actual sparse GQA.
- [Trace](Trace.lean) checks little-endian finite binary32 rows exactly
  in units of 2⁻¹⁴⁹, including negative scores, subnormals and both signed
  zeros. It proves uniqueness with lowest-index ties, agreement counts and
  strict disagreements including the attained runner-up. Its raw byte
  test proves exact array equality, distinguishing signed zeros.
  `Trace.paired_check` allows one winner scan when both the bytes and
  proposed indices match. [FastScores](FastScores.lean) proves its
  unsigned 32-bit rank and bounded byte loads return exactly the same
  decision as `Trace.check` for every byte array, width and index. The
  comparison rejects nonfinite challengers as well as nonfinite winners.
  `FastScores.sameBytes_eq` also proves that the machine-indexed byte
  scan gives the same decision for any two arrays as `Trace.sameBytes`.
  These claims concern the recorded arrays. They do not establish
  correct model semantics.
- [WordCap](WordCap.lean) packs a whole row into one integer and tests
  32-bit fields with a masked addition. Two 31-bit operands cannot carry
  into the next field. [Captured](Captured.lean) and the [Swift
  proof](baselines/CheckWitness.lean) check the actual three row literals,
  including the exact scores of the winner and runner-up. [StrictPair](StrictPair.lean)
  also handles negative logits with larger absolute values than the
  winner. In [the proof of all 91 pairs](baselines/CheckPairs.lean),
  kernel reduction checks finiteness, distinct strict winners and both
  runner-up scores over 44,615,096 binary32 scores. An independent
  executable traversal checks the same rankings one score at a time.
  For both proofs a byte reader supplies the literals.
  SHA-256 manifests bind the files to the intended captures.
- [FirstChoice](FirstChoice.lean) also allows tied maxima. Each earlier
  index must have a strictly lower score, while later indices can tie.
  [CheckFirst](baselines/CheckFirst.lean) applies this test to the first
  differing decision in 44 comparisons, covering 21,659,112 binary32
  values. This includes four changes with Qwen4 fast verification.
- [Generation](Generation.lean) checks the actual ID lists for 27
  pack and prompt combinations against two controls each. It proves the
  longest common prefix and counts matching decisions on the forced
  history. Every listed optimized run equals its serial output, so any
  deterministic evaluator of those IDs returns the same score with the
  prompt and answer key held fixed. This result applies only to the runs
  included in those 54 statements. After the first changed decision,
  the control's later predictions still use the serial history.
  Three [archived](baselines/CheckSuffix.lean) and twelve
  [matched-build](baselines/CheckSpeedups.lean) seeded comparisons
  check the sampled sequences and final 64-bit xorshift states against
  128 iterations from seed 42. They make no claim about other seeds.

## Speculation and rollback

[Position](Position.lean) covers a rejected Qwen4 batch following an
image. Recomputing an accepted key needs the same M-RoPE position as a
serial step, including the image offset. The proof tracks the live raw
tail and completed blocks through arbitrary further serial steps. It
assumes identical raw keys, deterministic compression and no integer
overflow. With stand-in image embeddings, the GPU regression at logical
position 2,052 and offset −24 caught four wrong compressed keys before
the fix. This tests position handling independently of image quality.

For full and partial acceptance, `commit_serial` relates copying at
most three accepted keys and their positions into the live tail to
serial replay. It permits stale values in unreachable slots. For ten
layers, `commit_work` counts at least 51 fewer copy or kernel operations
on rejection and 11 fewer on full acceptance. The C++ caller must supply
the same accepted prefix and keep the verification rows alive until commit.

- [Speculative](Speculative.lean) proves equality with serial greedy decode
  for arbitrary proposals, including a short draft, first mismatch, bonus,
  EOS and a finite budget. The model consumes the pending anchor and leaves
  the next emitted token pending. A draft may change without changing the
  verified output if the target rows, commit and stop rules agree. This is
  why MTP, DFlash, DSpark and suffix heuristics share one proof.
- [Adaptive](Adaptive.lean) allows a controller to update private state
  from the proposals and the verified block after each step. Replacing
  the controller preserves tokens and final target state under the same
  causal verification and commit assumptions. It proves the call count
  plus accepted tokens equals the number emitted, even through early
  stopping. It also models the Qwen4 suffix cooldown. In the [Unbound
  replay](baselines/UNBOUND-SUFFIX.md) fewer target calls took more time.
- [DraftState](DraftState.lean) covers Qwen4 MTP scratch. The old proposal
  layer could read an unwritten prompt and an unallocated next page.
  The [cache test](../qwen4/tests/test_mtp_state.cpp) varies stale contents
  while keeping the target fixed. The new layer writes a dense prefix
  from row zero on each chain, uses absolute rotary positions and leaves
  the committed hidden state alone. This changes what the drafter sees.
  Target correctness still requires exact causal verification and commit.
- [Replay](Replay.lean) relates two implementations along a continuation.
  A reference following the candidate's choices makes a free-generation
  comparison through the first mismatch. Later rows measure responses to
  a forced history. An unrelated teacher sequence can agree everywhere
  and still miss a divergence in two steps. A separate score test allows
  a shared logit shift if the spread of the errors is below the top margin.
- [Boundary](Boundary.lean) proves that processing only the returned
  prefix preserves the serial state across a stop or policy change.
  It also shows why checking after an entire speculative block can
  overrun a cutoff. The [two-slot test](../qwen/tests/test_batch_retirement.cpp)
  and [Inkling boundary cases](../inkling/tests/test_greedy.cpp) check
  clipping, cancellation, resumed state and reasoning budgets.
- [Retirement](Retirement.lean) relates a verified batch ordinal to its
  persistent slot. It proves the saved state, hidden row and consumed
  MTP prefix for arbitrary discarded rows, assuming the consumed rows
  agree with the serial recurrence. It also checks reverse-order erasure
  of retired slots and gives a counterexample to committing every match.
- [BatchSplit](BatchSplit.lean) gives the Qwen3.8 short-context rule.
  If the serial graph uses at least eight splits, a verifier ending at
  or before token 128 can use eight. Each nonempty split sees exactly
  one 16-token page and the reducer skips empty summaries. The ninth
  page can change this order. The proof covers the three KV formats
  under identical page contents, arithmetic and completed scratch writes.
  At a 320-token Terminal prefix the previous bucket changed 3,879 of
  5,120 saved hidden values in slot zero despite the same emitted IDs.
- [Rollback](Rollback.lean) proves convolution history, compact GDN cells,
  replay composition, per-layer separation, alias conditions and budget
  bounds given the right row data. [Attention](Attention.lean) proves
  Inkling's local and global partitions, matching key intervals for the
  16-split serial and verification launches using device positions, and
  scratch bounds. It shows that a 1,536-position ring preserves the
  1,024-key window during a prefill of up to 512 tokens. Given the same
  visible inputs and rounded per-key operations, both 16-split paths feed
  the same ordered summaries to the reducer. The proof also exhibits an
  eight-split partition change. Immediate-position launches can take
  a different path.
- [Forced rejection tests](../common/test_verifier.hpp) compare complete
  committed rows and two subsequent steps for the tested Qwen cache modes.
  At each of four prompts they use full acceptance at widths 2 through 8,
  then every possible disagreement at width 8. The [records](baselines/verifiers.txt)
  cover 29 configurations. [Inkling tests](../inkling/tests/test_greedy.cpp)
  compare DSpark, target-only generation and teacher-forced graph/eager
  paths. Tests check actual score buffers and subsequent observable state.
  They do not exhaust all stop, eviction or context-limit cases.
- [Sparse verifier tests](baselines/SPARSE.md) cross the first selection
  boundary in all five Qwen4 cache formats. The optional `--fast-verify`
  changes arithmetic. On the [Swift probe](baselines/FAST-VERIFY.md)
  it changed scores on every prompt and changed IDs on four of six.
  The portable evidence checks the two strict winners at each first
  disagreement. The exact speculative argument cannot justify this mode.

## Sampling

[Graph](Graph.lean) proves the causal mask and RNG consumption for the
used prefix of a candidate batch. It includes a counterexample for stale
graph parameters. [Sampling](Sampling.lean) proves the ideal single-step
acceptance and residual law for finite integer masses, including zero
draft mass and the no-rejection case. It requires the correct target and
proposal laws and random draws. Equality in distribution does not imply
the same token at the same seed. Finite RNGs, Gumbel approximations,
top-k truncation, different penalties and policy changes need their own
controls. The sampled Swift replay checks IDs and final RNG for specific
workloads. It does not certify arbitrary stochastic samplers.

[Penalty](Penalty.lean) proves that combining a unique history with the
first occurrence of each newly consumed ID gives the serial penalty
mask for every hypothetical row. The previous sampled MTP and suffix
path could omit the pending token, enough to change a winner. The
[penalty regression](../qwen/tests/penalty_history.hpp) checks eight
rows with duplicates and future IDs, then compares all 248,320 scores
on the first verified row against one-token decoding. This requires
valid IDs, an accurate history upload and the same per-cell arithmetic.

[TieOrder](TieOrder.lean) proves coverage and ordering of contiguous
token ranges, the per-lane ballot mask, compacted slot bounds and the
number of cutoff ties retained. It assumes the supplied counts and masks
are correct. In Qwen3.8, atomic allocation in the fallback used to choose
23 different sets in 24 runs at `top_k=65` on a uniform 248,320-entry
row. All 24 failed the lowest-index contract. The fixed build retained IDs
0 through 64 in every run. [Tests](../qwen/tests/test_decode_exact.cu)
also exercise the 8,192-score compaction boundary. The new deterministic
sum order and multiplication by the tie count can change rounded mass
and hence the stochastic output. This is a correction to the fallback,
with no speed or exact historical probability claim.

[Cdf](Cdf.lean) gives a binary32 counterexample to reconstructing the
previous cumulative mass by subtraction. The old CUDA path skipped a
valid draw at token 18 and selected token 20. The replacement takes the
first positive crossing and retains a last-positive fallback. Lean checks
the selection order, early exit and two-stage composition for exact masses.
The [CUDA test](../qwen/tests/test_decode_exact.cu) exercises 34 draws.
Rounded sums can still differ across implementations.

[Uniform](Uniform.lean) checks the binary64-to-binary32 conversion of
Qwen3.8's 53-bit draws, including the midpoint that rounds to one.
For seed 6363741353521137 the seventh draw used to reach exactly 1.0f.
The strict MTP test could reject a proposal with the same positive mass
on both sides. Clamping to the predecessor of one preserves every smaller
rounded value. The proof assumes round-to-nearest-even and the MTP
comparison in double precision. The [CPU test](../qwen/tests/test_batch_retirement.cpp)
checks all eight draws and the generator state.

Qwen3.8 DFlash formerly multiplied its proposal and draw in binary32.
For binary32 inputs `0.1f`, `0.75f` and target mass `0.075f`, rounding
the product first produced a tie. The original GPU test accepted zero
proposals. The corrected product in binary64 accepted the first and
rejected the next, a true tie. Sparse padding now uses ID −1 so it
cannot replace the probability of token 0. A cumulative mass just below
one used to select zero-mass token 15 instead of token 11. The [CUDA
regressions](../qwen/tests/test_dflash2.cu) check all three cases,
nonfinite inputs and very negative scores. These changes affect some
sampled outputs. Proposal softmax and cumulative mass still use binary32.
[DFlashSample](DFlashSample.lean) proves exact binary64 representation
of the product of any two finite binary32 numbers, including subnormals.
It checks the rounded tie above, and relates the 16-way selector and
its sparse lookup to the stored masses. These proofs assume IEEE
widening and multiplication. The [full-model controls](baselines/DRAFT.md)
check greedy parity and sampling with a one-token target support.

[Midpoint](Midpoint.lean) covers all 64-bit hash outputs. The last 24-bit
bucket used to round to 1. Clamping it makes the input to the first
logarithm strictly interior. In an SM86 test, the fast logarithm still
gave a score of 3.61908 instead of 1.63553 and beat the correct 1.80702
winner. [The regression](../inkling/tests/test_sampling.cu) compares the
new transform using `logf` with a double reference at every rounded input.
The largest absolute difference across 16,777,216 buckets was 5.51 × 10⁻⁷.
This test measures the logarithms separately from the interval proof.
Hash independence and CPU/GPU rounding at the min-p cutoff remain assumptions.

Inkling's [DSpark verifier](../inkling/src/dspark_verify.hpp) now requests
host draws only through the emitted prefix. A reasoning boundary used to
consume draws for discarded proposals before forcing the closing tokens.
The GPU still uses one seed to prepare all eight rows. The [CPU test](../inkling/tests/test_dspark_verify.cpp)
checks the callback order and number of draw requests for all 64 combinations
of a first rejection or full acceptance and a stopping position. It
uses a simulated chooser. Serial and speculative sampling have different
draw schedules.

## Memory and scheduling

[Memory](Memory.lean) proves address bounds, non-aliasing under an
injective page map, separation of storage pools, prefix reuse at a valid
boundary and projection of independent worker state. It includes a
changed-suffix case. Snapshot bytes and metadata must be correct. A hash
alone is insufficient to prove prefix or image equality. CUDA dependency
ordering, eviction policy, graph lifetime and overlapping HTTP requests
require implementation tests. The [serving](../qwen4/tests/test_serving.cpp),
[stream](../qwen4/tests/test_stream_writer.cpp) and parser tests cover
specific invariants. They give no universal race-freedom, liveness,
queueing or throughput guarantee.

[PagedSnapshot](PagedSnapshot.lean) uses physical pitch on the Qwen4
device and logical pitch on the host. It proves the merged page plan
covers the live prefix, the copies stay in bounds and a restore to a
different mapping recovers each byte without touching other workers.
It assumes valid injective mappings, disjoint ownership, complete
compression blocks and successful ordered transfers. The [GPU replay](baselines/WORKERS.md)
compares the actual host snapshots, fragmented restores, retries and
continuation scores against a static model.

[WorkerPool](WorkerPool.lean) covers the ordered CUDA graph key and
the sum of rounded context sizes. It assumes fewer than 2⁶⁴ capture
identities, unchanged bindings within each identity, exclusive worker
leases, and correct page accounting. An idle peer cannot prevent a
request that otherwise fits. The physical pool can still run out under
concurrent demand. [HTTP tests](../qwen4/tests/test_serving.cpp) cover
failed prefill, terminal stream errors and recovery through a host hit.
The admission proof checks that a nonzero ID implies successful target
initialization after any sequence of resets, initializations and
attachments. The previous attachment rule could give an uninitialized
target a fresh ID. The [worker test](../qwen4/tests/test_worker_dflash.cpp)
checks rejection with the loaded drafter before running either worker.

[PageRestore](PageRestore.lean) checks the live reference counts through
partial allocation, mixed host and resident pages, successful restoration
and rollback. Each fresh allocation already owns one reference. Acquiring
it again leaked one reference after retirement. Host slots waiting to be
restored must remain protected during a nested spill. The proof starts
after releasing the old state, with validated metadata, serialized access
and no counter or epoch overflow. The [cache tests](../qwen/tests/cache_lifetime.hpp)
exercise duplicate saves, actual device and host copies, failed allocation
and a second eviction while a restore is in progress.

[Admission](Admission.lean) bounds the pages held when requests share the
Qwen3.8 pool. A speculative request may need up to five extra token positions
and a handoff can already hold a longer draft. The scheduler reserves space
for each request with no sharing assumed. At exact capacity each live page
can have only one owner, so an epoch change can invalidate an old snapshot
without borrowing another page. This depends on counting all active pages
and updating references serially. The [batch test](../qwen/tests/test_batch_retirement.cpp)
uses two-token output limits. With 256 pages, two 2,032-token prompts fit
concurrently and two 2,048-token prompts need separate turns. Requests
may wait longer when both could have finished early or kept a shared prefix.
The initial dispatch and later handoff check the same queue head and page
reservation. A waiting request for log probabilities, an image or more
pages than remain must not force a solo request off its speculative path.

## Work and recorded performance

[Work](Work.lean) separates emitted tokens from target calls and gives
the exact break-even condition under a constant serial-step cost. Runtime
overhead includes the drafter, extra target work and rollback. It also
proves the integer duration comparison with rounding allowances for equal
work. [Rates](Rates.lean) bounds aggregate speed from rounded prompt rates.
[Timing](Timing.lean) applies these results to the actual integers from the
logs. Run `make check-proofs PROOF_OUT=/tmp/Measurements.lean` with a new
path to keep a copy of the kernel-checked statements. They quantify over
all measured run pairs or a specified aggregate, under the stated
assumptions about clock rounding and work. The same file includes the
54 generation comparisons and 25 seeded replays, including ten across
the first sparse position. For the matched builds,
Lean also checks the sorted permutation, median duration, rounded rates
and ratios. The timing proof covers the recorded numbers. The source
work counts make no assumption about cache hits or clock speed.
[Recorded measurements](baselines/timings/) include slower cases.
The [worker comparisons](baselines/WORKERS.md) measure aggregate
throughput against serialized requests. The [long-prompt comparison](baselines/PERFORMANCE.md#qwen4-qsa-selection)
measures a single request after a real prefill. The two gains cannot
be multiplied to predict service throughput.
The `record` entries in the history cover imports, operational changes,
defaults and observations. Deployment, ABI changes, OpenAI response
formatting and external Strata precision experiments make no native
mathematical parity claim.

## Before claiming a new speedup

1. State the baseline and contract, including effective precision, cache,
   workload, RNG/stop behavior, output quantity and speed threshold.
2. Add a model or lemma for the transformation and import it in
   [Check](Check.lean). Keep assumptions visible. For changes to order or
   precision, seek a counterexample and report a bound or measured drift.
3. Run `make check-evidence` and `make all && make check`. Add a negative
   test that would fail on the wrong implementation. Run the affected
   production path with matching weights and fixed inputs on an exclusive GPU.
4. Run [the candidate comparison](baselines/README.md) and retain the
   measurements. Default to full-logit equality. A top-1 claim must be
   labelled as such. Confirm the workload actually reaches the changed
   branch. Long-context, stochastic and concurrent changes need additional
   workload-specific tests. Never replace the baseline with a candidate
   merely because it runs faster.
