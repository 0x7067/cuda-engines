# Qwen4 sparse attention replay

**The repaired binary selector matched stable radix on all 2,080 sparse rows.**
The original selector chose the same blocks in a different order on every
sparse row. That changed at least one BF16 attention value on 1,527 rows.

On the code prompt, the original binary selector returned token `37780`
at greedy decision 10 in the serial warm-up. Timed runs 1, 3 and 5 returned
`795`, as did both speculative checks. All repaired runs agreed with radix
on `37780`. Decisions start after the pending token from the prompt.
All three chat prompts stayed clear of both stop IDs, `248044` and `248046`.
The Portuguese and JSON decisions agreed throughout both passes.

The `repeat` stress test kept decoding after the first stop at decision 10.
Its first disagreement was at decision 13. These later IDs test the kernels
outside normal chat generation.

## Attention comparisons

RTX 3090, Qwen4 Unbound v1.4 W4 with W8 PLE, K8V5 cache, greedy decoding,
2,064-token context and 128-token chunks. Each 2,050-token prefix left
14 decisions. Ten full attention layers at each length from 2,051 through
2,064 gave 140 rows per phase. The first ten rows fit the dense budget.
The remaining 130 include every partial tail length. In both passes every
block tied at the cutoff fit within the budget.

The table shows the original binary selector. Order and BF16 compare
binary with radix on identical scores, queries and cache contents. The last
three columns compare binary with its own cold serial run at each layer and
position. They count changed score rows, ordered block lists and attention
rows. After repair **every difference column was zero across all four
prompts and all four phases**.

| Prompt | Phase | Order only | BF16 rows | BF16 values | Max abs | Scores vs cold | Lists vs cold | BF16 vs cold |
|---|---|---|---|---|---|---|---|---|
| repeat | cold | 130 | 93 | 161 | 0.0009765625 | 0 | 0 | 0 |
| repeat | restored | 130 | 93 | 184 | 0.001953125 | 77 | 54 | 85 |
| repeat | accept7 | 130 | 93 | 185 | 0.001953125 | 111 | 98 | 120 |
| repeat | reject2 | 130 | 96 | 183 | 0.00390625 | 103 | 64 | 111 |
| code | cold | 130 | 98 | 188 | 0.00390625 | 0 | 0 | 0 |
| code | restored | 130 | 92 | 175 | 0.001953125 | 99 | 29 | 104 |
| code | accept7 | 130 | 93 | 196 | 0.001953125 | 111 | 62 | 120 |
| code | reject2 | 130 | 95 | 181 | 0.00390625 | 99 | 46 | 108 |
| portuguese | cold | 130 | 102 | 199 | 0.00390625 | 0 | 0 | 0 |
| portuguese | restored | 130 | 97 | 185 | 0.001953125 | 88 | 38 | 94 |
| portuguese | accept7 | 130 | 102 | 195 | 0.001953125 | 117 | 67 | 123 |
| portuguese | reject2 | 130 | 99 | 188 | 0.0078125 | 117 | 45 | 121 |
| json | cold | 130 | 96 | 183 | 0.001953125 | 0 | 0 | 0 |
| json | restored | 130 | 87 | 168 | 0.0009765625 | 107 | 53 | 111 |
| json | accept7 | 130 | 94 | 177 | 0.00390625 | 109 | 84 | 117 |
| json | reject2 | 130 | 97 | 186 | 0.00390625 | 112 | 62 | 115 |

`restored` replays the saved prefix. `accept7` accepts seven known drafts
and commits eight rows. `reject2` changes the third draft and commits
three rows. Both checks continue serially to the context limit. The probe
compares only committed rows. The separate greedy checks above use fresh
models without attention capture.

## Observed decode time

Each build ran in a separate pass, binary first and radix second for each
prompt. Each cell is the median wall time in milliseconds for five warmed
14-decision runs through the whole model. Loading, prefill, graph capture
and snapshot restore are excluded. The run order and changing legacy
decisions limit any speed comparison.

| Prompt | Original binary | Repaired binary | Radix before | Radix after |
|---|---|---|---|---|
| repeat | 64.759 | 65.623 | 64.340 | 64.732 |
| code | 65.365 | 65.537 | 64.709 | 64.858 |
| portuguese | 65.286 | 65.516 | 64.718 | 64.908 |
| json | 65.265 | 65.626 | 64.645 | 65.015 |

## Reproduction

Both builds used matching prompt digests from [the capture manifest](sparse.sha256).
`repeat` cycles the pinned 128-token trace. The three chat prompts request
Python code, a Portuguese analysis or JSON conversion of sensor readings.

| Prompt | SHA-256 of prompt.i32 |
|---|---|
| repeat | `2bb678c19151b1154ce63752ec4a844599867276d6df45f375cabf0befb32c0c` |
| code | `eade87a87035000dc49bc3957bbc91ee7dc3d20eed6f329bcbc049d240512a98` |
| portuguese | `4153e264b3fc6782dbae125abc39dd0402ec10aeab1f256c1938c1034762596b` |
| json | `edcc32f2b45ddc2fe4b25d30922f5d5d4778c73f120d5d570541df9f96fb9926` |

| Replay log | SHA-256 |
|---|---|
| [Original](sparse/before.txt) | `8b23b99f16dbbdc7a708103717fd4fb2ab05fc58903c40a5dfe0ea0c1fa7b279` |
| [Repaired](sparse/after.txt) | `f3d8b4ac85f02e7981af8a51c3f587cd7fab6858d91d4c45df26db1cceff97df` |

Run `python3 -B proofs/baselines/sparse.py` to check the logs and prompt
digests against this report. Add `--report` to
print the Markdown. [CheckSparse.lean](CheckSparse.lean) separately checks
the captured rows. These measurements cover four prompts on one packed
model and leave accuracy against the original BF16 weights open.

## All rejection positions across the first sparse block

Using the same code prompt, [test_sparse_verifier](../../qwen4/tests/test_sparse_verifier.cpp)
ran with context 4096, chunk 128 and radix selection on the RTX 3090. For
each pack and cache it restored a 2,050-token prefix, forced every possible
accept length at widths 2 through 8, then decoded to the next block
boundary plus one position. The [20 GPU records](sparse/verifier.txt) give
700 cases, including 560 rejections. All 5,040 compared rows matched the
corresponding cold serial IDs and all 248,320 BF16 logits. Each run checks
11 restored, 119 committed and 122 resumed rows. The comparison holds the
cache format and effective weights fixed.

| Target | Distinct 12-ID traces across K8V5, BF16, INT8, WHT4 and K8V4 |
|---|---:|
| Base | 1 |
| Unbound v1.4 | 2 |
| Swift | 3 |
| Swift with W8 dense overlay | 1 |

The first ID is pending after prefill. These are in-process comparisons.
The log checker recomputes the counts and matches the repaired Unbound
K8V5 IDs to the earlier replay. It does not re-read these 5,040 rows.
Verification log SHA-256 `f85771d8a1ea891824264da3436ca588a0562ddbbf89e22d4c7b46df292a4491`.
