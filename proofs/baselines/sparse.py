"""Validate Qwen4 sparse replay logs and reproduce the committed report."""

import argparse
from collections import deque, namedtuple
from hashlib import sha256
from pathlib import Path
import re
from statistics import median
from struct import unpack


HERE = Path(__file__).resolve().parent
CASES = ("repeat", "code", "portuguese", "json")
PHASES = ("cold", "restored", "accept7", "reject2")
COMMITS = {"accept7": 8, "reject2": 3}
STOPS = {248044, 248046}
MS = r"[0-9]+\.[0-9]{3}"
Run = namedtuple("Run", "pending first phases traces medians")
Counts = namedtuple("Counts", "order rows elements peak scores ids outputs")


def require(valid, message):
    if not valid:
        raise ValueError(message)


def prompts(manifest):
    paths = {}
    for line in manifest.splitlines():
        entry = re.fullmatch(r"([0-9a-f]{64})  ([a-z]+/(?:before|after)/(?:prompt\.i32|rows\.bin))", line)
        require(entry and entry[2] not in paths, "Malformed or duplicate sparse digest")
        paths[entry[2]] = entry[1]
    require(paths.keys() == {f"{case}/{side}/{name}" for case in CASES
                            for side in ("before", "after") for name in ("prompt.i32", "rows.bin")},
            "Unexpected sparse evidence set")
    result = {case: paths[f"{case}/before/prompt.i32"] for case in CASES}
    require(len(set(result.values())) == len(CASES), "Repeated prompt")
    for case, digest in result.items():
        require(digest == paths[f"{case}/after/prompt.i32"], f"Changed {case} prompt")
    return result


def parse(text, after):
    lines = deque(text.splitlines())

    def take(pattern):
        line = lines.popleft() if lines else ""
        match = re.fullmatch(pattern, line)
        require(match, f"Expected {pattern!r}, found {line!r}")
        return match.groups()

    def tokens(label):
        row, = take(label + r" greedy=((?:[0-9]+,){14})")
        ids = tuple(map(int, row[:-1].split(",")))
        require(all(0 <= i < 248320 for i in ids), "Bad token ID")
        require(case == "repeat" or STOPS.isdisjoint(ids), f"Early stop in {case}")
        return ids

    def commit(phase):
        n = COMMITS[phase]
        take(f"{phase} committed={n} expected={n}")

    results = {}
    for case in CASES:
        take(f"case={case} stop_check={int(case != 'repeat')}")
        take("K8V5 ctx=2064 chunk=128 prefix=2050 full_layers=10 greedy verifier_width=8")
        prefill, pending = take(rf"dense_prefix_ms=({MS}) pending=([0-9]+)")
        require(0 < float(prefill) < float("inf") and int(pending) < 248320 and
                (case == "repeat" or int(pending) not in STOPS), "Invalid prefix")
        summaries, traces, medians = {}, {}, {}
        for phase in PHASES:
            if phase in COMMITS:
                commit(phase)
            # The first sparse layer always prints. The old selector may
            # print another example for its first changed attention output.
            sample = (f"example {phase} len=2052 " +
                      r"layer=([0-9]+) score0=([0-9]+\.[0-9]+) cutoff=([0-9]+\.[0-9]+) tied=1 take=1 same_set=1")
            if not after:
                sample += r" block\[0\]=([0-9]+)/0(?: bf16\[([0-9]+)\]=([a-f0-9]{4})/([a-f0-9]{4}))?"
            layer, score, cutoff, *example = take(sample)
            require(layer == "3" and 0 < float(cutoff) <= float(score) < float("inf"), "Invalid first layer")
            if phase == "cold":
                first = score, cutoff
            require(first == (score, cutoff), "First sparse score or cutoff changed")
            if not after:
                require(0 < int(example[0]) < 513, "Invalid block example")
                if example[1] is None:
                    layer, _, _, *example = take(sample)
                    require(int(layer) in range(7, 40, 4), "Wrong example layer")
                block, index, x, y = example
                require(0 < int(block) < 513 and index is not None and int(index) < 4096 and x != y,
                        "Invalid BF16 example")
                a, b = (unpack(">f", bytes.fromhex(bits + "0000"))[0] for bits in (x, y))
            traces[phase] = tokens(phase)
            fields = take(f"QSA {phase} rows=140 scored=130 cutoff_ties=0 set_diff=0 " +
                          r"order_only=([0-9]+) bf16_rows=([0-9]+) bf16_elements=([0-9]+) max_abs=([0-9.]+) "
                          r"vs_cold_scores=([0-9]+) vs_cold_ids=([0-9]+) vs_cold_bf16=([0-9]+)")
            s = Counts(*map(int, fields[:3]), float(fields[3]), *map(int, fields[4:]))
            if after:
                require(not any(s), "Residual sparse disagreement")
            else:
                require(s.order == 130 and 0 < s.rows <= s.order and s.rows <= s.elements <= s.rows * 4096
                        and 0 < abs(a - b) <= s.peak < float("inf"), "Invalid legacy comparison")
                require(all(v == 0 if phase == "cold" else 0 < v <= 130 for v in s[4:]),
                        "Invalid comparison with cold replay")
            summaries[phase] = s

        for policy in ("binary", "radix"):
            serial = traces[policy] = tokens(policy)
            runs = [tokens(f"{policy}_time{i}") for i in range(1, 6)]
            traces.update({f"{policy}_time{i}": ids for i, ids in enumerate(runs, 1)})
            samples, middle, rate, drift, verdict = take(
                rf"{policy} decode_tokens=14 ms=((?:{MS},){{5}}) median_ms=({MS}) tok_s=({MS}) "
                r"repeat_drift=([0-5]) vs_cold=(EXACT|DIFF)")
            times = [int(t.replace(".", "")) for t in samples[:-1].split(",")]
            us, milli_rate = (int(t.replace(".", "")) for t in (middle, rate))
            # Both the median and its reciprocal were rounded independently.
            require(min(times) > 0 and median(times) == us and
                    (2*us-1)*(2*milli_rate-1) <= 4*14*10**9 <= (2*us+1)*(2*milli_rate+1),
                    "Inconsistent timing summary")
            medians[policy] = middle
            require(int(drift) == sum(ids != serial for ids in runs) and
                    (verdict == "EXACT") == (serial == traces["cold"]), "Incorrect serial verdict")
            for phase in COMMITS:
                commit(phase)
                status, = take(f"{policy} {phase} vs_serial=(EXACT|DIFF)")
                actual = serial if status == "EXACT" else tokens(phase)
                require((actual == serial) == (status == "EXACT"), "Incorrect verifier verdict")
                traces[f"{policy}_{phase}"] = actual
        for name, ids in traces.items():
            if after or name.startswith("radix") or case in ("portuguese", "json"):
                require(ids == traces["cold"], f"Unexpected drift for {case} {name}")
        results[case] = Run(pending, first, summaries, traces, medians)
    take("sparse_replay=" + ("EXACT" if after else "DIFF"))
    require(not lines, "Unexpected trailing data")
    return results


def verify_modes(text, baseline):
    """Check the exhaustive length sweep, including all serial resumes."""
    modes = ("k8v5", "bf16", "int8", "wht4", "k8v4")
    packs = ("qwen4", "unbound", "swift", "dense8")
    widths = [(width, keep) for width in range(2, 9) for keep in range(1, width + 1)]
    accepted = sum(w == keep for w, keep in widths)
    verified = sum(keep for _, keep in widths)
    resumed = sum(4 - (2050 + keep) % 4 + 1 for _, keep in widths)
    pattern = (
        rf"pack=([a-z0-9]+) sparse_verifier kv=([a-z0-9]+) ctx=4096 chunk=128 radix=1 "
        rf"prefix=2050 widths=2\.\.8 cases={len(widths)} full={accepted} rejected={len(widths)-accepted} "
        rf"restored=11 verified={verified} resumed={resumed} checked={11+verified+resumed} "
        r"vocab=248320 cold_tied_rows=([0-9]+) pending=([0-9]+) greedy=([0-9,]+) EXACT")
    runs = {}
    for line in text.splitlines():
        m = re.fullmatch(pattern, line)
        require(m, "Failed or malformed sparse verification")
        pack, mode, ties, pending, raw = m.groups()
        key = pack, mode
        require(key not in runs and int(ties) <= 11, "Duplicate run or invalid tie count")
        ids = tuple(map(int, (pending, *raw.split(","))))
        require(len(ids) == 12 and max(ids) < 248320 and STOPS.isdisjoint(ids),
                "Invalid sparse continuation")
        runs[key] = ids
    require(list(runs) == [(p, m) for p in packs for m in modes], "Incomplete verification")
    require(runs["unbound", "k8v5"] == (int(baseline.pending), *baseline.traces["radix"][:11]),
            "Repaired Unbound control drifted")
    return [len(set(runs[p, m] for m in modes)) for p in packs]


def report(before, after, manifest, verifier=None):
    old, new = parse(before, False), parse(after, True)
    if verifier is None:
        verifier = (HERE / "sparse/verifier.txt").read_text()
    counts = verify_modes(verifier, new["code"])
    hashes = prompts(manifest)
    for case, run in old.items():
        require((run.pending, run.first, run.traces["radix"]) ==
                (new[case].pending, new[case].first, new[case].traces["radix"]),
                f"Changed baseline for {case}")
    code = old["code"].traces
    changed = {key for key, ids in code.items() if ids != code["binary"]}
    repeats = [str(i) for i in range(1, 6) if f"binary_time{i}" in changed]
    require(repeats and changed == {"binary_accept7", "binary_reject2"} |
            {f"binary_time{i}" for i in repeats}, "Missing code regression")
    differences = {(i, a, b) for k in changed for i, (a, b) in
                   enumerate(zip(code["binary"], code[k]), 1) if a != b}
    require(len(differences) == 1, "Expected a single code decision change")
    step, reference, alternate = differences.pop()
    repeat = old["repeat"].traces
    stop = next((i for i, x in enumerate(repeat["cold"], 1) if x in STOPS), None)
    first = min((i for ids in repeat.values() for i, (x, y) in
                 enumerate(zip(ids, repeat["cold"]), 1) if x != y), default=None)
    require(stop and first and first > stop, "Expected only post-stop drift on repeat")

    rows = [s for run in old.values() for s in run.phases.values()]
    timed = ", ".join(repeats[:-1]) + " and " + repeats[-1] if len(repeats) > 1 else repeats[0]
    lines = [f"""# Qwen4 sparse attention replay

**The repaired binary selector matched stable radix on all {sum(s.order for s in rows):,} sparse rows.**
The original selector chose the same blocks in a different order on every
sparse row. That changed at least one BF16 attention value on {sum(s.rows for s in rows):,} rows.

On the code prompt, the original binary selector returned token `{reference}`
at greedy decision {step} in the serial warm-up. Timed runs {timed} returned
`{alternate}`, as did both speculative checks. All repaired runs agreed with radix
on `{reference}`. Decisions start after the pending token from the prompt.
All three chat prompts stayed clear of both stop IDs, `248044` and `248046`.
The Portuguese and JSON decisions agreed throughout both passes.

The `repeat` stress test kept decoding after the first stop at decision {stop}.
Its first disagreement was at decision {first}. These later IDs test the kernels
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
|---|---|---|---|---|---|---|---|---|"""]
    for case, run in old.items():
        for phase, s in run.phases.items():
            lines.append(f"| {case} | {phase} | " + " | ".join(map(str, s)) + " |")
    lines.append("""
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
|---|---|---|---|---|""")
    for case in CASES:
        times = [run[case].medians[k] for k in ("binary", "radix") for run in (old, new)]
        lines.append(f"| {case} | " + " | ".join(times) + " |")
    lines.append("""
## Reproduction

Both builds used matching prompt digests from [the capture manifest](sparse.sha256).
`repeat` cycles the pinned 128-token trace. The three chat prompts request
Python code, a Portuguese analysis or JSON conversion of sensor readings.

| Prompt | SHA-256 of prompt.i32 |
|---|---|""")
    lines.extend(f"| {case} | `{digest}` |" for case, digest in hashes.items())
    lines.append(f"""
| Replay log | SHA-256 |
|---|---|
| [Original](sparse/before.txt) | `{sha256(before.encode()).hexdigest()}` |
| [Repaired](sparse/after.txt) | `{sha256(after.encode()).hexdigest()}` |

Run `python3 -B proofs/baselines/sparse.py` to check the logs and prompt
digests against this report. Add `--report` to
print the Markdown. [CheckSparse.lean](CheckSparse.lean) separately checks
the captured rows. These measurements cover four prompts on one packed
model and leave accuracy against the original BF16 weights open.""")
    lines.append(f"""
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
| Base | {counts[0]} |
| Unbound v1.4 | {counts[1]} |
| Swift | {counts[2]} |
| Swift with W8 dense overlay | {counts[3]} |

The first ID is pending after prefill. These are in-process comparisons.
The log checker recomputes the counts and matches the repaired Unbound
K8V5 IDs to the earlier replay. It does not re-read these 5,040 rows.
Verification log SHA-256 `{sha256(verifier.encode()).hexdigest()}`.""")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", action="store_true", help="Print the generated report")
    args = parser.parse_args()
    logs = ("sparse/before.txt", "sparse/after.txt", "sparse.sha256")
    text = report(*((HERE / name).read_text() for name in logs))
    if args.report:
        print(text, end="")
    else:
        require(text == (HERE / "SPARSE.md").read_text(), "Stale sparse replay report")
