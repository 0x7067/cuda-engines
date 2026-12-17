"""Compare selected Qwen4 revisions with one QBN4 and one public-API driver."""

import argparse
from dataclasses import dataclass
from fractions import Fraction
import hashlib
from pathlib import Path
import shutil
from statistics import median

import numpy as np

from controls import HERE, prepare_trace, proposals, verify, verify_inputs

def snapshots(path=HERE / "revisions.list"):
    from string import hexdigits
    result = {"qwen": [], "inkling": [], "qwen4": []}
    for line in path.read_text().splitlines():
        engine, revision = line.split()
        if (engine not in result or len(revision) != 40
                or any(c not in hexdigits for c in revision)
                or revision[:7] in result[engine]):
            raise ValueError("Bad or duplicate snapshot")
        result[engine].append(revision[:7])
    if tuple(map(len, result.values())) != (16, 17, 26):
        raise ValueError("Incomplete historical series")
    return {name: tuple(values) for name, values in result.items()}


SNAPSHOTS = snapshots()
COMMITS = SNAPSHOTS["qwen4"]
MODES = ("bf16", "wht4")
WIDTH = 248320


@dataclass
class Trial:
    predictions: list[int]
    prefill: list[int]
    decode: list[int]


def parse(text):
    # EXACT here refers only to repeated outputs within a single build.
    lines = text.splitlines()
    if len(lines) != 14:
        raise ValueError("Expected seven lines per mode")
    result = {}
    for index, mode in enumerate(MODES):
        start = 7 * index
        fields = lines[start].split()
        if (len(fields) != 131 or fields[:2] != [mode, "decode_ids"]
                or fields[-2] != "prefill_id"):
            raise ValueError(f"Bad predictions for {mode}")
        ids = [int(t) for t in fields[2:-2] + fields[-1:]]
        if min(ids) < 0 or max(ids) >= WIDTH:
            raise ValueError("Out-of-range token")
        sample = Trial(ids, [], [])
        for i in range(1, 6):
            row = lines[start+i].split()
            if (len(row) != 8 or row[:4] != [mode, "repeat", str(i), "prefill_ns"]
                    or row[5::2] != ["decode_ns", "EXACT"]):
                raise ValueError("Missing repeated measurements")
            if not all(t.isdecimal() and int(t) > 0 for t in (row[4], row[6])):
                raise ValueError("Invalid duration")
            sample.prefill.append(int(row[4]))
            sample.decode.append(int(row[6]))
        if lines[start+6] != f"{mode} 127 + 128 full vocabulary logit rows":
            raise ValueError(f"Incomplete capture for {mode}")
        result[mode] = sample
    return result


def timings(controls):
    lines = (controls / "run.txt").read_text().splitlines()
    if lines and lines[0].startswith("Loaded Qwen4 qbin in "):
        lines.pop(0)
    text = "\n".join(lines) + "\n"
    return text, parse(text)


def capture(path):
    n = 127 if path.suffix == ".f32" else 128
    if path.stat().st_size != 4 * n * WIDTH:
        raise ValueError(f"Invalid shape for {path}")
    return np.memmap(path, mode="r", dtype="<f4", shape=(n, WIDTH))


def compare(before, after, mode):
    """Keep exact row equality, top-1 and timed path parity distinct."""
    same = winners = 0
    for suffix in (".f32", ".panel"):
        a = capture(before / (mode + suffix))
        b = capture(after / (mode + suffix))
        same += int((a.view("<u4") == b.view("<u4")).all(axis=1).sum())
        winners += int((a.argmax(axis=1) == b.argmax(axis=1)).sum())
    return same, winners


def check_prefixes(root, records, width, stage, parity):
    """Tie the end-of-prefill logits to the IDs returned on the timed path."""
    if stage == "decode":
        # Only legacy runs predate both the manifest and the prefix captures.
        # A Qwen4 capture contains both cache modes. Missing both files
        # for the selected mode must not downgrade a partial capture.
        folders = {(root / p).parent for p, _ in records}
        paths = [root / "capture.json"]
        for folder in folders:
            paths.extend(folder.glob("*.prefix"))
        if not any(path.exists() or path.is_symlink() for path in paths):
            return ""
    data, lines = [], []
    for path, expected in records:
        file = root / path
        if file.stat().st_size != len(expected) * width * 4:
            raise ValueError("Invalid prefix capture")
        values = np.fromfile(file, "<f4").reshape(len(expected), width)
        if proposals(values, *values.shape) != expected:
            raise ValueError("Timed ID disagrees with prefix scores")
        data.append(values)
        lines.append("\t".join(map(str, (path, width, *expected))) + "\n")
    if parity == "bytes" and not np.array_equal(data[0].view("<u4"), data[1].view("<u4")):
        raise ValueError("Different full prefill logits")
    return "".join(lines)


def speed(old, new):
    return Fraction(median(old), median(new))


def bounds(old, new, addends=1):
    """Strict interval in thousandths over every pair, allowing 0.5 ns per addend."""
    if addends < 1 or 2 * min(*old, *new) <= addends:
        raise ValueError("Duration too short for its rounding bound")
    lo = ((2 * min(old) - addends) * 1000 - 1) // (2 * max(new) + addends)
    hi = ((2 * max(old) + addends) * 1000) // (2 * min(new) - addends) + 1
    return lo, hi


def intervals(runs):
    pairs = list(zip(runs, list(runs)[1:]))
    if len(runs) > 2:
        pairs.append((next(iter(runs)), next(reversed(runs))))
    for a, b in pairs:
        for mode in MODES:
            before, after = runs[a][mode], runs[b][mode]
            for stage in ("prefill", "decode"):
                lo, hi = bounds(getattr(before, stage), getattr(after, stage))
                equal = "same" if before.predictions == after.predictions else "different"
                yield f"{a} {b} {mode} {stage} {lo} {hi} {equal}\n"


def gate(old, new, matches, parity, stage, minimum, *, rows=255, addends=1):
    if parity not in ("bytes", "top1") or stage not in ("prefill", "decode") or minimum < 1:
        raise ValueError("Specify a positive performance claim and a parity contract")
    if old.predictions != new.predictions or matches[1] != rows:
        raise ValueError("Different top-1 outputs")
    if parity == "bytes" and matches[0] != rows:
        raise ValueError("Different full logits")
    # Durations are nanoseconds. Allow a half-unit of rounding on each
    # observation. Compare every pair, not just the two medians.
    baseline = min(getattr(old, stage))
    candidate = max(getattr(new, stage))
    if Fraction(2*baseline-addends, 2*candidate+addends) <= minimum:
        raise ValueError("The requested speedup does not hold for every pair")


def audit(root, names=COMMITS):
    verify_inputs(HERE, manifest=HERE / "panels.sha256")
    observations, winners, hashes = [], [], []
    measurements = {}
    for name in names:
        directory = root / name
        verify_inputs(directory, {"tokens.i32"})
        text, trials = timings(directory)
        observations.append(f"revision {name}\n{text}")
        for mode in MODES:
            trial = trials[mode]
            for suffix in (".f32", ".panel"):
                path = Path(name) / (mode + suffix)
                data = capture(root / path)
                hashes.append(f"{hashlib.sha256(data).hexdigest()}  {path}\n")
                ids = proposals(data, *data.shape)
                if suffix == ".f32" and trial.predictions[:-1] != ids:
                    raise ValueError(f"Timed predictions differ from captured winners for {path}")
                winners.append("\t".join(map(str, (path, WIDTH, *ids))) + "\n")
        measurements[name] = trials
        print(f"{name} read both cache modes", flush=True)
    return {
        "revisions.txt": "".join(observations),
        "revisions.tsv": "".join(winners),
        "revisions.sha256": "".join(hashes),
        "revisions.bounds": "".join(intervals(measurements)),
    }, measurements


def report(root, runs):
    yield """# Qwen4 historical controls

One RTX 3090 at 300 W, CUDA 13.2, same base QBN4 with MTP disabled,
context 512, chunk 128. Each row compares to the previous listed revision
at the same cache precision. A dash marks the first baseline. Top-1 and
byte comparisons cover the same 127 forced trace positions and 128 panel
positions. The prefill ID is checked separately. Each timing uses a
resident model and a fresh state. Rates are medians of five repeats after
one warm-up. The prefill block processes 128 tokens. The decode run feeds
the first 127 tokens individually from position zero. Both use the same
fixed IDs even if predictions differ. Capturing full logits is untimed.

The last two columns give baseline divided by candidate median duration.
Parentheses enclose all 25 ratios, including half a nanosecond of rounding
per time. Lean checks the strict endpoints in [thousandths](revisions.bounds)
from the [timing records](revisions.txt). Values below one are slowdowns.
An interval spanning one does not establish a consistent direction.
These are observed ranges, without a statistical confidence level. Revisions were run
separately and may include multiple changes. These are measurements of
these workloads, without a general hardware or task-quality guarantee.

| Build | KV | Top-1 | Byte equal | Prefill ID equal | Prefill tok/s | Decode tok/s | Prefill ratio | Decode ratio |
|---|---|---:|---:|---|---:|---:|---:|---:|
"""
    for mode in MODES:
        prev = None
        for name, modes in runs.items():
            trial = modes[mode]
            pp = 128e9 / median(trial.prefill)
            td = 127e9 / median(trial.decode)
            if prev:
                a = runs[prev][mode]
                same, hits = compare(root / prev, root / name, mode)
                prefill = "yes" if a.predictions[-1] == trial.predictions[-1] else "no"
                parity = f"{hits}/255 | {same}/255 | {prefill}"
                rates = []
                for x, y in [(a.prefill, trial.prefill), (a.decode, trial.decode)]:
                    low, high = bounds(x, y)
                    rates.append(f"{float(speed(x, y)):.3f} ({low/1000:.3f}, {high/1000:.3f})")
                ratios = " | ".join(rates)
            else:
                parity = "— | — | —"
                ratios = "— | —"
            yield f"| `{name}` | {mode} | {parity} | {pp:.2f} | {td:.2f} | {ratios} |\n"
            prev = name
    first, last = next(iter(runs)), next(reversed(runs))
    yield f"\n## Cumulative change from `{first}` to `{last}`\n\n"
    for mode in MODES:
        old, new = runs[first][mode], runs[last][mode]
        same, hits = compare(root / first, root / last, mode)
        yield (f"- **{mode}** matched {hits}/255 winners and {same}/255 complete rows. "
               f"Median prefill speed changed by {float(speed(old.prefill, new.prefill)):.3f}× "
               f"and decode speed by {float(speed(old.decode, new.decode)):.3f}×.\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    action = p.add_mutually_exclusive_group()
    action.add_argument("--prepare", action="store_true", help="Create fresh input directories")
    action.add_argument("--record", type=Path, help="Produce a new comparison for review")
    action.add_argument("--gate", choices=["top1", "bytes"], help="Check before/ and after/ with no historical data")
    p.add_argument("--mode", choices=MODES)
    p.add_argument("--stage", choices=["prefill", "decode"])
    p.add_argument("--minimum", type=Fraction)
    p.add_argument("--index", type=Path, help="Write proposed winners in a new file for the Lean checker")
    args = p.parse_args()
    if args.gate:
        if not args.stage or not args.mode:
            p.error("--gate requires --mode and --stage")
        items, runs = audit(args.root, ("before", "after"))
        matches = compare(args.root / "before", args.root / "after", args.mode)
        minimum = args.minimum if args.minimum is not None else Fraction(1)
        gate(runs["before"][args.mode], runs["after"][args.mode], matches, args.gate,
             args.stage, minimum)
        prefixes = check_prefixes(args.root, [
            (Path(side) / (args.mode + ".prefix"), runs[side][args.mode].predictions[-1:])
            for side in ("before", "after")], WIDTH, args.stage, args.gate)
        if args.index:
            with args.index.open("x") as out:
                out.write(items["revisions.tsv"] + prefixes)
        print(f"{args.mode} {args.gate} passed, all 25 {args.stage} ratios exceed {minimum}")
        return
    if args.mode or args.stage or args.index or args.minimum is not None:
        p.error("--mode, --stage, --index and --minimum only apply to --gate")
    if args.prepare:
        args.root.mkdir(parents=True, exist_ok=True)
        required = len(COMMITS) * len(MODES) * WIDTH * 255 * 4
        if shutil.disk_usage(args.root).free < required:
            raise ValueError(f"Need at least {required} bytes for the historical captures")
        for name in COMMITS:
            prepare_trace(args.root / name)
        return
    items, runs = audit(args.root)
    items["REVISIONS.md"] = "".join(report(args.root, runs))
    if args.record:
        args.record.mkdir(exist_ok=False)
        for name, text in items.items():
            (args.record / name).write_text(text)
    else:
        verify(items, HERE)
        print("All recorded revision results match")


if __name__ == "__main__":
    main()
