"""Audit forced panel replays of Qwen3.8 Terminal and Inkling Unbound v3."""

import argparse
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from statistics import median

import numpy as np

from controls import HERE, dimensions, proposals, verify, verify_inputs
from revisions import SNAPSHOTS, Trial, bounds, check_prefixes, gate, speed

ENGINES = {"qwen": (144, 248320), "inkling": (64, 200058)}


def cache(engine, name):
    if engine == "qwen":
        return "bf16"
    series = SNAPSHOTS["inkling"]
    return "fp8" if series.index(name) < series.index("5fbf69c") else "wht4-swa-bf16"


@dataclass
class Panel(Trial):
    repeats: list[list[int]]

    @property
    def stable(self):
        return sum(ids == self.predictions for ids in self.repeats)


def parse(lines, engine, mode, *, archive=False):
    pp, width = ENGINES[engine]
    if len(lines) != 7 or lines[-1].split()[:4] != ["captured", "128", "rows", str(width)]:
        raise ValueError("Incomplete panel")
    title = lines[0].split()
    if title[:4] != ["panel", mode, str(pp), "128"] or len(title) != 4 + 132:
        raise ValueError("Different mode, length or token counts")
    ids = list(map(int, title[4:]))
    if min(ids) < 0 or max(ids) >= width:
        raise ValueError("Token out of range")
    def predictions_at(tail, marker):
        if tail == marker:
            return ids
        if not archive or len(tail) != 133 or tail[0] != "CHANGED":
            raise ValueError("Repeat parity failure or invalid record")
        observed = list(map(int, tail[1:]))
        if min(observed) < 0 or max(observed) >= width or observed == ids:
            raise ValueError("Invalid changed predictions")
        return observed

    observed = predictions_at(lines[-1].split()[4:], [])
    result = Panel(observed, [], [], [ids])
    for index, row in enumerate(lines[1:6], 1):
        parts = row.split()
        if (len(parts) < 7 or parts[:3] != ["repeat", str(index), "prefill_ns"]
                or parts[4] != "decode_ns"
                or not all(t.isdecimal() and int(t) > 2 for t in (parts[3], parts[5]))):
            raise ValueError("Wrong sample, parity failure or invalid duration")
        result.prefill.append(int(parts[3]))
        result.decode.append(int(parts[5]))
        result.repeats.append(predictions_at(parts[6:], ["EXACT"]))
    return result


def predictions(trial):
    """Each group contains the prefill token followed by 32 decode picks."""
    return [x for i, x in enumerate(trial.predictions) if i % 33 != 0]


def metrics(root, name, engine, mode, *, archive=False):
    _, width = ENGINES[engine]
    path = Path(engine) / f"{name}.panel"
    text = (root / engine / f"{name}.txt").read_text()
    if not text.endswith("\n"):
        raise ValueError("Truncated panel log")
    trial = parse(text.splitlines(), engine, mode, archive=archive)
    if dimensions(path) != (128, width) or (root / path).stat().st_size != 128 * width * 4:
        raise ValueError(f"Wrong dimensions for {path}")
    data = np.memmap(root / path, "<f4", "r", shape=(128, width))
    winners = proposals(data, 128, width)
    if predictions(trial) != winners:
        raise ValueError(f"Replay IDs disagree with full rows for {path}")
    return path, data, trial, text


def compare(a, b):
    return int((a.view("<u4") == b.view("<u4")).all(axis=1).sum()), int(
        (a.argmax(axis=1) == b.argmax(axis=1)).sum())


def difference(engine, previous, current, ranges):
    oldname, olddata, old = previous
    name, data, trial = current
    same, hit = compare(olddata, data)
    matches = sum(x == y for x, y in zip(old.predictions[::33], trial.predictions[::33], strict=True))
    rates = []
    for stage in ("prefill", "decode"):
        x, y = getattr(old, stage), getattr(trial, stage)
        lo, hi = bounds(x, y, 4)
        rates.append(f"{float(speed(x, y)):.3f} ({lo/1000:.3f}, {hi/1000:.3f})")
        ranges.append(f"{engine} {oldname} {name} {stage} {lo} {hi} {matches} {hit}\n")
    return f"{matches}/4 | {hit}/128 | {same}/128", " | ".join(rates)


def disagreements(trial):
    sequences = trial.repeats + [trial.predictions]
    for n, ids in enumerate(zip(*sequences, strict=True)):
        if len(set(ids)) > 1:
            prompt = ("Python", "JSON", "Portuguese", "arithmetic")[n//33]
            label = f"step {n%33-1}" if n%33 else "prefix"
            yield f"{prompt} {label} ({', '.join(map(str, ids))})"


def candidate(args):
    verify_inputs(HERE, manifest=HERE / "panels.sha256")
    valid = ("bf16",) if args.engine == "qwen" else ("fp8", "wht4-swa-bf16")
    if args.mode not in valid:
        raise ValueError("Wrong cache mode for this engine")
    samples = [metrics(args.root, side, args.engine, args.mode) for side in ("before", "after")]
    (_, a, old, _), (_, b, new, _) = samples
    gate(old, new, compare(a, b), args.gate, args.stage, args.minimum, rows=128, addends=4)
    prefixes = check_prefixes(args.root, [
        (path.with_suffix(".prefix"), trial.predictions[::33]) for path, _, trial, _ in samples],
        a.shape[1], args.stage, args.gate)
    with args.index.open("x") as out:
        for path, data, trial, _ in samples:
            print(path, data.shape[1], *predictions(trial), sep="\t", file=out)
        out.write(prefixes)
    print(f"{args.mode} {args.gate} passed, all 25 {args.stage} ratios exceed {args.minimum}")


def audit(root):
    verify_inputs(HERE, manifest=HERE / "panels.sha256")
    hashes, ids, times, ranges = [], [], [], []
    lines = ["""# Qwen3.8 and Inkling history

RTX 3090, 300 W, CUDA 13.2, one resident engine, context 4096, greedy
target only. Each build executes four fresh prefixes and 32 forced decode
steps per prefix. There are 144 prefill tokens in total for Qwen and 64 for
Inkling. Timing includes device argmax and waiting for each ID. Reset, page
reservation, model load and the separate full-logit capture are excluded.
Each build gets a warm-up and five repetitions. Ratios compare the preceding
listed build with the current build, using median durations. Parentheses
enclose all 25 measured pairs with half a nanosecond per prompt allowed
for rounding. The intervals are not statistical confidence intervals.

Qwen uses the same Terminal AutoRound tensors throughout. The first build
reads the source safetensors directly. Later builds read the Marlin QBIN.
Inkling uses the same Unbound v3 IBIN. The change from FP8 KV to WHT4
global and BF16 sliding-window KV deliberately changes precision. Where
cache modes or logits differ, speed alone cannot establish equivalence.

Repeats counts how many of the warm-up and five timed sequences agreed
with all 132 IDs during score capture. A value below 6/6 disqualifies
the build as a deterministic baseline. Its timings are diagnostic.
The next two parity columns compare the four prefill IDs and the 128
decode IDs. The third counts decode rows whose entire binary32 score
arrays agree byte for byte. Drivers use forward calls, with no HTTP,
prefix reuse, MTP or DSpark. An unchanged row on this short test does
not qualify an optimization of a path that the test did not exercise.

| Engine | Build | KV | Repeats | Prefix IDs | Decode IDs | Byte equal | Pre tok/s | Decode tok/s | Pre ratio | Decode ratio |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
"""]
    cumulative = []
    failures = []
    for engine, (tokens, width) in ENGINES.items():
        panel = HERE / ("inkling.i32.txt" if engine == "inkling" else "panel.i32.txt")
        rows = panel.read_text().splitlines()
        if len(rows) != 4 or sum(len(row.split())-33 for row in rows) != tokens:
            raise ValueError("Wrong panel length")
        previous = None
        for name in SNAPSHOTS[engine]:
            mode = cache(engine, name)
            path, data, trial, text = metrics(root, name, engine, mode, archive=True)
            ids.append("\t".join(map(str, (path, width, *predictions(trial)))) + "\n")
            hashes.append(f"{sha256(data).hexdigest()}  {path}\n")
            times.append(f"revision {engine} {name}\n{text}")
            current = name, data, trial
            if previous is None:
                first = current
                parity, ratios = "— | — | —", "— | —"
            else:
                parity, ratios = difference(engine, previous, current, ranges)
            pp = tokens * 1e9 / median(trial.prefill)
            td = 128e9 / median(trial.decode)
            lines.append(f"| {engine} | `{name}` | {mode} | {trial.stable}/6 | {parity} | "
                         f"{pp:.2f} | {td:.2f} | {ratios} |\n")
            previous = current
            if trial.stable < 6:
                changes = ", ".join(disagreements(trial))
                failures.append(f"- {engine} `{name}` changed at {changes}.\n")
            print(f"{engine} {name} checked", flush=True)
        parity, ratios = difference(engine, first, previous, ranges)
        cumulative.append(f"| {engine} | `{first[0]}` → `{previous[0]}` | {parity} | {ratios} |\n")
    lines.append("""
## Cumulative change

Inkling's comparison below includes the change of KV precision.

| Engine | Builds | Prefix IDs | Decode IDs | Byte equal | Pre ratio | Decode ratio |
|---|---|---:|---:|---:|---:|---:|
""")
    lines.extend(cumulative)
    lines.append("""
## Repeatability

These lists show the warm-up, five timed picks and untimed capture in
that order. Steps start at zero after each prefix. The inputs were
forced identically. A changed prediction never feeds the next step.

""")
    lines.extend(failures or ["All recorded sequences repeated exactly.\n"])
    fixed, controls = [], []
    for rev in SNAPSHOTS["qwen"][:4]:
        name = rev + "-fixed"
        path, data, trial, text = metrics(root, name, "qwen", "bf16")
        hashes.append(f"{sha256(data).hexdigest()}  {path}\n")
        ids.append("\t".join(map(str, (path, data.shape[1], *predictions(trial)))) + "\n")
        controls.append(f"revision qwen {name}\n{text}")
        fixed.append((name, data, trial))
    lines.append("""
### Isolated Qwen control

These diagnostic builds use [a separate result cell](isolated.patch)
in the 128-thread sum and leave all other kernels unchanged. They use
the same driver, flags, Terminal weights and forced tokens as the series
above. Each must reproduce all four prefill choices and 128 decode
choices six times or the control is rejected. Compare the [repeat
records](isolated.txt) with [the original records](panels.txt).
These observations do not exclude other races.

The first comparison across the pack format change is between
`0a349f0-fixed` (original AutoRound files) and `8ac3c87-fixed` (Marlin
QBIN). For reproducibility the historical table above still reports
the unmodified, sometimes unstable builds. Below, each row compares
to its predecessor except the last, which compares the corrected first
build with the last unmodified target in the series.

| Control | Reference | Candidate | Repeats | Prefix IDs | Decode IDs | Byte equal | Pre tok/s | Decode tok/s | Pre ratio | Decode ratio |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
""")
    final = SNAPSHOTS["qwen"][-1]
    _, data, trial, _ = metrics(root, final, "qwen", "bf16")
    tests = [*zip(fixed, fixed[1:]), (fixed[0], (final, data, trial))]
    for ref, target in tests:
        name, _, trial = target
        parity, ratios = difference("qwen", ref, target, ranges)
        pp = 144e9 / median(trial.prefill)
        td = 128e9 / median(trial.decode)
        lines.append(f"| isolated | `{ref[0]}` | `{name}` | {trial.stable}/6 | {parity} | "
                     f"{pp:.2f} | {td:.2f} | {ratios} |\n")
    return {"panels.tsv": "".join(ids), "panel-data.sha256": "".join(hashes),
            "panels.txt": "".join(times), "PANEL-HISTORY.md": "".join(lines),
            "panels.bounds": "".join(ranges), "isolated.txt": "".join(controls)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    action = p.add_mutually_exclusive_group()
    action.add_argument("--record", type=Path, help="Save a proposed set of results in a new directory")
    action.add_argument("--gate", choices=["bytes", "top1"])
    p.add_argument("--engine", choices=ENGINES)
    p.add_argument("--mode")
    p.add_argument("--stage", choices=["prefill", "decode"])
    p.add_argument("--minimum", type=Fraction)
    p.add_argument("--index", type=Path)
    args = p.parse_args()
    fields = [args.engine, args.mode, args.stage, args.minimum, args.index]
    if args.gate:
        if any(v is None for v in fields):
            p.error("--gate needs --engine, --mode, --stage, --minimum and --index")
        candidate(args)
        raise SystemExit(0)
    if any(v is not None for v in fields):
        p.error("Candidate options require --gate")
    result = audit(args.root)
    if args.record:
        args.record.mkdir(exist_ok=False)
        for key, value in result.items():
            (args.record / key).write_text(value)
    else:
        verify(result, HERE)
        print("All Qwen and Inkling panel measurements match")
