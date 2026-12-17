"""Recheck every adjacent transition that had matching scores and lower times."""

import argparse
from fractions import Fraction
from itertools import pairwise
import json
from pathlib import Path
import re

from controls import HERE
import history_results as history
import panels
from record_change import digest, measurements, outputs, SIDES
import revisions
from timing import require

PACKS = {
    "qwen": "llama-serving/qwen-cuda/terminal-rsi-27b.qbin",
    "inkling": "llama-serving/inkling-cuda/inkling-2-mini-unbound-v3.ibin",
    "qwen4": "model-cache/qwen4/qwen4-35b-a3b-w4.qbin",
}


def pins(name):
    return {path: sha for sha, path in (s.split() for s in (HERE / name).read_text().splitlines())}


def scenarios():
    for label, trials in history.groups():
        engine = {"Inkling": "inkling", "Qwen3.8": "qwen"}.get(label, "qwen4")
        for a, b in pairwise(trials):
            old, new = trials[a], trials[b]
            low, _ = revisions.bounds(old.samples, new.samples, old.terms)
            if history.category(old, new) == "Same captured scores" and low >= 1000:
                yield label, engine, a, b, old


def directory(a, b):
    subdir = {"9b4d3db": "", "ffc24ed": "terminal"}.get(a, f"{a}-{b}")
    return HERE / "candidate" / subdir


def read_trial(folder, engine, side, recorded, ref):
    if engine == "qwen4":
        name = side + "/" + ref.mode
        log = side + "/run.txt"
        trial = revisions.timings(folder / side)[1][ref.mode]
        require(recorded[side + "/tokens.i32"] == pins("swift-eval.sha256")["tokens.i32"],
                "Wrong forced trace")
        hashes = (recorded[name + ".f32"], recorded[name + ".panel"])
        # Trace and prefill winners are timed. The extra panel is captured separately.
        expected = ref.winners[:128]
    else:
        name = engine + "/" + side
        log = name + ".txt"
        trial = panels.parse((folder / log).read_text().splitlines(), engine, ref.mode)
        hashes = (recorded[name + ".panel"],)
        expected = ref.winners
    require(trial.predictions == expected and hashes == ref.digests,
            f"Changed historical predictions or decode score hashes at {name}")
    require(digest(folder / log) == recorded[log], f"Changed timing log at {name}")
    return trial.decode, recorded[name + ".prefix"]


def verify_pair(engine, a, b, ref, folder):
    """Bind the portable logs to the historical digests and the intended workload."""
    builds = {sha[:7]: sha for label, sha in
              (s.split() for s in (HERE / "revisions.list").read_text().splitlines())
              if label == engine}
    expected = {"before": builds[a], "after": builds[b]}
    inputs = {"pack": pins("packs.sha256")[PACKS[engine]], "input_ids": digest(HERE / "panels.sha256")}
    if engine == "inkling":
        inputs["tokenizer"] = pins("inkling.sha256")["tokenizer.json"]
    previous, prefixes = {}, set()
    times = {k: [] for k in SIDES}
    for order, sides in (("forward", SIDES), ("reverse", SIDES[::-1])):
        root = folder / order
        info = json.loads((root / "capture.json").read_text())
        require(info["order"] == list(sides) and info["engine"] == engine
                and info["commits"] == expected, "Unexpected capture order, engine or commits")
        require(info["gpu"] == {"driver": "595.91.07", "name": "NVIDIA GeForce RTX 3090",
                                "watts": "300.00"}, "Different measurement configuration")
        source, recorded = info["inputs"], info["outputs"]
        require(set(source) == set(inputs).union(SIDES) and inputs.items() <= source.items()
                and source == previous.setdefault("inputs", source), "Different inputs")
        require(set(recorded) == set(map(str, outputs(engine))) and all(
            re.fullmatch("[a-f0-9]{64}", h) for h in (*source.values(), *recorded.values())),
            "Invalid output pins")
        for side in SIDES:
            samples, prefix = read_trial(root, engine, side, recorded, ref)
            require(previous.setdefault(side, prefix) == prefix, "Unstable prefill across run orders")
            require(times[side] != list(samples), "Repeated five-sample vector across run orders")
            prefixes.add(prefix)
            times[side].extend(samples)
    return times["before"], times["after"], len(prefixes) == 1, source["before"] != source["after"]


def ratio(old, new):
    # Twice each median keeps the ten-observation calculation integral.
    def middle(times):
        require(len(times) == 10, "Expected both orders")
        return sum(sorted(times)[4:6])
    return round(1000 * Fraction(middle(old), middle(new)))


def prefixes():
    """One score witness per distinct prefix digest in each comparison."""
    for label, engine, a, b, ref in scenarios():
        meta = directory(a, b) / "forward/capture.json"
        recorded = json.loads(meta.read_text())["outputs"]
        seen = set()
        for side in SIDES:
            if engine == "qwen4":
                name = side + "/" + ref.mode + ".prefix"
                winners = [ref.winners[127]]
                width = revisions.WIDTH
            else:
                name = engine + "/" + side + ".prefix"
                winners = ref.winners[::33]
                width = panels.ENGINES[engine][1]
            sha = recorded[name]
            if sha in seen:
                continue
            seen.add(sha)
            dest = f"{engine}/{a}-{b}-{ref.mode}-{side}.prefix"
            yield f"{a}-{b}/forward/{name}", dest, width, winners, sha


def verify_raw(root):
    """Check every file, including the unselected Qwen4 cache modes."""
    checked = set()
    for _, engine, a, b, _ in scenarios():
        if (a, b) in checked:
            continue
        for order in ("forward", "reverse"):
            folder = root / f"{a}-{b}" / order
            expected = (directory(a, b) / order / "capture.json").read_bytes()
            require((folder / "capture.json").read_bytes() == expected and
                    measurements(folder, engine) == json.loads(expected)["outputs"],
                    f"Different raw captures for {a} to {b}, {order}")
        checked.add((a, b))
    print(f"Verified both complete recordings for {len(checked)} pairs")


def checkpoint(engine, run):
    cpu = {"qwen4": "qwen4/bf16", "inkling": "inkling/source", "qwen": "terminal/bf16"}[engine]
    ref = {path: list(map(int, ids)) for path, _, *ids in
           (row.split() for row in (HERE / "winners.tsv").read_text().splitlines())}
    source = ref[cpu + ".panel"]
    if engine == "qwen4":
        source = ref[cpu + ".f32"] + source
        observed = run.winners[:127] + run.winners[128:]
    else:
        observed = [t for i, t in enumerate(run.winners) if i % 33]
    hits = sum(a == b for a, b in zip(observed, source, strict=True))
    return f"{hits}/{len(source)}"


def report():
    rows, counts = [], [0, 0]
    changed, identical = [], []
    for label, engine, a, b, ref in scenarios():
        x, y, same_prefix, different_binary = verify_pair(engine, a, b, ref, directory(a, b))
        lo, _ = revisions.bounds(x, y, ref.terms)
        tag = f"{label} `{a}` → `{b}`"
        if not same_prefix:
            changed.append(tag)
        if not different_binary:
            identical.append(tag)
        passes = (lo >= 1000, lo >= 1010)
        flags = " | ".join("yes" if ok else "no" for ok in passes)
        for i, ok in enumerate(passes):
            counts[i] += ok
        rows.append(f"| {label} | `{a}` | `{b}` | {checkpoint(engine, ref)} | "
                    f"{ratio(x, y)/1000:.3f}× | {lo/1000:.3f}× | {flags} |")
    require(len(rows) == 14, "Expected all 14 first-pass results")
    prefill = ("Prefill scores changed for " + ", ".join(changed) + "." if changed else
               "Every captured prefill score digest also matched.")
    binaries = ("Identical executables were used for " + ", ".join(identical) + "." if identical else
                "Each pair had distinct executable hashes.")
    return f"""# Repeating the historical speedups

We repeated the 14 [historical comparisons](HISTORY-RESULTS.md) that
kept the same captured decode scores and were faster in all 25 original
timing comparisons. We ran each pair in both orders on the same 300 W
RTX 3090. **{counts[0]} of 14** still ran faster across all 100 timing
comparisons. **{counts[1]}** cleared a strict 1% improvement.

The [new recordings](candidate/) reproduced the historical IDs and
decode score digests for the selected cache modes. {prefill}
{binaries} A commit can change more than one path, and matching CPU
or GPU instructions in a particular kernel can still accompany different
end-to-end timings.

The checkpoint column counts matching top choices against the
[original weights](README.md#what-matched-the-source) on the same
forced decode histories. It applies to both builds. Qwen3.8 uses
Terminal, Qwen4 uses the base pack and Inkling uses Unbound v3.
The comparison excludes prefill. The 128 extra Qwen4 panel rows were
captured separately from the 127 timed trace predictions.

| Series | From | To | Checkpoint | Median ratio | Strict lower bound | All >1× | All >1.01× |
|---|---|---|---:|---:|---:|---|---|
""" + "\n".join(rows) + """

The ratio divides the old median decode duration by the new one, using
ten observations per build. The bound includes half a nanosecond of
rounding per timer reading. A value of 1.000 in that column still means
a strict improvement in all recorded comparisons. The 100 ratios reuse
the same 20 measurements. They give no guarantee on future inputs or
hardware, and the selected comparisons favor earlier positive results.

The [Lean checker](CheckChange.lean) recomputes the table from the timed
IDs and durations. The [manifest checker](repeats.py) compares the
recorded hashes, IDs, input files and build metadata. To inspect the
raw matrices and the actual binaries follow the
[two-order procedure](README.md#checking-a-new-change) per pair.
These are fixed target inputs with no drafting. See the
[generation measurements](PERFORMANCE.md) for speculative decoding.
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--report", action="store_true")
    parser.add_argument("--raw", type=Path)
    mode.add_argument("--record", type=Path)
    args = parser.parse_args()
    if args.raw:
        verify_raw(args.raw)
    if args.report:
        print(report(), end="")
    else:
        items = list(prefixes())
        files = {
            "REPEATS.md": report(),
            "repeats.tsv": "".join("\t".join([p, str(w), *map(str, ids)]) + "\n"
                                   for _, p, w, ids, _ in items),
            "repeats.sha256": "".join(f"{h}  {p}\n" for _, p, _, _, h in items),
        }
        if args.record:
            require(args.raw, "Need the captures for the prefix witnesses")
            dest = args.record / "prefixes"
            dest.mkdir(parents=True, exist_ok=False)
            for src, name, _, _, sha in items:
                path = dest / name
                path.parent.mkdir(exist_ok=True)
                path.write_bytes((args.raw / src).read_bytes())
                require(digest(path) == sha, "Wrong prefix witness")
            for name, text in files.items():
                (args.record / name).write_text(text)
        else:
            for name, text in files.items():
                require((HERE / name).read_text() == text, f"Stale {name}")
        print("Checked 14 paired historical measurements in both run orders")
