"""Group adjacent same-workload comparisons in the recorded historical sweeps."""

import argparse
from collections import Counter
from dataclasses import dataclass
from itertools import pairwise
import re

import panels
import revisions
from controls import HERE
from timing import require

LABELS = ("Unstable IDs", "KV changed", "ID changed", "Scores changed", "Same captured scores")


@dataclass(frozen=True)
class Run:
    mode: str
    stable: bool
    winners: list[int]
    digests: tuple[str, ...]
    samples: list[int]
    terms: int


def category(a, b):
    if not a.stable or not b.stable:
        return LABELS[0]
    if a.mode != b.mode:
        return LABELS[1]
    if a.winners != b.winners:
        return LABELS[2]
    return LABELS[4] if a.digests == b.digests else LABELS[3]


def score_files(stem, expected):
    digests, ids = {}, {}
    manifest = "panel-data" if stem == "panels" else stem
    for line in (HERE / (manifest + ".sha256")).read_text().splitlines():
        h, path = line.split("  ")
        require(re.fullmatch("[a-f0-9]{64}", h) and path not in digests, "Bad score digest")
        digests[path] = h
    for line in (HERE / (stem + ".tsv")).read_text().splitlines():
        path, width, *tokens = line.split("\t")
        require(path not in ids and width == ("200058" if path.startswith("inkling/") else "248320")
                and len(tokens) == (128 if path.endswith(".panel") else 127), "Invalid score index")
        ids[path] = list(map(int, tokens))
        require(0 <= min(ids[path]) and max(ids[path]) < int(width), "Invalid winner")
    require(digests.keys() == ids.keys() and len(ids) == expected, "Missing score files")
    return digests, ids


def groups():
    digests, ids = score_files("revisions", 104)
    modes = {m: {} for m in revisions.MODES}
    rows = iter((HERE / "revisions.txt").read_text().splitlines())
    for rev in revisions.COMMITS:
        require(next(rows) == f"revision {rev}", "Unexpected Qwen4 revision order")
        data = revisions.parse("\n".join(next(rows) for _ in range(14)))
        for mode, trial in data.items():
            trace, panel = (f"{rev}/{mode}.{ext}" for ext in ("f32", "panel"))
            require(ids[trace] == trial.predictions[:-1], "Trace winners differ from timed IDs")
            modes[mode][rev] = Run(mode, True, trial.predictions + ids[panel],
                                   (digests[trace], digests[panel]), trial.decode, 1)
    require(next(rows, None) is None, "Extra Qwen4 revision")
    for mode, runs in modes.items():
        yield "Qwen4 " + mode.upper(), runs
    digests, ids = score_files("panels", 37)
    rows = iter((HERE / "panels.txt").read_text().splitlines())
    for engine, label in (("qwen", "Qwen3.8"), ("inkling", "Inkling")):
        runs = {}
        for rev in revisions.SNAPSHOTS[engine]:
            require(next(rows) == f"revision {engine} {rev}", "Unexpected panel order")
            mode = panels.cache(engine, rev)
            trial = panels.parse([next(rows) for _ in range(7)], engine, mode, archive=True)
            path = f"{engine}/{rev}.panel"
            require(ids[path] == panels.predictions(trial), "Panel winners differ from captured IDs")
            runs[rev] = Run(mode, trial.stable == 6, trial.predictions, (digests[path],), trial.decode, 4)
        yield label, runs
    require(next(rows, None) is None, "Extra panel revision")


def report():
    counts, faster = [], []
    for label, runs in groups():
        bins = Counter()
        for before, after in pairwise(runs):
            a, b = runs[before], runs[after]
            kind = category(a, b)
            bins[kind] += 1
            lo, hi = revisions.bounds(a.samples, b.samples, a.terms)
            if kind == LABELS[4] and lo >= 1000:
                ratio = revisions.speed(a.samples, b.samples)
                faster.append(f"| {label} | `{before}` | `{after}` | {float(ratio):.3f}× | "
                              f"({lo/1000:.3f}, {hi/1000:.3f}) |")
                bins["faster"] += 1
        counts.append((label, bins))
    total = sum((bins for _, bins in counts), Counter())
    n = sum(total[k] for k in LABELS)
    require(n == 81, "Wrong number of adjacent comparisons")
    header = "| Series | " + " | ".join(LABELS) + " | Also faster |"
    table = [header, "|---|---:|---:|---:|---:|---:|---:|"]
    for label, bins in counts + [("Total", total)]:
        table.append(f"| {label} | " + " | ".join(str(bins[k]) for k in (*LABELS, "faster")) + " |")
    return f"""# Historical target decode results

On the RTX 3090, **{total[LABELS[4]]} of {n}** adjacent comparisons had
unchanged KV precision, stable and equal prefill and decode choices, and matching
digests for all captured decode scores. Of those, **{len(faster)}**
also ran faster in every comparison of the five old and five new
decode measurements. These are transitions between selected builds.
They can include several commits, and one commit can appear with
two cache formats. A no-op on the exercised path can pass parity.

""" + "\n".join(table) + """

Assign each transition to the first applicable column, reading from
left to right. The last column is a subset of the preceding column.
Unstable means a warm-up or a timed repetition differed from the
captured IDs in either build. Otherwise a changed cache format takes
precedence over a changed ID. Identical greedy choices still allow
different score bytes.

## Faster with matching captured scores

| Series | From | To | Median ratio | Bounds over 25 ratios |
|---|---|---|---:|---:|
""" + "\n".join(faster) + """

This screen uses a strict ratio above one, including the rounding
allowance on every duration. Even a very small difference qualifies.
The trials share observations and ran in separate windows. Frequency,
temperature and run order can change the ranking. Use the
[two-order gate](README.md#checking-a-new-change) before making a new
claim. That gate also checks prefill scores where available.

For example, Qwen4 WHT4 from `ce87479` to `1a90a20` shows a 0.6% gain.
The kernel and model sources did not change. In both builds the host
instructions and device instruction words in `kernels.o` and `model.o`
matched. A timing difference of this size can appear without a change
in those instructions. Other objects and the host environment can vary.

## Scope

[Qwen4](REVISIONS.md) has 26 builds in two cache modes on the base W4
pack. Each build has a prefill ID, 127 timed trace predictions, and
128 additional panel rows. [Qwen3.8 and Inkling](PANEL-HISTORY.md)
have 16 and 17 builds respectively on Terminal and Unbound v3. Each
has four prefill IDs and 128 decode rows. Only the prefill winner was
captured for these historical comparisons. The corrected historical
reruns and the cumulative comparisons are excluded from the counts.

The [summary checker](history_results.py) and the independent
[Lean check](CheckHistoryResults.lean) reconstruct both tables from
the recorded IDs, durations and score digests. The original
score matrices are needed to recompute all bytes using
`make check-revisions` and `make check-panels`. The tests here have no
draft, sampling, HTTP scheduling or image input. Use the
[generation](PERFORMANCE.md), [worker](WORKERS.md), [vision](VISION.md)
and [checkpoint](COMPARISONS.md) comparisons for those questions.
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", action="store_true")
    if parser.parse_args().report:
        print(report(), end="")
    else:
        require((HERE / "HISTORY-RESULTS.md").read_text() == report(), "Stale history results")
        print("Checked all 81 adjacent historical decode comparisons")
