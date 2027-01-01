"""Summarize the recorded full-vocabulary comparisons and fixed-length HTTP runs."""
import csv
import json
import math
from pathlib import Path
import statistics
import sys

HISTORIES = ("code", "prose", "python", "design", "edit", "copy")
TASKS = ("python", "rust", "edit", "reason")


def fidelity(path):
    values = {}
    with path.open() as file:
        for name, pos, teacher, model, kl in csv.reader(file):
            key = name, int(pos)
            if key in values or not math.isfinite(float(kl)) or float(kl) < -1e-9:
                raise ValueError(f"bad score at {key}")
            values[key] = int(teacher) == int(model), float(kl)
    if values.keys() != {(name, i) for name in HISTORIES for i in range(256)}:
        raise ValueError(f"incomplete histories in {path}")

    def stats(rows):
        matches, scores = zip(*rows)
        return dict(n=len(matches), matches=sum(matches), kl=statistics.mean(scores))

    return {name: stats(v for (task, _), v in values.items() if name == task or name == "all")
            for name in (*HISTORIES, "all")}


def speed(path):
    timings = {}
    for row in map(json.loads, path.read_text().splitlines()):
        if row["task"] not in TASKS:
            continue
        key = row["task"], row["seed"]
        t = row["timings"]
        if (key in timings or t["cache_n"] or t["predicted_n"] != (256 if row["seed"] else 128)
                or (row["seed"] and not 0 < t.get("draft_n_accepted", 0) <= t["draft_n"])):
            raise ValueError(f"bad speed row {key}")
        timings[key] = t
    if timings.keys() != {(task, seed) for task in TASKS for seed in (0, 42, 43, 44)}:
        raise ValueError(f"incomplete speed run in {path}")

    def stats(samples):
        proposed = sum(t.get("draft_n", 0) for t in samples)
        accepted = sum(t.get("draft_n_accepted", 0) for t in samples)
        # Both servers count the first token as part of prompt processing.
        return dict(tps=1000*sum(t["predicted_n"]-1 for t in samples) /
                    sum(t["predicted_ms"] for t in samples), proposed=proposed, accepted=accepted)

    rates = {seed: stats([timings[task, seed] for task in TASKS]) for seed in (0, 42, 43, 44)}
    rates["median_sampled"] = statistics.median(rates[i]["tps"] for i in (42, 43, 44))
    return rates


def parallel(path):
    groups = {}
    for run in map(json.loads, path.read_text().splitlines()):
        if run["task"] != "parallel-code":
            continue
        width, seed, rows = run["width"], run["seed"], run["rows"]
        samples = groups.setdefault(width, {})
        if (seed in samples or not run["passed"] or len(rows) != width
                or {r["slot"] for r in rows} != set(range(width))
                or any(r["count"] != 256 or r["times"]["cache_n"] or
                       r["times"]["predicted_n"] != r["count"] for r in rows)):
            raise ValueError(f"invalid run at width {width} seed {seed}")
        elapsed = max(r["end"] for r in rows) - min(r["start"] for r in rows)
        samples[seed] = (width*256/elapsed, max(r["ttft"] for r in rows),
                         elapsed, run["overlap_s"])
    expected = {n for n in (1, 2, 3, 4, 6) if n <= max(groups, default=0)}
    if not groups or groups.keys() != expected or any(set(g) != {42, 43, 44} for g in groups.values()):
        raise ValueError(f"incomplete sweep in {path}")
    return {width: dict(zip(("tps", "slowest_first_s", "elapsed_s", "overlap_s"),
                            map(statistics.median, zip(*samples.values()))))
            for width, samples in groups.items()}


def greedy(path, control):
    hashes = {}
    for row in map(json.loads, path.read_text().splitlines()):
        if row.get("seed") != 0:
            continue
        t = row["timings"]
        if (t["predicted_n"] != 128 or t["cache_n"] or row["task"] in hashes
                or (control and t.get("draft_n", 0))):
            raise ValueError(f"bad greedy row in {path}")
        hashes[row["task"]] = (row["digest"], t["prompt_n"])
    if hashes.keys() != set(TASKS):
        raise ValueError(f"incomplete greedy run in {path}")
    return hashes


def summarize(path):
    if path.suffix == ".csv":
        return fidelity(path)
    if "parallel" in path.name:
        return parallel(path)
    if path.name.startswith("control-"):
        baseline = path.with_name(path.name.replace("control-", "speed-", 1))
        reference, candidate = greedy(path, True), greedy(baseline, False)
        return {name: candidate[name] == reference[name] for name in TASKS}
    return speed(path)


if __name__ == "__main__":
    for path in map(Path, sys.argv[1:]):
        print(path, json.dumps(summarize(path)))
