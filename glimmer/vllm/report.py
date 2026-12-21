"""Summarize single-worker measurements from bench.py."""
import json
import sys
from collections import defaultdict
from pathlib import Path


def summarize(rows):
    def speed(subset):
        return sum(r["tokens"] - 1 for r in subset) / sum(r["decode_s"] for r in subset)

    groups = defaultdict(dict)
    for row in rows:
        key = row["model"], row["draft"], row["adaptive"]
        case = row["task"], row["seed"]
        if case in groups[key]:
            raise ValueError(f"duplicate {key} {case}")
        groups[key][case] = row
    print("Profile Draft Code Reason All GreedyMatches Verified/Draft Accepted/Draft")
    for (model, draft, adaptive), cases in sorted(groups.items()):
        ref = groups.get((model, 0, False))
        expected = {(task, seed) for task in ("python", "rust", "edit", "reason")
                    for seed in (0, 42, 43)}
        if cases.keys() != expected:
            raise ValueError("incomplete sweep")
        matches = "-"
        if ref and draft:
            exact = sum(v["digest"] == ref[k]["digest"] for k, v in cases.items() if not k[1])
            matches = f"{exact}/4"
        samples = [v for v in cases.values() if v["seed"]]
        code = [r for r in samples if r["task"] != "reason"]
        reason = [r for r in samples if r["task"] == "reason"]
        count = sum(r["drafts"] for r in samples)
        ratios = [sum(r[k] for r in samples) / count if count else 0
                  for k in ("verified", "accepted")]
        print("edit" if model.endswith("uncensored") else "stock",
              "adaptive" if adaptive else draft,
              *(round(speed(s), 1) for s in (code, reason, samples)),
              matches, *(round(r, 2) for r in ratios))


if __name__ == "__main__":
    summarize(json.loads(line) for path in sys.argv[1:] for line in Path(path).read_text().splitlines())
