#!/usr/bin/env python3
"""Check the paired RTX 3090 logs and recompute the published rates offline."""

import csv
import math
from collections import defaultdict
from pathlib import Path


def check(condition, context):
    if not condition:
        raise ValueError(context)


def read(engine):
    with Path(__file__).with_name(engine + ".csv").open(newline="") as f:
        cases = defaultdict(lambda: defaultdict(list))
        for row in csv.DictReader(f):
            cases[row["case"]][int(row["round"])].append(row)
    return cases


def verify(block, order, label):
    check("".join(r["variant"] for r in block) == order, label)
    check([int(r["order"]) for r in block] == list(range(len(order))), label)
    for row in block:
        for field in ("prefill_ms", "decode_ms"):
            t = float(row[field])
            one_token = row["case"] == "four" and field == "decode_ms"
            check(math.isfinite(t) and (t > 0 or (t == 0 and one_token)), label)
        check(len(row["digest"]) == 16 and int(row["digest"], 16) >= 0, label)
    for key in ("prompt", "output", "proposals_or_calls", "accepted", "drafts", "digest", "cache"):
        check(len({r.get(key) for r in block}) == 1, (label, key))


def report(name, blocks, first=0, prompt_only=False):
    # The two Qwen engines emit the first token during prefill.
    def elapsed(row):
        return float(row["prefill_ms"]) + (0 if prompt_only else float(row["decode_ms"]))

    def total(block, side):
        return sum(elapsed(row) for row in block if row["variant"] == side)

    wins = sum(total(block, "B") < total(block, "A") for block in blocks)
    stats = []
    for side in "AB":
        rows = [r for block in blocks for r in block if r["variant"] == side]
        prompt = sum(int(r["prompt"]) for r in rows)
        generated = sum(int(r["output"]) - first for r in rows)
        prefill = 1000 * prompt / sum(float(r["prefill_ms"]) for r in rows)
        decode = 0 if prompt_only else 1000 * generated / sum(float(r["decode_ms"]) for r in rows)
        stats.append((prefill, decode, total(rows, side) / len(rows)))

    def rate(a, b):
        return f"{a:.2f} → {b:.2f} ({100 * (b/a - 1):+.2f}%)" if a else "—"

    (p, d, t), (pp, dd, tt) = stats
    print(f"| {name} | {rate(p, pp)} | {rate(d, dd)} | {t:.2f} → {tt:.2f} "
          f"| {t-tt:+.2f} ({100*(1-tt/t):+.2f}%) | {wins}/{len(blocks)} |")


def native(engine):
    cases = read(engine)
    check(set(cases) == set("01234"), engine)
    first = int(engine != "inkling")
    sizes = (32, 764, 2546, 1221, 32) if first else (49, 689, 2255, 1401, 49)
    main = []
    for c in "01234":
        rounds = cases[c]
        check(set(rounds) == set(range(4)), (engine, c))
        for j, block in rounds.items():
            order = "BAAB" if (j + int(c)) % 2 else "ABBA"
            verify(block, order, (engine, c, j))
            check((int(block[0]["proposals_or_calls"]) > 0) == (c != "4"), (engine, c))
        rows = [r for block in rounds.values() for r in block]
        check(all(int(r["prompt"]) == sizes[int(c)] and r["output"] == "64" for r in rows), (engine, c))
        for key in ("digest", "accepted", "proposals_or_calls"):
            check(len({r[key] for r in rows}) == 1, (engine, c, key))
        if c != "4":
            main.extend(rounds.values())
        else:
            check(rows[0]["digest"] == cases["0"][0][0]["digest"], (engine, "serial"))
            check(rows[0]["accepted"] == rows[0]["proposals_or_calls"] == "0", (engine, "serial"))
        report(f"{engine} {c} ({rows[0]['prompt']})", rounds.values(), first)
    report(engine + " pooled", main, first)


def glimmer():
    cases = read("glimmer")
    counts = {"four": 8, "long": 4, "sampled": 8, "repeat": 32}
    check(set(cases) == set(counts), "glimmer cases")
    for c, n in counts.items():
        four = c == "four"
        rounds = cases[c]
        check(set(rounds) == set(range(1, n+1) if four else range(n)), c)
        for j, block in rounds.items():
            if four:
                verify(block, "BAAB" if j % 2 else "ABBA", (c, j))
                check([int(r["slot"]) for r in block] == [(i + 2*(j//2)) % 4 for i in range(4)], (c, j))
                check(int(block[0]["cache"]) == 17408 + 4096*(j-1), (c, j))
                check(block[0]["prompt"] == "4096" and block[0]["output"] == "1", c)
            else:
                verify(block, "BA" if (j ^ (j >> 1)) & 1 else "AB", (c, j))
                sizes = ("17309", "48") if c == "long" else ("190", "160")
                check((block[0]["prompt"], block[0]["output"]) == sizes, c)
                check(all(r["slot"] == r["cache"] == "0" for r in block), (c, j))
                ref = cases["long" if c == "long" else "sampled"][0][0]
                for key in ("cache", "prompt", "output", "digest", "drafts", "accepted"):
                    check(block[0][key] == ref[key], (c, j, key))
        report("glimmer " + c, rounds.values(), prompt_only=four)


if __name__ == "__main__":
    print("| Case (input tokens) | Input tok/s | Output tok/s | Mean ms | Saved ms | Wins |")
    print("|---|---:|---:|---:|---:|---:|")
    for model in ("pi", "swift", "inkling"):
        native(model)
    glimmer()
