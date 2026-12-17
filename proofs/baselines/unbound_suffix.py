"""Replay the suffix proposals, greedy decisions and seeded draws for Unbound v1.4."""

import argparse
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

from continuations import HERE, Q4, check_record, histories
from revisions import bounds
from timing import require

LOG = HERE / "unbound-suffix.txt"
PIN = "cd47626b89ffc71280ba715ba0f046d5b8118f6bcdce2f555c9b7ff83250b67c"
MASK = (1 << 64) - 1


def bucket(ids):
    h = ids[0]
    for token in ids[1:]:
        h = ((h * 0x9E3779B97F4A7C15) ^ token) & MASK
    return (h ^ (h >> 32)) & 65535


def proposals(history, limit):
    """Search the history from scratch, newest first, including collisions in the hop cap."""
    end = len(history)
    if end < 12 or limit < 4:
        return []
    last = history[-4:]
    key = bucket(last)
    best, match, visits = 3, 0, 0
    for i in range(end, 3, -1):
        if bucket(history[i-4:i]) != key:
            continue
        visits += 1
        if visits > 16:
            break
        if i > end-4 or history[i-4:i] != last:
            continue
        length = 4
        while length < min(i, 32) and history[i-length-1] == history[-length-1]:
            length += 1
        if length > best:
            best, match = length, i
            if best >= 16:
                break
    if not match:
        return []
    ids = history[match:match+limit]
    stop = next((j for j, t in enumerate(ids) if t >= 248044), len(ids))
    return ids[:stop] if stop >= 4 else []


def events(prompt, ids):
    result = []
    offset = 1  # First token was selected during prefill.
    while offset < len(ids):
        draft = proposals(prompt + ids[:offset], min(7, len(ids) - offset - 1))
        if not draft:
            offset += 1
            continue
        accepted = next((j for j, t in enumerate(draft) if t != ids[offset+j]), len(draft))
        result.append(f"{offset},{len(draft)},{accepted}")
        offset += accepted + 1
        if accepted < 2:
            offset += 8
    return result


def final_state():
    x = 42
    for _ in range(128):
        x ^= x >> 12
        x ^= (x << 25) & MASK
        x ^= x >> 27
    return x


def controls():
    raw = (HERE / "continuations.tokens").read_bytes().decode("ascii")
    check_record(raw, (HERE / "continuations.sha256").read_text())
    return histories("unbound", "\n".join(s.removeprefix("unbound ") for s in raw.splitlines()
                                           if s.startswith("unbound ")))


def replay(lines, refs):
    require(len(lines) == 49 and lines[-1] == "suffix_parity EXACT", "Incomplete capture")
    sample = {}
    times = [[], []]
    counts = [[0, 0, 0] for _ in Q4]
    for trial in range(8):
        for order in range(2):
            suffix = order if trial == 7 else order ^ (trial % 2)
            total = 0
            for i, name in enumerate(Q4):
                prompt, serial = refs[i]
                row = lines[trial*6 + order*3 + i].split()
                require(len(row) >= 136 and row[:5] == [
                    "suffix_trial", str(trial), str(order), str(suffix), name], "Unexpected order")
                ns, rng, count = map(int, row[5:8])
                require(ns > 1 and len(row) == 136 + count, "Invalid duration or length")
                ids = list(map(int, row[-128:]))
                require(all(0 <= t < 248320 and t not in (248044, 248046) for t in ids),
                        "Invalid ID or early stop")
                if trial == 7 and not suffix:
                    sample[name] = ids
                require(ids == (sample[name] if trial == 7 else serial), "Different decisions")
                require(rng == (final_state() if trial == 7 else 42), "RNG drift")
                expected = events(prompt, ids) if suffix else []
                require(row[8:-128] == expected, "Incorrect proposals or accepted prefix")
                if 1 <= trial <= 6:
                    for event in expected:
                        _, proposed, kept = map(int, event.split(","))
                        counts[i][0] += 1
                        counts[i][1] += proposed
                        counts[i][2] += kept
                total += ns
            if 1 <= trial <= 6:
                times[suffix].append(total)
    return times, counts


def summary(raw):
    (old, new), counts = replay(raw.decode("ascii").splitlines(), controls())
    # Six trials per path, using the sum of the two middle times.
    a, b = (sum(sorted(t)[2:4]) for t in (old, new))
    x, y = (round(Fraction(381 * 2 * 100 * 10**9, t)) for t in (a, b))
    speed = round(Fraction(1000 * a, b))
    lo, hi = bounds(old, new, 6)
    return [
        f"| Greedy | {x/100:.2f} | {y/100:.2f} | {speed/1000:.3f}× | ({lo/1000:.3f}, {hi/1000:.3f}) |",
        *(f"| {name} | {n} | {proposed} | {kept} |" for name, (n, proposed, kept) in zip(Q4, counts)),
        f"| Total | {' | '.join(str(sum(col)) for col in zip(*counts))} |",
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Check and summarize another bench_suffix capture")
    args = parser.parse_args()
    raw = (args.data or LOG).read_bytes()
    rows = summary(raw)
    if args.data:
        print(*rows, sep="\n")
    else:
        require(sha256(raw).hexdigest() == PIN, "Unexpected Unbound capture digest")
        report = (HERE / "UNBOUND-SUFFIX.md").read_text().splitlines()
        require([r for r in report if r.startswith("| ") and not r.startswith(
            ("| Mode |", "| Prompt |"))] == rows, "Stale suffix report")
        print("Checked Unbound v1.4 suffix events, cooldown, timing, decisions and final RNG")
