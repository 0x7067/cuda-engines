"""Reduce paired, teacher-forced Glimmer measurements to their comparison windows."""
import json
import math
from pathlib import Path


def rows(path):
    return list(map(json.loads, path.read_text().splitlines()))


def unique(entries, key):
    by_name = {key(r): r for r in entries}
    if len(by_name) != len(entries):
        raise ValueError("Duplicate capture")
    return by_name


def leaders(pairs, winner):
    if (len(pairs) < 3 or len({i for i, _ in pairs}) != len(pairs)
            or any(not 0 <= i < 202048 or not math.isfinite(y) for i, y in pairs)
            or pairs[0][0] != winner or any(a[1] < b[1] for a, b in zip(pairs, pairs[1:]))):
        raise ValueError("Bad ranking")
    # Differences in log probability and differences in logits have the same units.
    return [[i, round(1_000_000 * (pairs[0][1] - y))] for i, y in pairs[:3]]


def reduce_scores(root, model):
    """Each trace ends at the first differing decision, or at the 256-token limit."""
    root = Path(root)
    control = rows(root / f"gguf-{model}-deployed.jsonl")
    runs = rows(root / f"scores-{model}.jsonl")
    for method in ("bias", "offset"):
        runs.extend(dict(r, variant=method) for r in rows(root / f"{method}-{model}.jsonl"))
    by_key = unique(runs, lambda r: (r.get("variant", r["precision"]), Path(r["prompt"]).stem))
    caches = [unique(rows(root / f"kv-{model}-{kv}.jsonl"), lambda r: r["prompt"])
              for kv in ("q4_0", "f16")]
    for ref in control:
        name, ids = ref["prompt"], ref["ids"]
        if len(ids) != len(ref["scores"]):
            raise ValueError("Missing GGUF scores")
        for token, step in zip(ids, ref["scores"]):
            leaders(step, token)
        out = dict(model=model, prompt=name, gguf=ids, gguf_top=leaders(ref["scores"][-1], ids[-1]))
        for method in ("a8", "qad", "a16", "mix", "bias", "offset"):
            r = by_key.pop((method, name))
            expected = "a8" if method in ("bias", "offset") else method
            if ((r["mode"], r["precision"], r["wire"]) != ("serial", expected, "fp32")
                    or not r["teacher_forced"] or r["n"] != ref["n"]
                    or len(r["ids"]) != len(r["scores"]) or len(r["ids"]) != max(2, len(ids))):
                raise ValueError(f"Bad capture for {model}/{name}/{method}")
            # The native runner requires two positions even for a prefill disagreement.
            out[method] = r["ids"][:len(ids)]
            for i, token in enumerate(ids):
                step = r["scores"][i]
                if step["forced"] != token:
                    raise ValueError("Inconsistent teacher history")
                leaders(step["top"], r["ids"][i])
            if method == "a8":
                out["a8_top"] = leaders(step["top"], out["a8"][-1])
                out["raw"] = [s["raw_top"][0][0] for s in r["scores"][1:len(ids)]]
        # The KV comparisons use a separate, single prefill of the *entire*
        # matched history. Replaying this way can itself change the winner.
        out["kv"] = []
        if ids[-1] != out["a8"][-1]:
            for cache in caches:
                snapshot = cache.pop(name)
                if snapshot["n"] != ref["n"] + len(ids) - 1:
                    raise ValueError("Mismatched KV prefix")
                pairs = snapshot["scores"]
                out["kv"].append(leaders(pairs, pairs[0][0]))
        yield out
    if by_key or any(caches):
        raise ValueError("Unexpected captures")
