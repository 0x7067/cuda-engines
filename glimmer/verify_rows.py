"""Locate the first disagreement relative to the verifier and its rollback."""
import argparse
import json
import math
import os
from pathlib import Path

import decode
import edit
import engine

# Lookup, proposal length, attention override, matrix-vector override.
CASES = {
    "serial": (0, 0, False, False),
    "control": (0, 0, True, True),
    "default": (5, 6, False, False),
    "attention": (5, 6, True, False),
    "matrix": (5, 6, False, True),
    "both": (5, 6, True, True),
    "pair": (2, 2, False, False),
    "pairvec": (2, 2, True, False),
    "limited": (0, 2, True, False),
    "df2": (0, 2, True, True),
    "df3": (0, 3, True, True),
    "df7": (0, 7, True, True),
    "triple": (3, 3, True, True),
}


def parse(log, ids):
    if not ids:
        raise ValueError("empty completion")
    rows = []
    for line in log.splitlines():
        if not line.startswith("GLTRACE "):
            continue
        _, at, width, offset, draft, token, score, runner, second = line.split()
        if int(at) != len(rows):
            raise ValueError("non-contiguous trace")
        rows.append(dict(at=int(at), width=int(width), offset=int(offset), draft=int(draft),
                         token=int(token), score=float(score), runner=int(runner), second=float(second)))
        if not math.isfinite(float(score)) or not math.isfinite(float(second)):
            raise ValueError("non-finite score")
        if len(rows) == len(ids):
            break
    if [r["token"] for r in rows] != ids:
        raise ValueError("missing or inconsistent GLTRACE records")
    return rows


def compare(ref, rows):
    if len(ref) != len(rows):
        raise ValueError("unequal trace lengths")

    def first(test):
        return next((i for i, (a, b) in enumerate(zip(ref, rows, strict=True)) if test(a, b)), None)
    return dict(
        block=first(lambda a, b: b["width"] > 0),
        rejected=first(lambda a, b: b["draft"] >= 0 and b["draft"] != b["token"]),
        logit=first(lambda a, b: a["score"] != b["score"] or a["second"] != b["second"] or a["runner"] != b["runner"]),
        token=first(lambda a, b: a["token"] != b["token"]),
    )


def run(args):
    os.environ["GLIMMER_TRACE"] = "1"
    os.environ.pop("GLIMMER_EDIT", None)
    if args.uncensored:
        path = edit.CACHE / f"edit-{edit.PACKED[:12]}.f32"
        edit.verify(path.read_bytes(), edit.PACKED)
        os.environ["GLIMMER_EDIT"] = str(path)
    ref = {}
    for name in ["serial", *args.cases]:
        n, m, attn, matrix = CASES[name]
        args.profile = name
        args.decode_flags = [] if not n else [
            "--spec-type", "ngram-simple", "--spec-ngram-simple-size-n", str(n),
            "--spec-ngram-simple-size-m", str(m)]
        for key, enabled in [("GLIMMER_VEC", attn), ("GLIMMER_MMVQ", matrix),
                             ("GLIMMER_PAIR", name == "limited")]:
            os.environ.pop(key, None)
            if enabled:
                os.environ[key] = "1"
        log = engine.BUILD / f"server-{name}.log"
        args.decode_flags += ["--ctx-checkpoints", "0"]
        drafted = False
        with engine.server(args, 0 if n else m):
            for case in args.prompts:
                prompt = engine.request(args.port, "apply-template", {
                    "messages": [{"role": "user", "content": decode.PROMPTS[case]}]})["prompt"]
                start = log.stat().st_size
                ids, _ = engine.generate(args, prompt, args.tokens)
                rows = parse(log.read_bytes()[start:].decode(errors="replace"), ids)
                diff = compare(ref.setdefault(case, rows), rows)
                drafted |= diff["block"] is not None
                print(name, case, diff, flush=True)
                args.output.mkdir(exist_ok=True, parents=True)
                (args.output / f"{name}-{case}.json").write_text(json.dumps(rows))
        if m and not drafted:
            raise RuntimeError(f"{name}: no speculative blocks observed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--uncensored", action="store_true")
    p.add_argument("--cases", nargs="+", choices=list(CASES)[1:], default=["default", "both", "limited"])
    p.add_argument("--tokens", type=int, default=96)
    p.add_argument("--prompts", nargs="+", choices=list(decode.PROMPTS), default=["design", "python"])
    p.add_argument("--ctx", type=int, default=1048576)
    p.add_argument("--slots", type=int, default=8)
    p.set_defaults(kv="q4_0", port=18986)
    args = p.parse_args()
    if args.tokens < 2 or args.ctx < 512 or not 1 <= args.slots <= 8:
        p.error("need two tokens, 512 context and 1–8 slots")
    engine.require_diagnostics()
    run(args)
