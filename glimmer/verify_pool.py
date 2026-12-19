"""Compare simultaneous greedy requests against isolated outputs in the same pool."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from threading import Barrier
import time

import edit
import engine


def run(args):
    for key in ("GLIMMER_EDIT", "GLIMMER_VEC", "GLIMMER_MMVQ", "GLIMMER_PAIR", "GLIMMER_SOLO", "GLIMMER_TRACE"):
        os.environ.pop(key, None)
    if args.uncensored:
        path = edit.CACHE / f"edit-{edit.PACKED[:12]}.f32"
        edit.verify(path.read_bytes(), edit.PACKED)
        os.environ["GLIMMER_EDIT"] = str(path)
    prompts = [f"Write a Python function to sort a list of {i+2} integers. Include unit tests.\n"
               for i in range(args.clients)]
    solo = getattr(args, "solo", False)
    ref = []
    control = []
    passed = True
    for draft in (0, 2):
        if draft:
            os.environ.update(GLIMMER_VEC="1", GLIMMER_PAIR="1")
            if solo:
                os.environ["GLIMMER_SOLO"] = "1"
        with engine.server(args, draft):
            engine.generate(args, "Hello", 24)
            if not draft:
                ref = [engine.generate(args, p, args.tokens)[0] for p in prompts]
            barrier = Barrier(args.clients)

            def complete(prompt):
                barrier.wait(timeout=30)
                return engine.generate(args, prompt, args.tokens)

            with ThreadPoolExecutor(max_workers=args.clients) as pool:
                start = time.monotonic()
                runs = list(pool.map(complete, prompts))
                elapsed = time.monotonic() - start
            first = [next((i for i, (a, b) in enumerate(zip(ids, target, strict=True)) if a != b), None)
                     for (ids, _), target in zip(runs, ref, strict=True)]
            if not draft:
                control = [ids for ids, _ in runs]
            pool_diff = [i for i, ((ids, _), target) in enumerate(zip(runs, control, strict=True))
                         if ids != target]
            proposed = sum(t.get("draft_n", 0) for _, t in runs)
            resumed = None
            if draft and solo:
                ids, timing = engine.generate(args, prompts[0], args.tokens)
                resumed = ids == ref[0] and timing.get("draft_n", 0) > 0
            passed &= all(i is None for i in first)
            if draft:
                passed &= not pool_diff and (resumed if solo else proposed > 0)
            print(json.dumps(dict(draft=draft, clients=args.clients, tokens=args.tokens,
                                  uncensored=args.uncensored, wall_tps=args.clients*args.tokens/elapsed,
                                  proposed=proposed, solo=solo, resumed=resumed, first_difference=first,
                                  changed_vs_pool=pool_diff, runs=runs, reference=ref)), flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--clients", type=int, choices=range(2, 9), default=8)
    p.add_argument("--tokens", type=int, default=96)
    p.add_argument("--solo", action="store_true")
    p.add_argument("--uncensored", action="store_true")
    p.set_defaults(ctx=1048576, slots=8, kv="q4_0", port=18986)
    args = p.parse_args()
    if args.tokens < 2:
        p.error("need at least two tokens")
    engine.require_diagnostics()
    raise SystemExit(run(args))
