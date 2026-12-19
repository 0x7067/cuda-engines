"""Measure 1–4 active clients on a 1M shared pool against isolated greedy controls."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, ExitStack
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import time
import urllib.request

import decode
import edit
import engine

# Values are the maximum draft tokens per stream and the total verifier budget.
PROFILES = {
    "pool": (0, 0), "df1": (1, 0), "df2": (2, 0),
    "aligned": (0, 8), "four1": (1, 8), "four2": (2, 12),
    "auto8": (3, 8), "auto12": (3, 12), "four3": (3, 16), "auto16": (3, 16),
    "four4": (4, 24), "four5": (5, 24), "auto24": (5, 24),
}
CORPORA = {
    "sort": [f"Write a Python function to sort a list of {i+2} integers. Include unit tests.\n"
             for i in range(4)],
    "mixed": [engine.PROMPTS["prose"], engine.PROMPTS["code"], engine.PROMPTS["copy"],
              "List the tradeoffs between adaptive and fixed-size buffers in a streaming system."],
    "chat": [engine.CHAT["design"], engine.CHAT["python"], decode.EDIT_PROMPT,
             "Design a job scheduler for a small team. Explain how it handles three simultaneous requests."],
}
SUITE = tuple(CORPORA)
# Unequal attention padding, the 2,048-token sliding boundary and staggered
# starts are intentionally slower than the default short-prompt suite.
CORPORA["uneven"] = [
    "".join(f"Entry {j}: quantity {j % 91}.\n" for j in range(n))
    + "Write Python to calculate a rolling sum of the last three quantities. Give an example.\n"
    for n in (1, 36, 130, 318)
]


def options(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profiles", choices=PROFILES, nargs="+", default=["pool", "aligned", "four1", "four2", "auto12"])
    p.add_argument("--clients", type=int, choices=range(1, 5), default=4)
    p.add_argument("--slots", type=int, choices=[4, 8], default=4)
    p.add_argument("--tokens", type=int, default=128)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--corpus", choices=CORPORA, default="sort")
    source.add_argument("--suite", type=Path, help="write one JSONL per corpus, optionally list names in SUITE/corpora.txt")
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--uncensored", action="store_true")
    p.add_argument("--reference-binary", type=Path,
                   help="use a separate target-only binary for the legacy serial and pool controls")
    p.add_argument("--backend", choices=["legacy", "tensor", "tall"], default="legacy",
                   help="tensor and tall also run the isolated serial reference on tensor cores")
    p.add_argument("--rows", type=int, choices=[0, 1, 2, 4], default=4)
    p.add_argument("--fast-host", action="store_true")
    p.add_argument("--mask", action="store_true", help="cache position-ordered cells and fill causal intervals")
    p.add_argument("--plan", action="store_true", help="separate the small DFlash injection scheduler")
    p.add_argument("--conv", action="store_true", help="fuse two-tap DFlash convolutions")
    p.add_argument("--uniform", action="store_true", help="validate QAT scales and specialize the dot product")
    p.add_argument("--imma", action="store_true", help="preserve the legacy dot product layout on integer tensor cores")
    p.add_argument("--greedy", action="store_true", help="use the guarded host argmax for simple greedy requests")
    p.add_argument("--select", action="store_true", help="reduce greedy logit readback to unique token IDs on CUDA")
    p.add_argument("--trace", action="store_true")
    p.add_argument("--port", type=int, default=18986)
    p.set_defaults(ctx=1048576, kv="q4_0")
    args = p.parse_args(argv)
    if args.tokens < 2 or args.repeats < 1:
        p.error("need at least two tokens and one repeat")
    if args.backend == "legacy" and any(PROFILES[p][1] > 16 for p in args.profiles):
        p.error("more than 16 rows require a tensor backend")
    if args.imma and (args.backend != "legacy" or not args.uniform):
        p.error("--imma requires --backend legacy --uniform")
    if args.reference_binary and args.backend != "legacy":
        p.error("tensor backends require a matching isolated tensor reference")
    if args.select:
        args.greedy = True
    return args


@contextmanager
def configured(args, profile):
    keep = {k: v for k, v in os.environ.items() if k.startswith("GLIMMER_")}
    engine.clear_experiments()
    try:
        if args.uncensored:
            path = edit.CACHE / f"edit-{edit.PACKED[:12]}.f32"
            edit.verify(path.read_bytes(), edit.PACKED)
            os.environ["GLIMMER_EDIT"] = str(path)
        draft, budget = PROFILES[profile]
        args.profile = "four-" + profile
        launch = args
        if profile == "pool" and args.reference_binary:
            launch = argparse.Namespace(**vars(args), server_binary=args.reference_binary)
        else:
            os.environ.update(engine.four_flags(
                args.backend, rows=args.rows, uniform=args.uniform, draft=draft, budget=budget,
                fixed=not profile.startswith("auto"), fast_host=args.fast_host, trace=args.trace,
                imma=args.imma, greedy=args.greedy, select=args.select,
                mask=args.mask, plan=args.plan, conv=args.conv))
        with engine.server(launch, draft):
            yield
    finally:
        engine.clear_experiments()
        os.environ.update(keep)


def stream(args, prompt, barrier, slot, on_first=None):
    body = dict(prompt=prompt, id_slot=slot, temperature=0, ignore_eos=True, n_predict=args.tokens,
                return_tokens=True, cache_prompt=False, stream=True, seed=42)
    req = urllib.request.Request(f"http://127.0.0.1:{args.port}/completion",
                                 json.dumps(body).encode(), {"Content-Type": "application/json"})
    ids = []
    first = None
    barrier.wait(timeout=30)
    start = time.monotonic_ns()
    with urllib.request.urlopen(req, timeout=300) as reply:
        for line in reply:
            if not line.startswith(b"data: "):
                continue
            part = json.loads(line[6:])
            if part.get("tokens"):
                if first is None:
                    first = time.monotonic_ns()
                    if on_first is not None:
                        on_first.set()
                ids.extend(part["tokens"])
            if part.get("stop"):
                end = time.monotonic_ns()
                tm = part["timings"]
                if (part["id_slot"] != slot or part.get("truncated") or tm.get("cache_n") != 0
                        or len(ids) != args.tokens or tm["predicted_n"] != args.tokens or first is None
                        or not all(type(x) is int for x in ids)):
                    raise RuntimeError(f"slot {slot}: {len(ids)} IDs, {tm}")
                return dict(slot=slot, ids=ids, start=start, first=first, end=end, timings=tm)
    raise RuntimeError("missing final SSE event")


def measure(rows, refs):
    first = min(r["first"] for r in rows)
    end = max(r["end"] for r in rows)
    elapsed = end - min(r["start"] for r in rows)
    overlap = min(r["end"] for r in rows) - max(r["first"] for r in rows)
    changed = []
    for r, ref in zip(rows, refs, strict=True):
        changed.append(next((i for i, (x, y) in enumerate(zip(r["ids"], ref, strict=True)) if x != y), None))
    return dict(overlap_ms=overlap/1e6, first_difference=changed,
                wall_tps=1e9*sum(len(r["ids"]) for r in rows)/elapsed,
                decode_tps=1e9*sum(len(r["ids"])-1 for r in rows)/(end-first),
                per_session=[r["timings"]["predicted_per_second"] for r in rows],
                stream_tps=[1e9*(len(r["ids"])-1)/(r["end"]-r["first"]) for r in rows],
                ttft_ms=[(r["first"]-r["start"])/1e6 for r in rows],
                proposed=sum(r["timings"].get("draft_n", 0) for r in rows),
                accepted=sum(r["timings"].get("draft_n_accepted", 0) for r in rows))


def trial(args, profile, corpus, controls, stream_out):
    meta = dict(backend=args.backend, ctx=args.ctx, kv=args.kv, clients=args.clients, slots=args.slots, tokens=args.tokens,
                corpus=corpus, uncensored=args.uncensored, rows=args.rows, fast_host=args.fast_host,
                uniform=args.uniform, greedy=args.greedy, select=args.select, imma=args.imma,
                mask=args.mask, plan=args.plan, conv=args.conv,
                binary_sha256=getattr(args, "binary_sha256", None),
                reference_sha256=getattr(args, "reference_sha256", None))
    if profile == "pool":
        prompts = CORPORA[corpus][:args.clients]
        if corpus == "chat":
            prompts = [engine.request(args.port, "apply-template", {
                "messages": [{"role": "user", "content": p}]})["prompt"] for p in prompts]
        baseline = [engine.generate(args, p, args.tokens) for p in prompts]
        refs = [r[0] for r in baseline]
        controls[corpus] = prompts, refs
        print(json.dumps(dict(meta, profile="serial", refs=refs, timings=[r[1] for r in baseline],
              prompt_hashes=[hashlib.sha256(p.encode()).hexdigest() for p in prompts])), file=stream_out, flush=True)
        if profile not in args.profiles:
            return True
    prompts, refs = controls[corpus]
    passed = True
    for iteration in range(args.repeats):
        barrier = threading.Barrier(args.clients)
        with ThreadPoolExecutor(max_workers=args.clients) as pool:
            runs = list(pool.map(lambda i: stream(args, prompts[i], barrier, i), range(args.clients)))
        stats = measure(runs, refs)
        passed &= (all(i is None for i in stats["first_difference"]) and stats["overlap_ms"] > 0
                   and (not PROFILES[profile][0] or all(r["timings"].get("draft_n", 0) > 0 for r in runs)))
        print(json.dumps(dict(meta, profile=profile, iteration=iteration, runs=runs, **stats)), file=stream_out, flush=True)
        speed = " ".join(f"{t:.1f}" for t in stats["stream_tps"])
        print(corpus, profile, iteration, f"wall {stats['wall_tps']:.1f} decode {stats['decode_tps']:.1f}",
              speed, stats["first_difference"], f"{stats['accepted']}/{stats['proposed']}",
              f"overlap {stats['overlap_ms']:.1f}ms", file=sys.stderr, flush=True)
    return passed


def suite_corpora(directory):
    selection = directory / "corpora.txt"
    if not selection.exists():
        return SUITE
    names = selection.read_text().split()
    if not names or len(names) != len(set(names)) or any(c not in CORPORA for c in names):
        raise ValueError(f"expected unique corpus names from {tuple(CORPORA)} in {selection}")
    print("selected corpora", *names, file=sys.stderr, flush=True)
    return names


def run(args):
    passed = True
    controls = {}
    with ExitStack() as stack:
        outputs = {args.corpus: sys.stdout}
        if args.suite:
            args.suite.mkdir(parents=True, exist_ok=True)
            model = "open" if args.uncensored else "stock"
            outputs = {c: stack.enter_context((args.suite / f"{model}-{c}.jsonl").open("x"))
                       for c in suite_corpora(args.suite)}
        for profile in dict.fromkeys(["pool", *args.profiles]):
            with configured(args, profile):
                engine.generate(args, "Hello", 24)
                for corpus, stream_out in outputs.items():
                    passed &= trial(args, profile, corpus, controls, stream_out)
    return 0 if passed else 1


if __name__ == "__main__":
    args = options()
    engine.require_four()
    args.binary_sha256 = engine.fingerprint(engine.BINARY, args.uncensored)
    args.reference_sha256 = (engine.fingerprint(args.reference_binary, args.uncensored)
                             if args.reference_binary else args.binary_sha256)
    raise SystemExit(run(args))
