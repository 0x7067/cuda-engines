"""Live four-slot regression checks for the guarded greedy selector."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import re
from threading import Barrier, Event
import time

import edit
import engine
import four


def group(args, configs):
    barrier = Barrier(4)

    def complete(i):
        prompt = f'def square_{i}(n):\n    """Return the square of n."""\n'
        body = dict(prompt=prompt, temperature=0, n_predict=16, cache_prompt=False,
                    seed=42, return_tokens=True, ignore_eos=True, id_slot=i)
        body.update(configs[i])
        barrier.wait(timeout=15)
        data = engine.request(args.port, "completion", body)
        tm = data["timings"]
        ids = data["tokens"]
        if (data["id_slot"] != i or not ids or data["truncated"] or tm["cache_n"] != 0
                or tm["predicted_n"] != len(ids) or any(type(x) is not int for x in ids)
                or (body["ignore_eos"] and len(ids) != body["n_predict"])):
            raise RuntimeError(f"invalid response in slot {i}")
        if (body["temperature"] > 0 or body.get("post_sampling_probs")) and tm.get("draft_n", 0):
            raise RuntimeError("unsupported request speculated")
        if body.get("n_probs"):
            probs = data.get("completion_probabilities", [])
            key = "top_probs" if body.get("post_sampling_probs") else "top_logprobs"
            if [p["id"] for p in probs] != ids or not all(p.get(key) for p in probs):
                raise RuntimeError(f"missing {key}")
        return ids

    with ThreadPoolExecutor(max_workers=4) as pool:
        return list(pool.map(complete, range(4)))


def children(args):
    """Force a generation view before the parent view in the same batch."""
    prompt = four.CORPORA["uneven"][1]
    ids, _ = engine.generate(args, prompt, 24)
    first = Event()
    with ThreadPoolExecutor(max_workers=1) as pool:
        running = pool.submit(four.stream, argparse.Namespace(**vars(args), tokens=96),
                              four.CORPORA["sort"][0], Barrier(1), 3, first)
        if not first.wait(15):
            raise RuntimeError("background stream did not start")
        result = engine.request(args.port, "completion", dict(
            prompt=prompt, temperature=0, n_predict=24, n_cmpl=2, cache_prompt=False,
            seed=42, return_tokens=True, ignore_eos=True))
        finish = time.monotonic_ns()
        stream = running.result()
    if finish >= stream["end"] or [r["tokens"] for r in result] != [ids, ids]:
        raise RuntimeError("child slots did not overlap or match isolated decode")
    return [stream["ids"], ids, *(r["tokens"] for r in result)]


def reuse(args):
    """Exercise repeated transitions from generated rows to a one-token prefill."""
    prompt = engine.request(args.port, "tokenize", dict(content=four.CORPORA["sort"][1]))["tokens"]
    outputs = []
    for i in range(4):
        obj = engine.request(args.port, "completion", dict(
            prompt=prompt, id_slot=0, temperature=0, n_predict=16, cache_prompt=i != 0,
            seed=42, return_tokens=True, ignore_eos=True))
        tm = obj["timings"]
        if i and (not tm["cache_n"] or tm["prompt_n"] != 1):
            raise RuntimeError(f"cache tail was not one token: {tm}")
        outputs.append(obj["tokens"])
    if len(outputs[0]) != 16 or outputs[1:] != [outputs[0]]*3:
        raise RuntimeError("cache reuse changed IDs")
    return outputs


def pressure(args):
    """Fill a small KV pool, force recomputation and exercise the final context cells."""
    seed = engine.request(args.port, "tokenize", dict(content=engine.PROMPTS["copy"]*30))["tokens"]

    def generate(prompt, n):
        return engine.request(args.port, "completion", dict(
            prompt=prompt, n_predict=n, cache_prompt=False, temperature=0, seed=42,
            return_tokens=True, ignore_eos=True))

    if len(seed) < 1536:
        raise RuntimeError("insufficient test tokens")
    short = [seed[i:i+976] for i in range(4)]
    isolated = [generate(ids, 96)["tokens"] for ids in short]
    concurrent = generate(short, 96)
    if len(concurrent) != 4 or any(len(r["tokens"]) != 96 or r["truncated"] for r in concurrent):
        raise RuntimeError("preempted generation was incomplete")
    log = (engine.BUILD / f"server-{args.profile}.log").read_text()
    if not re.search(r"recomputed [1-9]\d* tokens", log):
        raise RuntimeError("no preemption observed")
    if [r["tokens"] for r in concurrent] != isolated:
        raise RuntimeError("preemption changed token IDs")
    limits = []
    for remaining in (3, 4, 6, 8):
        item = generate(seed[:1536-remaining], 16)
        if not item["truncated"] or len(item["tokens"]) != remaining:
            raise RuntimeError(f"expected {remaining} tokens up to context limit: {item['timings']}")
        limits.append(item["tokens"])
    return dict(preempt=isolated, limits=limits)


def run(args, compact, banned=None):
    engine.clear_experiments()
    os.environ.update(engine.four_flags(
        args.backend, draft=args.draft, budget=24 if args.draft == 5 else 16, uniform=True,
        fixed=args.draft != 5, fast_host=True, select=compact, trace=True, imma=args.backend == "legacy",
        mask=compact, plan=compact and args.plan, conv=compact and args.conv))
    if args.uncensored:
        path = edit.CACHE / f"edit-{edit.PACKED[:12]}.f32"
        edit.verify(path.read_bytes(), edit.PACKED)
        os.environ["GLIMMER_EDIT"] = str(path)
    args.profile = "guard-" + ("compact" if compact else "dense")
    with engine.server(args, args.draft):
        if args.pressure:
            return pressure(args), [], [], 0
        ordinary = group(args, [{}]*4)
        # Choose a winner from decode, after prefill's first prediction.
        if banned is None:
            banned = [next(t for t in ids[1:] if t != ids[0]) for ids in ordinary]
        masked = group(args, [dict(logit_bias=[[t, False]]) for t in banned])
        for token, ids, ref in zip(banned, masked, ordinary, strict=True):
            if token in ids or ids[0] != ref[0]:
                raise RuntimeError("masked winner survived or first prediction changed")
        outputs = dict(
            ordinary=ordinary, masked=masked,
            excluded=group(args, [dict(logit_bias=[[banned[0], -40.0]]), dict(repeat_penalty=1.4),
                                  dict(grammar="root ::= [a-z]+", ignore_eos=False), dict(temperature=0.7)]),
            probabilities=group(args, [dict(n_probs=3), {}, {}, {}]),
            post_probs=group(args, [dict(n_probs=3, post_sampling_probs=True), {}, {}, {}]),
            drain=group(args, [dict(n_predict=n) for n in (11, 23, 39, 62)]),
            children=children(args),
            reuse=reuse(args),
        )
    log = (engine.BUILD / f"server-{args.profile}.log").read_text()
    widths = sorted(set(map(int, re.findall(r"^GLSELECT (\d+)", log, re.M))))
    dense = log.count("GLDENSE ")
    if compact and (not widths or max(widths) < 4 or not dense):
        raise RuntimeError(f"missing compact selection or fallback, widths={widths}, fallbacks={dense}")
    if not compact and (widths or dense):
        raise RuntimeError("compact selection in dense control")
    return outputs, banned, widths, dense


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--draft", type=int, choices=[0, 1, 2, 3, 5], default=3)
    p.add_argument("--backend", choices=["legacy", "tall"], default="tall")
    p.add_argument("--port", type=int, default=18986)
    p.add_argument("--uncensored", action="store_true")
    p.add_argument("--pressure", action="store_true", help="exercise KV preemption and context limits instead")
    p.add_argument("--plan", action="store_true")
    p.add_argument("--conv", action="store_true")
    p.set_defaults(ctx=1048576, kv="q4_0", slots=4)
    args = p.parse_args()
    if args.backend == "legacy" and args.draft > 3:
        p.error("legacy supports at most three drafts")
    if args.pressure:
        args.ctx = 4096
        args.decode_flags = ["--kv-unified-per-slot", "1536", "--no-context-shift",
                             "--no-cache-idle-slots", "--cache-ram", "0"]
    engine.require_four()
    reference = argparse.Namespace(**vars(args))
    if args.pressure:
        reference.draft = 0
    baseline, banned, _, _ = run(reference, False)
    checked, _, widths, fallbacks = run(args, True, banned)
    matches = {name: [a == b for a, b in zip(rows, checked[name], strict=True)]
               for name, rows in baseline.items()}
    print(json.dumps(dict(uncensored=args.uncensored, draft=args.draft, backend=args.backend, matches=matches,
                          pressure=args.pressure, plan=args.plan, conv=args.conv,
                          banned=banned, widths=widths, fallbacks=fallbacks,
                          baseline=baseline, checked=checked)))
    return int(checked != baseline)


if __name__ == "__main__":
    raise SystemExit(main())
