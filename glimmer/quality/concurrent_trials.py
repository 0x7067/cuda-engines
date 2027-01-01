"""Measure end-to-end throughput and first token delay on an isolated server."""
from concurrent.futures import ThreadPoolExecutor
import json
from threading import Barrier
import time
import urllib.request

import context_four
import check_context


def run(args, width, ledgers, seed):
    barrier = Barrier(width)

    def one(slot):
        ids, codes = ledgers[slot]
        limit = 512 if codes else 256
        body = dict(prompt=ids, id_slot=slot, n_predict=limit, cache_prompt=False,
                    temperature=1, top_k=64, top_p=0.95, min_p=0, seed=seed+slot,
                    stream=True, return_tokens=True, ignore_eos=not codes,
                    preserved_tokens=["<|start|>", "<|message|>", "<|eot|>", "<|eom|>"])
        req = urllib.request.Request(f"http://127.0.0.1:{args.port}/completion",
                                     json.dumps(body).encode(), {"Content-Type": "application/json"})
        barrier.wait(timeout=60)
        start = time.monotonic()
        tokens = []
        first, end, text, event = context_four.stream(req, 1800, tokens)
        t = event["timings"]
        if (event["id_slot"] != slot or event["truncated"] or t["cache_n"] or
                t["prompt_n"] != len(ids) or t["predicted_n"] != len(tokens) or
                not 0 < len(tokens) <= limit):
            raise ValueError((slot, len(ids), len(tokens), t))
        passed = (check_context.final_answer(text) == codes and event["stop_type"] != "limit"
                  if codes else len(tokens) == limit)
        return dict(slot=slot, start=start, first=first, end=end, ttft=first-start,
                    times=t, passed=passed, count=len(tokens), stop=event["stop_type"])

    with ThreadPoolExecutor(max_workers=width) as pool:
        rows = list(pool.map(one, range(width)))
    duration = max(r["end"] for r in rows) - min(r["start"] for r in rows)
    overlap = min(r["end"] for r in rows) - max(r["first"] for r in rows)
    passed = all(r["passed"] for r in rows)
    print(json.dumps(dict(task="parallel-ledger" if ledgers[0][1] else "parallel-code",
                          width=width, seed=seed, duration=duration, overlap_s=overlap,
                          tps=sum(r["count"] for r in rows)/duration, passed=passed,
                          rows=rows)), flush=True)
    if not passed:
        raise SystemExit("incorrect parallel result")


def sweep(args):
    if args.parallel:
        prompts = list(json.loads((args.inputs / "speed.json").read_text()).values())
        for seed in (42, 43, 44):
            widths = [w for w in (1, 2, 3, 4, 6) if w <= args.slots]
            for width in (widths if seed != 43 else reversed(widths)):
                run(args, width, [(prompts[(slot+seed) % len(prompts)], None)
                                  for slot in range(width)], seed)
    if args.ledgers:
        args.prompt_tokens = args.context // args.ledgers - 1024
        args.seed = 492109
        ledgers = []
        for slot in range(args.ledgers):
            codes = [f"{(slot+1)*8513793913+i*51819917:010x}" for i in range(3)]
            ledgers.append((context_four.ledger(args, slot, codes), codes))
        run(args, args.ledgers, ledgers, 42)
