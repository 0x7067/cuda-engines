"""Compare consecutive native builds against one deterministic Glimmer ledger."""
import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import time

from check_wide import Codec, Native, Pool, OUTPUT, CAPACITY, ledger


async def compare(args):
    codec = Codec(args.weights)
    ledgers = [ledger(codec, size) for size in args.tokens]
    if any(len(ids) != size for size, (ids, _) in zip(args.tokens, ledgers)):
        raise ValueError("ledger length mismatch")
    short = codec.prepare(dict(prompt="def merge_sorted(left, right):\n"), False)
    expected = {}
    ok = True
    for index, binary in enumerate(args.runners):
        digest = hashlib.sha256(binary.read_bytes()).hexdigest()
        pool = Pool(lambda: Native(binary.resolve(), args.weights.resolve()))
        try:
            async with pool.lease():
                worker = pool.worker
            repeats = 1 if args.single_control and index == 0 else args.repeats
            cases = [('short', short, 64, None)]
            for ids, codes in ledgers:
                cases += [('ledger', ids, OUTPUT, codes)] * repeats
                if args.extend:
                    # Duplicate 128 filler tokens just before the last 512 tokens.
                    # This crosses a DFlash checkpoint while keeping all three codes.
                    extended = ids[:-512] + ids[-640:]
                    cases += [('extended', extended, OUTPUT, codes)] * repeats
            cases.append(cases[0])
            for name, prompt, budget, codes in cases:
                tokens = []
                async with pool.lease(len(prompt) + budget + 16) as (active, lane):
                    if active is not worker:
                        raise RuntimeError("worker restarted")
                    start = time.monotonic()
                    async with active.request(lane, prompt, budget) as queue:
                        while True:
                            row = await queue.get()
                            if not row or "error" in row:
                                raise RuntimeError("generation failed")
                            if not tokens:
                                first = time.monotonic()
                            tokens.extend(row["ids"])
                            if row["done"]:
                                break
                    end = time.monotonic()
                if not 0 < len(tokens) <= budget:
                    raise RuntimeError("invalid output length")
                ref = expected.setdefault((name, len(prompt)), tokens)
                result = dict(binary=digest, edited=bool(os.getenv("GLIMMER_EDIT")), case=name,
                              prompt=len(prompt), generated=len(tokens), prefill_s=first-start,
                              decode_s=end-first, total_s=end-start, exact=tokens == ref,
                              sha256=hashlib.sha256(json.dumps(tokens).encode()).hexdigest())
                if name != 'short':
                    answer = "".join(d.get("content", "") for d in codec.stream(True).feed(tokens, True))
                    result['retrieval'] = answer.split() == codes
                    ok &= result['retrieval']
                ok &= result['exact']
                print(json.dumps(result), flush=True)
        finally:
            await pool.close()
    return 0 if ok else 1


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--tokens', type=int, action='append', help='repeat to test multiple sizes per load')
    p.add_argument('--repeats', type=int, default=2)
    p.add_argument('--single-control', action='store_true', help='run just one repeat on the first binary')
    p.add_argument('--extend', action='store_true', help='also check a 128-token extension')
    p.add_argument('runners', nargs='+', type=Path)
    args = p.parse_args()
    args.tokens = args.tokens or [65537]
    bound = CAPACITY - (128 if args.extend else 0) - OUTPUT - 16
    if args.repeats < 1 or any(not 2176 <= size <= bound for size in args.tokens):
        p.error("expected positive repeats and a cacheable prompt with output and verifier headroom")
    raise SystemExit(asyncio.run(compare(args)))
