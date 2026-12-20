"""Run one exclusive full-context ledger on an otherwise idle GPU."""
import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import random
import time

from messages import Codec
from workers import CAPACITY, Native, Pool

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = 512


def ledger(codec, size):
    seed = 492109
    codes = [f"{n:010x}" for n in random.Random(seed).sample(range(16**10), 12)[:3]]
    marker = "__LEDGER_ROWS__"
    records = [f"\nSPECIAL RECORD: The verification code for {k} is {v}.\n"
               for k, v in zip(("LARCH", "TOPAZ", "CEDAR"), codes)]
    text = ("Ledger 0. Remember the exact verification codes in the three special records.\n"
            + marker.join(records)
            + "Return the verification codes for LARCH, TOPAZ and CEDAR in that order. "
            "Write only the three codes separated by spaces.")
    template = codec.template.render(messages=[dict(role="user", content=text)], reasoning_effort="low",
                                     add_generation_prompt=True, bos_token=codec.bos, current_date="2026-12-19")
    head, middle, tail = [codec._encode(s, False) for s in template.split(marker)]
    fill = size - len(head) - len(middle) - len(tail)
    rng = random.Random(f"{seed}:0")
    rows = []
    while len(rows) < fill:
        rows.extend(codec._encode("".join(
            f"{i:06d},{rng.randrange(10**6):06d},{rng.randrange(10**6):06d}\n"
            for i in range(8192)), False))
    return head + rows[:fill//2] + middle + rows[fill//2:fill] + tail, codes


async def run(args):
    codec = Codec(args.weights)
    ids, codes = ledger(codec, args.tokens)
    assert len(ids) == args.tokens
    short = codec.prepare({"prompt": "def merge_sorted(left, right):\n"}, False)
    pool = Pool(lambda: Native(args.runner, args.weights))

    async def generate(prompt, limit):
        async with pool.lease(len(prompt) + limit + 16) as (worker, lane):
            start = time.monotonic()
            tokens = []
            async with worker.request(lane, prompt, limit) as queue:
                while True:
                    row = await queue.get()
                    if not row or "error" in row:
                        raise RuntimeError("worker interrupted")
                    if not tokens:
                        first = time.monotonic()
                    tokens.extend(row["ids"])
                    if row["done"]:
                        break
            elapsed = time.monotonic() - first
            stats = dict(lane=lane, prompt=len(prompt), generated=len(tokens),
                         prefill_s=first-start, decode_s=elapsed,
                         sha256=hashlib.sha256(json.dumps(tokens).encode()).hexdigest())
            print(json.dumps(stats), flush=True)
            return tokens

    try:
        before = await generate(short, 64)
        original = pool.worker
        tokens = await generate(ids, OUTPUT)
        answer = "".join(d.get("content", "") for d in codec.stream(True).feed(tokens, True))
        after = await generate(short, 64)
        passed = answer.split() == codes
        replay = before == after and original is pool.worker
        print(json.dumps(dict(edited=bool(os.getenv("GLIMMER_EDIT")), expected=codes,
                              answer=answer, retrieval=passed, short_replay=replay)), flush=True)
        if not (passed and replay):
            raise SystemExit(1)
    finally:
        await pool.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--runner", type=Path, default=ROOT / "build/strata-serving/bin/glimmer-resident")
    parser.add_argument("--tokens", type=int, default=CAPACITY - OUTPUT - 16)
    args = parser.parse_args()
    if not 65536 < args.tokens <= CAPACITY - OUTPUT - 16:
        parser.error("expected a wide prompt with verifier and output headroom")
    asyncio.run(run(args))
