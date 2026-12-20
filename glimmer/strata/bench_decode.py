"""Sequential warm Strata decode sweeps. Use an idle GPU after make check."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from inputs import CAPTURE_DATE, GLIMMER, decode, engine
from messages import Codec
from workers import CAPACITY, SLOTS

FLAGS = {
    "default": {},
    "no-slab": {"GLIMMER_SLAB": "0"},
    "no-suffix": {"GLIMMER_SUFFIX": "0"},
    **{f"gqa{n}": {"GLIMMER_GQA": str(n)} for n in (2, 4, 8, 16)},
    **{f"proposal{n}": {"GLIMMER_PROPOSAL": str(n)} for n in (0, 1, 2)},
}
# Hash the exact input arrays used for the original serial captures.
INPUTS = {
    "code": "49f6cb49ee022c6e0b5f95dcb4b51f3a01ea2e9f7f8d2bd7dbd2f49654119ca1",
    "prose": "94f92a7952f86f47ef5180e833e173cfec370917b9147786741310589684f7a2",
    "copy": "71f47378c0343255112a7064c42487fc7ae6b3ec156a8367ed82d9154380b9ef",
    "python": "d1b74d9dc13b95c10acfd24134116c520f6bc382a58a050d6472ae3e1b20424d",
    "design": "8a76b31d784d0b91afdb053c152a346c72999ee0dd1caef5096be860d0dd774a",
    "long": "6eabf14bdbf2724aa644a429469affede8c873cc73e48c6cd9781b943b7044cc",
    "edit": "88c6ab6b4fdd5240640167661c0e1291c0b92f723d759b171dad6536f8653d5f",
}


def digest(ids):
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()


def fixtures(args):
    codec = Codec(args.weights)
    path = GLIMMER / "results/strata" / ("open.jsonl" if args.edit else "stock.jsonl")
    refs = {Path(row["prompt"]).stem: row for row in map(json.loads, path.read_text().splitlines())
            if row["mode"] == "serial"}
    for name in args.prompts:
        if name in engine.PROMPTS:
            ids = codec._encode(engine.PROMPTS[name], True)
        else:
            text = codec.template.render(messages=[dict(role="user", content=decode.PROMPTS[name])],
                                         reasoning_effort="xhigh", add_generation_prompt=True,
                                         bos_token=codec.bos, current_date=CAPTURE_DATE)
            ids = codec._encode(text, False)
        ref = refs[name]
        if digest(ids) != INPUTS[name] or len(ids) != ref["n"] or len(ref["ids"]) != 256:
            raise ValueError(f"fixture drift: {name}")
        yield name, ids, ref["ids"]


def sample(proc, ids, expected):
    body = json.dumps(dict(ids=ids, max_tokens=len(expected)), separators=(",", ":"))
    proc.stdin.write(f"0 {body}\n")
    proc.stdin.flush()
    tokens = []
    rounds = 0
    while True:
        line = proc.stdout.readline()
        now = time.perf_counter()
        if not line:
            raise RuntimeError("worker exited during decode")
        row = json.loads(line)
        if (row["lane"] != 0 or "error" in row or not 1 <= len(row["ids"]) <= 16 or
                len(tokens) + len(row["ids"]) > len(expected)):
            raise RuntimeError("invalid worker response")
        if tokens:
            rounds += 1
        else:
            if len(row["ids"]) != 1:
                raise RuntimeError("expected one anchor")
            first = now
        tokens.extend(row["ids"])
        if row["done"]:
            break
    diff = next((i for i, (a, b) in enumerate(zip(tokens, expected)) if a != b), None)
    if diff is None and len(tokens) != len(expected):
        diff = len(tokens)
    return dict(seconds=now-first, generated=len(tokens), rounds=rounds, sha256=digest(tokens),
                parity="EXACT" if diff is None else f"DIFF@{diff}")


def benchmark(args, cases, variant, runner_hash):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("GLIMMER_") and k not in ("LLAMA_API_TOKEN", "LLAMA_API_KEY")}
    env.update(FLAGS[variant], OMP_NUM_THREADS="6")
    if args.edit:
        env["GLIMMER_EDIT"] = str(args.edit)
    print(f"Loading {variant}", file=sys.stderr, flush=True)
    with subprocess.Popen([args.runner, args.weights, "--resident"], env=env, text=True,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        try:
            ready = json.loads(proc.stdout.readline())
            if (ready.get("ready"), ready.get("slots"), ready.get("capacity")) != (True, SLOTS, CAPACITY):
                raise RuntimeError("invalid worker handshake")
            total = 0
            count = 0
            valid = True
            for name, ids, expected in cases:
                for i in range(args.repeats + 1):
                    row = sample(proc, ids, expected)
                    valid &= row["parity"] == "EXACT"
                    if i:
                        total += row["seconds"]
                        count += row["generated"] - 1
                    print(json.dumps(dict(variant=variant, flags=FLAGS[variant], runner=runner_hash,
                                          edited=bool(args.edit), prompt=name, warmup=i == 0,
                                          repeat=i, **row)), flush=True)
            rate = f"{count / total:.2f} tok/s EXACT" if valid else "DIFF"
            print(f"{variant}: {rate}", file=sys.stderr, flush=True)
            return valid
        finally:
            proc.stdin.close()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            if proc.returncode:
                raise RuntimeError(f"worker exited with {proc.returncode}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--edit", type=Path, help="OpenUncensored projection file; omit for stock")
    parser.add_argument("--runner", type=Path, default=GLIMMER / "build/strata-serving/bin/glimmer-resident")
    parser.add_argument("--variants", nargs="+", choices=FLAGS, default=["default", "no-slab", "gqa4", "gqa2"])
    parser.add_argument("--prompts", nargs="+", choices=INPUTS, default=["prose", "python", "design", "edit"])
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--check-inputs", action="store_true", help="verify prompts and traces without CUDA")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("at least one measured repeat required")
    cases = list(fixtures(args))
    if args.check_inputs:
        print({name: len(ids) for name, ids, _ in cases})
        return 0
    with args.runner.open("rb") as f:
        runner_hash = hashlib.file_digest(f, "sha256").hexdigest()
    valid = True
    for variant in args.variants:
        valid &= benchmark(args, cases, variant, runner_hash)
    return 0 if valid else 1


if __name__ == "__main__":
    sys.exit(main())
