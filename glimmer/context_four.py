"""Four pinned Glimmer sessions. Stage unique ledgers, then ask all four questions together."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import json
import os
from pathlib import Path
import random
import re
import sys
import tempfile
from threading import Barrier
import time
import urllib.request

import edit
import engine

SLOTS, CONTEXT = 4, 1048576
FULL, TAIL = 260000, 64
NAMES = ("LARCH", "TOPAZ", "CEDAR")


def options(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    size = p.add_mutually_exclusive_group()
    size.add_argument("--full", dest="prompt_tokens", action="store_const", const=FULL,
                      help="260,000 prompt tokens per session")
    size.add_argument("--prompt-tokens", type=int, help="input tokens per session (default 4096)")
    p.add_argument("--tokens", type=int, default=512, help="output allowance per session")
    p.add_argument("--seed", type=int, default=492109)
    p.add_argument("--port", type=int, default=18986)
    p.add_argument("--timeout", type=int, default=14400, help="HTTP read timeout in seconds")
    p.add_argument("--uncensored", action="store_true")
    p.add_argument("--four", choices=["legacy", "tensor"], help="use a four-session engine.py serving profile")
    p.add_argument("--slots", type=int, choices=[4, 8], default=4, help="configured slots, always four active")
    p.add_argument("--binary", type=Path, help="use an existing llama-server, e.g. the deployed binary")
    p.add_argument("--compare-serial", action="store_true",
                   help="save all four cold KV prefixes, then replay each question on a target-only server")
    p.add_argument("--reference-binary", type=Path, help="alternate legacy target for --compare-serial")
    p.set_defaults(prompt_tokens=4096, ctx=CONTEXT, kv="q4_0")
    args = p.parse_args(argv)
    if args.prompt_tokens < 512 or args.tokens < 1 or args.timeout < 1:
        p.error("need at least 512 input tokens, one output token and a positive timeout")
    if SLOTS * (args.prompt_tokens + args.tokens) >= CONTEXT:
        p.error("four prompts and output allowances must fit inside the shared context")
    if args.four and args.slots != SLOTS:
        p.error("--four requires four slots")
    if args.reference_binary and (not args.compare_serial or args.four == "tensor"):
        p.error("a separate binary is only valid for legacy serial replay")
    args.profile = "context-four-" + ("open" if args.uncensored else "stock")
    # Idle slot offload would defeat the residency check. Special tokens separate
    # Glimmer's user-facing answer from any internal analysis.
    args.decode_flags = ["--no-cache-idle-slots", "--cache-ram", "0", "--no-context-shift", "--special"]
    return args


def ledger(args, slot, codes):
    def tokenize(text, first=False):
        return engine.request(args.port, "tokenize", dict(content=text, add_special=first,
                                                         parse_special=True))["tokens"]

    marker = "__LEDGER_ROWS__"
    records = [f"\nSPECIAL RECORD: The verification code for {k} is {v}.\n"
               for k, v in zip(NAMES, codes, strict=True)]
    text = (f"Ledger {slot}. Remember the exact verification codes in the three special records.\n"
            + marker.join(records)
            + "Return the verification codes for LARCH, TOPAZ and CEDAR in that order. "
            "Write only the three codes separated by spaces.")
    prompt = engine.request(args.port, "apply-template", dict(
        messages=[dict(role="user", content=text)], reasoning_effort="low"))["prompt"]
    first, middle, last = prompt.split(marker)
    head, center, tail = tokenize(first, True), tokenize(middle), tokenize(last)
    fill = args.prompt_tokens - len(head) - len(center) - len(tail)
    if fill < 2:
        raise ValueError("template exceeds the prompt budget")
    # Submit token IDs to preserve the exact count, including the chat template.
    # Filler is ASCII so cutting a row at a token boundary cannot split UTF-8.
    rng = random.Random(f"{args.seed}:{slot}")
    rows = []
    while len(rows) < fill:
        count = max(1, (fill - len(rows) + 7) // 8)
        block = "".join(f"{i:06d},{rng.randrange(10**6):06d},{rng.randrange(10**6):06d}\n"
                        for i in range(count))
        ids = tokenize(block)
        if not ids:
            raise ValueError("empty ledger tokenization")
        rows.extend(ids)
    return head + rows[:fill//2] + center + rows[fill//2:fill] + tail


def final_codes(text):
    # The pinned Muse Glimmer parser accepts an optional " to=user" recipient.
    # Only score the final answer. A code repeated in analysis cannot count.
    tail = text.rsplit("<|start|>assistant", 1)[-1]
    header, marker, answer = tail.partition("<|message|>")
    if not marker or header.strip() not in ("", "to=user"):
        return []
    answer = answer.split("<|eot|>")[0].split("<|eom|>")[0]
    return re.findall(r"\b[0-9a-fA-F]{10}\b", answer)


def stream(req, timeout, output=None):
    chunks = []
    first = None
    with urllib.request.urlopen(req, timeout=timeout) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            if "error" in event:
                raise RuntimeError(event["error"])
            if "prompt_progress" in event:
                continue
            if event.get("content") or event.get("tokens"):
                if first is None:
                    first = time.monotonic()
                chunks.append(event.get("content", ""))
                if output is not None:
                    output.extend(event.get("tokens", []))
            if event.get("stop") and first is not None:
                return first, time.monotonic(), "".join(chunks), event
    raise RuntimeError("incomplete completion stream")


def phase(args, ledgers, *, preload, serial=False):
    barrier = Barrier(1 if serial else SLOTS)

    def complete(slot):
        ids = ledgers[slot][:-TAIL] if preload else ledgers[slot]
        limit = 1 if preload else args.tokens
        body = dict(prompt=ids, id_slot=slot, n_predict=limit, temperature=0, stream=True,
                    cache_prompt=not preload, seed=42, return_tokens=True,
                    response_fields=["id_slot", "stop", "stop_type", "tokens_evaluated", "truncated", "timings"])
        req = urllib.request.Request(f"http://127.0.0.1:{args.port}/completion", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        barrier.wait(timeout=60)
        start = time.monotonic()
        generated = []
        first, end, text, event = stream(req, args.timeout, generated)
        timings = event["timings"]
        cached = 0 if preload else len(ids) - TAIL
        if (event["id_slot"] != slot or event["truncated"] or event["tokens_evaluated"] != len(ids)
                or timings["cache_n"] != cached or timings["prompt_n"] != len(ids) - cached
                or not 1 <= timings["predicted_n"] <= limit):
            raise RuntimeError(f"slot {slot} unexpected prompt, cache or generation counts: {timings}")
        if args.compare_serial and (len(generated) != timings["predicted_n"] or
                                    not all(type(t) is int and t >= 0 for t in generated)):
            raise RuntimeError(f"slot {slot} missing generated IDs")
        return dict(slot=slot, start=start, first=first, end=end, ttft_s=first-start, ids=generated,
                    timings=timings, stop=event["stop_type"], codes=[] if preload else final_codes(text))

    with ThreadPoolExecutor(max_workers=barrier.parties) as pool:
        runs = list(pool.map(complete, range(SLOTS)))
    begin = min(r["start"] for r in runs)
    finish = max(r["end"] for r in runs)
    overlap = max(0.0, min(r["end"] for r in runs) - max(r["first"] for r in runs))
    for run in runs:
        for field in ("start", "first", "end"):
            run[field] -= begin
    return dict(seconds=finish-begin, decode_overlap_s=overlap, runs=runs)


def transfer(args, action):
    field = "n_saved" if action == "save" else "n_restored"
    for slot in range(SLOTS):
        result = engine.request(args.port, f"slots/{slot}?action={action}", {"filename": f"ledger-{slot}.bin"})
        if result["id_slot"] != slot or result[field] != args.prompt_tokens - TAIL:
            raise RuntimeError(f"unexpected {action} response for slot {slot}")


def run(args):
    # Snapshots are temporary, private, and kept on the model volume.
    storage = (tempfile.TemporaryDirectory(dir=engine.CACHE, prefix="ledger-")
               if args.compare_serial else nullcontext())
    with storage as directory:
        if directory:
            args.decode_flags += ["--slot-save-path", directory]
        return evaluate(args)


def evaluate(args):
    engine.clear_experiments()
    draft = engine.configure_four(args.four) if args.four else 0
    if args.uncensored:
        path = edit.CACHE / f"edit-{edit.PACKED[:12]}.f32"
        edit.verify(path.read_bytes(), edit.PACKED)
        os.environ["GLIMMER_EDIT"] = str(path)
    rng = random.Random(args.seed)
    values = rng.sample(range(16**10), SLOTS * len(NAMES))
    expected = [[f"{n:010x}" for n in values[i:i + len(NAMES)]] for i in range(0, len(values), len(NAMES))]
    with engine.server(args, draft):
        ledgers = [ledger(args, i, codes) for i, codes in enumerate(expected)]
        if any(len(ids) != args.prompt_tokens for ids in ledgers):
            raise RuntimeError("unexpected prompt length")
        print(f"{args.profile}: staging {SLOTS} × {args.prompt_tokens - TAIL} tokens", file=sys.stderr, flush=True)
        start = time.monotonic()
        staged = phase(args, ledgers, preload=True)
        print(f"staged in {staged['seconds']:.2f}s", file=sys.stderr, flush=True)
        if args.compare_serial:
            transfer(args, "save")
        print("starting questions", file=sys.stderr, flush=True)
        answers = phase(args, ledgers, preload=False)
        elapsed = time.monotonic() - start
    runs = answers["runs"]
    hits = [r["codes"] == codes for r, codes in zip(runs, expected, strict=True)]
    passed = all(hits) and answers["decode_overlap_s"] > 0
    reference = None
    if args.compare_serial:
        print("checking isolated target-only answers from saved prefixes", file=sys.stderr, flush=True)
        engine.clear_experiments()
        if args.uncensored:
            os.environ["GLIMMER_EDIT"] = str(path)
        if args.four == "tensor":
            os.environ.update(engine.four_flags("tall", draft=0, budget=0, uniform=True))
        control = argparse.Namespace(**vars(args), server_binary=args.reference_binary or engine.BINARY)
        control.profile += "-reference"
        with engine.server(control, 0):
            transfer(control, "restore")
            reference = phase(control, ledgers, preload=False, serial=True)
        reference["binary_sha256"] = args.reference_sha256
        reference["matches"] = [r["ids"] == ref["ids"] and r["stop"] == ref["stop"]
                                for r, ref in zip(runs, reference["runs"], strict=True)]
        passed &= all(reference["matches"])
    print(json.dumps(dict(profile=args.profile, backend=args.four or "default", draft=draft,
                          binary_sha256=getattr(args, "sha256", None),
                          seed=args.seed, ctx=args.ctx, kv=args.kv,
                          slots=args.slots, clients=SLOTS, prompt_tokens=args.prompt_tokens, output_budget=args.tokens,
                          expected=expected, exact=hits, passed=passed, total_s=elapsed,
                          query_wall_tps=sum(r["timings"]["predicted_n"] for r in runs)/answers["seconds"],
                          staged=staged, answers=answers, reference=reference)), flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    args = options()
    if args.binary:
        engine.BINARY = args.binary.resolve(strict=True)
    args.sha256 = engine.fingerprint(engine.BINARY, args.uncensored)
    args.reference_sha256 = (engine.fingerprint(args.reference_binary, args.uncensored)
                             if args.reference_binary else args.sha256)
    raise SystemExit(run(args))
