"""Compare Amuse profiles on a dedicated llama-server using its decode timings."""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from urllib.request import Request, urlopen

PROMPTS = [
    ("code", "Write a clean, self-contained Python 3.12 asyncio rate-limited HTTP fetcher with exponential backoff, per-host semaphores, and unit tests using unittest.mock. Be thorough."),
    ("edit", "Refactor this Python function to avoid O(n^2) string concatenation and handle malformed UTF-8 gracefully:\n```python\ndef merge_logs(chunks):\n    out = ''\n    for c in chunks:\n        out += c.decode('utf-8') + '\\n'\n    return out\n```\nShow the refactored code and explain each change briefly."),
    ("json", "Return a JSON object describing 8 Linux kernel tuning parameters for high-throughput TCP servers. Each entry should have keys: sysctl, default_value, recommended_value, unit, and explanation."),
    ("prose", "Write a short, vivid technical essay (about 350 words) explaining why memory bandwidth rather than FLOPs limits autoregressive LLM decoding on consumer GPUs."),
]

LONG_PROMPT = (
    "You are reading a server telemetry log. Find the single line containing 'ERR_CODE_9941' and return the exact host and timestamp.\n\n"
    + ("2026-12-23T07:00:00Z host=node-014 status=OK latency_ms=12.4 queue=0 mem_mb=18432\n" * 180)
    + "2026-12-23T07:14:22Z host=node-777 status=ERR_CODE_9941 latency_ms=991.2 queue=19 mem_mb=23901\n"
    + ("2026-12-23T07:20:00Z host=node-019 status=OK latency_ms=11.8 queue=0 mem_mb=18400\n" * 180)
    + "\nAnswer concisely with just the host and timestamp."
)


def generate(url, prompt, seed, count):
    def post(endpoint, **kwargs):
        req = Request(url + endpoint, data=json.dumps(kwargs).encode(),
                      headers={"Content-Type": "application/json"})
        with urlopen(req, timeout=180) as response:
            return json.load(response)

    rendered = post("/apply-template", messages=[dict(role="user", content=prompt)])
    result = post("/completion", prompt=rendered["prompt"], n_predict=count,
                  seed=seed, temperature=1 if seed else 0, top_p=0.95, top_k=64,
                  min_p=0, cache_prompt=False, ignore_eos=True, return_tokens=True)
    timing = result["timings"]
    ids = result.get("tokens")
    if not isinstance(ids, list) or any(type(i) is not int or i < 0 for i in ids):
        raise ValueError("invalid token IDs")
    predicted = timing.get("predicted_n")
    if len(ids) != count or type(predicted) is not int or predicted != count:
        raise ValueError(f"expected {count} tokens, got {len(ids)} IDs and predicted_n={predicted!r}")
    if bool(timing.get("draft_n")) != bool(seed):
        raise ValueError("expected DFlash for sampled requests only")
    return timing, hashlib.sha256(json.dumps(ids).encode()).hexdigest()


def token_count(seed, task):
    if task == "long":
        return 128
    return 384 if seed else 64


def read_reference(path, seeds, include_long, check_sampled):
    checked_seeds = seeds if check_sampled else (0,)
    requested = {(seed, task) for seed in checked_seeds for task, _ in PROMPTS}
    if check_sampled and include_long:
        requested.add((42, "long"))
    reference = {}
    for line_no, line in enumerate(path.read_text().splitlines(), 1):
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_no}: {exc}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{line_no}: expected a JSON object")
        if "seed" not in row and "task" not in row:  # summary
            continue
        seed, task = row.get("seed"), row.get("task")
        if type(seed) is not int or not isinstance(task, str):
            raise ValueError(f"{path}:{line_no}: invalid seed or task")
        key = seed, task
        if key not in requested:
            continue
        case = f"{path}:{line_no}: seed {seed} task {task}"
        if key in reference:
            raise ValueError(f"{case}: duplicate reference")
        digest = row.get("digest")
        if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError(f"{case}: invalid token digest")
        if check_sampled:
            timings = row.get("timings")
            n = timings.get("predicted_n") if isinstance(timings, dict) else None
            count = token_count(seed, task)
            if type(n) is not int or n != count:
                raise ValueError(f"{case}: expected predicted_n={count}, got {n!r}")
        reference[key] = digest
    missing = requested - reference.keys()
    if missing:
        cases = ", ".join(f"seed {s} task {t}" for s, t in sorted(missing))
        raise ValueError(f"{path}: missing reference for {cases}")
    return reference


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:18999")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--long", action="store_true")
    parser.add_argument("--reference", type=Path,
                        help="compare greedy IDs with a previous JSONL report")
    parser.add_argument("--check-sampled", action="store_true",
                        help="with --reference, compare token ID digests and lengths for all requested cases, including --long")
    args = parser.parse_args(argv)
    if args.check_sampled and not args.reference:
        parser.error("--check-sampled requires --reference")
    if args.check_sampled and len(set(args.seeds)) != len(args.seeds):
        parser.error("--check-sampled requires unique seeds")
    reference = {}
    if args.reference:
        if not args.check_sampled and 0 not in args.seeds:
            parser.error("--reference requires seed 0")
        try:
            reference = read_reference(args.reference, args.seeds, args.long, args.check_sampled)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))

    def measure(seed, task, prompt):
        try:
            timing, digest = generate(args.url, prompt, seed, token_count(seed, task))
        except ValueError as exc:
            parser.error(f"seed {seed} task {task}: {exc}")
        expected = reference.get((seed, task))
        if expected is not None and expected != digest:
            parser.error(f"seed {seed} task {task}: token ID mismatch, expected {expected}, got {digest}")
        print(json.dumps(dict(seed=seed, task=task, digest=digest, timings=timing)), flush=True)
        return timing

    sampled_ms = sampled_steps = 0
    generate(args.url, "Reply OK.", 42, 32)
    for index, seed in enumerate(args.seeds, 1):
        elapsed = steps = 0
        for name, prompt in PROMPTS:
            timing = measure(seed, name, prompt)
            elapsed += timing["predicted_ms"]
            steps += timing["predicted_n"] - 1
        print(f"[{index}/{len(args.seeds)}] seed {seed}: {1000 * steps / elapsed:.1f} tok/s",
              file=sys.stderr, flush=True)
        if seed:
            # The first token comes from the prompt batch.
            sampled_steps += steps
            sampled_ms += elapsed
        elif args.reference:
            print(json.dumps(dict(greedy="EXACT")))
    if sampled_steps:
        print(json.dumps(dict(sampled_tps=1000 * sampled_steps / sampled_ms)))
    if args.long:
        measure(42, "long", LONG_PROMPT)
    if args.check_sampled:
        print(json.dumps(dict(output_ids="EXACT", cases=len(reference))))


if __name__ == "__main__":
    main()
