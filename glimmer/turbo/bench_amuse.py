"""Compare Amuse profiles on a dedicated llama-server using its decode timings."""
import argparse
import hashlib
import json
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
    ids = result["tokens"]
    if len(ids) != count or timing["predicted_n"] != count:
        raise ValueError("incomplete generation")
    if bool(timing.get("draft_n")) != bool(seed):
        raise ValueError("expected DFlash for sampled requests only")
    return timing, hashlib.sha256(json.dumps(ids).encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:18999")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--long", action="store_true")
    parser.add_argument("--reference", type=Path,
                        help="compare greedy IDs with a previous JSONL report")
    args = parser.parse_args()
    reference = {}
    if args.reference:
        if 0 not in args.seeds:
            parser.error("--reference requires seed 0")
        for line in args.reference.read_text().splitlines():
            row = json.loads(line)
            if row.get("seed") == 0:
                reference[row["task"]] = row["digest"]
    sampled_ms = sampled_steps = 0
    generate(args.url, "Reply OK.", 42, 32)
    for index, seed in enumerate(args.seeds, 1):
        count = 384 if seed else 64
        elapsed = 0
        for name, prompt in PROMPTS:
            timing, digest = generate(args.url, prompt, seed, count)
            elapsed += timing["predicted_ms"]
            if not seed and args.reference and reference.get(name) != digest:
                raise ValueError(f"greedy token mismatch or missing reference for {name}")
            print(json.dumps(dict(seed=seed, task=name, digest=digest, timings=timing)), flush=True)
        steps = (count - 1) * len(PROMPTS)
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
        timing, digest = generate(args.url, LONG_PROMPT, 42, 128)
        print(json.dumps(dict(seed=42, task="long", digest=digest, timings=timing)))


if __name__ == "__main__":
    main()
