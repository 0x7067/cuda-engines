"""Seeded Swift accuracy checks and paired short-answer comparisons."""

import argparse
import random
import statistics
import time
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from swift_trace import sample, trace_prompt

from bench_swift import chat


def cases(seed):
    rng = random.Random(seed)
    for _ in range(12):
        x, y = rng.sample(range(101, 999), 2)
        yield "math", f"What is {x} * {y}?", str(x * y)
    for _ in range(12):
        values = rng.sample(range(1, 50), 10)
        expr = f"sum(x for x in {values}[1::2] if x % 3)"
        yield "python", expr, str(
            sum(x for x in values[1::2] if x % 3)
        )
    # Similar keys and randomized values make the answer depend on context.
    for size in (128, 512):
        records = rng.sample(range(100000, 999999), size)
        table = "".join(f"item {i:04} = {v}\n" for i, v in enumerate(records))
        for _ in range(6):
            ids = rng.sample(range(size), 5)
            keys = ", ".join(f"{i:04}" for i in ids)
            yield f"lookup{size}", (
                f"{table}\nList values for items {keys} in that order, separated by commas."
            ), ",".join(str(records[i]) for i in ids)


def run(port, paired, seed):
    opts = dict(temperature=0, presence_penalty=0, reasoning_effort="off")
    scores = {}
    single = total = 0.0
    for group, question, expected in cases(seed):
        plain = f"What does this Python expression evaluate to? {question}" if group == "python" else question
        prompt = plain + " Return only the result, no explanation or formatting."
        if paired:
            if group != "python":
                continue
            start = time.monotonic()
            answer = sample(port, prompt, 42, 2048)
            middle = time.monotonic()
            result = sample(port, trace_prompt(question), 42, 2048)
            single += middle - start
            total += time.monotonic() - middle
            scores.setdefault("plain", []).append(answer == expected)
            scores.setdefault("trace", []).append(result == expected)
            print(expected, answer, result, flush=True)
        else:
            choice, _, _ = chat(port, prompt, 64, **opts)
            answer = (choice["message"]["content"] or "").strip()
            correct = choice["finish_reason"] == "stop" and answer.replace(", ", ",") == expected
            scores.setdefault(group, []).append(correct)
    for group, results in scores.items():
        print(f"{group} {sum(results)}/{len(results)}", flush=True)
    if paired:
        print(f"plain {single:.2f}s trace {total:.2f}s")
        return

    prompt = "Count from 1 to 200, separated by commas."
    chat(port, prompt, 1, **opts)
    times = []
    for _ in range(3):
        _, usage, elapsed = chat(port, prompt, 129, **opts)
        assert usage["completion_tokens"] == 129
        assert usage["prompt_tokens_details"]["cached_tokens"] == usage["prompt_tokens"]
        times.append(elapsed)
    print(f"cached decode {128/statistics.median(times):.1f} tok/s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", type=int)
    parser.add_argument("--paired", action="store_true",
                        help="Compare plain and trace prompts on Python expressions")
    parser.add_argument("--case-seed", type=int, default=143)
    args = parser.parse_args()
    run(args.port, args.paired, args.case_seed)
