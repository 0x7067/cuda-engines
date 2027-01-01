"""Measure Swift on a private server with prefix reuse and xhigh defaults."""

import argparse
import hashlib
import json
import statistics
import time
from http.client import HTTPConnection


def chat(port, prompt, limit, **options):
    body = json.dumps(
        {
            "messages": [{"role": "user", "content": prompt}],
            "seed": 42,
            "max_tokens": limit,
            **options,
        }
    )
    conn = HTTPConnection("127.0.0.1", port, timeout=600)
    start = time.perf_counter()
    try:
        conn.request(
            "POST", "/v1/chat/completions", body, {"Content-Type": "application/json"}
        )
        response = conn.getresponse()
        data = json.load(response)
        elapsed = time.perf_counter() - start
    finally:
        conn.close()
    assert response.status == 200, data
    assert data["model"] == options.get("model", "ukisai/Swift-Qwen4-35B-A3B")
    choice = data["choices"][0]
    usage = data["usage"]
    return choice, usage, elapsed


def run(port, lengths):
    question = "What is 17 * 23? Answer with just the number."
    answer, usage, seconds = chat(port, question, 1024)
    assert (
        answer["finish_reason"] == "stop" and "391" in answer["message"]["content"]
    ), answer
    repeat, hit, _ = chat(port, question, 1024, reasoning_effort="xhigh")
    assert (
        answer == repeat
        and hit["prompt_tokens_details"]["cached_tokens"] == usage["prompt_tokens"]
    )
    print(
        f"xhigh arithmetic: 391, {usage['completion_tokens']} tokens in {seconds:.3f}s, seeded replay matched"
    )
    greedy = {"temperature": 0, "presence_penalty": 0, "reasoning_effort": "off"}
    chat(port, "Count from 1 to 10.", 8, **greedy)
    for length in lengths:
        prompt = (
            f"Trial {length}. Ignore the padding below.\n"
            + " padding" * length
            + "\nList the integers from 1 to 200, separated by commas. Start with 1."
        )
        _, usage, cold = chat(port, prompt, 1, **greedy)
        size = usage["prompt_tokens"]
        assert usage["prompt_tokens_details"]["cached_tokens"] == 0, usage
        times = []
        for i in range(3):
            choice, usage, seconds = chat(port, prompt, 129, **greedy)
            assert usage["prompt_tokens_details"]["cached_tokens"] == size, usage
            assert usage["completion_tokens"] == 129, usage
            if i == 0:
                reference = choice
            elif choice != reference:
                raise RuntimeError(f"greedy replay drift at {size} tokens")
            times.append(seconds)
        digest = hashlib.sha256(reference["message"]["content"].encode()).hexdigest()[
            :12
        ]
        print(
            f"prompt={size} cold={cold:.3f}s replay={128 / statistics.median(times):.1f} tok/s "
            f"text_sha256={digest}",
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", type=int)
    parser.add_argument("lengths", nargs="*", type=int, default=[128, 4096, 16384])
    args = parser.parse_args()
    run(args.port, args.lengths)
