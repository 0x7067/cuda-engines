"""Compare two simultaneous Swift SSE streams with their solo greedy replies."""

import argparse
import json
import statistics
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from threading import Barrier
from time import perf_counter


def stream(port, prompt, gate=None):
    body = json.dumps(
        {
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "presence_penalty": 0,
            "reasoning_effort": "off",
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_tokens": 257,
        }
    )
    conn = HTTPConnection("127.0.0.1", port, timeout=120)
    if gate:
        gate.wait(timeout=10)
    start = perf_counter()
    times, pieces = [], []
    usage = None
    try:
        conn.request(
            "POST", "/v1/chat/completions", body, {"Content-Type": "application/json"}
        )
        response = conn.getresponse()
        assert response.status == 200, response.status
        for line in response:
            if line.strip() == b"data: [DONE]":
                break
            if not line.startswith(b"data: "):
                continue
            chunk = json.loads(line[6:])
            if "usage" in chunk:
                usage = chunk["usage"]
            for choice in chunk["choices"]:
                content = choice["delta"].get("content")
                if content:
                    times.append(perf_counter())
                    pieces.append(content)
        else:
            raise RuntimeError("Incomplete stream")
        end = perf_counter()
    finally:
        conn.close()
    assert usage and usage["completion_tokens"] == 257 and len(times) > 1, usage
    return "".join(pieces), start, times[0], times[-1], end


def run(port):
    prompts = [
        f"List every integer from {n} to {n + 600} separated by commas. Start with {n}."
        for n in (1, 701)
    ]
    solo = [stream(port, p) for p in prompts]
    assert solo[0][0] != solo[1][0]
    print(
        "Solo decode tok/s", [round(256 / (s[4] - s[2]), 1) for s in solo], flush=True
    )
    rates = []
    with ThreadPoolExecutor(2) as pool:
        for _ in range(3):
            gate = Barrier(2)
            jobs = [pool.submit(stream, port, p, gate) for p in prompts]
            pair = [job.result() for job in jobs]
            assert all(a[0] == b[0] for a, b in zip(pair, solo)), (
                "Concurrent output drift"
            )
            overlap = min(s[3] for s in pair) - max(s[2] for s in pair)
            assert overlap > 0, "Streams serialized"
            total = 514 / (max(s[4] for s in pair) - min(s[1] for s in pair))
            rates.append([*(256 / (s[4] - s[2]) for s in pair), total])
            print(
                f"Overlap {overlap:.3f}s, decode A/B, aggregate incl. TTFT",
                *(round(v, 1) for v in rates[-1]),
                flush=True,
            )
    print("Median tok/s", *(round(statistics.median(v), 1) for v in zip(*rates)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("port", type=int)
    run(parser.parse_args().port)
