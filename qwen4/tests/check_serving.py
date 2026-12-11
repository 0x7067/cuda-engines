"""Exercise a private two-worker server. Run once per build with the same reference file."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
import json
from pathlib import Path
import time


def chat(port, prompt, stream, limit=128):
    conn = HTTPConnection("127.0.0.1", port, timeout=60)
    payload = {
        "messages": [{"role": "user", "content": [{"type": "text", "text": prompt}]}],
        "temperature": 0,
        "reasoning_effort": "off",
        "max_tokens": limit,
        "stream": stream,
        "stream_options": {"include_usage": True},
    }
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(payload),
                     {"Content-Type": "application/json"})
        response = conn.getresponse()
        assert response.status == 200, response.status
        if not stream:
            data = json.load(response)
            choice = data["choices"][0]
            return [choice["message"]["content"], choice["finish_reason"],
                    data["usage"]["completion_tokens"]]
        text = []
        reason = count = None
        for line in response:
            if not line.strip():
                continue
            assert line.startswith(b"data: "), line
            if line.strip() == b"data: [DONE]":
                assert count is not None and reason is not None
                return ["".join(text), reason, count]
            data = json.loads(line[6:])
            if data["choices"]:
                choice = data["choices"][0]
                text.append(choice["delta"].get("content", ""))
                reason = choice["finish_reason"] or reason
            else:
                count = data["usage"]["completion_tokens"]
        raise AssertionError("stream ended without DONE")
    finally:
        conn.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("port", type=int)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    prompts = [
        "Write Python to find the longest common prefix of a list of strings.",
        "Explain why the sky is blue in exactly three paragraphs.",
        "List the first 100 square numbers, separated by commas.",
        "Escreva um poema sobre São Paulo e a chuva.",
    ]
    chat(args.port, "Say hello.", False, 8)
    start = time.monotonic()
    results = [chat(args.port, prompt, False) for prompt in prompts]
    elapsed = time.monotonic() - start
    tokens = sum(r[2] for r in results)
    assert all(r[0] and 0 < r[2] <= 128 for r in results)
    print(f"Serial {tokens} tokens, {tokens/elapsed:.2f} tok/s including prefill")
    if args.record:
        with args.reference.open("x") as f:
            json.dump(results, f)
    else:
        expected = json.loads(args.reference.read_text())
        assert results == expected, [i for i, r in enumerate(results) if r != expected[i]]
    start = time.monotonic()
    with ThreadPoolExecutor(4) as workers:
        streams = list(workers.map(lambda p: chat(args.port, p, True), prompts))
    elapsed = time.monotonic() - start
    assert streams == results, [i for i, r in enumerate(streams) if r != results[i]]
    print(f"Concurrent SSE matched 4/4, {tokens/elapsed:.2f} tok/s including prefill")
    for limit in range(1, 9):
        assert chat(args.port, prompts[2], True, limit)[2] == limit
    print("Limits 1..8 passed")


if __name__ == "__main__":
    main()
