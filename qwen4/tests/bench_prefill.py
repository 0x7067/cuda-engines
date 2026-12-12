"""Measure cold and repeated prompts on an idle two-worker --reuse-prefix server."""

import argparse
from http.client import HTTPConnection
import json
from pathlib import Path
from statistics import median
from time import perf_counter


def request(port, text, count):
    body = json.dumps({
        "messages": [{"role": "user", "content": text}],
        "temperature": 0, "reasoning_effort": "off", "max_tokens": count,
    })
    conn = HTTPConnection("127.0.0.1", port, timeout=120)
    start = perf_counter()
    try:
        conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
        response = conn.getresponse()
        assert response.status == 200, response.status
        data = json.load(response)
        elapsed = perf_counter() - start
    finally:
        conn.close()
    usage = data["usage"]
    return (elapsed, usage["prompt_tokens"], usage["prompt_tokens_details"]["cached_tokens"],
            data["choices"][0]["message"]["content"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("port", type=int)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    request(args.port, "Warm up.", 4)
    outputs = []
    for length in (128, 512, 1024, 2048, 4096):
        cold, warm = [], []
        for trial in range(3):
            prompt = (f"Document {length} trial {trial}. The answer is {trial + 5}. "
                      + " apple" * length + " What is the answer? Reply with its digit.")
            first, tokens, cached, answer = request(args.port, prompt, 1)
            assert cached == 0, cached
            repeat, _, reused, again = request(args.port, prompt, 1)
            assert answer == again and answer, (answer, again)
            cold.append(first)
            warm.append(repeat)
            outputs.append(answer)
        print(f"{tokens} tokens, {reused} reused, median one-token latency "
              f"{median(cold)*1000:.1f} ms cold, {median(warm)*1000:.1f} ms warm")
    if args.record:
        with args.reference.open("x") as f:
            json.dump(outputs, f)
    else:
        assert outputs == json.loads(args.reference.read_text()), outputs
        print("All prefill responses match control")


if __name__ == "__main__":
    main()
