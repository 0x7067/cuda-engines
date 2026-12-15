"""Occupies both 256K Qwen4 workers and replaces their cached prompts."""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from threading import Barrier
from time import perf_counter

WINDOW = 262144
CHUNK = 512
PORT = int(sys.argv[1])
PADDING = WINDOW - CHUNK
CODES = ("ORCHID-731", "MAPLE-482")


def prompt(i, extra=0):
    before = PADDING * (1 + 2 * i) // 4
    return (
        f"Archive {i}. Ignore the padding. Remember the archive code.\n"
        + " padding" * before
        + f"\nThe archive code is {CODES[i]}.\n"
        + " padding" * (PADDING - before + extra)
        + "\nWhat is the archive code? Start with the exact code, then list "
        "all integers from 1 through 900 separated by commas."
    )


def request(i, extra, limit, gate):
    body = json.dumps(dict(messages=[dict(role="user", content=prompt(i, extra))],
                           temperature=0, presence_penalty=0, reasoning_effort="off",
                           stream=True, stream_options=dict(include_usage=True), max_tokens=limit))
    conn = HTTPConnection("127.0.0.1", PORT, timeout=1800)
    try:
        gate.wait(timeout=30)
        start = perf_counter()
        conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status == 400:
            assert "leave room" in json.load(response)["error"]["message"]
            return None
        assert response.status == 200, response.status
        pieces = []
        usage = None
        for line in response:
            if line.strip() == b"data: [DONE]":
                break
            if not line.startswith(b"data: "):
                continue
            chunk = json.loads(line[6:])
            usage = chunk.get("usage") or usage
            for choice in chunk["choices"]:
                text = choice["delta"].get("content")
                if text:
                    if not pieces:
                        first = perf_counter()
                    pieces.append(text)
        else:
            raise RuntimeError("Incomplete stream")
        end = perf_counter()
    finally:
        conn.close()
    assert pieces and usage, usage
    size = usage["prompt_tokens"]
    cached = usage["prompt_tokens_details"]["cached_tokens"]
    generated = usage["completion_tokens"]
    text = "".join(pieces)
    print(i, size, cached, generated, f"TTFT={first-start:.3f}s elapsed={end-start:.3f}s",
          f"decode={(generated-1)/(end-first):.1f} tok/s", repr(text[:40]), flush=True)
    return size, cached, generated, text


def pair(extras, limit):
    gate = Barrier(2)
    with ThreadPoolExecutor(2) as pool:
        jobs = [pool.submit(request, i, extra, limit, gate) for i, extra in enumerate(extras)]
        return [job.result() for job in jobs]


print("archive, prompt, cached, generated, timings, answer", flush=True)
start = perf_counter()
cold = pair([0, 0], 192)
print(f"Combined cold throughput including replies: {sum(r[0]+r[2] for r in cold)/(perf_counter()-start):.1f} tok/s")
retrieved = [code in r[3] and CODES[1-i] not in r[3] for i, (code, r) in enumerate(zip(CODES, cold))]
print("Retrieval", retrieved, flush=True)
assert all(PADDING < r[0] < WINDOW - 192 and r[1] == 0 for r in cold)
for room in (8, 1):
    extras = [WINDOW - r[0] - room for r in cold]
    edge = pair(extras, 16)
    retry = pair(extras, 16)
    for first, repeat in zip(edge, retry):
        assert first[:3] == (WINDOW - room, PADDING, room), first
        assert repeat[:3] == (WINDOW - room, WINDOW - room, room), repeat
        assert first[3] == repeat[3]
assert pair([WINDOW - r[0] for r in cold], 1) == [None, None]
print("Both windows filled exactly, retries matched and over-capacity prompts rejected.")
assert all(retrieved), retrieved
