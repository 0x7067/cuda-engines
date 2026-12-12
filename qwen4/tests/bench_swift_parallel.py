"""Compare two simultaneous Swift SSE streams with their solo greedy replies."""

import argparse
import json
import os
import statistics
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from threading import Barrier, Event
from time import perf_counter
from typing import NamedTuple

WINDOW = 262144
CHUNK = 512


class Reply(NamedTuple):
    text: str
    start: float
    first: float
    last: float
    end: float
    prompt: int
    cached: int

    @property
    def decode(self):
        return 256 / (self.end - self.first)


def stream(args, prompt, gate=None, started=None, limit=257, expected=None):
    request = {
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "presence_penalty": 0,
        "reasoning_effort": "off",
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": limit,
    }
    headers = {"Content-Type": "application/json"}
    if args.llama_swap:
        request["model"] = "swift-qwen4-35b-a3b"
        headers["Authorization"] = "Bearer " + os.environ["LLAMA_API_TOKEN"]
    body = json.dumps(request)
    conn = HTTPConnection("127.0.0.1", args.port, timeout=1800 if args.padding else 180)
    if gate:
        gate.wait(timeout=10)
    start = perf_counter()
    times, pieces = [], []
    usage = None
    try:
        conn.request("POST", "/v1/chat/completions", body, headers)
        response = conn.getresponse()
        assert response.status == 200, response.status
        if started:
            started.set()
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
    assert usage and usage["completion_tokens"] == (expected or limit) and times, usage
    if limit == 257 and expected is None:
        assert len(times) > 1
    return Reply(
        "".join(pieces),
        start,
        times[0],
        times[-1],
        end,
        usage["prompt_tokens"],
        usage["prompt_tokens_details"]["cached_tokens"],
    )


def trial_prompts(padding):
    prompts = [
        f"List every integer from {n} to {n + 600} separated by commas. Start with {n}."
        for n in (1, 701)
    ]
    if padding:
        prompts = [
            f"Trial {padding}-{i}. Ignore this padding.\n"
            + " padding" * padding
            + "\n"
            + p
            for i, p in enumerate(prompts)
        ]
    return prompts


def check_window_edges(args, prompts, sizes):
    # Reuse the expensive cold prefills. Each extra " padding" costs one
    # token, so the final chunk can leave exactly 1..8 slots for generation.
    for room in range(8, 0, -1):
        for prompt, size in zip(prompts, sizes):
            pad = WINDOW - size - room
            assert 0 < pad < CHUNK
            edge = prompt.replace("\nList", " padding" * pad + "\nList", 1)
            first = stream(args, edge, limit=16, expected=room)
            assert first.prompt == WINDOW - room and first.cached == WINDOW - CHUNK
            retry = stream(args, edge, limit=16, expected=room)
            assert retry.cached == first.prompt and retry.text == first.text
        print(
            f"Free slots before generation on each worker = {room}, both retries matched",
            flush=True,
        )

    # Shorten the primary's prompt below its resident boundary. Only the
    # capped host snapshot can answer this prefix hit. The deployed 2 GiB
    # budget fits 228864 tokens with K8V5, GDN and the DFlash 2 ring.
    label = prompts[0].split("\n", 1)[0]
    shorter = label + "\n" + " padding" * 235520 + "\nReply with just OK."
    hit = stream(args, shorter, limit=1)
    print(
        f"Host restore reused {hit.cached}/{hit.prompt} tokens in {hit.end - hit.start:.3f}s",
        flush=True,
    )
    assert hit.cached == 228864, hit


def run(args):
    prompts = trial_prompts(args.padding)
    if args.padding:
        # On an idle server the first long miss owns the host LRU. Start B
        # as soon as A has its HTTP headers, before A finishes prefill.
        with ThreadPoolExecutor(2) as pool:
            started = Event()
            a = pool.submit(stream, args, prompts[0], started=started)
            if not started.wait(timeout=30):
                raise RuntimeError("No headers from the primary worker")
            b = pool.submit(stream, args, prompts[1])
            print(
                f"Submitted both cold prompts with {args.padding} padding tokens each",
                flush=True,
            )
            cold = [a.result(), b.result()]
        assert cold[1].start < cold[0].first, "No overlap during cold prefill"
        for s in cold:
            print(
                f"Cold {s.prompt} tokens, first content in {s.first - s.start:.3f}s",
                flush=True,
            )
            assert s.prompt >= args.padding and s.cached == 0, s
    solo = [stream(args, p) for p in prompts]
    if args.padding:
        assert all(a.text == b.text for a, b in zip(cold, solo)), "Cold/replay drift"
        assert all(s.cached == s.prompt for s in solo), "Missing resident prompt"
    assert solo[0].text != solo[1].text
    print("Solo decode tok/s", [round(s.decode, 1) for s in solo], flush=True)
    rates = []
    with ThreadPoolExecutor(2) as pool:
        for _ in range(3):
            gate = Barrier(2)
            jobs = [pool.submit(stream, args, p, gate) for p in prompts]
            pair = [job.result() for job in jobs]
            assert all(s.cached == s.prompt for s in pair), "Missing resident prompt"
            assert all(a.text == b.text for a, b in zip(pair, solo)), (
                "Concurrent output drift"
            )
            overlap = min(s.last for s in pair) - max(s.first for s in pair)
            assert overlap > 0, "Streams serialized"
            total = 514 / (max(s.end for s in pair) - min(s.start for s in pair))
            rates.append([*(s.decode for s in pair), total])
            print(
                f"Overlap {overlap:.3f}s, decode A/B, aggregate incl. TTFT",
                *(round(v, 1) for v in rates[-1]),
                flush=True,
            )
    print("Median tok/s", *(round(statistics.median(v), 1) for v in zip(*rates)))
    if args.padding >= CHUNK:
        for i, prompt in enumerate(prompts):
            follow = stream(args, prompt + " Use one space after each comma.", limit=1)
            print(
                f"Extension {i} reused {follow.cached}/{follow.prompt} tokens in {follow.end - follow.start:.3f}s",
                flush=True,
            )
            if not args.baseline:
                assert follow.cached == (solo[i].prompt - 1) // CHUNK * CHUNK
    if args.padding == WINDOW - CHUNK and not args.baseline:
        check_window_edges(args, prompts, [s.prompt for s in solo])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("port", type=int)
    parser.add_argument(
        "--llama-swap",
        action="store_true",
        help="Use the local authenticated Swift route",
    )
    parser.add_argument(
        "--padding",
        type=int,
        default=0,
        help="Padding per cold prompt. Use 261632 to test the 256K limits and 2 GiB host cache.",
    )
    parser.add_argument(
        "--baseline",
        action="store_true",
        help="Allow missing follow-up cache hits on old builds",
    )
    run(parser.parse_args())
