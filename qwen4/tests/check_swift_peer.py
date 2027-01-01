"""Compare a fresh dual Swift server with the two separate SM86 controls."""

import argparse
import hashlib
import json
import threading
from concurrent.futures import ThreadPoolExecutor

from bench_swift import chat
from check_swift_vision import solid_png

STOCK = "swift-qwen4-35b-a3b"
HERETIC = STOCK + "-heretic"
PROMPT = "Implement a bounded, thread-safe LRU cache in Python and explain the invariants."
# Two identical runs per profile with only the corresponding overlay loaded.
CONTROL = {
    STOCK: "a5ad78ef34fc193e17f18335e53c59db32039845ecdbe41b4cc66780dc2d0d29",
    HERETIC: "1f40e1b5e803627ab50d8caf6eac2a851e95a898a08c3264d7891cc294e93cef",
}


def run(port, workers):
    def probe(model, prompt=PROMPT, greedy=False):
        # Thinking off uses a default presence penalty of 1.5. Keep the
        # standalone controls, then explicitly exercise the greedy verifier.
        options = dict(presence_penalty=0, repetition_penalty=1) if greedy else {}
        choice, usage, _ = chat(port, prompt, 64, model=model, temperature=0,
                                enable_thinking=False, reasoning_effort="none", **options)
        message = choice["message"]
        pieces = [message.get(k) or "" for k in ("reasoning_content", "content")]
        digest = hashlib.sha256(json.dumps(pieces).encode()).hexdigest()
        assert usage["completion_tokens"] == 64
        if prompt == PROMPT and not greedy:
            assert digest == CONTROL[model], (model, digest)
        return digest, usage["prompt_tokens_details"]["cached_tokens"]

    solo = {m: probe(m, greedy=True)[0] for m in CONTROL}

    def concurrent(models, greedy=False):
        barrier = threading.Barrier(len(models))

        def start(model):
            barrier.wait(10)
            digest, _ = probe(model, greedy=greedy)
            if greedy:
                assert digest == solo[model], (model, digest)

        with ThreadPoolExecutor(max_workers=len(models)) as pool:
            list(pool.map(start, models))

    for models in ([STOCK, HERETIC] * workers, [STOCK] * workers, [HERETIC] * workers):
        concurrent(models)
        concurrent(models, greedy=True)
    prefix = "Ignore the padding." + " padding" * 2250 + "\n" + PROMPT
    cold = {}
    for model in (STOCK, HERETIC, HERETIC, STOCK):
        digest, cached = probe(model, prefix)
        if model in cold:
            assert cached >= 2048 and cold[model] == digest
        else:
            assert cached == 0
            cold[model] = digest

    def color(model, rgb, size):
        content = [
            dict(type="image_url", image_url=dict(url=solid_png(rgb, size))),
            dict(type="text", text="What color fills the picture? Reply with one word."),
        ]
        choice, _, _ = chat(port, content, 32, model=model, temperature=0, enable_thinking=False)
        return choice["message"]["content"].lower().strip(".*! \n")

    with ThreadPoolExecutor(max_workers=2) as pool:
        for a, b in [(STOCK, HERETIC), (HERETIC, STOCK)]:
            red = pool.submit(color, a, (255, 0, 0), 256)
            blue = pool.submit(color, b, (0, 0, 255), 1024)
            assert (red.result(), blue.result()) == ("red", "blue")
    concurrent([HERETIC, STOCK] * workers)
    print("PASS dual Swift routing, standalone output digests, prefix isolation and concurrent images")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--workers-per-profile", type=int, choices=range(1, 5), default=3)
    args = parser.parse_args()
    run(args.port, args.workers_per_profile)
