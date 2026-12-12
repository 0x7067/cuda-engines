"""Run on a private --serve --mtp 0 --reuse-prefix server. Evicts cached prompts."""

import json
import sys
import time
from http.client import HTTPConnection


def chat(messages, limit, **sampling):
    body = json.dumps(
        {
            "messages": messages,
            "reasoning_effort": "off",
            "temperature": 0,
            "max_tokens": limit,
            **sampling,
        }
    ).encode()
    conn = HTTPConnection("127.0.0.1", int(sys.argv[1]), timeout=60)
    start = time.monotonic()
    try:
        conn.request(
            "POST", "/v1/chat/completions", body, {"Content-Type": "application/json"}
        )
        response = conn.getresponse()
        data = json.load(response)
    finally:
        conn.close()
    return (data["choices"][0]["message"], data["usage"], time.monotonic() - start)


def user(text):
    return {"role": "user", "content": text}


def cold_replay(messages, limit):
    # Fill the host LRU with distinct full chunks before measuring cold replay.
    slots = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    for i in range(slots + 1):
        chat([user(f"Eviction {i} " + " distinct" * 512)], 1)
    cold, usage, elapsed = chat(messages, limit)
    assert usage["prompt_tokens_details"]["cached_tokens"] == 0, usage
    return cold, usage, elapsed


history = [user("The orchard grows pears. " * 96 + "Name the fruit in one word.")]
answer, _, _ = chat(history, 8)
history += [answer, user("What color could it be? Answer in one word.")]
warm, usage, warm_s = chat(history, 1)
cached = usage["prompt_tokens_details"]["cached_tokens"]
assert cached == 512, usage
# Only complete 512-token chunks may be restored.
cold, cold_usage, cold_s = cold_replay(history, 1)
assert cold_usage["prompt_tokens_details"]["cached_tokens"] == 0, cold_usage
assert cold == warm, (cold, warm)
assert cold_usage["prompt_tokens"] == usage["prompt_tokens"]
print(
    f"Reused {cached}/{usage['prompt_tokens']} tokens; one-token request: "
    f"{warm_s:.3f}s warm, {cold_s:.3f}s cold. Identical response."
)

# Test a longer generation after a cache hit, then replay it from a fresh state.
extended = history + [cold, user("Explain how you decided on that color.")]
# The preceding cold request created the checkpoint used by this turn.
warm, usage, _ = chat(extended, 32)
cold, cold_usage, _ = cold_replay(extended, 32)
assert usage["prompt_tokens_details"]["cached_tokens"] == cached, usage
assert cold_usage["prompt_tokens_details"]["cached_tokens"] == 0, cold_usage
assert warm == cold, (warm, cold)
print("Follow-up generation also matches cold replay.")

# A separate prefix lets the cold request populate the longer checkpoint
# directly. On a repeated run an existing hit still requires eviction.
longer = [user("Another orchard grows apples. " * 224 + "Name the fruit.")]
cold, usage, _ = chat(longer, 8)
if usage["prompt_tokens_details"]["cached_tokens"]:
    cold, usage, _ = cold_replay(longer, 8)
hit, usage, _ = chat(longer, 8)
assert usage["prompt_tokens_details"]["cached_tokens"] == usage["prompt_tokens"], usage
assert hit == cold, (hit, cold)
print("Exact retry matches cold replay.")

# Short prompts have no host checkpoint. Vary sampling after greedy decode,
# then invalidate the resident entry and reproduce the sampled run cold.
short = [user("Invent ten playful names for a pet owl.")]
greedy, _, _ = chat(short, 32)
params = {"temperature": 0.9, "top_k": 32, "seed": 42, "repetition_penalty": 1.1}
hit, usage, _ = chat(short, 32, **params)
assert usage["prompt_tokens_details"]["cached_tokens"] == usage["prompt_tokens"], usage
chat([user("Different prompt.")], 1)
chat([user("Another distinct prompt.")], 1)
cold, usage, _ = chat(short, 32, **params)
assert usage["prompt_tokens_details"]["cached_tokens"] == 0, usage
assert hit == cold and hit != greedy, (hit, cold, greedy)
again, usage, _ = chat(short, 32)
assert again == greedy and usage["prompt_tokens_details"]["cached_tokens"] == usage["prompt_tokens"]
print("Seeded sampling and greedy retries match cold replay.")
