"""Run on a private --serve --mtp 0 --reuse-prefix server. Evicts cached prompts."""

import json
import sys
import time
from http.client import HTTPConnection


def chat(messages, limit):
    body = json.dumps(
        {
            "messages": messages,
            "reasoning_effort": "off",
            "temperature": 0,
            "max_tokens": limit,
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
    answer, usage, elapsed = chat(messages, limit)
    restored = usage["prompt_tokens_details"]["cached_tokens"]
    if restored == 0:
        return answer, usage, elapsed
    # The host LRU can legally supply an earlier turn even when the live
    # prefix cannot be rewound. Evict it before measuring a cold replay.
    slots = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    for i in range(slots + 1):
        chat([user(f"Eviction {i} " + " distinct" * 72)], 1)
    cold, usage, elapsed = chat(messages, limit)
    assert usage["prompt_tokens_details"]["cached_tokens"] == 0, usage
    assert cold == answer, (cold, answer)
    print(f"Snapshot replay ({restored} cached tokens) matches verified cold replay.")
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
chat(history, 1)  # ensure the shared checkpoint exists after eviction
warm, usage, _ = chat(extended, 32)
cold, cold_usage, _ = cold_replay(extended, 32)
assert usage["prompt_tokens_details"]["cached_tokens"] == cached, usage
assert cold_usage["prompt_tokens_details"]["cached_tokens"] == 0, cold_usage
assert warm == cold, (warm, cold)
print("Follow-up generation also matches cold replay.")

longer = extended + [warm, user("Another orchard grows apples. " * 96 + "Name the fruit.")]
chat(longer, 1)
hit, usage, _ = chat(longer, 8)
assert usage["prompt_tokens_details"]["cached_tokens"] > cached, usage
cold, _, _ = cold_replay(longer, 8)
assert hit == cold
print("Longer checkpoint matches cold replay.")
