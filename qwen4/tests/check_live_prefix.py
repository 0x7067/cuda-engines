"""Run against an idle --serve --mtp 0 --reuse-prefix instance on localhost."""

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


history = [user("The orchard grows pears. " * 96 + "Name the fruit in one word.")]
answer, _, _ = chat(history, 8)
history += [answer, user("What color could it be? Answer in one word.")]
warm, usage, warm_s = chat(history, 1)
cached = usage["prompt_tokens_details"]["cached_tokens"]
assert cached > 400, usage
# Repeating a long but partially matching history must miss: no rewinding GDN.
cold, cold_usage, cold_s = chat(history, 1)
assert cold_usage["prompt_tokens_details"]["cached_tokens"] == 0, cold_usage
assert cold == warm, (cold, warm)
assert cold_usage["prompt_tokens"] == usage["prompt_tokens"]
print(
    f"Reused {cached}/{usage['prompt_tokens']} tokens; one-token request: "
    f"{warm_s:.3f}s warm, {cold_s:.3f}s cold. Identical response."
)

# Test a longer generation after a cache hit, then replay it from a fresh state.
extended = history + [cold, user("Explain how you decided on that color.")]
warm, usage, _ = chat(extended, 32)
cold, cold_usage, _ = chat(extended, 32)
assert usage["prompt_tokens_details"]["cached_tokens"] > cached, usage
assert cold_usage["prompt_tokens_details"]["cached_tokens"] == 0, cold_usage
assert warm == cold, (warm, cold)
print("Follow-up generation also matches cold replay.")
