"""Ask a local Swift server to predict a Python expression. Never executes the expression."""

import argparse
import json
import sys
from http.client import HTTPConnection

STOCK = "swift-qwen4-35b-a3b"


def sample(port, prompt, seed, limit, model=STOCK):
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "seed": seed, "max_tokens": limit, "reasoning_effort": "xhigh",
    })
    conn = HTTPConnection("127.0.0.1", port, timeout=600)
    try:
        conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
        response = conn.getresponse()
        data = json.load(response)
        if response.status != 200:
            raise RuntimeError(data)
    finally:
        conn.close()
    choice = data["choices"][0]
    if choice["finish_reason"] != "stop":
        return ""
    return (choice["message"]["content"] or "").strip()


def trace_prompt(expression):
    return (
        "Trace this Python code exactly, using zero-based positions. "
        "Write down the result of each subexpression in your private reasoning. "
        "What does it print?\n\n```python\nprint(" + expression + ")\n```\n\n"
        "Return only the output, no explanation or formatting."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", type=int)
    parser.add_argument("expression")
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--model", default=STOCK, choices=[STOCK, STOCK + "-heretic"])
    args = parser.parse_args()
    result = sample(args.port, trace_prompt(args.expression), 42, args.max_tokens, args.model)
    if not result:
        sys.exit("No complete answer within the token limit.")
    print(result)
