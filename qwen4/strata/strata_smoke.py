import ast
import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path

cases = {
    "count": (
        "Count from 1 to 200, separated by commas. Output only the numbers.",
        128,
    ),
    "math": ("What is 17 times 23? Answer with just the number.", 64),
    "code": (
        "Write a Python function merge_sorted(a, b) that merges two sorted integer "
        "lists without changing either input. Output only code, no Markdown.",
        512,
    ),
}
results = {}
for name, (prompt, limit) in cases.items():
    payload = {
        "model": "qwen4-35b-a3b-iq3xxs",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "reasoning_effort": "off",
        "max_tokens": limit,
        "stream": False,
    }
    req = urllib.request.Request(
        "http://127.0.0.1:9017/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    start = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=90) as r:  # noqa: S310 - fixed loopback endpoint
            data = json.load(r)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Local inference request failed: {exc}") from exc
    data["wall_seconds_measured"] = time.monotonic() - start
    content = data["choices"][0]["message"]["content"]
    if name == "count":
        nums = [int(s) for s in re.findall("[0-9]+", content)]
        # Length truncation may cut the last number in half.
        assert len(nums) > 20 and nums[:-1] == list(range(1, len(nums))), content
    elif name == "math":
        assert content.strip().strip(".") == "391", content
    else:
        code = content.strip()
        if code.startswith("```"):
            code = code.split(chr(10), 1)[1].rsplit("```", 1)[0]
        tree = ast.parse(code)  # syntax only: never execute generated code
        assert any(
            isinstance(n, ast.FunctionDef) and n.name == "merge_sorted"
            for n in tree.body
        ), content
    results[name] = data
    print(
        json.dumps(
            {
                "case": name,
                "valid": True,
                "timings": data.get("timings"),
                "usage": data.get("usage"),
                "content_preview": content[:500],
            }
        ),
        flush=True,
    )
Path(
    os.environ["BB_THREAD_STORAGE"], "strata-smoke-" + sys.argv[1] + ".json"
).write_text(json.dumps(results, indent=2))
