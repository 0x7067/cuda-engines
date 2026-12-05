"""Validate visible counting (not hidden reasoning) and report decode throughput."""

import json
import re
import statistics
import time
import urllib.request
from pathlib import Path

results = []
for i in range(3):
    body = {
        "model": "qwen4-35b-a3b-iq3xxs",
        "messages": [
            {
                "role": "user",
                "content": (
                    "Count from 1 to 10000, separated by commas. "
                    "Output only the numbers."
                ),
            }
        ],
        "temperature": 0,
        "reasoning_effort": "off",
        "max_tokens": 800,
    }
    request = urllib.request.Request(
        "http://127.0.0.1:9017/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    start = time.monotonic()
    try:
        with urllib.request.urlopen(request, timeout=90) as response:  # noqa: S310 - fixed loopback endpoint
            data = json.load(response)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Local inference request failed: {exc}") from exc
    elapsed = time.monotonic() - start
    nums = [
        int(x) for x in re.findall("[0-9]+", data["choices"][0]["message"]["content"])
    ]
    assert len(nums) > 100 and nums[:-1] == list(range(1, len(nums))), nums
    assert data["usage"]["completion_tokens_details"]["reasoning_tokens"] == 0
    row = {
        "run": i,
        "validated_numbers": len(nums) - 1,
        "usage": data["usage"],
        "timings": data["timings"],
        "wall_seconds": elapsed,
        "response": data,
    }
    results.append(row)
    print(json.dumps({k: v for k, v in row.items() if k != "response"}), flush=True)
Path(__file__).with_name("peak-visible-results.json").write_text(
    json.dumps(results, indent=2)
)
print(
    "Median visible-count decode tok/s:",
    statistics.median(r["timings"]["predicted_per_second"] for r in results),
)
