"""Exercise the full advertised context with a synthetic prompt on an isolated worker."""
import argparse
import json
import time
import urllib.request

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("model")
parser.add_argument("--limit", type=int)
args = parser.parse_args()
url = "http://127.0.0.1:5902/v1/"
with urllib.request.urlopen(url + "models", timeout=10) as response:
    card, = json.load(response)["data"]
limit = args.limit or card["max_model_len"]
if card["id"] != args.model or not 1 < limit <= card["max_model_len"]:
    raise ValueError("wrong model or context")
print(f"Testing {limit} tokens on {args.model}", flush=True)
payload = dict(model=args.model, prompt=[28] * (limit - 1), temperature=0, max_tokens=1)
req = urllib.request.Request(url + "completions", json.dumps(payload).encode(),
                             {"Content-Type": "application/json"})
start = time.monotonic()
with urllib.request.urlopen(req, timeout=3600) as response:
    result = json.load(response)
usage = result["usage"]
if (usage["prompt_tokens"], usage["completion_tokens"]) != (limit - 1, 1):
    raise ValueError(usage)
print(json.dumps(dict(usage=usage, seconds=time.monotonic() - start)))
