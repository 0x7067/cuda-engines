"""Single-client Muse coding sweep. Run on an otherwise idle loopback worker."""
import argparse
import hashlib
import json
import time
import urllib.request

URL = "http://127.0.0.1:5902/"
PROMPTS = {
    "python": """Write a Python 3.12 asyncio single-flight TTL cache with max size eviction.
Concurrent misses must share one loader, caller cancellation must not cancel it,
and exceptions must never be cached. Include type hints and four pytest cases.
Return only the complete module.""",
    "rust": """Implement a Rust streaming CSV record decoder without external crates.
Support quoted fields with embedded newlines, escaped quotes, UTF-8 split
across chunks and CRLF. Provide a feed and finish API and table-driven tests.
Return the complete source.""",
    "edit": """Review and fix this React TypeScript component. Search results arrive out
of order and updates after unmount cause problems. Preserve the prop contract.
Return a unified diff including React Testing Library regression tests.
export function Search({query}: {query: string}) {
 const [rows, setRows] = useState<string[]>([]);
 useEffect(() => { fetch('/search?q='+query).then(r=>r.json()).then(setRows) }, [query]);
 return <ul>{rows.map(r=><li>{r}</li>)}</ul>
}""",
    "reason": """Diagnose this bug in a database-backed job queue. Two workers select the
same pending job, both send email, and one crashes before recording success.
Explain which guarantees can actually be made. Design a PostgreSQL migration
and a retry protocol, walk through failure interleavings and give test cases.""",
}


def get(path, body=None):
    data = json.dumps(body).encode() if body else None
    req = urllib.request.Request(URL + path, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=240) as res:
        return res.read()


def metrics():
    result = {}
    for line in get("metrics").decode().splitlines():
        if line.startswith("vllm:") and "{" in line:
            result[line.split("{")[0][5:]] = float(line.split("} ")[1].split()[0])
    return result


def run(model, draft, task, seed, size, adaptive):
    body = dict(model=model, messages=[dict(role="user", content=PROMPTS[task])],
                reasoning_effort="high" if task == "reason" else "low",
                temperature=0 if seed == 0 else 1, top_p=0.95, top_k=64,
                seed=seed, max_tokens=size, return_token_ids=True)
    before = metrics()
    start = time.monotonic()
    data = json.loads(get("v1/chat/completions", body))
    wall = time.monotonic() - start
    ids = data["choices"][0]["token_ids"]
    n = data["usage"]["completion_tokens"]
    if len(ids) != n or n < 2:
        raise RuntimeError((len(ids), n))
    for _ in range(50):
        after = metrics()
        def delta(key):
            return after.get(key, 0) - before.get(key, 0)
        if delta("generation_tokens_total") == n:
            break
        time.sleep(0.02)
    else:
        raise RuntimeError("missing or concurrent generation")
    duration = delta("request_decode_time_seconds_sum")
    proposals = int(delta("spec_decode_num_drafts_total"))
    drafted = int(delta("spec_decode_num_draft_tokens_total"))
    accepted = int(delta("spec_decode_num_accepted_tokens_total"))
    if (draft and not proposals) or (not adaptive and drafted != proposals * draft):
        raise RuntimeError((draft, proposals, drafted))
    return dict(model=model, draft=draft, task=task, seed=seed, tokens=n,
                prompt=data["usage"]["prompt_tokens"], wall_s=round(wall, 5),
                decode_s=round(duration, 5), tps=round((n-1)/duration, 2),
                drafts=proposals, accepted=accepted, verified=int(delta("spec_decode_num_verified_tokens_total")),
                adaptive=adaptive,
                digest=hashlib.sha256(json.dumps(ids).encode()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("draft", type=int)
    parser.add_argument("--adaptive", action="store_true")
    parser.add_argument("--context", type=int, default=262144)
    args = parser.parse_args()
    card, = json.loads(get("v1/models"))["data"]
    if card["max_model_len"] != args.context:
        raise RuntimeError("wrong context")
    model = card["id"]
    run(model, args.draft, "python", 17, 64, args.adaptive)
    for seed in (0, 42, 43):
        for task in PROMPTS:
            size = 128 if not seed else 768 if task == "reason" else 512
            print(json.dumps(run(model, args.draft, task, seed, size, args.adaptive)), flush=True)
