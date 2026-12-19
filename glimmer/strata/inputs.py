"""Export the seven window benchmark prompts for Strata using a local Glimmer server."""
import argparse
import json
from pathlib import Path
import sys

GLIMMER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GLIMMER))
import decode
import engine


# The GGUF template otherwise inserts the day of the replay via strftime_now.
CAPTURE_DATE = "2026-12-19"


def lengths(model):
    path = GLIMMER / "results" / f"window-{model}.jsonl"
    rows = [row for row in map(json.loads, path.read_text().splitlines()) if row["profile"] == "target"]
    counts = {row["prompt"]: row["timings"][0]["prompt_n"] for row in rows}
    if len(counts) != len(rows) or counts.keys() != engine.PROMPTS.keys() | decode.PROMPTS.keys():
        raise ValueError(f"Missing, duplicate or unknown target prompt in {path}")
    return counts


def export(directory, port):
    counts = lengths("stock")
    if counts != lengths("open"):
        raise ValueError("Stock and OpenUncensored prompt lengths differ")
    prompts = {}
    for name, count in counts.items():
        prompt = engine.PROMPTS.get(name)
        if prompt is None:
            prompt = engine.request(port, "apply-template", {
                "messages": [{"role": "user", "content": decode.PROMPTS[name]}],
                "chat_template_kwargs": {"current_date": CAPTURE_DATE},
                "reasoning_effort": "xhigh",
            })["prompt"]
            if f"Current date: {CAPTURE_DATE}." not in prompt:
                raise ValueError(f"{name}: missing capture date in rendered prompt")
            if "Reasoning strength: 512." not in prompt:
                raise ValueError(f"{name}: different reasoning strength in rendered prompt")
        # /completion enables both flags, unlike /tokenize's add_special default.
        ids = engine.request(port, "tokenize", {
            "content": prompt, "add_special": True, "parse_special": True,
        })["tokens"]
        if not isinstance(ids, list) or not all(type(i) is int and 0 <= i < 202048 for i in ids):
            raise ValueError(f"{name}: invalid Glimmer token IDs")
        if len(ids) != count:
            raise ValueError(f"{name}: expected {count} prompt tokens, got {len(ids)}")
        prompts[name] = ids

    directory.mkdir(parents=True, exist_ok=True)
    for name, ids in prompts.items():
        (directory / f"{name}.json").write_text(json.dumps(ids, separators=(",", ":")) + "\n")
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--port", type=int, default=18986)
    args = parser.parse_args()
    print(json.dumps(export(args.directory, args.port)))
