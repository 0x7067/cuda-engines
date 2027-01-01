"""Check simultaneous greedy and sampled requests against a draft-free control."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
from threading import Barrier
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine import request


def check(port, prompts, control):
    reference = {row["task"]: row["digest"] for row in control if row.get("seed") == 0}
    if len(prompts) != 4 or reference.keys() != prompts.keys():
        raise ValueError("expected four matched controls")

    def generate(task, slot, sampled, start, delay):
        body = dict(prompt=prompts[task], id_slot=slot, temperature=int(sampled),
                    n_predict=128, seed=42 if sampled else 0, ignore_eos=True,
                    top_k=64, top_p=0.95, min_p=0, return_tokens=True, cache_prompt=True,
                    preserved_tokens=["<|start|>", "<|message|>", "<|eot|>", "<|eom|>"])
        start.wait(timeout=10)
        time.sleep(delay)
        data = request(port, "completion", body)
        timings = data["timings"]
        ids = data["tokens"]
        if data["id_slot"] != slot or data["truncated"] or len(ids) != 128:
            raise ValueError("incomplete or misrouted response")
        if sampled:
            if timings.get("draft_n_accepted", 0) <= 0:
                raise ValueError("no accepted drafts")
        else:
            digest = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
            if timings["cache_n"] or timings.get("draft_n", 0) or digest != reference[task]:
                raise ValueError(f"greedy mismatch on {task}: {digest}, {timings}")
        return timings

    with ThreadPoolExecutor(max_workers=2) as pool:
        names = list(prompts)
        for i, task in enumerate(names):
            barrier = Barrier(2)
            slot = i % 2
            greedy = pool.submit(generate, task, slot, False, barrier, 0.1 * slot)
            sampled = pool.submit(generate, names[(i+1) % 4], 1-slot, True, barrier, 0.1 * (1-slot))
            print(json.dumps(dict(task=task, greedy=greedy.result(), sampled=sampled.result())), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompts", type=Path)
    parser.add_argument("control", type=Path)
    parser.add_argument("--port", type=int, default=18986)
    args = parser.parse_args()
    check(args.port, json.loads(args.prompts.read_text()),
          list(map(json.loads, args.control.read_text().splitlines())))
