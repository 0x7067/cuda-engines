"""Time the Muse coding prompts on one idle llama.cpp server using native token IDs."""
import argparse
import hashlib
import json

from vllm.bench import PROMPTS, get


def run(task, seed, size):
    rendered = json.loads(get("apply-template", dict(
        messages=[dict(role="user", content=PROMPTS[task])],
        reasoning_effort="high" if task == "reason" else "low")))
    result = json.loads(get("completion", dict(
        prompt=rendered["prompt"], id_slot=0, n_predict=size, return_tokens=True,
        cache_prompt=False, seed=seed, temperature=1 if seed else 0, top_p=0.95,
        top_k=64, min_p=0, ignore_eos=True)))
    ids, timing = result["tokens"], result["timings"]
    if len(ids) != size or timing["predicted_n"] != size:
        raise ValueError("unexpected generation length")
    return dict(task=task, seed=seed, digest=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                timings=timing)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", action="store_true", help="target only, greedy controls")
    args = parser.parse_args()
    card, = json.loads(get("v1/models"))["data"]
    if card["meta"]["n_ctx"] != 393216:
        raise ValueError("wrong context")
    run("python", 17, 64)
    for seed in ([0] if args.control else [0, 42, 43]):
        for task in PROMPTS:
            row = run(task, seed, 128 if not seed else 768 if task == "reason" else 512)
            if bool(row["timings"].get("draft_n")) != bool(seed):
                raise ValueError("unexpected draft activity")
            print(json.dumps(dict(model=card["id"], **row)), flush=True)
