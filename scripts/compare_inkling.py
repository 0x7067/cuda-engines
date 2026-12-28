"""Run two Inkling test_greedy builds in both orders under scripts/with-gpu."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from proofs.baselines import continuations, timing

PACK = Path("/data/development/llama-serving/inkling-cuda")


def measure(binary, model, tokenizer):
    with TemporaryDirectory() as tmp:
        run = subprocess.run([binary, model, tokenizer, "--bench", "--continuations", tmp],
                             check=True, text=True, stdout=subprocess.PIPE)
        ids = (Path(tmp) / "runs.txt").read_text()
        histories = continuations.histories("inkling", ids)
        scores_path = Path(tmp) / "serial.decode"
        rows = sum(len(generated) for _, generated in histories)
        if scores_path.stat().st_size != rows * continuations.width("inkling") * 4:
            raise ValueError("Incomplete FP32 serial logit capture")
        with scores_path.open("rb") as scores:
            digest = hashlib.file_digest(scores, "sha256").hexdigest()
    # The first five cases are untimed controls, including explicit stops.
    lines = run.stdout.splitlines()
    if len(lines) != 20 or any(" EXACT " not in line for line in lines[:5]):
        raise ValueError("Incomplete Inkling control run")
    rates = {rate.label.split()[-1]: {"serial": rate.before, "dspark": rate.after}
             for rate in timing.inkling(lines[5:])}
    return histories, {"tok_s": rates, "serial_logits_sha256": digest, "observations": lines}


def compare(args):
    reference = None
    report = {"model": str(args.model), "tokenizer": str(args.tokenizer), "ctx": 4096,
              "temperature": 0, "runs": [], "speedups": []}
    for order in [("baseline", "candidate"), ("candidate", "baseline")]:
        pair = {}
        for role in order:
            binary = getattr(args, role).resolve()
            print(f"Running {role} {binary}", file=sys.stderr, flush=True)
            ids, run = measure(binary, args.model, args.tokenizer)
            if reference is None:
                reference = ids
                report["prompt_and_generated_ids"] = dict(zip(continuations.TRIALS["inkling"], ids))
            elif ids != reference:
                raise ValueError(f"{role} prompt or generated IDs differ from first baseline")
            pair[role] = run["tok_s"]["all"]
            report["runs"].append({"role": role, "binary": str(binary), **run})
        report["speedups"].append({mode: pair["candidate"][mode] / rate
                                   for mode, rate in pair["baseline"].items()})
    report["ids"] = "EXACT"
    report["serial_logits_exact"] = len({r["serial_logits_sha256"] for r in report["runs"]}) == 1
    report["faster_in_both_orders"] = {mode: all(s[mode] > 1 for s in report["speedups"])
                                       for mode in ("serial", "dspark")}
    report["passed"] = report["serial_logits_exact"] and all(report["faster_in_both_orders"].values())
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--model", type=Path, default=PACK / "inkling-2-mini-unbound-v3.ibin")
    parser.add_argument("--tokenizer", type=Path, default=PACK / "tokenizer.json")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = compare(args)
    if args.out:
        args.out.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps({k: v for k, v in result.items() if k not in ("runs", "prompt_and_generated_ids")}))
    else:
        print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["passed"] else 1)
