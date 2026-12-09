import argparse
from pathlib import Path
import subprocess

parser = argparse.ArgumentParser()
parser.add_argument("--binary", default="qwen/build/qwen-cuda")
parser.add_argument("--qbin", required=True)
parser.add_argument("--dflash2", required=True)
parser.add_argument("--output", default="qwen/dflash2-evidence")
parser.add_argument("--prompt", default="Write a complete Python CLI tool using only stdlib that parses nginx access logs, computes p50/p95/p99 latency per endpoint, and outputs a formatted ASCII table.")
args = parser.parse_args()
output = Path(args.output)
output.mkdir(parents=True, exist_ok=True)
common = [args.binary, "--qbin", args.qbin, "--ctx", "262144", "--kv-cache", "wht4",
          "--temp", "0", "--max-tokens", "128", "--prompt", args.prompt]
for label, extra in [("baseline", ["--mtp", "0"]), ("dflash", ["--dflash2", args.dflash2])]:
    command = common + extra + ["--tokens-out", str(output / (label + ".tokens"))]
    print("Running", label, flush=True)
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    lines = []
    for line in process.stdout:
        print(line, end="", flush=True)
        lines.append(line)
    if process.wait() != 0:
        raise RuntimeError(label + " failed")
    (output / (label + ".log")).write_text("".join(lines))
baseline = (output / "baseline.tokens").read_text().splitlines()
draft = (output / "dflash.tokens").read_text().splitlines()
if len(baseline) != 128 or baseline != draft:
    mismatch = next((index for index, pair in enumerate(zip(baseline, draft)) if pair[0] != pair[1]), min(len(baseline), len(draft)))
    raise AssertionError(f"Greedy parity failed at token {mismatch}: lengths {len(baseline)}, {len(draft)}")
print("Greedy parity: 128/128 token IDs EXACT", flush=True)
