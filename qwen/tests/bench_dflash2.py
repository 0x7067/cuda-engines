import argparse
import json
import os
from pathlib import Path
import re
import statistics
import subprocess


def summarize(output, suffix, runs, labels):
    summary = {}
    for label in labels:
        measurements = {}
        for iteration in range(runs):
            log = output / f"{label}-{suffix}-{iteration + 1}.log"
            for line in log.read_text().splitlines():
                speed = re.search(r"decode=[^(]+\(([\d.]+) tok/s\)", line)
                if speed:
                    prefill = re.search(r"pp=\s*(\d+)", line)
                    key = f"pp{prefill.group(1)}" if prefill else "sampled"
                    measurements.setdefault(key, []).append(float(speed.group(1)))
        if not measurements or any(len(values) != runs for values in measurements.values()):
            raise RuntimeError(f"Incomplete decode measurements for {label}")
        summary[label] = {
            key: {"runs": len(values), "median_tok_s": statistics.median(values),
                  "min_tok_s": min(values), "max_tok_s": max(values)}
            for key, values in measurements.items()
        }
    rendered = json.dumps(summary, indent=2) + "\n"
    (output / f"{suffix}-summary.json").write_text(rendered)
    print(rendered, end="", flush=True)


parser = argparse.ArgumentParser()
parser.add_argument("--binary", default="qwen/build/qwen-cuda")
parser.add_argument("--baseline-binary")
parser.add_argument("--include-m1", action="store_true")
parser.add_argument("--qbin", required=True)
parser.add_argument("--dflash2", required=True)
parser.add_argument("--output", default="qwen/dflash2-evidence")
parser.add_argument("--runs", type=int, default=5)
parser.add_argument("--profile", action="store_true")
parser.add_argument("--bench", action="store_true")
parser.add_argument("--summarize-only", action="store_true")
parser.add_argument("--prompt", default="Write a complete Python CLI tool using only stdlib that parses nginx access logs, computes p50/p95/p99 latency per endpoint, and outputs a formatted ASCII table.")
args = parser.parse_args()
output = Path(args.output)
output.mkdir(parents=True, exist_ok=True)
suffix = "profile" if args.profile else "bench" if args.bench else "sampled"
labels = ["mtp5", "dflash"] + (["m1"] if args.include_m1 else [])
if args.baseline_binary:
    labels = [variant for label in labels for variant in ("before-" + label, label)]
if args.summarize_only:
    summarize(output, suffix, args.runs, labels)
    raise SystemExit(0)
(output / "benchmark-config.json").write_text(json.dumps(vars(args), indent=2) + "\n")
common = [args.binary, "--qbin", args.qbin, "--ctx", "262144", "--kv-cache", "wht4",
          "--temp", "0.6", "--top-p", "0.95", "--top-k", "20", "--max-tokens", "384", "--spec-suffix"]
common += ["--bench"] if args.bench else ["--prompt", args.prompt]
environment = dict(os.environ)
if args.profile:
    environment["QWEN_PROFILE"] = "1"
for iteration in range(args.runs):
    for label in labels:
        mode = label.removeprefix("before-")
        extra = {"mtp5": ["--mtp", "5"], "dflash": ["--dflash2", args.dflash2], "m1": ["--mtp", "0"]}[mode]
        command = common + extra
        if label.startswith("before-"):
            command[0] = args.baseline_binary
        if mode == "m1":
            command.remove("--spec-suffix")
        print(f"Run {iteration + 1}: {label}", flush=True)
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=environment)
        lines = []
        for line in process.stdout:
            print(line, end="", flush=True)
            lines.append(line)
        status = process.wait()
        (output / f"{label}-{suffix}-{iteration + 1}.log").write_text("".join(lines))
        if status != 0:
            raise RuntimeError(f"{label} exited {status}")

summarize(output, suffix, args.runs, labels)
