"""Record or recheck fixed-input before/after captures on an exclusive RTX 3090.

Build the two observer directories first with build_revision.sh. No actions
here unload models, pause services, modify weights or erase previous results.
"""

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
import time

from controls import HERE, prepare_trace, verify_inputs
from revisions import MODES, WIDTH, audit, timings
from panels import ENGINES, parse, predictions

PROJECT = HERE.parents[1]
SIDES = ("before", "after")
GPU_NAMES = ("NVIDIA GeForce RTX 3090", "GeForce RTX 3090")


def device():
    def query(fields):
        return subprocess.check_output(
            ["nvidia-smi", "--query-" + fields, "--format=csv,noheader,nounits"],
            text=True, timeout=10).strip().splitlines()
    info = query("gpu=name,driver_version,power.limit,memory.free,utilization.gpu")
    if len(info) != 1 or query("compute-apps=pid"):
        raise RuntimeError("Expected one unloaded GPU with no compute processes")
    gpu, driver, power, free, usage = (s.strip() for s in info[0].split(","))
    if gpu not in GPU_NAMES or int(free) < 23500 or int(usage):
        raise RuntimeError("Expected the idle RTX 3090 with at least 23500 MiB free")
    return {"name": gpu, "driver": driver, "watts": power}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def stamp(path):
    st = path.stat()
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def inputs(engine, pack, tokenizer, builds):
    """Record the exact artifacts, including the driver linked to each binary."""
    if (engine == "inkling") != bool(tokenizer):
        raise ValueError("Only Inkling requires a tokenizer file")
    if not pack.is_file():
        raise ValueError("Use one native pack for both builds")
    verify_inputs(HERE, manifest=HERE / "panels.sha256")
    files = {"pack": pack, "input_ids": HERE / "panels.sha256"}
    if tokenizer:
        files["tokenizer"] = tokenizer
    commits = {}
    for side, build in zip(SIDES, builds, strict=True):
        commit = (build / "commit").read_text().strip()
        if not re.fullmatch(r"[0-9a-f]{40}", commit) or (build / "modified.sha256").exists():
            raise ValueError("Expected unmodified build_revision.sh directories")
        commits[side] = commit
        files[side] = build / engine / "build/revision"
    if commits["before"] == commits["after"]:
        raise ValueError("Expected two distinct revisions")
    return files, commits


def outputs(engine):
    for side in SIDES:
        if engine == "qwen4":
            yield Path(side) / "run.txt"
            yield Path(side) / "tokens.i32"
            for mode in MODES:
                for ext in (".prefix", ".f32", ".panel"):
                    yield Path(side) / (mode + ext)
        else:
            for ext in (".txt", ".panel", ".prefix"):
                yield Path(engine) / (side + ext)


def capture(root, engine, side, files):
    if engine == "qwen4":
        out = root / side
        prepare_trace(out)
        log = out / "run.txt"
        args = [files[side], files["pack"], HERE / "panel.i32.txt", out, "--prefix"]
    else:
        out = root / engine
        out.mkdir(exist_ok=True)
        log = out / (side + ".txt")
        panel = "inkling.i32.txt" if engine == "inkling" else "panel.i32.txt"
        args = [files[side], files["pack"], files.get("tokenizer", "-"),
                HERE / panel, out / (side + ".panel"), "--prefix"]
    print(f"Running {engine} {side}", flush=True)
    with log.open("x") as stream:
        subprocess.run(args, check=True, stdout=stream)
    lines = log.read_text().splitlines()
    if engine == "qwen4":
        lines = [s for s in lines if s.startswith(("bf16 ", "wht4 "))]
        log.write_text("\n".join(lines) + "\n")
        timings(out)
    else:
        lines = [s for s in lines if s.startswith(("panel ", "repeat ", "captured "))]
        mode = "bf16"
        if engine == "inkling":
            mode = "fp8" if lines and lines[0].startswith("panel fp8 ") else "wht4-swa-bf16"
        parse(lines, engine, mode)
        log.write_text("\n".join(lines) + "\n")

def measurements(root, engine):
    return {str(path): digest(root / path) for path in outputs(engine)}


def check_stamps(files, before):
    if before != {key: stamp(path) for key, path in files.items()}:
        raise ValueError("Capture inputs changed")
    verify_inputs(HERE, manifest=HERE / "panels.sha256")


def fingerprint(files):
    """Hash once before reserving the GPU, then check identity at each boundary."""
    before = {key: stamp(path) for key, path in files.items()}
    pins = {key: digest(path) for key, path in files.items()}
    check_stamps(files, before)
    return before, pins


def record(root, engine, files, commits, reverse, *, prepared=None):
    if root.exists() or root.is_symlink():
        raise FileExistsError("Select a fresh results directory")
    # A complete two-sided Qwen4 result is just over one decimal GB.
    # Preserve headroom on the GPU host. A large shared HDD can have
    # ample available space even when less than ten percent is free.
    disk = shutil.disk_usage(root.parent)
    required = (2 * 2 * 256 * 248320 * 4 if engine == "qwen4"
                else 2 * 132 * ENGINES[engine][1] * 4)
    if disk.free - required < min(disk.total // 10, 80 * 1024**3):
        raise ValueError("Insufficient space for the captures and free space reserve")
    before, pins = prepared if prepared is not None else fingerprint(files)
    check_stamps(files, before)
    info = device()
    root.mkdir(mode=0o700)
    order = list(reversed(SIDES) if reverse else SIDES)
    for side in order:
        # The utilization sample can still contain the previous run.
        time.sleep(1.1)
        if device() != info:
            raise RuntimeError("GPU configuration changed")
        check_stamps(files, before)
        capture(root, engine, side, files)
    check_stamps(files, before)
    data = {"engine": engine, "commits": commits, "order": order, "gpu": info,
            "inputs": pins, "outputs": measurements(root, engine)}
    with (root / "capture.json").open("x") as out:
        json.dump(data, out, sort_keys=True, indent=2)
        out.write("\n")


def verify_capture(root, engine, commits, pins, reverse):
    info = json.loads((root / "capture.json").read_text())
    order = list(reversed(SIDES) if reverse else SIDES)
    if info["engine"] != engine or info["commits"] != commits or info["order"] != order:
        raise ValueError("Different engine, revisions or trial order")
    gpu = info.get("gpu")
    if (not isinstance(gpu, dict) or gpu.get("name") not in GPU_NAMES
            or not re.fullmatch(r"[0-9]+(?:\.[0-9]+)+", gpu.get("driver", ""))
            or not re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", gpu.get("watts", ""))
            or not 0 < float(gpu["watts"]) < 1000):
        raise ValueError("Missing or invalid GPU description")
    if info["inputs"] != pins:
        raise ValueError("Changed binary, pack, tokenizer or panel pins")
    if info["outputs"] != measurements(root, engine):
        raise ValueError("Changed captures")
    return info


def verify(root, engine, files, commits, *, reverse=False, pair=None):
    """Recheck identity offline. The numerical gate still runs on each order."""
    if pair is not None and (reverse or root.samefile(pair)):
        raise ValueError("Expected separate forward and reverse runs")
    stamps, pins = fingerprint(files)
    if pair is not None and pins["before"] == pins["after"]:
        raise ValueError("The two executables are identical. Use --verify for a control run. "
                         "A speedup claim requires distinct binaries.")
    current = verify_capture(root, engine, commits, pins, reverse)
    if pair is not None:
        other = verify_capture(pair, engine, commits, pins, True)
        if current["gpu"] != other["gpu"]:
            raise ValueError("Different GPU configurations")
        for path in outputs(engine):
            if path.suffix == ".txt":
                if current["outputs"][str(path)] == other["outputs"][str(path)]:
                    raise ValueError(f"Duplicate timing log across run orders: {path}")
                continue
            if current["outputs"][str(path)] != other["outputs"][str(path)]:
                raise ValueError(f"Unstable between orders: {path}")
        print("Forward and reverse runs reproduce all captured score bytes")
    check_stamps(files, stamps)
    print(f"Matching {engine} capture files and inputs for {commits['before']} to {commits['after']}")


def score_index(root, engine, mode):
    """Propose winners from the timed IDs, including each prefill prediction."""
    if engine == "qwen4":
        if mode not in MODES:
            raise ValueError("Unknown Qwen4 cache mode")
        # The Qwen4 timed log covers the trace. audit() also proposes the
        # panel winners and validates the fixed input for each build.
        files, runs = audit(root, SIDES)
        return files["revisions.tsv"] + "".join(
            f"{side}/{mode}.prefix\t{WIDTH}\t{runs[side][mode].predictions[-1]}\n" for side in SIDES)
    if mode not in (("bf16",) if engine == "qwen" else ("fp8", "wht4-swa-bf16")):
        raise ValueError("Unknown panel cache mode")
    width = ENGINES[engine][1]
    rows = []
    for side in SIDES:
        lines = (root / engine / f"{side}.txt").read_text().splitlines()
        trial = parse(lines, engine, mode)
        for ext, ids in (("panel", predictions(trial)), ("prefix", trial.predictions[::33])):
            rows.append("\t".join(map(str, (f"{engine}/{side}.{ext}", width, *ids))) + "\n")
    return "".join(rows)


def check_scores(orders, engine, mode):
    """Check full rows even when serial timings overlap across builds."""
    with TemporaryDirectory() as tmp:
        index = Path(tmp) / "scores.tsv"
        for root in orders:
            index.write_text(score_index(root, engine, mode))
            # Prefill requires the prefix files in addition to every decode row.
            subprocess.run(["bash", HERE / "check_rows.sh", root, index,
                            "--candidate", engine, mode, "prefill", "bytes"], check=True)
    print(f"Both orders passed {engine} {mode} score parity. No timing claim.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("engine", choices=(*ENGINES, "qwen4"))
    p.add_argument("pack", type=Path)
    p.add_argument("builds", type=Path, nargs=2, metavar="BUILD", help="Before and after build directories, in that order")
    p.add_argument("--tokenizer", type=Path)
    p.add_argument("--verify", action="store_true", help="Verify artifacts offline in the specified order")
    order = p.add_mutually_exclusive_group()
    order.add_argument("--reverse", action="store_true", help="Record or check a candidate-first run")
    order.add_argument("--verify-pair", type=Path, metavar="REVERSE",
                       help="Verify both orders offline, using the forward run as root")
    p.add_argument("--check-scores", metavar="MODE",
                   help="With --verify-pair, check exact score bytes independently of timing")
    args = p.parse_args()
    if args.check_scores is not None and args.verify_pair is None:
        p.error("--check-scores requires --verify-pair")
    files, commits = inputs(args.engine, args.pack, args.tokenizer, args.builds)
    if args.verify or args.verify_pair is not None:
        verify(args.root, args.engine, files, commits, reverse=args.reverse, pair=args.verify_pair)
        if args.check_scores is not None:
            check_scores((args.root, args.verify_pair), args.engine, args.check_scores)
    else:
        prepared = fingerprint(files)
        device()
        subprocess.run(["make", "check"], cwd=PROJECT, check=True)
        time.sleep(1.1)
        record(args.root, args.engine, files, commits, args.reverse, prepared=prepared)
        direction = "reverse" if args.reverse else "forward"
        print(f"Saved the {direction} run at {args.root}.")
        _, pins = prepared
        if pins["before"] == pins["after"]:
            option = "--verify --reverse" if args.reverse else "--verify"
            print(f"The executables are identical. Recheck this control with {option}.")
            return
        print(f"After recording both orders, run make check-pair ENGINE={args.engine} "
              "with CHANGE_DIR, REVERSE_DIR, PACK, BEFORE_BUILD and AFTER_BUILD"
              + (", plus TOKENIZER for Inkling." if args.tokenizer else "."))


if __name__ == "__main__":
    main()
