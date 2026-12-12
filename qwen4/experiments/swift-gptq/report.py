"""Compare full-vocabulary logit files produced by sweep_swift."""

import argparse
from pathlib import Path

import numpy as np
from compare import metrics


def read(root, name, panel=False):
    count = 128 if panel else 127
    path = root / (name + (".panel" if panel else ".f32"))
    if path.stat().st_size != count * 248320 * 4:
        raise ValueError(f"Invalid logit file {path}")
    return np.memmap(path, dtype="<f4", mode="r", shape=(count, 248320))


def report(root):
    ids = np.fromfile(root / "tokens.i32", dtype="<i4")
    if len(ids) != 128 or ids[49] != 248068:
        raise ValueError("Expected the fixed xhigh trace")
    ref = read(root, "bf16")[49:]
    kv = read(root, "kv-bf16")[49:]
    panel = read(root, "kv-bf16", True)
    print("All KL values in nats. Counts are full-vocabulary greedy matches.")
    print("Variant,assistant KL vs BF16,matches/78,PPL,KL vs W4 BF16 KV,matches/78")
    modes = ["kv-bf16", "kv-int8", "kv-wht4", "kv-k8v4", "kv-k8v5"]
    for name in modes + [
        "shared8",
        "gdn8",
        "qsa8",
        "dense8",
        "dense8-int8",
        "dense8-k8v4",
        "dense8-k8v5",
    ]:
        data = read(root, name)[49:]
        score = metrics(ref, data, ids[50:])
        line = f"{name},{score['kl']:.6f},{round(score['top1'] * 78)},{score['perplexity']:.4f}"
        if name in modes:
            isolated = metrics(kv, data, ids[50:])
            line += f",{isolated['kl']:.6f},{round(isolated['top1'] * 78)}"
        print(line)
    print(
        "KV only vs native BF16 KV,code KL,JSON KL,Portuguese KL,math KL,mean KL,matches/128"
    )
    for name in modes:
        data = read(root, name, True)
        # The fixed targets are unnecessary for KL and greedy agreement.
        scores = [
            metrics(panel[i : i + 32], data[i : i + 32]) for i in range(0, 128, 32)
        ]
        kl = [s["kl"] for s in scores]
        print(
            name,
            *(f"{v:.6f}" for v in [*kl, np.mean(kl)]),
            round(sum(s["top1"] for s in scores) * 32),
            sep=",",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    report(parser.parse_args().out)
