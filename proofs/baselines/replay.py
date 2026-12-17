"""Qwen4 CPU control. Hold the Transformers implementation and tokens fixed.

By default use BF16 safetensors. With --pack, reconstruct the model from
native QBN4 groups, rounding dequantized weights once to BF16. This isolates
weight conversion from the CUDA reduction order, KV codec and serving policy.
"""
import argparse
import math
from pathlib import Path
import sys

import torch

from check_pack import Pack, Source, overlay_entries, qwen4_plan
from controls import prepare_trace
from continuations import histories
from dequant import decode

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "qwen4/experiments/swift-gptq"))
import dense
import reference


class Packed(reference.Checkpoint):
    def __init__(self, root, path, overlay=None):
        self.source = Source(root)
        self.pack = Pack(path)
        if self.pack.engine != "qwen4":
            raise ValueError("Expected a QBN4 file")
        self.names = {}
        for key, names, kind in qwen4_plan(self.pack.ple_bits):
            for name in names:
                self.names[name] = (key, kind)
        self.override = {}
        if overlay is not None:
            self.load_overlay(overlay)

    def load_overlay(self, path):
        if not dense.cached(path):
            raise ValueError("Wrong Swift W8 overlay digest")
        self.override = overlay_entries(self.pack, path)

    def read(self, name):
        key, kind = self.names[name]
        meta = self.source.meta(name)
        if key in self.override:
            result = decode(*self.override[key], 8)
        elif kind in (4, 8):
            result = decode(self.pack.entries[key + ".p"], self.pack.entries[key + ".s"],
                            kind, key == "embed")
        else:
            dtype = {"BF16": torch.bfloat16, "F32": torch.float32, "I64": torch.int64}[meta["dtype"]]
            storage = torch.float32 if kind == "f32" else dtype
            result = torch.frombuffer(self.pack.entries[key].copy(), dtype=storage).to(dtype)
        if result.numel() != math.prod(meta["shape"]):
            raise ValueError(f"Wrong shape for {name}")
        return result.reshape(meta["shape"])

    def lookup(self, ids):
        bits = self.pack.ple_bits
        table = self.pack.entries["ple.tbl.p"].reshape(-1, bits*16)
        scales = self.pack.entries["ple.tbl.s"].reshape(-1, 2)
        if ids.min() < 0 or ids.max() >= len(table):
            raise ValueError("Invalid PLE index")
        rows = ids.numpy().reshape(-1)
        return decode(table[rows], scales[rows], bits).reshape(*ids.shape, 128)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--pack", type=Path)
    p.add_argument("--dense", type=Path, help="Swift dense.w8 (requires --pack)")
    p.add_argument("--continuations", choices=("qwen4", "unbound", "swift"),
                   help="Replay the captured generated IDs instead of the forced panel")
    args = p.parse_args()
    if args.dense and not args.pack:
        p.error("--dense requires --pack")
    name = "reconstructed-dense" if args.dense else "reconstructed" if args.pack else "bf16"
    if args.continuations:
        if args.pack and bool(args.dense) != (args.continuations == "swift"):
            p.error("Only the Swift generation control requires --dense with --pack")
        if (args.out / (name + ".decode")).exists():
            p.error(f"Refusing to overwrite {name} continuation scores")
        rows = histories(args.continuations, (args.out / "runs.txt").read_text())
        reader = Packed(args.source, args.pack, args.dense) if args.pack else None
        reference.run(args.source, args.out, 0, 40, reader=reader, name=name, histories=rows)
        return
    if any((args.out / (name + ext)).exists() for ext in (".f32", ".panel")):
        p.error(f"Refusing to overwrite {name} output. Choose a fresh directory.")
    panel = [[int(token) for token in line.split()] for line in
             (HERE / "panel.i32.txt").read_text().splitlines()]
    reader = Packed(args.source, args.pack, args.dense) if args.pack else None
    reference.run(args.source, args.out, 0, 40, reader=reader, panel=panel, name=name,
                  trace=prepare_trace(args.out))


if __name__ == "__main__":
    main()
