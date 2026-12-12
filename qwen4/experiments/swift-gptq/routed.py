"""Pool the calibration inputs at each router before expert selection."""

import argparse
import ctypes
from pathlib import Path

import torch
from calibrate import factors
from reference import LENGTH, PREFIX, ROOT, Checkpoint


def quantize_routed(weight, inputs):
    rows, cols = weight.shape
    if (
        rows % 32
        or cols % 128
        or weight.dtype != torch.bfloat16
        or not weight.is_contiguous()
    ):
        raise ValueError(
            "Expected contiguous BF16, rows divisible by 32 and columns by 128"
        )
    if (
        inputs.ndim != 2
        or inputs.shape[1] != cols
        or len(inputs) == 0
        or not inputs.isfinite().all()
        or not inputs.is_cpu
        or not weight.is_cpu
        or weight.numel() >= 2**31
    ):
        raise ValueError("Invalid CPU weight or input dimensions")
    kernel = ctypes.CDLL(
        str(Path(__file__).resolve().parents[2] / "build/routed.so")
    ).routed
    kernel.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 2
    kernel.restype = None
    u = factors(inputs)
    packed = torch.empty((rows, cols // 2), dtype=torch.uint8)
    scales = torch.empty((rows, cols // 128), dtype=torch.float16)
    kernel(
        weight.data_ptr(),
        u.data_ptr(),
        packed.data_ptr(),
        scales.data_ptr(),
        rows,
        cols // 128,
    )
    return packed, scales


def calibrate(root, out, start, stop):
    torch.set_num_threads(4)
    ckpt = Checkpoint(root)
    for i in range(start, stop):
        x = torch.load(out / f"inputs-{i}.pt", weights_only=True)[:-LENGTH]
        weight = ckpt.read(PREFIX + f"layers.{i}.mlp.experts.gate_up_proj")
        if weight.shape != (256, 1024, 2048):
            raise ValueError(weight.shape)
        p, s = quantize_routed(weight.flatten(0, 1), x)
        with (out / "routed.tmp").open("wb") as f:
            p.numpy().tofile(f)
            s.numpy().tofile(f)
        (out / "routed.tmp").replace(out / f"routed-{i}.w4")
        del weight, p, s
        print("routed layer", i, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int, default=40)
    args = parser.parse_args()
    calibrate(args.root, args.out, args.start, args.stop)
