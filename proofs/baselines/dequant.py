"""Reconstruct offset-binary weight groups for CPU controls."""

import numpy as np
import torch

from check_pack import bf16, widen


def decode(codes, scales, bits, embed=False):
    """Decode whole groups, bounding temporary storage even for routed experts."""
    width = bits * 16
    values = codes.reshape(-1, width)
    scale = scales.view("<u2").reshape(-1)
    if bits not in (4, 8) or len(scale) != len(values):
        raise ValueError("Invalid code/scale array")
    output = np.empty((len(scale), 128), dtype="<u2")
    for start in range(0, len(scale), 8192):
        block = values[start:start+8192]
        if bits == 4:
            nibbles = np.empty((len(block), 128), dtype="u1")
            nibbles[:, ::2], nibbles[:, 1::2] = block & 15, block >> 4
            block = nibbles
        group = scale[start:start+len(block)]
        weight = block.astype("<f4") - (1 << (bits-1))
        weight *= (widen(group) if embed else group.view("<f2"))[:, None]
        output[start:start+len(block)] = bf16(weight)
    return torch.from_numpy(output).view(torch.bfloat16)
