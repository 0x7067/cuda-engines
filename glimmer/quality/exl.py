"""Score EXL3 Glimmer using the same histories and FP32 teacher rows as score.c."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from exllamav3 import Config, Model


@torch.inference_mode()
def score(args):
    record = json.loads(args.teacher.with_suffix(".json").read_text())
    data = args.histories.read_bytes()
    if record["adapter"] or record["histories"] != hashlib.sha256(data).hexdigest():
        raise ValueError("expected matching stock teacher")
    teacher = np.memmap(args.teacher, dtype=np.float32, mode="r").reshape(1536, 202048)
    model = Model.from_config(Config.from_directory(str(args.model)))
    model.load(torch.device("cuda:0"))
    offset = 0
    for row in data.decode().splitlines():
        name, count, start, *ids = row.split()
        tokens = torch.tensor([list(map(int, ids))])
        raw = model.forward(tokens, {"attn_mode": "flash_attn_nc"})[0]
        logits = raw[int(start):, :teacher.shape[1]]
        if len(ids) != int(count) or logits.shape != (256, 202048):
            raise ValueError("unexpected sequence or vocabulary")
        for i in range(0, len(logits), 16):
            p = torch.tensor(teacher[offset:offset+16], device="cuda", dtype=torch.float64)
            q = logits[i:i+16].to("cuda", torch.float64)
            kl = (p.softmax(-1) * (p.log_softmax(-1) - q.log_softmax(-1))).sum(-1)
            if not torch.isfinite(kl).all():
                raise ValueError("non-finite logits")
            for j, (a, b, d) in enumerate(zip(p.argmax(-1).tolist(), q.argmax(-1).tolist(), kl.tolist())):
                print(name, i+j, a, b, d, sep=",")
            offset += 16
    if offset != len(teacher):
        raise ValueError("incomplete comparison")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("model", "histories", "teacher"):
        parser.add_argument(arg, type=Path)
    score(parser.parse_args())
