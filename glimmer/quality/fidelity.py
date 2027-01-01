"""Collect or compare Glimmer teacher logits with libllama from llamAmpere v0.9.6.6."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import sys

MODEL_CACHE = Path("/data/development/model-cache/glimmer")
POSITIONS = 6 * 256
VOCAB = 202048


def run(args):
    rows = args.histories.read_bytes()
    names = set()
    for row in rows.splitlines():
        name, size, start, *ids = row.split()
        if (name in names or len(ids) != int(size) or len(ids)-int(start) != 256 or
                any(not 0 <= int(i) < VOCAB for i in ids)):
            raise ValueError("invalid histories")
        names.add(name)
    if len(names) != 6:
        raise ValueError("expected six histories")
    fingerprint = hashlib.sha256(rows).hexdigest()
    target = args.teacher.resolve()
    meta = target.with_suffix(".json")
    adapter = hashlib.sha256(args.adapter.read_bytes()).hexdigest() if args.adapter else None
    if args.collect:
        if target.exists() or meta.exists() or target.with_suffix(".part").exists():
            raise FileExistsError("choose a fresh teacher path")
        path = target.with_suffix(".part")
    else:
        record = json.loads(meta.read_text())
        if args.baked:
            if not record["adapter"] or adapter:
                raise ValueError("baked comparison requires an edited teacher and no second adapter")
        elif record["adapter"] != adapter:
            raise ValueError("different adapter from teacher")
        if record["histories"] != fingerprint or target.stat().st_size != POSITIONS * VOCAB * 4:
            raise ValueError("incompatible teacher")
        path = target

    ctypes.CDLL("libllama.so.1", mode=ctypes.RTLD_GLOBAL)
    fn = ctypes.CDLL(str(args.probe.resolve())).score
    fn.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p]
    rc = fn(os.fsencode(args.model), args.layers, os.fsencode(args.histories),
            os.fsencode(path), int(args.collect),
            os.fsencode(args.adapter) if args.adapter else None)
    if rc:
        sys.exit(f"probe failed at stage {rc}")
    if args.collect:
        if path.stat().st_size != POSITIONS * VOCAB * 4:
            raise ValueError("incomplete teacher")
        path.rename(target)
        meta.write_text(json.dumps(dict(histories=fingerprint, teacher=args.model.name,
                                        adapter=adapter)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("histories", type=Path)
    parser.add_argument("--teacher", type=Path, default=MODEL_CACHE / "teacher.f32")
    parser.add_argument("--probe", type=Path, default=Path("score.so"))
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--baked", action="store_true", help="target already includes the teacher edit")
    parser.add_argument("--layers", type=int, default=999)
    parser.add_argument("--collect", action="store_true")
    run(parser.parse_args())
