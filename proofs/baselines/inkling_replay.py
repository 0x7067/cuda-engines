"""CPU control using Inkling's original NVFP4/MXFP8 source and BF16 output head.

Use the Transformers loop model with one physical decoder's weights resident
at a time. A second readout of the same hidden states isolates the effect of
the engine's INT8 head rounded back to BF16, without another 48 visits.
"""
import argparse
from pathlib import Path

import numpy as np
from safetensors import safe_open
import torch
from transformers.conversion_mapping import get_checkpoint_conversion_mapping
from transformers.core_model_loading import (
    Inkling2LoopDequantizeExperts, Inkling2LoopMergeMessageQueries, Interleave,
    WeightRenaming, rename_source_key,
)
from transformers.models.inkling2_loop import modeling_inkling2_loop as ink

from check_pack import Pack, Source
from continuations import histories

HERE = Path(__file__).resolve().parent
VOCAB = 200058
LANG = "model.llm."


class Checkpoint:
    def __init__(self, path):
        source = Source(path)
        self.path = path
        self.files = source.files
        self.used = set()
        self.keys = {}
        rename = [x for x in get_checkpoint_conversion_mapping("inkling2_loop_text")
                  if isinstance(x, WeightRenaming)]
        for k in self.files:
            if k.startswith(LANG) and ".mlp.experts." not in k and "middle_cycle_" not in k:
                name, _ = rename_source_key(k, rename, [])
                name = name.removeprefix("model.")
                if name in self.keys:
                    raise ValueError(f"Duplicate mapping: {name}")
                self.keys[name] = k

    def tensor(self, key):
        self.used.add(key)
        with safe_open(self.path / self.files[key], framework="pt") as f:
            return f.get_tensor(key)

    def load(self, name):
        if name == "message_input.query":
            names = [LANG + "middle_cycle_cross_pass" + part + "_queries" for part in ("", "_kv")]
            return Inkling2LoopMergeMessageQueries().convert(
                {k: self.tensor(k) for k in names}, names, [name])[name]
        if ".experts." not in name:
            # load_state_dict(assign=True) bypasses from_pretrained's FP32
            # exceptions, including the router, convolution and loop gates.
            tensor = self.tensor(self.keys[name])
            if any(k in name for k in ink.Inkling2LoopTextModel._keep_in_fp32_modules_strict):
                return tensor.float()
            return tensor.bfloat16()
        gate = name.endswith("gate_up_proj")
        proj = name.rsplit(".", 1)[0] + (".w13_weight" if gate else ".w2_weight")
        names = [LANG + proj + suffix for suffix in ("", "_scale", "_amax", "_outer_scale_denominator")]
        inputs = {k: self.tensor(k) for k in names if k in self.files}
        x = Inkling2LoopDequantizeExperts().convert(inputs, names, [name])
        if gate:
            x = Interleave(dim=1).convert(x, [name], [name])
        return x[name]

    def setup(self, model):
        outer = {k: self.load(k) for k in model.state_dict() if not k.startswith("layers.")}
        missing, extra = model.load_state_dict(outer, assign=True, strict=False)
        if extra or any(not k.startswith("layers.") for k in missing):
            raise ValueError("Incomplete outer weights")

        def attach(layer, index):
            def before(module, args):
                weights = {k: self.load(f"layers.{index}.{k}") for k in module.state_dict()}
                module.load_state_dict(weights, assign=True, strict=True)

            def after(module, args, result):
                module.to_empty(device="meta")
                if not result.isfinite().all():
                    raise ValueError(f"Non-finite output at layer {index}")
                print("Inkling layer", index, flush=True)

            layer.register_forward_pre_hook(before)
            layer.register_forward_hook(after)
        for i, layer in enumerate(model.layers):
            attach(layer, i)


@torch.inference_mode()
def run(path, pack, out, *, decode=False):
    torch.set_num_threads(6)
    out.mkdir(parents=True, exist_ok=True)
    files = [out / (x + (".decode" if decode else ".panel")) for x in ("source", "head8")]
    if any(file.exists() for file in files):
        raise ValueError("Refusing to overwrite a saved control")
    if decode:
        controls = histories("inkling", (out / "runs.txt").read_text())
        panel = [prompt + answer for prompt, answer in controls]
        lengths = [len(answer) for _, answer in controls]
    else:
        panel = [[int(x) for x in line.split()] for line in (HERE / "inkling.i32.txt").read_text().splitlines()]
        if len(panel) != 4 or any(not 33 < len(t) <= 128 or min(t) < 0 or max(t) >= VOCAB for t in panel):
            raise ValueError("Invalid Inkling panel")
        lengths = [32] * len(panel)
    ids = torch.zeros(len(panel), max(map(len, panel)), dtype=torch.long)
    for row, tokens in zip(ids, panel):
        row[:len(tokens)] = torch.tensor(tokens)
    cfg = ink.Inkling2LoopTextConfig.from_pretrained(path, local_files_only=True)
    if (cfg.num_hidden_layers, cfg.loop_num_passes, cfg.unpadded_vocab_size) != (24, 3, VOCAB):
        raise ValueError("Expected Inkling-2 Mini Unbound v3")
    cfg._attn_implementation = cfg._experts_implementation = "eager"
    with torch.device("meta"):
        model = ink.Inkling2LoopTextModel(cfg)
    reader = Checkpoint(path)
    reader.setup(model)
    hidden = model.eval()(input_ids=ids, use_cache=False).last_hidden_state
    rows = torch.cat([hidden[i, len(t)-lengths[i]-1:len(t)-1] for i, t in enumerate(panel)])

    def save(head, file):
        logits = torch.nn.functional.linear(rows, head[:VOCAB]).float()
        scores = ink.Inkling2LoopSoftcap(cfg.final_logit_softcapping)(logits)
        if not scores.isfinite().all() or scores.shape != (sum(lengths), VOCAB):
            raise ValueError("Invalid Inkling output")
        scores.numpy().astype("<f4", copy=False).tofile(file)

    head = reader.load("lm_head.weight")
    if any(k.startswith(LANG) and k not in reader.used for k in reader.files):
        raise ValueError("Unused target tensors")
    native = Pack(pack)
    if native.engine != "inkling":
        raise ValueError("Expected an Inkling pack")
    codes = native.entries["lm_head.q"].view("i1").reshape(head.shape)
    scales = native.entries["lm_head.s"].view("<f4")
    reconstructed = torch.empty_like(head)
    for i in range(0, len(head), 1024):
        block = codes[i:i+1024] * scales[i:i+1024, None]
        reconstructed[i:i+len(block)] = torch.from_numpy(block)
    save(head, files[0])
    save(reconstructed, files[1])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("pack", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--continuations", action="store_true", help="Replay the three serial DSpark controls")
    args = p.parse_args()
    run(args.source, args.pack, args.out, decode=args.continuations)
