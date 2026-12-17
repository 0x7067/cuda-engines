"""Replay Qwen3.8 on CPU from BF16, a LoRA merge, AutoRound, or a Marlin pack.

Use the same Qwen3_5 Transformers modules for every run. Stream one decoder
layer at a time. No executable checkpoint code, CUDA, KV cache or drafter.
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from safetensors import safe_open
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

from check_pack import Source, projection
from dequant import decode

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "qwen4/experiments/swift-gptq"))
from baseline import verify_inputs

LANG = "model.language_model."


class Weights:
    def __init__(self, root, adapter, quantized):
        self.src = Source(root)
        self.adapter = adapter
        self.quantized = quantized
        self.used = set()
        if adapter:
            cfg = json.loads((adapter / "adapter_config.json").read_text())
            if (cfg["peft_type"] != "LORA" or cfg["r"] != 32 or cfg["lora_alpha"] != 64
                    or cfg["bias"] != "none" or any(cfg.get(k) for k in
                    ("use_rslora", "use_dora", "rank_pattern", "alpha_pattern", "fan_in_fan_out"))):
                raise ValueError("Expected the Pi rank-32, alpha-64 adapter")
            self.lora = adapter / "adapter_model.safetensors"
            with safe_open(self.lora, framework="pt") as f:
                self.keys = set(f.keys())
            if len(self.keys) != 512:
                raise ValueError("Expected 256 adapter pairs")

    def read(self, name):
        if self.quantized and name not in self.src.files and name.endswith(".weight"):
            # AutoRound, before Marlin reordering. Both W4 and W8 use a
            # zero code at the midpoint. Some embedding scales are F16.
            prefix = name.removesuffix(".weight")
            embed = prefix == LANG + "embed_tokens"
            bits = 8 if embed or prefix == "lm_head" else 4
            if bits == 8:
                # Terminal omits the optional shape for these two tables.
                n, k = 248320, 5120
            else:
                shape = self.src.tensor(prefix + ".weight_shape", "I64").view("<i8")
                n, k = map(int, shape)
            codes = projection(self.src, prefix, k, bits)
            scale_name = prefix + ".weight_scale"
            scales = self.src.tensor(scale_name, ("BF16", "F16") if embed else "F16")
            return decode(codes, scales, bits, self.src.meta(scale_name)["dtype"] == "BF16").reshape(n, k)

        with safe_open(self.src.root / self.src.files[name], framework="pt") as f:
            w = f.get_tensor(name)
        if self.adapter and name.endswith(".weight"):
            prefix = "base_model.model." + name.removesuffix(".weight")
            ka, kb = (prefix + ".lora_" + side + ".weight" for side in ("A", "B"))
            if ka in self.keys:
                with safe_open(self.lora, framework="pt") as f:
                    a, b = f.get_tensor(ka), f.get_tensor(kb)
                if (w.dtype != torch.bfloat16 or a.dtype != torch.float32 or b.dtype != torch.float32
                        or a.shape != (32, w.shape[1]) or b.shape != (w.shape[0], 32)):
                    raise ValueError(f"Unexpected adapter for {name}")
                self.used.update((ka, kb))
                return (w.float() + 2 * (b @ a)).bfloat16()
        return w

    def finish(self):
        if self.adapter and self.used != self.keys:
            raise ValueError(f"Unused LoRA tensors: {sorted(self.keys - self.used)}")


@torch.inference_mode()
def replay(base, out, adapter, autoround, pack=None, vocab=None, greedy=False):
    torch.set_num_threads(6)
    name = "reconstructed" if pack else "autoround" if autoround else "bf16"
    extensions = (".greedy",) if greedy else (".f32", ".panel")
    if any((out / (name + ext)).exists() or (out / (name + ext)).is_symlink() for ext in extensions):
        raise ValueError("Refusing to overwrite existing logits")
    verify_inputs(out, {"tokens.i32"})
    verify_inputs(HERE, manifest=HERE / "panels.sha256")
    panel = [[int(x) for x in line.split()] for line in (HERE / "panel.i32.txt").read_text().splitlines()]
    if len(panel) != 4 or any(not 32 < len(t) <= 128 or min(t) < 0 or max(t) >= 248320 for t in panel):
        raise ValueError("Expected four independent prompts with 32 forced answer tokens")
    answer = 32
    if greedy:
        # Follow the CUDA continuation. A causal reference agrees freely
        # until its first mismatch. Later choices are teacher-forced.
        from greedy import serial_ids
        answer = 64
        choices = serial_ids(out)
        panel = [row[:-32] + choices[i*answer:(i+1)*answer] for i, row in enumerate(panel)]
        if any(len(row) > 128 for row in panel):
            raise ValueError("Greedy replay exceeds the reference length")
    ids = torch.zeros(5, 128, dtype=torch.long)
    ids[-1] = torch.from_numpy(np.fromfile(out / "tokens.i32", dtype="<i4"))
    for i, row in enumerate(panel):
        ids[i, :len(row)] = torch.tensor(row)

    config = qwen.Qwen3_5TextConfig.from_pretrained(base, local_files_only=True)
    if (config.num_hidden_layers, config.hidden_size, config.vocab_size) != (64, 5120, 248320):
        raise ValueError("Expected Qwen3.8-27B")
    config._attn_implementation = "eager"
    if pack:
        from qwen_native import Native
        weights = Native(base, pack, vocab)
    else:
        weights = Weights(autoround or base, adapter, autoround is not None)
    hidden = weights.read(LANG + "embed_tokens.weight")[ids]
    positions = torch.arange(128).view(1, 1, -1).expand(4, len(ids), -1)
    mask = dict(config=config, inputs_embeds=hidden, attention_mask=None, cache=None,
                position_ids=positions[0])
    masks = {"full_attention": qwen.create_causal_mask(**mask),
             "linear_attention": qwen.create_recurrent_attention_mask(**mask)}
    rope = qwen.Qwen3_5TextRotaryEmbedding(config)(hidden, positions[1:])
    for i, kind in enumerate(config.layer_types):
        with torch.device("meta"):
            layer = qwen.Qwen3_5DecoderLayer(config, i)
        layer.load_state_dict({k: weights.read(f"{LANG}layers.{i}.{k}") for k in layer.state_dict()},
                              strict=True, assign=True)
        hidden = layer.eval()(hidden, position_embeddings=rope, attention_mask=masks[kind],
                              position_ids=positions[0], cache=None, use_cache=False)
        if not hidden.isfinite().all():
            raise ValueError(f"Non-finite output at layer {i}")
        del layer
        print(name, "layer", i, flush=True)
    norm = qwen.Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
    norm.load_state_dict({"weight": weights.read(LANG + "norm.weight")}, assign=True)
    hidden = norm.eval()(hidden)
    head = weights.read("lm_head.weight")
    weights.finish()
    answers = torch.cat([hidden[i, len(t)-answer-1:len(t)-1] for i, t in enumerate(panel)])
    outputs = [(".greedy", answers)] if greedy else [(".f32", hidden[-1, :-1]), (".panel", answers)]
    for suffix, rows in outputs:
        scores = torch.nn.functional.linear(rows, head).float()
        if not scores.isfinite().all():
            raise ValueError("Non-finite logits")
        with (out / (name + suffix)).open("xb") as file:
            scores.numpy().astype("<f4", copy=False).tofile(file)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path, help="Qwen3.8-27B checkpoint with config.json")
    parser.add_argument("out", type=Path, help="Trace directory containing the pinned tokens.i32")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--bf16", action="store_true", help="Use the base BF16 text tensors directly")
    group.add_argument("--adapter", type=Path, help="Pi LoRA checkpoint for the BF16 reference")
    group.add_argument("--autoround", type=Path, help="AutoRound checkpoint for the W4/W8 control")
    group.add_argument("--pack", type=Path, help="Audit and replay the Cyber Marlin pack using BF16 shapes")
    parser.add_argument("--draft-ids", type=Path, help="Draft vocabulary for --pack")
    parser.add_argument("--greedy", action="store_true", help="Follow serial.greedy on four real generations")
    args = parser.parse_args()
    if bool(args.pack) != bool(args.draft_ids):
        parser.error("--pack and --draft-ids must be used together")
    replay(args.base, args.out, args.adapter, args.autoround, args.pack, args.draft_ids, args.greedy)
