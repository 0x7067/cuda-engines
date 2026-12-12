"""Stream pinned Swift BF16 through Transformers one decoder layer at a time."""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open
from tokenizers import Tokenizer
from transformers.models.qwen4_moe import modeling_qwen4_moe as qwen

ROOT = Path("/data/development/model-cache/swift-qwen4")
PREFIX = "model.language_model."
PLE = "layers.1.ple.ple_embedding.ngram_embedding."
LENGTH = 128


def corpus(root):
    tokenizer = Tokenizer.from_file(str(root / "tokenizer-compat/tokenizer.json"))

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    # Independent sequences, no held-out token enters a calibration Hessian.
    source = Path(__file__).resolve().parents[2]
    calibration = []
    for name in (
        "src/tokenizer.cpp",
        "tests/quality_swift.py",
        "PERFORMANCE-3090.md",
        "src/kernels.cu",
    ):
        tokens = encode((source / name).read_text()[:8192])
        calibration.append(tokens[128 : 128 + LENGTH])
    test = encode(
        "<|im_start|>system\nReasoning effort is set to xhigh.<|im_end|>\n"
        "<|im_start|>user\nHow can I count the number of pairs of distinct indices "
        "in an integer array whose values sum to a given target? Show Python code."
        "<|im_end|>\n<|im_start|>assistant\n<think>"
        "I need to count index pairs, so duplicates matter. For each item, I can "
        "look up the number of times its complement has already appeared. Then "
        "I increment the count of the current item. This way I count every pair "
        "exactly once and never match an item with itself.</think>\n"
        "Use a dictionary to count values as you go.\n```python\n"
        "def pairs(items, target):\n    seen = {}\n    total = 0\n"
        "    for x in items:\n        total += seen.get(target - x, 0)\n"
        "        seen[x] = seen.get(x, 0) + 1\n    return total\n```"
    )
    if test[49] != tokenizer.token_to_id("<think>"):
        raise ValueError("Unexpected Swift assistant boundary")
    return torch.tensor(calibration + [test[:LENGTH]])


class Checkpoint:
    def __init__(self, root):
        self.root = root
        self.files = json.loads((root / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]

    def read(self, name):
        with safe_open(self.root / self.files[name], framework="pt") as f:
            return f.get_tensor(name)

    def load(self, module, prefix):
        params = {
            k: self.read(PREFIX + prefix + k)
            for k in module.state_dict()
            if prefix + k != PLE + "weight"
        }
        missing, extra = module.load_state_dict(params, strict=False, assign=True)
        if extra or any(prefix + k != PLE + "weight" for k in missing):
            raise ValueError((missing, extra))

    def lookup(self, ids):
        # The original table is 38 GiB. Gather only requested rows.
        result = torch.empty((*ids.shape, 128), dtype=torch.bfloat16)
        start = 0
        for i in range(128):
            table = self.read(PREFIX + PLE + f"shard_{i}.weight")
            mask = (ids >= start) & (ids < start + len(table))
            result[mask] = table[ids[mask] - start]
            start += len(table)
        if ids.min() < 0 or ids.max() >= start:
            raise IndexError("Invalid PLE index")
        return result


@torch.inference_mode()
def run(root, out, start, stop):
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(6)
    ckpt = Checkpoint(root)
    config = qwen.Qwen4MoeTextConfig.from_pretrained(root, local_files_only=True)
    config._attn_implementation = config._experts_implementation = "eager"
    if config.num_hidden_layers != 40 or not 0 <= start < stop <= 40:
        raise ValueError("Expected a nonempty layer range in Swift Qwen4")
    ids = corpus(root)
    if start:
        resume = torch.load(out / "resume.pt", weights_only=True)
        if resume["next"] != start or not torch.equal(ids, resume["ids"]):
            raise ValueError("Resume point or corpus mismatch")
        hidden = resume["hidden"]
    else:
        hidden = ckpt.read(PREFIX + "embed_tokens.weight")[ids].repeat(
            1, 1, config.hc_count
        )
        ids[-1].int().numpy().tofile(out / "tokens.i32")
    positions = torch.arange(LENGTH).view(1, 1, -1).expand(3, len(ids), -1)
    rope = qwen.Qwen4MoeTextRotaryEmbedding(config)(hidden, positions)
    mask = qwen.create_compression_mask(
        config=config, inputs_embeds=hidden, attention_mask=None, cache=None
    )
    for i in range(start, stop):
        with torch.device("meta"):
            layer = qwen.Qwen4MoeTextDecoderLayer(config, i)
        ckpt.load(layer, f"layers.{i}.")
        if layer.ple is not None:
            emb = layer.ple.ple_embedding
            emb.layer_multipliers = qwen._build_layer_multipliers(
                emb.unigram_vocab_size, emb.ngram_size, emb.ple_layer_index, emb.seed
            )
            emb.ngram_heads_vocab_sizes = torch.tensor(emb.head_vocab_sizes)
            emb.ngram_heads_offsets = torch.tensor(emb.head_offsets)
            emb.ngram_embedding.forward = ckpt.lookup

        def capture(module, inputs, i=i):
            torch.save(inputs[0].clone(), out / f"inputs-{i}.pt")

        layer.mlp.shared_expert.register_forward_pre_hook(capture)
        hidden = layer.eval()(
            hidden, position_embeddings=rope, attention_mask=mask, ple_input_ids=ids
        )
        if not hidden.isfinite().all():
            raise ValueError(f"Non-finite output at layer {i}")
        del layer
        torch.save({"next": i + 1, "ids": ids, "hidden": hidden}, out / "next.pt")
        (out / "next.pt").replace(out / "resume.pt")
        print("BF16 layer", i, flush=True)
    if stop == config.num_hidden_layers:
        with torch.device("meta"):
            mixer = qwen.Qwen4MoeTextGatedResidual(config, use_combine=False)
        ckpt.load(mixer, "hyper_connection_mixer.")
        logits = torch.nn.functional.linear(
            mixer(hidden[-1, :-1]), ckpt.read("lm_head.weight")
        )
        logits.float().numpy().tofile(out / "bf16.f32")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int, default=40)
    args = parser.parse_args()
    run(args.root, args.out, args.start, args.stop)
