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
def run(root, out, start, stop, *, reader=None, panel=None, name="bf16", trace=None,
        histories=None):
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(6)
    ckpt = reader if reader is not None else Checkpoint(root)
    config = qwen.Qwen4MoeTextConfig.from_pretrained(root, local_files_only=True)
    config._attn_implementation = config._experts_implementation = "eager"
    if config.num_hidden_layers != 40 or not 0 <= start < stop <= 40:
        raise ValueError("Expected a nonempty layer range in Swift Qwen4")
    if histories is not None:
        if start or stop != 40 or panel is not None or trace is not None or not histories:
            raise ValueError("Generation needs a separate full forward pass")
        size = max(len(p) + len(a) - 1 for p, a in histories)
        # Right-pad only. The final chosen ID is never an input to its own
        # prediction. Equal lengths keep all rows in the same layer pass.
        ids = torch.zeros(len(histories), size, dtype=torch.long)
        for row, (prompt, answer) in zip(ids, histories):
            inputs = prompt + answer[:-1]
            if not prompt or not answer or min(inputs) < 0 or max(inputs) >= config.vocab_size:
                raise ValueError("Invalid continuation")
            row[:len(inputs)] = torch.tensor(inputs)
    elif trace is None:
        ids = corpus(root)
    else:
        if panel is None or len(trace) != LENGTH or min(trace) < 0 or max(trace) >= config.vocab_size:
            raise ValueError("Only a full panel replay can use a supplied trace")
        ids = torch.zeros(5, LENGTH, dtype=torch.long)
        ids[-1] = torch.tensor(trace)
    if panel is not None:
        # Replace only the calibration sequences. The held-out trace stays
        # in the same batch slot and is an independent reproducibility check.
        if start or stop != 40 or len(panel) != len(ids)-1:
            raise ValueError("A panel requires all layers and four independent rows")
        for row, tokens in zip(ids[:-1], panel):
            if not 32 < len(tokens) <= LENGTH or min(tokens) < 0 or max(tokens) >= config.vocab_size:
                raise ValueError("Invalid panel tokens")
            row.zero_()
            row[:len(tokens)] = torch.tensor(tokens)
    if start:
        resume = torch.load(out / "resume.pt", weights_only=True)
        if resume["next"] != start or not torch.equal(ids, resume["ids"]):
            raise ValueError("Resume point or corpus mismatch")
        hidden = resume["hidden"]
    else:
        hidden = ckpt.read(PREFIX + "embed_tokens.weight")[ids].repeat(
            1, 1, config.hc_count
        )
        if histories is None:
            frozen = out / "tokens.i32"
            tokens = ids[-1].int().numpy().astype("<i4", copy=False).tobytes()
            if frozen.exists():
                if frozen.read_bytes() != tokens:
                    raise ValueError("Held-out token IDs differ from existing trace")
            else:
                frozen.write_bytes(tokens)
    positions = torch.arange(ids.size(1)).view(1, 1, -1).expand(3, len(ids), -1)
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
            # Keep the checkpoint buffers. Changing the hash would silently
            # select different rows from the 38 GiB embedding table.
            for key, expected in (
                ("layer_multipliers", qwen._build_layer_multipliers(
                    emb.unigram_vocab_size, emb.ngram_size, emb.ple_layer_index, emb.seed
                )),
                ("ngram_heads_vocab_sizes", torch.tensor(emb.head_vocab_sizes)),
                ("ngram_heads_offsets", torch.tensor(emb.head_offsets)),
            ):
                actual = getattr(emb, key)
                if actual.dtype != expected.dtype or not torch.equal(actual, expected):
                    raise ValueError(f"PLE buffer disagrees with config: {key}")
            emb.ngram_embedding.forward = ckpt.lookup

        def capture(module, inputs, i=i):
            torch.save(inputs[0].clone(), out / f"inputs-{i}.pt")

        if panel is None and histories is None:
            layer.mlp.shared_expert.register_forward_pre_hook(capture)
        hidden = layer.eval()(
            hidden, position_embeddings=rope, attention_mask=mask, ple_input_ids=ids
        )
        if not hidden.isfinite().all():
            raise ValueError(f"Non-finite output at layer {i}")
        del layer
        if panel is None and histories is None:
            torch.save({"next": i + 1, "ids": ids, "hidden": hidden}, out / "next.pt")
            (out / "next.pt").replace(out / "resume.pt")
        print(name, "layer", i, flush=True)
    if stop == config.num_hidden_layers:
        with torch.device("meta"):
            mixer = qwen.Qwen4MoeTextGatedResidual(config, use_combine=False)
        ckpt.load(mixer, "hyper_connection_mixer.")
        head = ckpt.read("lm_head.weight")

        def project(rows):
            logits = torch.nn.functional.linear(mixer(rows), head).float()
            if not logits.isfinite().all():
                raise ValueError("Non-finite logits")
            return logits.numpy()

        if histories is not None:
            with (out / (name + ".decode")).open("xb") as stream:
                for row, (prompt, answer) in zip(hidden, histories):
                    first = len(prompt) - 1
                    project(row[first:first+len(answer)]).tofile(stream)
            return

        def save(rows, suffix):
            project(rows).tofile(out / (name + suffix))

        save(hidden[-1, :-1], ".f32")
        if panel is not None:
            # Each final prompt token predicts the first forced answer ID.
            save(torch.cat([hidden[i, len(t)-33:len(t)-1] for i, t in enumerate(panel)]), ".panel")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int, default=40)
    args = parser.parse_args()
    run(args.root, args.out, args.start, args.stop)
