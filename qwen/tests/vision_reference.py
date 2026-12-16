"""Compare test_vision with the Hugging Face vision encoder using the same checkpoint and image."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import torch
from safetensors import safe_open

def components(model_type):
    if model_type == "qwen3_5":
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionConfig, Qwen3_5VisionModel
        return "qwen", Qwen3_5VisionConfig, Qwen3_5VisionModel
    if model_type == "qwen4_moe":
        from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeVisionConfig, Qwen4MoeVisionModel
        return "qwen4", Qwen4MoeVisionConfig, Qwen4MoeVisionModel
    if model_type == "inkling2_loop":
        from transformers.models.inkling2.modeling_inkling2 import Inkling2VisionConfig, Inkling2VisionModel
        return "inkling", Inkling2VisionConfig, Inkling2VisionModel
    raise ValueError(f"Unsupported encoder {model_type}")


def inkling_names(state):
    from transformers.conversion_mapping import get_checkpoint_conversion_mapping
    from transformers.core_model_loading import WeightRenaming, rename_source_key
    rules = [x for x in get_checkpoint_conversion_mapping("inkling2_loop") if isinstance(x, WeightRenaming)]
    result = {}
    for key, value in state.items():
        name, _ = rename_source_key("model.visual." + key, rules, [])
        name = name.removeprefix("model.vision_tower.")
        if name in result:
            raise ValueError(f"Duplicate vision tensor {name}")
        result[name] = value
    return result


@torch.inference_mode()
def reference(directory, device="cuda"):
    raw = json.loads((directory / "config.json").read_text())
    engine, config_cls, model_cls = components(raw["model_type"])
    config = config_cls(**raw["vision_config"])
    config._attn_implementation = "eager"
    model = model_cls(config).eval()

    weight_map = json.loads((directory / "model.safetensors.index.json").read_text())["weight_map"]
    prefix = "model.visual."
    state = {}
    for shard in {name for key, name in weight_map.items() if key.startswith(prefix)}:
        with safe_open(directory / shard, framework="pt") as tensors:
            for key in tensors.keys():
                if key.startswith(prefix):
                    state[key.removeprefix(prefix)] = tensors.get_tensor(key)
    if engine == "inkling":
        state = inkling_names(state)
    model.load_state_dict(state, strict=True, assign=True)
    model.to(device)

    if engine == "inkling":
        y, x = torch.meshgrid(torch.arange(640), torch.arange(640), indexing="ij")
        rgb = torch.stack([x % 256, y % 256, ((x // 20 + y // 20) % 2) * 255], -1)
        tiles = (rgb.float() * (2 / 255) - 1).view(16, 40, 16, 40, 3)
        pixels = tiles.transpose(1, 2).reshape(256, 40, 40, 3).bfloat16()
        grid = torch.tensor([[1, 16, 16]])
        return model(pixels.to(device), grid).pooler_output.cpu()

    y, x = torch.meshgrid(torch.arange(256), torch.arange(256), indexing="ij")
    rgb = torch.stack([x, y, ((x // 16 + y // 16) % 2) * 255])
    spatial = (rgb.float() / 127.5 - 1).view(3, 8, 2, 16, 8, 2, 16)
    spatial = spatial.permute(1, 4, 2, 5, 0, 3, 6).unsqueeze(5)
    patches = spatial.expand(-1, -1, -1, -1, -1, 2, -1, -1).reshape(256, 1536)
    grid = torch.tensor([[1, 16, 16]], device=device)
    return model(patches.bfloat16().to(device), grid).pooler_output.cpu()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hf_dir", type=Path)
    parser.add_argument("vbin", type=Path, nargs="?")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--save", type=Path, help="Write BF16 reference only, without running the GPU test")
    args = parser.parse_args()
    if (args.vbin is None) == (args.save is None):
        parser.error("Supply either VBIN or --save")
    engine, _, _ = components(json.loads((args.hf_dir / "config.json").read_text())["model_type"])
    build = Path(__file__).resolve().parents[2] / engine / "build"
    output = reference(args.hf_dir, args.device)
    shapes = {"inkling": (256, 2304), "qwen": (64, 5120), "qwen4": (64, 2048)}
    if output.dtype != torch.bfloat16 or output.shape != shapes[engine] or not output.isfinite().all():
        raise ValueError(f"Invalid embedding {output.dtype}, {output.shape}")
    if args.save:
        with args.save.open("xb") as file:
            output.contiguous().view(torch.uint16).numpy().tofile(file)
        print(f"{engine} {args.device} {tuple(output.shape)} {output.dtype}")
        raise SystemExit(0)
    torch.cuda.empty_cache()
    with tempfile.NamedTemporaryFile(dir=build) as fixture:
        output.view(torch.uint16).numpy().tofile(fixture.name)
        subprocess.run([build / "test_vision", args.vbin, fixture.name], check=True)
