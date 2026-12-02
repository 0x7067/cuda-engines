"""Compare test_vision with the Hugging Face vision encoder using the same checkpoint and image."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import torch
from safetensors import safe_open
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionConfig, Qwen3_5VisionModel


@torch.inference_mode()
def reference(directory):
    config = json.loads((directory / "config.json").read_text())["vision_config"]
    config = Qwen3_5VisionConfig(**config)
    config._attn_implementation = "eager"
    model = Qwen3_5VisionModel(config).eval()

    weight_map = json.loads((directory / "model.safetensors.index.json").read_text())["weight_map"]
    prefix = "model.visual."
    state = {}
    for shard in {name for key, name in weight_map.items() if key.startswith(prefix)}:
        with safe_open(directory / shard, framework="pt") as tensors:
            for key in tensors.keys():
                if key.startswith(prefix):
                    state[key.removeprefix(prefix)] = tensors.get_tensor(key)
    model.load_state_dict(state, assign=True)
    model.cuda()

    y, x = torch.meshgrid(torch.arange(256), torch.arange(256), indexing="ij")
    rgb = torch.stack([x, y, ((x // 16 + y // 16) % 2) * 255])
    spatial = (rgb.float() / 127.5 - 1).view(3, 8, 2, 16, 8, 2, 16)
    spatial = spatial.permute(1, 4, 2, 5, 0, 3, 6).unsqueeze(5)
    patches = spatial.expand(-1, -1, -1, -1, -1, 2, -1, -1).reshape(256, 1536)
    grid = torch.tensor([[1, 16, 16]], device="cuda")
    return model(patches.bfloat16().cuda(), grid).pooler_output.cpu()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hf_dir", type=Path)
    parser.add_argument("vbin", type=Path)
    args = parser.parse_args()
    build = Path(__file__).resolve().parents[1] / "build"
    output = reference(args.hf_dir)
    torch.cuda.empty_cache()
    with tempfile.NamedTemporaryFile(dir=build) as fixture:
        output.view(torch.uint16).numpy().tofile(fixture.name)
        subprocess.run([build / "test_vision", args.vbin, fixture.name], check=True)
