"""Build-time installer and optional runtime Muse 1.5 projection helpers.

Run python3 edit.py /path/to/vllm/model_executor/models/muse_glimmer.py
after the Ampere patch. Leave GLIMMER_EDIT unset to use the stock model.
Give the edited profile its own vLLM compilation cache.
"""
import hashlib
import os
from functools import lru_cache
from pathlib import Path

LAYERS, WIDTH = 52, 6656
DIGEST = "3dad515a57ddd8b48f3e862343430e660beecc5b963b0fff42ec316035110556"


@lru_cache(maxsize=1)
def _read(path):
    import sys
    import torch

    size = LAYERS * 2 * WIDTH * 4
    with open(path, "rb") as source:
        data = bytearray(source.read(size + 1))
    if (sys.byteorder != "little" or len(data) != size
            or hashlib.sha256(data).hexdigest() != DIGEST):
        raise ValueError("Invalid GLIMMER_EDIT direction pack")
    return torch.frombuffer(data, dtype=torch.float32).view(LAYERS, 2, WIDTH)


def directions(config, index, device):
    path = os.environ.get("GLIMMER_EDIT")
    if path is None:
        return None
    if (config.hidden_size != WIDTH or config.num_hidden_layers != LAYERS
            or not 0 <= index < LAYERS or device.type == "meta"):
        raise ValueError("GLIMMER_EDIT requires materialized Muse 1.5 30B layers")
    return _read(path)[index].to(device=device)


def project(branch, vector):
    # vLLM's Marlin writer has already rounded the branch. Do the projection
    # in FP32 and return the writer dtype expected by GemmaRMSNorm.
    x = branch.float()
    return (x - (x * vector).sum(dim=-1, keepdim=True) * vector).to(branch.dtype)


def transform(source):
    start = source.index("class MuseGlimmerDecoderLayer(nn.Module):")
    end = source.index("class MuseGlimmerModel(", start)
    layer = source[start:end]
    if "_muse_edit" in layer:
        raise ValueError("Muse edit already installed")
    init = "    def forward("
    if layer.count(init) != 1:
        raise ValueError("Unrecognized Muse decoder")
    layer = layer.replace(init, '''        self.register_buffer(
            "_muse_edit",
            _muse_directions(config, self.self_attn.layer_idx, self.input_layernorm.weight.device),
            persistent=False,
        )

''' + init)
    for row, (writer, norm) in enumerate((
        ("self_attn(positions=positions, hidden_states=hidden_states)", "post_attention"),
        ("mlp(hidden_states)", "post_feedforward"),
    )):
        emit = f"        hidden_states = self.{writer}\n"
        normalize = f"        hidden_states = self.{norm}_layernorm(hidden_states)\n"
        if layer.count(emit + normalize) != 1:
            raise ValueError(f"Unrecognized Muse {norm} projection point")
        layer = layer.replace(emit + normalize, emit +
                              "        if self._muse_edit is not None:\n"
                              f"            hidden_states = _muse_project(hidden_states, self._muse_edit[{row}])\n"
                              + normalize)
    imports = ("from ._muse_edit import directions as _muse_directions, "
               "project as _muse_project\n\n\n")
    return source[:start] + imports + layer + source[end:]


def install(target):
    import shutil

    patched = transform(target.read_text())
    compile(patched, str(target), "exec")
    shutil.copyfile(__file__, target.with_name("_muse_edit.py"))
    target.write_text(patched)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    install(parser.parse_args().target)
