"""CPU projection, placement and stock bypass tests. Requires torch."""
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

import edit

LAYER = """
class MuseGlimmerDecoderLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.self_attn = SimpleNamespace(layer_idx=9)
        self.input_layernorm = nn.Identity()
        self.input_layernorm.weight = torch.empty(1)
        self.post_attention_layernorm = lambda x: x + 1
        self.post_feedforward_layernorm = lambda x: x + 2
        self.mlp = lambda x: x * 3

    def forward(self, hidden_states, positions=None):
        residual = hidden_states
        hidden_states = self.self_attn(positions=positions, hidden_states=hidden_states)
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.mlp(hidden_states)
        hidden_states = self.post_feedforward_layernorm(hidden_states)
        return residual + hidden_states


class MuseGlimmerModel(nn.Module):
    pass
"""


class TestEdit(unittest.TestCase):
    def test_injection(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "muse_glimmer.py"
            target.write_text(LAYER)
            edit.install(target)
            with self.assertRaises(ValueError):
                edit.install(target)
            package = dict(globals())
            exec(target.read_text().replace("from ._muse_edit", "from edit"), package)
            decoder = package["MuseGlimmerDecoderLayer"]
            with patch.dict(os.environ, {}, clear=True):
                model = decoder(None)
            self.assertIsNone(model._muse_edit)
            vector = torch.eye(2)
            with patch.object(edit, "_read", return_value={9: vector}), patch.dict(
                os.environ, GLIMMER_EDIT="example"
            ):
                edited = decoder(SimpleNamespace(hidden_size=6656, num_hidden_layers=52))
            x = torch.tensor([[2, 4]], dtype=torch.bfloat16)
            for layer in model, edited:
                layer.self_attn = lambda positions, hidden_states: hidden_states * 2
            self.assertTrue(torch.equal(model(x), torch.tensor([[30, 54]])))
            self.assertTrue(torch.equal(edited(x), torch.tensor([[14, 15]])))
            self.assertNotIn("_muse_edit", edited.state_dict())

    def test_edit_math(self):
        generator = torch.Generator().manual_seed(412)
        x = torch.randn(3, 6656, generator=generator).bfloat16()
        vector = torch.randn(6656, generator=generator)
        vector /= vector.norm()
        expected = x.double() - torch.outer(x.double() @ vector.double(), vector.double())
        torch.testing.assert_close(edit.project(x, vector), expected.bfloat16())

    def test_fail_closed(self):
        with self.assertRaises(ValueError):
            edit.transform(LAYER.replace("post_attention_layernorm", "new_norm"))
        with tempfile.NamedTemporaryFile() as bad:
            bad.write(bytes(6656 * 104 * 4))
            bad.flush()
            with self.assertRaises(ValueError):
                edit._read(bad.name)


if __name__ == "__main__":
    unittest.main()
