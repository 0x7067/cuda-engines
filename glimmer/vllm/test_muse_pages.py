"""CPU tests for the isolated Muse INT4 cache layout."""
from dataclasses import dataclass
import unittest

from muse_pages import muse_pages


@dataclass(frozen=True)
class Spec:
    row: int
    block_size: int = 64
    page_size_padded: int | None = None

    @property
    def unpadded_page_size_bytes(self):
        return self.row * self.block_size


@dataclass(frozen=True)
class Layer:
    spec: Spec


def layers(draft=True):
    rows = [272] * 13 + [1024] * 39 + [4096] * (5 if draft else 0)
    return {i: Layer(Spec(row)) for i, row in enumerate(rows)}


class PlannerTest(unittest.TestCase):
    def test_shapes(self):
        for draft in (False, True):
            original = layers(draft)
            planned = muse_pages(original)
            self.assertEqual(original, layers(draft))
            self.assertEqual(len(planned), len(original))
            for layer in planned.values():
                spec = layer.spec
                self.assertEqual(spec.page_size_padded, 278528)
                self.assertLessEqual(spec.unpadded_page_size_bytes, spec.page_size_padded)
                self.assertEqual(spec.block_size, {272: 1024, 1024: 256, 4096: 64}[spec.row])
            self.assertEqual(muse_pages(planned), planned)

    def test_wrong_layout(self):
        for spec in (Spec(512), Spec(272, 96)):
            inputs = layers()
            inputs[0] = Layer(spec)
            with self.assertRaises(ValueError):
                muse_pages(inputs)


if __name__ == "__main__":
    unittest.main()
