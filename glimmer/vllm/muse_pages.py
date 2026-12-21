"""Size mixed INT4/BF16 pages for the pinned Muse 30B DFlash-2 worker."""
from collections import Counter
from dataclasses import replace


def muse_pages(layers):
    # Bytes per token for two packed 128-d heads including two fp32
    # scales per head, BF16 sliding attention, and draft attention.
    sizes = {name: layer.spec.unpadded_page_size_bytes // layer.spec.block_size
             for name, layer in layers.items()}
    counts = Counter(sizes.values())
    if counts not in ({272: 13, 1024: 39, 4096: 5}, {272: 13, 1024: 39}):
        raise ValueError(f"Unexpected Muse KV layout: {counts}")
    # 1024 global tokens including scale metadata. Pad only windowed
    # pages to match. Preserve block-size divisibility for prefix reuse.
    tokens = {272: 1024, 1024: 256, 4096: 64}
    page = 1024 * 272
    result = {}
    for name, layer in layers.items():
        n = tokens[sizes[name]]
        if n % layer.spec.block_size:
            raise ValueError(f"Incompatible kernel block for {name}")
        spec = replace(layer.spec, block_size=n, page_size_padded=page)
        if spec.unpadded_page_size_bytes > page:
            raise ValueError(f"Undersized page for {name}")
        result[name] = replace(layer, spec=spec)
    return result
