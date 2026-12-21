"""Exercise the patched Triton codec on the target GPU before loading Muse."""
import torch
from vllm.triton_utils import tl, triton
from vllm.v1.attention.ops.triton_reshape_and_cache_flash import _sm86_encode_e4m3
from vllm.v1.attention.ops.triton_unified_attention import _cast_kv_tile


@triton.jit
def codec(src, encoded, decoded, scale):
    i = tl.program_id(0) * 256 + tl.arange(0, 256)
    f = tl.load(src + i)
    tl.store(encoded + i, _sm86_encode_e4m3(f))
    tl.store(decoded + i, _cast_kv_tile((i % 256).to(tl.uint8), f, scale, 1))


def test_codec():
    x = torch.arange(65536, device="cuda", dtype=torch.int32).short().view(torch.bfloat16).float()
    torch.manual_seed(42)
    x = torch.cat([x, torch.randn(262144, device="cuda") * 10])
    packed = torch.empty_like(x, dtype=torch.uint8)
    y = torch.empty_like(x)
    scale = torch.tensor([0.75], device="cuda")
    codec[(x.numel() // 256,)](x, packed, y, scale)
    ref = x.clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)
    assert torch.equal(packed[~x.isnan()], ref[~x.isnan()])
    assert ((packed[x.isnan()] & 127) == 127).all()
    codes = torch.arange(256, device="cuda", dtype=torch.uint8)
    expected = codes.view(torch.float8_e4m3fn).float() * scale
    torch.testing.assert_close(y[:256], expected, rtol=0, atol=0, equal_nan=True)
    print("PASS all BF16 bit patterns, 262144 random floats and all 256 E4M3 codes")


def test_attention():
    from vllm.v1.attention.ops.triton_reshape_and_cache_flash import triton_reshape_and_cache_flash
    from vllm.v1.attention.ops.triton_unified_attention import unified_attention
    from vllm.v1.kv_cache_interface import KVQuantMode

    torch.manual_seed(20)
    device = "cuda"
    key, value = torch.randn(2, 97, 2, 128, device=device, dtype=torch.bfloat16)
    pages = torch.zeros(3, 2, 64, 256, device=device, dtype=torch.uint8)
    k, v = pages.transpose(1, 2).chunk(2, dim=-1)
    slots = torch.cat((torch.arange(128, 192), torch.arange(32), torch.tensor([-1]))).cuda()
    ks, vs = torch.tensor([0.5], device=device), torch.tensor([0.25], device=device)
    triton_reshape_and_cache_flash(key, value, k, v, slots, "fp8", ks, vs)
    for cache, data, scale in ((k, key, ks), (v, value, vs)):
        packed = (data[:-1].float() / scale).to(torch.float8_e4m3fn).view(torch.uint8)
        assert torch.equal(cache[2], packed[:64])
        assert torch.equal(cache[0, :32], packed[64:])
        assert not cache[0, 32:].any() and not cache[1].any()
    q = torch.randn(7, 8, 128, device=device, dtype=torch.bfloat16)
    out = torch.empty_like(q)
    def ints(x):
        return torch.tensor(x, dtype=torch.int32, device=device)
    unified_attention(q, k, v, out, ints([0, 7]), 7, ints([96]), 96, 128**-0.5,
                      True, (-1, -1), ints([[2, 0]]), 0.0, None, ks, vs,
                      kv_quant_mode=KVQuantMode.FP8_PER_TENSOR)
    def unpack(x, scale):
        return (x[:-1].float() / scale).to(torch.float8_e4m3fn).float().repeat_interleave(4, 1) * scale
    logits = torch.einsum("qhd,khd->qhk", q.float(), unpack(key, ks)) * 128**-0.5
    logits.masked_fill_(torch.ones(7, 96, device=device).triu(90).bool()[:, None], -torch.inf)
    ref = torch.einsum("qhk,khd->qhd", logits.softmax(-1), unpack(value, vs))
    torch.testing.assert_close(out.float(), ref, atol=0.005, rtol=0.01)
    print("PASS paged cache write, masked slot and causal grouped-query attention")


if __name__ == "__main__":
    test_codec()
    test_attention()
