"""Group-local GPTQ for Swift's shared experts. No changes to the qbin."""

import argparse
from pathlib import Path

import torch
from reference import LENGTH, PREFIX, ROOT, Checkpoint


def factors(inputs, damp=0.05):
    cols = inputs.shape[-1]
    x = inputs.float().reshape(-1, cols // 128, 128).transpose(0, 1)
    h = x.transpose(1, 2) @ x
    diag = h.diagonal(dim1=1, dim2=2)
    diag.add_(damp * diag.mean(-1, keepdim=True).clamp_min(1e-8))
    u = torch.linalg.cholesky(
        torch.cholesky_inverse(torch.linalg.cholesky(h)), upper=True
    )
    return u.contiguous()


def quantize(weight, inputs, damp=0.05):
    # Batched over independent 128-column Hessian blocks, sharing a factor
    # across all output rows. Round the scale to the engine's actual FP16.
    rows = weight.shape[0]
    w = weight.float().reshape(rows, -1, 128).permute(1, 2, 0).contiguous()
    u = factors(inputs, damp)
    scales = (w.abs().amax(1) / 7).clamp_min(1e-6).half()
    scale = scales.float()
    codes = torch.empty_like(w, dtype=torch.int8)
    for i in range(128):
        q = (w[:, i] / scale).round().clamp_(-8, 7)
        codes[:, i] = q
        if i < 127:
            error = (w[:, i] - q * scale) / u[:, i, i, None]
            w[:, i + 1 :].addcmul_(u[:, i, i + 1 :, None], error[:, None, :], value=-1)
    q = codes.permute(2, 0, 1).contiguous()
    s = scales.T.contiguous()
    return q, s


def pack(q):
    nibbles = (q + 8).byte()
    return nibbles[..., ::2] | (nibbles[..., 1::2] << 4)


@torch.inference_mode()
def calibrate(root, out, layers):
    torch.set_num_threads(4)
    ckpt = Checkpoint(root)
    errors = torch.zeros(3, dtype=torch.double)
    with (out / "shared.tmp").open("wb") as f:
        for i in range(layers):
            x = torch.load(out / f"inputs-{i}.pt", weights_only=True).float()
            train, test = x[:-LENGTH], x[-LENGTH:]
            if len(train) == 0 or not x.isfinite().all():
                raise ValueError("Invalid calibration data")

            def project(name, inputs, variants, i=i):
                weight = ckpt.read(
                    PREFIX + f"layers.{i}.mlp.shared_expert.{name}_proj.weight"
                ).float()
                q, s = quantize(weight, inputs)
                pack(q).numpy().tofile(f)
                s.numpy().tofile(f)
                grouped = weight.view(*q.shape)
                normalized = grouped * s.float().reciprocal().unsqueeze(-1)
                rtn = (normalized.abs() + 0.5).floor().copysign(normalized).clamp(-8, 7)
                matrices = [weight] + [
                    (v * s.float().unsqueeze(-1)).view_as(weight) for v in (rtn, q)
                ]
                return [a @ b.T for a, b in zip(variants, matrices)], weight

            gate, g = project("gate", train, [test] * 3)
            up, u = project("up", train, [test] * 3)
            hidden = torch.nn.functional.silu(train @ g.T) * (train @ u.T)
            outputs, _ = project(
                "down",
                hidden,
                [torch.nn.functional.silu(a) * b for a, b in zip(gate, up)],
            )
            errors += torch.tensor(
                [outputs[0].square().sum()]
                + [(v - outputs[0]).square().sum() for v in outputs[1:]]
            )
            print(
                "layer",
                i,
                "cumulative relative MSE (RTN, GPTQ)",
                (errors[1:] / errors[0]).tolist(),
                flush=True,
            )
    (out / "shared.tmp").replace(out / "shared.w4")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--layers", type=int, default=40)
    args = parser.parse_args()
    calibrate(args.root, args.out, args.layers)
