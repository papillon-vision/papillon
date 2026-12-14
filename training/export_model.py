"""Fold BN, then calibrate the standalone model using training images only."""

import argparse
import struct
from pathlib import Path

import torch
from torch import nn
from train import Block, norm
from trials import load


def layers(net):
    for m in net:
        if isinstance(m, Block):
            yield m.path[0][0], m.path[0][1], False
            yield m.path[1], m.path[2], True
        elif isinstance(m, nn.Conv2d):
            yield m, None, False
        else:
            yield m[0], m[1], False


def arrays(op, bn):
    w = op.weight.detach()
    bias = torch.zeros(w.shape[0]) if op.bias is None else op.bias.detach()
    if bn is not None:
        m = bn.weight.detach() / torch.sqrt(bn.running_var + bn.eps)
        bias = (bias - bn.running_mean) * m + bn.bias.detach()
        w = w * m[:, None, None, None]
    return w, bias


@torch.no_grad()
def export(path, samples, out):
    net = load(path)
    ops = list(layers(net))
    x = norm(samples)
    before = 1 / 128
    records = []
    residual = None
    skipscale = 0.0
    for i, (op, bn, skip) in enumerate(ops):
        final = i == len(ops) - 1
        k, stride, pad = op.kernel_size[0], op.stride[0], op.padding[0]
        w, bias = arrays(op, bn)
        y = op(x)
        if bn is not None:
            y = bn(y)
        if skip:
            y = y + residual
        if not final:
            y = y.relu()
        if i + 1 < len(ops) and ops[i + 1][2]:
            residual = x
            skipscale = before
        w = w.permute(0, 2, 3, 1).contiguous().reshape(w.shape[0], -1)
        step = w.abs().amax(1).clamp_min(1e-10) / 127
        q = (w / step[:, None]).round().clamp(-127, 127).to(torch.int8)
        after = (
            1.0
            if final
            else max(0.01, float(torch.quantile(y.flatten(), 0.99995))) / 255
        )
        record = struct.pack(
            "<8Bf",
            op.in_channels,
            op.out_channels,
            k,
            stride,
            pad,
            int(skip),
            int(final),
            0,
            skipscale / after if skip else 0.0,
        )
        coeff = torch.stack([step * before / after, bias / after], dim=1)
        records.append(
            record + coeff.numpy().astype("<f4").tobytes() + q.numpy().tobytes()
        )
        x = y
        before = after
    assert torch.allclose(net(norm(samples)), x, atol=1e-5)
    blob = struct.pack("<4sI", b"PFL1", len(ops)) + b"".join(records)
    out.write_bytes(blob)
    print(out, len(blob), "bytes")


if __name__ == "__main__":
    torch.set_num_threads(3)
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--calibration", type=Path)
    args = p.parse_args()
    from calibration import samples

    images = samples(args.calibration)
    export(
        args.checkpoint,
        torch.from_numpy(images).permute(0, 3, 1, 2),
        args.checkpoint.with_suffix(".pfl"),
    )
