"""Train an independent focus-location CNN on 144 x 96 RGB images."""

import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def conv(inp, out, k, stride=1, pad=0):
    return nn.Sequential(
        nn.Conv2d(inp, out, k, stride, pad, bias=False), nn.BatchNorm2d(out), nn.ReLU()
    )


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.path = nn.Sequential(
            conv(width, width, 3, pad=1),
            nn.Conv2d(width, width, 1, bias=False),
            nn.BatchNorm2d(width),
        )

    def forward(self, x):
        return F.relu(x + self.path(x))


def network():
    return nn.Sequential(
        conv(3, 16, 4, 4),
        conv(16, 32, 4, 2, 1),
        *[Block(32) for _ in range(4)],
        nn.Conv2d(32, 1, 1),
    )


def dataset(folder, name):
    labels = json.loads((folder / (name + ".json")).read_text())
    x = torch.from_numpy(np.load(folder / (name + ".npy"))).permute(0, 3, 1, 2)
    assert x.shape == (len(labels), 3, 96, 144)
    box = torch.zeros(len(labels), max(len(r["boxes"]) for r in labels), 4)
    for n, r in enumerate(labels):
        box[n, : len(r["boxes"])] = torch.tensor(r["boxes"])
    return x, box


def norm(x):
    return (x.float() - 127.5) / 64.0


def augment(x, box):
    b = len(x)
    center = (box[:, :, :2] + box[:, :, 2:]) * 0.5
    size = box[:, :, 2:] - box[:, :, :2]
    flip = torch.where(torch.rand(b, 1) < 0.5, -1.0, 1.0)
    factor = torch.cat([flip, torch.ones_like(flip)], dim=-1) * (
        0.86 + 0.34 * torch.rand(b, 1)
    )
    shift = (torch.rand(b, 2) - 0.5) * 0.22
    pos = (center - 0.5) * factor[:, None] + 0.5 + shift[:, None]
    good = (
        (size[:, :, 0] > 0)
        & (pos.min(dim=-1).values >= 0)
        & (pos.max(dim=-1).values < 1)
    )
    invalid = ~good.any(1)
    factor[invalid] = 1
    shift[invalid] = 0
    pos[invalid] = center[invalid]
    good[invalid] = size[invalid, :, 0] > 0
    theta = torch.cat(
        [torch.diag_embed(1 / factor), (-2 * shift / factor).unsqueeze(-1)], dim=-1
    )
    img = F.grid_sample(
        x,
        F.affine_grid(theta, x.shape, align_corners=False),
        padding_mode="reflection",
        align_corners=False,
    )
    img = img * torch.empty(b, 1, 1, 1).uniform_(0.72, 1.24) + torch.empty(
        b, 1, 1, 1
    ).uniform_(-0.48, 0.48)
    img = img + torch.empty(b, 3, 1, 1).uniform_(-0.12, 0.12)
    grid = torch.tensor([18.0, 12.0])
    pos = pos * grid
    spread = (size * grid * factor[:, None].abs() * 0.19).clamp(0.56, 1.65)
    gx = (torch.arange(18) + 0.5 - pos[:, :, 0:1]) / spread[:, :, 0:1]
    gy = (torch.arange(12) + 0.5 - pos[:, :, 1:2]) / spread[:, :, 1:2]
    heat = (
        (
            torch.exp(-0.5 * gy.square()).unsqueeze(-1)
            * torch.exp(-0.5 * gx.square()).unsqueeze(-2)
            * good[..., None, None]
        )
        .amax(dim=1)
        .flatten(1)
    )
    return img.clamp(-2, 2), heat / heat.sum(1, keepdim=True).clamp_min(1e-7)


@torch.inference_mode()
def evaluate(net, ds):
    x, box = ds
    net.eval()
    scores = torch.cat([net(norm(v)).cpu().flatten(1) for v in x.split(64)])
    peak = scores.argmax(1)
    a = torch.stack([peak % 18, peak // 18], 1)
    loc = (
        torch.stack([torch.arange(216) % 18, torch.arange(216) // 18], 1).float() + 0.5
    )
    window = (loc[None] - a[:, None] - 0.5).abs().amax(2) <= 1
    prob = (scores * 1.3).masked_fill(~window, -torch.inf).softmax(1)
    pred = (prob @ loc) / torch.tensor([18.0, 12.0])

    def hits(point):
        return int(
            ((point[:, None] >= box[:, :, :2]) & (point[:, None] < box[:, :, 2:]))
            .all(2)
            .any(1)
            .sum()
        )

    return dict(n=len(x), hits=hits(pred), center=hits(torch.full_like(pred, 0.5)))
