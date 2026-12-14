"""Single-pass point decoding and box metrics."""

import json

import numpy as np
import torch
from train import dataset, norm
from trials import D

validation = ["select", "pets-val"]
tests = ["unseen", "field", "blind", "guard-oi", "pets-test", "heads"]


def decode(logits, center=0):
    loc = (
        torch.stack([torch.arange(216) % 18, torch.arange(216) // 18], 1).float() + 0.5
    )
    dimensions = torch.tensor([18.0, 12.0])
    prior = ((loc / dimensions - 0.5) * 2).square().sum(1)
    peak = (logits - center * prior).argmax(1)
    window = (loc[None] - loc[peak, None, :]).abs().amax(2) <= 1
    prob = (logits * 1.3).masked_fill(~window, -torch.inf).softmax(1)
    return (prob @ loc) / dimensions


@torch.inference_mode()
def forward(net, x):
    return torch.cat([net(norm(batch)).flatten(1) for batch in x.split(64)])


def hit(points, boxes):
    return (
        ((points[:, None] >= boxes[:, :, :2]) & (points[:, None] < boxes[:, :, 2:]))
        .all(2)
        .any(1)
    )


def measure(points, b, groups):
    h = hit(points, b)
    return dict(
        n=len(b),
        hits=int(h.sum()),
        groups={
            g: [int(h[groups == g].sum()), int((groups == g).sum())]
            for g in sorted(set(groups))
        },
    )


def inputs(key):
    x, b = dataset(D, key)
    g = np.array([r["group"] for r in json.loads((D / (key + ".json")).read_text())])
    return x, b, g
