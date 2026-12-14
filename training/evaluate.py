"""Evaluate a PyTorch checkpoint and PFL1 export on the published splits."""

import argparse
from pathlib import Path
import json

import torch

from compare import decode, inputs, forward, measure, validation, tests
from native import Native, compile_c
from trials import load


def evaluate(checkpoint):
    compile_c()
    net = load(checkpoint)
    runtime = Native(checkpoint.with_suffix(".pfl"))
    for split in validation + tests:
        images, boxes, groups = inputs(split)
        fp = decode(forward(net, images), 1.0)
        scores, points = runtime.run(images.permute(0, 2, 3, 1).numpy(), prior=True)
        c = torch.from_numpy(points)
        torch.testing.assert_close(
            c, decode(torch.from_numpy(scores), 1.0), atol=2e-6, rtol=0
        )
        yield dict(
            split=split, fp32=measure(fp, boxes, groups), c=measure(c, boxes, groups)
        )


if __name__ == "__main__":
    torch.set_num_threads(4)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "checkpoint", nargs="?", type=Path, default=Path("model/papillon.pt")
    )
    for result in evaluate(parser.parse_args().checkpoint):
        print(json.dumps(result), flush=True)
