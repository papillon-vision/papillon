"""Run the Papillon FP32 model on a single image."""

import argparse
import json
from pathlib import Path

import torch

from compare import decode
from photo import coordinates, prepare
from train import norm
from trials import build, load


def load_model(path):
    if path.suffix != ".safetensors":
        return load(path)
    from safetensors.torch import load_file

    net = build("overlap")
    net.load_state_dict(load_file(str(path), device="cpu"), strict=True)
    return net.eval()


@torch.inference_mode()
def predict(net, path):
    frame, offset, size = prepare(path)
    rgb = torch.from_numpy(frame.copy()).permute(0, 3, 1, 2)
    scores = net(norm(rgb)).flatten(1)
    return coordinates(decode(scores, 1.0)[0].numpy(), offset, size)


if __name__ == "__main__":
    torch.set_num_threads(4)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--model", type=Path, default=Path("model/papillon.pt"))
    args = parser.parse_args()
    print(json.dumps(predict(load_model(args.model), args.image)))
