"""Run one JPEG or PNG through the standalone model and print the source coordinates."""

import argparse
import json
from pathlib import Path

from training.native import Native, compile_c
from training.photo import coordinates, prepare


def predict(model, path):
    frame, offset, wh = prepare(path)
    xy = model.run(frame, prior=True)[1][0]
    return coordinates(xy, offset, wh)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("image", type=Path)
    p.add_argument("--model", type=Path)
    args = p.parse_args()
    if not args.model:
        args.model = Path("model/papillon.pfl")
    compile_c()
    print(json.dumps(predict(Native(args.model), args.image)))
