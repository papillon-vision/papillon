"""Score an already selected PFL1 model on the COCO val2017 eye-pair subset."""

import argparse
import json
from pathlib import Path
import numpy as np
from native import Native, compile_c
from replay import sources, decode


def score(points, rows):
    return np.array(
        [
            any(x1 <= x < x2 and y1 <= y < y2 for x1, y1, x2, y2 in row["boxes"])
            for (x, y), row in zip(points, rows, strict=True)
        ]
    )


def run(args):
    rows = json.loads(Path("results/coco-val-eyes.json").read_text())
    inputs = sources([rows], [args.images], args.fetch)
    compile_c()
    path = Path("study/coco-val-eyes.npy")
    path.parent.mkdir(exist_ok=True)
    decode(path, rows, inputs)
    frames = np.load(path, mmap_mode="r")

    def hits(model):
        points = Native(model).run(frames, prior=True)[1]
        return score(points.astype(float), rows)

    actual = hits(args.model)
    center = score(np.full((len(rows), 2), 0.5), rows)
    result = dict(photos=len(rows), hits=int(actual.sum()), center=int(center.sum()))
    if args.reference:
        ref = hits(args.reference)
        result.update(
            reference=int(ref.sum()),
            gained=int((actual & ~ref).sum()),
            lost=int((~actual & ref).sum()),
        )
    print(json.dumps(result))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--model", type=Path, default=Path("model/papillon.pfl"))
    p.add_argument("--reference", type=Path)
    run(p.parse_args())
