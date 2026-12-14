"""Keep calibration examples in every subset, replacing excluded IDs by split."""

import json
from pathlib import Path

import numpy as np


def key(row):
    return row["source"], row["id"]


def select(available=None):
    rng = np.random.default_rng(164)
    for split, n in [("train", 192), ("pets-train", 96), ("extra", 32)]:
        rows = json.loads(Path(f"data/{split}.json").read_text())
        ids = list(rng.choice(len(rows), n, replace=False))
        if available is not None:
            keep = set(ids)
            reserve = (
                i for i, r in enumerate(rows) if i not in keep and key(r) in available
            )
            for j, i in enumerate(ids):
                if key(rows[i]) not in available:
                    ids[j] = next(reserve)
        for i in ids:
            yield split, int(i), key(rows[i])


def samples(manifest=None):
    if manifest:
        chosen = json.loads(Path(manifest).read_text())
        if len(chosen) != 320 or len({tuple(k) for k in chosen}) != 320:
            raise ValueError("Expected 320 unique calibration IDs")
        images = {}
        for name in ("train", "pets-train", "extra"):
            rows = json.loads(Path(f"data/{name}.json").read_text())
            frames = np.load(f"data/{name}.npy", mmap_mode="r")
            images.update(
                (key(r), frame) for r, frame in zip(rows, frames, strict=True)
            )
        return np.stack([images[tuple(k)] for k in chosen])
    arrays = {
        s: np.load(f"data/{s}.npy", mmap_mode="r")
        for s in ("train", "pets-train", "extra")
    }
    return np.stack([arrays[s][i] for s, i, _ in select()])
