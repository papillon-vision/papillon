"""Audit a training pool and build nested, stratified subsets."""

import hashlib
import json
from pathlib import Path

import numpy as np

DATA = Path("data")
SHAPE = (96, 144, 3)


def key(row):
    return row["source"], row["id"]


def read_pool(path):
    rows = json.loads((path / "pool.json").read_text())
    rgb = path / "pool.rgb"
    if rgb.stat().st_size != len(rows) * 41472:
        raise ValueError(f"Wrong RGB length in {path}")
    return rows, np.memmap(rgb, mode="r", dtype="uint8", shape=(len(rows), *SHAPE))


def audit(rows, frames):
    seen = [set(), set(), set()]

    def check(row, frame):
        for index, value in zip(
            seen, (key(row), row["sha256"], hashlib.sha256(frame).digest())
        ):
            if value in index:
                raise ValueError(f"Duplicate or split overlap: {key(row)}")
            index.add(value)

    for split in (
        "select",
        "pets-val",
        "unseen",
        "field",
        "blind",
        "pets-test",
        "heads",
        "guard-oi",
    ):
        meta = json.loads((DATA / f"{split}.json").read_text())
        images = np.load(DATA / f"{split}.npy", mmap_mode="r")
        for row, frame in zip(meta, images, strict=True):
            check(row, frame)
    for row, frame in zip(rows, frames, strict=True):
        check(row, frame)
        if not row["boxes"] or not all(
            0 <= x < u <= 1 and 0 <= y < v <= 1 for x, y, u, v in row["boxes"]
        ):
            raise ValueError(f"Invalid box: {key(row)}")


def calibration(rows, frames):
    from calibration import select

    lookup = {key(r): i for i, r in enumerate(rows)}
    images = {
        s: np.load(DATA / f"{s}.npy", mmap_mode="r")
        for s in ("train", "pets-train", "extra")
    }
    required = set()
    for split, j, k in select(lookup):
        i = lookup[k]
        if not np.array_equal(images[split][j], frames[i]):
            raise ValueError("Calibration pixel mismatch")
        required.add(i)
    if len(required) != 320:
        raise ValueError("Missing calibration samples")
    return required
