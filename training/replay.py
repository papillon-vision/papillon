"""Rebuild Papillon data from the published manifests. Run from the repository root."""

import argparse
import hashlib
import json
import os
import re
import tarfile
import tempfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import calibration
import numpy as np
import prepare
from subsets import DATA, SHAPE, audit, key, read_pool

CLEAN = Path("clean")
CALIBRATION = CLEAN / "calibration.json"
SOURCES = {
    "train": "https://open-images-dataset.s3.amazonaws.com/train/",
    "validation": "https://open-images-dataset.s3.amazonaws.com/validation/",
    "coco-train": "https://s3.amazonaws.com/images.cocodataset.org/train2017/",
    "coco-val": "https://s3.amazonaws.com/images.cocodataset.org/val2017/",
}
OXFORD = "https://thor.robots.ox.ac.uk/~vgg/data/pets/images.tar.gz"
LIMIT = 32 * 1024 * 1024


@contextmanager
def new_file(target):
    """Publish complete files without replacing existing paths."""
    with tempfile.TemporaryDirectory(dir=target.parent) as folder:
        temp = Path(folder) / target.name
        yield temp
        os.link(temp, target)


def cache_file(root, row):
    source, name = key(row)
    return root / source / (name + ".jpg")


def save_jpeg(root, row, data):
    path = cache_file(root, row)
    if len(data) > LIMIT or hashlib.sha256(data).hexdigest() != row["sha256"]:
        raise ValueError(f"Unexpected bytes for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.parent.is_symlink():
        raise ValueError(f"Refusing to write through {path.parent}")
    with new_file(path) as temp:
        temp.write_bytes(data)


def fetch_oxford(root, rows):
    wanted = {f"images/{row['id']}.jpg": row for row in rows}
    # Only read regular files with names listed in the manifest.
    with urllib.request.urlopen(OXFORD, timeout=90) as response:
        with tarfile.open(fileobj=response, mode="r|gz") as archive:
            for member in archive:
                if member.name not in wanted:
                    continue
                if not member.isfile() or not 0 < member.size <= LIMIT:
                    raise ValueError(f"Invalid Oxford archive member {member.name}")
                with archive.extractfile(member) as stream:
                    save_jpeg(root, wanted.pop(member.name), stream.read(LIMIT + 1))
                if not wanted:
                    return
    raise ValueError(f"Missing Oxford file {next(iter(wanted))}")


def batches(rows, size=128):
    for start in range(0, len(rows), size):
        yield rows[start : start + size]


def sources(manifests, roots, fetch):
    patterns = {
        "train": r"[0-9a-f]{16}",
        "validation": r"[0-9a-f]{16}",
        "coco-train": r"[0-9]{12}",
        "coco-val": r"[0-9]{12}",
        "oxford": r"[A-Za-z_]+_[0-9]+",
    }
    records = {}
    for rows in manifests:
        for row in rows:
            source, name = key(row)
            if source not in patterns or not re.fullmatch(patterns[source], name):
                raise ValueError(f"Invalid image ID {source}/{name}")
            previous = records.setdefault(key(row), row)
            if previous["sha256"] != row["sha256"] or not re.fullmatch(
                "[a-f0-9]{64}", row["sha256"]
            ):
                raise ValueError(f"Invalid or conflicting hash for {source}/{name}")

    locations = {}
    missing, pets = [], []
    for item, row in records.items():
        for root in roots:
            if cache_file(root, row).is_file():
                locations[item] = root
                break
        else:
            locations[item] = roots[0]
            (pets if row["source"] == "oxford" else missing).append(row)
    if (missing or pets) and not fetch:
        first = cache_file(roots[0], (missing or pets)[0])
        raise FileNotFoundError(
            f"{len(missing) + len(pets)} missing JPEGs, including {first}. "
            "Supply a cache or enable --fetch."
        )
    if pets:
        print(f"Streaming Oxford archive for {len(pets)} images", flush=True)
        fetch_oxford(roots[0], pets)

    def download(row):
        url = SOURCES[row["source"]] + row["id"] + ".jpg"
        with urllib.request.urlopen(url, timeout=45) as response:
            save_jpeg(roots[0], row, response.read(LIMIT + 1))

    with ThreadPoolExecutor(4) as workers:
        count = 0
        for batch in batches(missing):
            list(workers.map(download, batch))
            count += len(batch)
            print(f"Downloaded {count}/{len(missing)} individual JPEGs", flush=True)
    return locations


@contextmanager
def array(path, n):
    """Validate an existing array or create a new one under a temporary name."""
    shape = (n, *SHAPE)
    verify = path.exists()
    if verify:
        if path.suffix == ".npy":
            frames = np.load(path, mmap_mode="r")
        else:
            _, frames = read_pool(path.parent)
        if frames.dtype != np.uint8 or frames.shape != shape:
            raise ValueError(f"Wrong array layout in {path}")
        yield frames, True
    else:
        with new_file(path) as temp:
            create = np.lib.format.open_memmap if path.suffix == ".npy" else np.memmap
            frames = create(temp, mode="w+", dtype=np.uint8, shape=shape)
            yield frames, False
            frames.flush()
    print(path, shape, "verified" if verify else "created", flush=True)


def decode(path, rows, locations):
    by_root = {}
    for i, row in enumerate(rows):
        by_root.setdefault(locations[key(row)], []).append(i)
    with array(path, len(rows)) as (frames, verify), ThreadPoolExecutor(4) as workers:
        for root, indices in by_root.items():
            # prepare.decode reads one cache at a time and checks the JPEG SHA-256.
            from functools import partial

            for batch in batches(indices):
                decoded = workers.map(
                    partial(prepare.decode, source=root), (rows[i] for i in batch)
                )
                for i, image in zip(batch, decoded, strict=True):
                    if verify:
                        if not np.array_equal(frames[i], image):
                            raise ValueError(f"{path} differs at row {i}")
                    else:
                        frames[i] = image


def replay(roots, fetch):
    splits = {
        p.with_suffix(".npy"): json.loads(p.read_text())
        for p in sorted(DATA.glob("*.json"))
    }
    full = json.loads((CLEAN / "pool.json").read_text())
    pools = {
        CLEAN / name: json.loads((CLEAN / name / "pool.json").read_text())
        for name in ("25k", "50k", "curated")
    }
    fixed = [tuple(k) for k in json.loads(CALIBRATION.read_text())]
    lookup = {key(row): i for i, row in enumerate(full)}
    if len(lookup) != len(full) or not set(fixed) <= lookup.keys():
        raise ValueError("Duplicate training IDs or missing calibration IDs")
    ids = {}
    for folder, rows in pools.items():
        ids[folder] = [lookup[key(r)] for r in rows]
        unique = set(ids[folder])
        if len(unique) != len(rows) or any(lookup[k] not in unique for k in fixed):
            raise ValueError(f"Duplicate or missing calibration rows in {folder}")
        if any(full[i] != r for i, r in zip(ids[folder], rows, strict=True)):
            raise ValueError(f"Subset metadata differs in {folder}")
    if not set(ids[CLEAN / "25k"]) <= set(ids[CLEAN / "50k"]):
        raise ValueError("Training subsets are not nested")

    locations = sources([*splits.values(), full], roots, fetch)
    for path, rows in splits.items():
        decode(path, rows, locations)
    decode(CLEAN / "pool.rgb", full, locations)
    _, frames = read_pool(CLEAN)
    audit(full, frames)
    if not np.array_equal(
        calibration.samples(CALIBRATION), frames[[lookup[k] for k in fixed]]
    ):
        raise ValueError("Calibration mismatch")
    for folder, indices in ids.items():
        with array(folder / "pool.rgb", len(indices)) as (dest, verify):
            for j, i in enumerate(indices):
                if verify:
                    if not np.array_equal(dest[j], frames[i]):
                        raise ValueError(f"{folder} differs at row {j}")
                else:
                    dest[j] = frames[i]
    print(
        "Verified training and held-out splits, subset membership and 320 calibration frames."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True, help="primary JPEG cache")
    parser.add_argument("--extra", type=Path, help="read-only fallback cache")
    parser.add_argument(
        "--fetch", action="store_true", help="download missing JPEGs to --images"
    )
    args = parser.parse_args()
    replay([args.images] + ([args.extra] if args.extra else []), args.fetch)
