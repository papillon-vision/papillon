"""Replay scenario benchmarks for the selected Papillon C checkpoint."""

import argparse
import csv
import hashlib
import json
import platform
import subprocess
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, __version__ as pillow_version, features

from native import Native
from prepare import decode
from replay import batches, cache_file, sources
from subsets import key


MODEL = Path("model/papillon.pfl")
MODEL_SHA256 = "4642e7b846719ae93033c639e4dc3d83727bfa684fffed19cc8e5a58bc2e3b97"
CORE = ("unseen", "field", "blind")
MANIFESTS = {
    **{name: Path(f"data/{name}.json") for name in (*CORE, "heads", "pets-test")},
    "coco-val-eyes": Path("results/coco-val-eyes.json"),
}
MIXED_PETS = Path("results/mixed-pets.json")
EXPECTED_PHOTOS = {
    "unseen": 1800,
    "field": 1800,
    "blind": 3600,
    "heads": 54,
    "pets-test": 369,
    "coco-val-eyes": 1477,
}
CORE_SCENARIOS = {
    "face": "face",
    "group": "group",
    "pet": "pet",
    "mixed": "mixed-face",
    "partial": "partial-pet",
}
DARK_SCENARIO = "unseen-synthetic-dark"
SCENARIOS = (
    ("core-7200", 7200),
    ("face", 2250),
    ("group", 1600),
    ("pet", 2250),
    ("mixed-face", 550),
    ("mixed-pet", 550),
    ("mixed-either", 550),
    ("partial-pet", 550),
    ("heads-54", 54),
    ("oxford-pet-heads", 369),
    ("coco-val2017-eye-pairs", 1477),
    ("unseen-clean", 1800),
    (DARK_SCENARIO, 1800),
)
SEPARATE_SCENARIOS = {
    "heads": "heads-54",
    "pets-test": "oxford-pet-heads",
    "coco-val-eyes": "coco-val2017-eye-pairs",
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load_manifests():
    manifests, hashes = {}, {}
    seen = set()
    for name, path in MANIFESTS.items():
        raw = path.read_bytes()
        rows = json.loads(raw)
        ids = {key(row) for row in rows}
        if len(rows) != EXPECTED_PHOTOS[name] or len(ids) != len(rows) or seen & ids:
            raise ValueError(f"Unexpected count or duplicate image in {path}")
        seen.update(ids)
        manifests[name] = rows
        hashes[str(path)] = digest(raw)

    raw = MIXED_PETS.read_bytes()
    rows = json.loads(raw)
    pet_boxes = {key(row): row["boxes"] for row in rows}
    expected_pets = {
        key(row)
        for name in CORE
        for row in manifests[name]
        if row["group"] == "mixed"
    }
    if len(rows) != len(pet_boxes) or pet_boxes.keys() != expected_pets:
        raise ValueError(f"Image IDs in {MIXED_PETS} must match the mixed subset")
    for boxes in pet_boxes.values():
        if not boxes or not all(
            0 <= l < r <= 1 and 0 <= t < b <= 1 for l, t, r, b in boxes
        ):
            raise ValueError(f"Invalid box in {MIXED_PETS}")
    hashes[str(MIXED_PETS)] = digest(raw)
    return manifests, pet_boxes, hashes


def hit(point, boxes):
    x, y = map(float, point)
    return any(
        left <= x < right and top <= y < bottom for left, top, right, bottom in boxes
    )


def byte_range(values):
    return np.rint(values).clip(0, 255).astype(np.uint8)


def dark_frame(row, root):
    raw = cache_file(root, row).read_bytes()
    if digest(raw) != row["sha256"]:
        raise ValueError(f"JPEG checksum mismatch for {key(row)}")
    with Image.open(BytesIO(raw)) as source:
        photo = ImageOps.exif_transpose(source).convert("RGB")
    frame_size = (720, 480)
    resized = ImageOps.contain(photo, frame_size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", frame_size, (127, 127, 127))
    origin = ((720 - resized.width) // 2, (480 - resized.height) // 2)
    canvas.paste(resized, origin)

    # Full-range BT.601 luma and top-left samples from each 2 × 2 chroma block.
    red, green, blue = np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1)
    y = byte_range(0.299 * red + 0.587 * green + 0.114 * blue)
    r, g, b = (channel[::2, ::2] for channel in (red, green, blue))
    cb = byte_range(128 + (-0.168736 * r - 0.331264 * g + 0.5 * b))
    cr = byte_range(128 + (0.5 * r - 0.418688 * g - 0.081312 * b))

    generator = np.random.Generator(np.random.PCG64(int(row["sha256"][:8], 16)))
    noise = generator.standard_normal(y.shape, dtype=np.float32)
    dark_y = byte_range(y.astype(np.float64) / 4 + 3 + noise * 5).astype(np.float32)
    chroma = (
        byte_range(128 + (plane.astype(np.float32) - 128) / 4) for plane in (cb, cr)
    )
    u, v = (
        plane.repeat(2, axis=0).repeat(2, axis=1).astype(np.float32) - 128
        for plane in chroma
    )
    rgb = np.empty((480, 720, 3), dtype=np.float32)
    rgb[:, :, 0] = dark_y + 1.402 * v
    rgb[:, :, 1] = dark_y - 0.344136 * u - 0.714136 * v
    rgb[:, :, 2] = dark_y + 1.772 * u
    image = Image.fromarray(byte_range(rgb))
    return np.array(image.resize((144, 96), Image.Resampling.BOX))


def record(stats, scenario, succeeded):
    photos, hits = stats[scenario]
    stats[scenario] = photos + 1, hits + int(succeeded)


def score(args):
    if digest(MODEL.read_bytes()) != MODEL_SHA256:
        raise ValueError(f"Checkpoint checksum mismatch for {MODEL}")
    manifests, pet_boxes, hashes = load_manifests()
    locations = sources(list(manifests.values()), args.images, args.fetch)
    runtime = Native(MODEL)
    stats = dict.fromkeys((name for name, _ in SCENARIOS), (0, 0))

    with ThreadPoolExecutor(4) as workers:
        for split, rows in manifests.items():
            with_dark = args.include_dark and split == "unseen"
            for batch in batches(rows, size=64):
                roots = [locations[key(row)] for row in batch]
                clean = np.stack(list(workers.map(decode, batch, roots)))
                points = runtime.run(clean, prior=True)[1]
                for row, point in zip(batch, points, strict=True):
                    primary = hit(point, row["boxes"])
                    if split in CORE:
                        record(stats, "core-7200", primary)
                        record(stats, CORE_SCENARIOS[row["group"]], primary)
                        if split == "unseen":
                            record(stats, "unseen-clean", primary)
                        if row["group"] == "mixed":
                            animal = hit(point, pet_boxes[key(row)])
                            record(stats, "mixed-pet", animal)
                            record(stats, "mixed-either", primary or animal)
                    else:
                        record(stats, SEPARATE_SCENARIOS[split], primary)
                if with_dark:
                    dark = np.stack(list(workers.map(dark_frame, batch, roots)))
                    points = runtime.run(dark, prior=True)[1]
                    for row, point in zip(batch, points, strict=True):
                        record(stats, DARK_SCENARIO, hit(point, row["boxes"]))

    results = []
    for name, expected in SCENARIOS:
        if name == DARK_SCENARIO and not args.include_dark:
            continue
        photos, hits = stats[name]
        if photos != expected:
            raise ValueError(f"Expected {expected} photos in {name}, found {photos}")
        results.append(
            {"scenario": name, "photos": photos, "hits": hits, "percent": round(100 * hits / photos, 2)}
        )
    if sum(stats[name][1] for name in CORE_SCENARIOS.values()) != stats["core-7200"][1]:
        raise ValueError("Core hits must equal the sum of the five primary groups")

    return {
        "model": "Papillon refine_heads C",
        "model_sha256": MODEL_SHA256,
        "runtime_sha256": digest(Path("runtime.c").read_bytes()),
        "runtime_header_sha256": digest(Path("runtime.h").read_bytes()),
        "decoder": "pfl_point_prior",
        "environment": {
            "architecture": platform.machine(),
            "compiler": subprocess.check_output(["clang", "--version"], text=True).splitlines()[0],
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pillow": pillow_version,
            "jpeg": features.version_codec("jpg"),
            "libjpeg_turbo": features.version_feature("libjpeg_turbo"),
        },
        "manifest_sha256": hashes,
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--images", required=True, action="append", type=Path,
        help="JPEG cache, repeat to search additional caches",
    )
    parser.add_argument(
        "--fetch", action="store_true", help="download missing JPEGs to the first cache"
    )
    parser.add_argument(
        "--include-dark", action="store_true",
        help="also score simulated low light on the 1,800 Unseen photos",
    )
    parser.add_argument(
        "--output", type=Path, help="existing directory for scenarios.json and scenarios.csv"
    )
    args = parser.parse_args()
    if args.output and not args.output.is_dir():
        parser.error("--output must be an existing directory")
    result = score(args)
    report = json.dumps(result, indent=2) + "\n"
    if args.output:
        (args.output / "scenarios.json").write_text(report, encoding="utf-8")
        with (args.output / "scenarios.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=("scenario", "photos", "hits", "percent"), lineterminator="\n")
            writer.writeheader()
            for row in result["results"]:
                writer.writerow({**row, "percent": f"{row['percent']:.2f}"})
    print(report, end="")


if __name__ == "__main__":
    main()
