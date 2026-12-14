"""Smoke-test the release package. Use --model-dir for an external fixture."""

import argparse
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "training")]

from predict import predict  # noqa: E402
from training.native import Native, compile_c  # noqa: E402
from trials import load  # noqa: E402


WEIGHTS = ("papillon.pt", "papillon.pfl")
PUBLIC_RASTERS = {
    "docs/architecture.png",
    "docs/experiments.png",
    "docs/predictions.png",
    "docs/specifications.png",
    "docs/training.png",
    *(
        f"web/examples/{name}"
        for name in (
            "beach.jpg", "burmese.jpg", "camera.png", "cat.jpg", "chelsea.png",
            "crew.jpg", "dog.jpg", "golden.jpg", "person.png", "ride.jpg",
            "shih.png", "tabby.png",
        )
    ),
}
RASTER_SUFFIXES = {
    ".avif", ".bmp", ".dng", ".gif", ".heic", ".heif", ".jpeg", ".jpg",
    ".jxl", ".png", ".raw", ".tif", ".tiff", ".webp",
}
# Split the alternatives so this source does not contain a matching path.
PRIVATE_PATH = re.compile(
    rb"/(?:Users|home)/[^/\s\"'<>]+/|"
    rb"/(?:private/)?var/folders/|"
    rb"[A-Za-z]:(?:\\\\?Users\\\\?|/Users/)|"
    rb"\.\.[/\\\\](?:sunset|work|larger|scratch-train)[/\\\\]",
    re.IGNORECASE,
)


def repository_files():
    if (ROOT / ".git").exists():
        raw = subprocess.check_output(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
            cwd=ROOT,
        )
        yield from (os.fsdecode(name) for name in raw.split(b"\0") if name)
        return

    # Source archives have no Git metadata. Skip local build and data caches.
    ignored = {"__pycache__", ".venv", ".ruff_cache", "build", "study", "dist"}
    for directory, dirs, files in os.walk(ROOT):
        dirs[:] = [name for name in dirs if name not in ignored]
        for name in files:
            path = Path(directory) / name
            if path.suffix not in {".pyc", ".rgb", ".npy"}:
                yield path.relative_to(ROOT).as_posix()


def check_repository():
    for rel in repository_files():
        name = os.fsencode(rel)
        path = ROOT / rel
        local_dir = set(Path(rel).parts[:-1]) & {"sunset", "work", "cache", "larger"}
        if local_dir or PRIVATE_PATH.search(name) or path.is_symlink():
            raise AssertionError(f"Unexpected local path in release: {rel}")
        if not path.exists():
            continue
        content = path.read_bytes()
        if PRIVATE_PATH.search(content):
            raise AssertionError(f"Local path in {rel}")
        signature = content.startswith((b"\xff\xd8\xff", b"\x89PNG", b"GIF8"))
        webp = content.startswith(b"RIFF") and content[8:12] == b"WEBP"
        if (path.suffix.lower() in RASTER_SUFFIXES or signature or webp) and rel not in PUBLIC_RASTERS:
            raise AssertionError(f"Unexpected raster image in release: {rel}")


def check_weights(model_dir):
    metadata = json.loads((model_dir / "metadata.json").read_text())
    for name in WEIGHTS:
        with (model_dir / name).open("rb") as artifact:
            actual = hashlib.file_digest(artifact, "sha256").hexdigest()
        if actual != metadata["sha256"][name]:
            raise AssertionError(f"SHA-256 mismatch for {name}")
    with torch.inference_mode():
        torch.set_num_threads(1)
        logits = load(model_dir / "papillon.pt")(torch.zeros(1, 3, 96, 144))
    assert logits.shape == (1, 1, 12, 18) and torch.isfinite(logits).all()


def check_native(model):
    rgb = np.full((1, 96, 144, 3), 127, dtype=np.uint8)
    out, point = model.run(rgb, prior=True)
    out_again, point_again = model.run(rgb, prior=True)
    np.testing.assert_array_equal(out, out_again)
    np.testing.assert_array_equal(point, point_again)
    assert np.isfinite(out).all() and ((point >= 0) & (point < 1)).all()

    blob = model.blob
    cases = (
        ("short file header", blob[:7], -1),
        ("bad magic", b"X" + blob[1:], -1),
        ("bad layer count", blob[:4] + b"\0" * 4 + blob[8:], -1),
        ("short layer header", blob[:19], -2),
        ("bad input channels", blob[:8] + b"\0" + blob[9:], -3),
        ("short layer payload", blob[:-1], -4),
        ("invalid residual", blob[:13] + b"\1" + blob[14:], -6),
        ("non-finite scale", blob[:20] + b"\0\0\xc0\x7f" + blob[24:], -7),
        ("trailing bytes", blob + b"\0", -8),
    )
    for name, candidate, expected in cases:
        status = model.lib.pfl_run(
            candidate, len(candidate), rgb.ctypes.data, model.work, out.ctypes.data
        )
        assert status == expected, f"{name}: expected {expected}, got {status}"

    scores = (ct.c_float * 216)(*([-100.0] * 216))
    xy = (ct.c_float * 2)()
    scores[3 * 18 + 14] = 100.0
    assert model.lib.pfl_point_prior(scores, xy) == 0
    np.testing.assert_allclose(list(xy), (14.5 / 18, 3.5 / 12), rtol=1e-6)
    scores[0] = float("nan")
    assert model.lib.pfl_point_prior(scores, xy) == -2


class FixedPoint:
    """Return a known padded-input point to test source-image geometry."""

    def __init__(self, x, y):
        self.point = np.array([[x, y]])

    def run(self, frame, prior=False):
        assert prior and frame.shape == (1, 96, 144, 3)
        np.testing.assert_array_equal(frame[0, 48, 72], (20, 40, 60))
        np.testing.assert_array_equal(frame[0, 0, 0], (127, 127, 127))
        return None, self.point


def check_coordinates(directory):
    portrait = directory / "portrait.png"
    landscape = directory / "landscape.png"
    Image.new("RGB", (80, 160), (20, 40, 60)).save(portrait)
    Image.new("RGB", (240, 80), (20, 40, 60)).save(landscape)
    assert predict(FixedPoint(0.375, 0.75), portrait) == {
        "x": 0.125, "y": 0.75, "in_frame": True,
    }
    assert predict(FixedPoint(0.625, 0.375), landscape) == {
        "x": 0.625, "y": 0.25, "in_frame": True,
    }
    assert predict(FixedPoint(0.125, 0.75), portrait) == {
        "x": -0.625, "y": 0.75, "in_frame": False,
    }


def check_predictor(model_path):
    with tempfile.TemporaryDirectory() as temp:
        directory = Path(temp)
        shutil.copy(ROOT / "runtime.c", directory)
        shutil.copy(ROOT / "runtime.h", directory)
        previous = Path.cwd()
        try:
            os.chdir(directory)
            compile_c()
            check_native(Native(model_path))
            check_coordinates(directory)
            example = ROOT / "web/examples/cat.jpg"
            model = Native(model_path)
            expected = predict(model, example)
            assert expected == predict(model, example)
            output = subprocess.check_output(
                [sys.executable, str(ROOT / "predict.py"), str(example), "--model", str(model_path)]
            )
            assert json.loads(output) == expected
        finally:
            os.chdir(previous)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=ROOT / "model")
    model_dir = parser.parse_args().model_dir.resolve()
    check_repository()
    check_weights(model_dir)
    check_predictor(model_dir / "papillon.pfl")
    print("Release smoke checks passed.")


if __name__ == "__main__":
    main()
