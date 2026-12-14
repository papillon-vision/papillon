"""Validate prepared packages and README metrics without downloading images."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys

import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = (
    "core-7200",
    "face",
    "group",
    "pet",
    "mixed-face",
    "mixed-pet",
    "mixed-either",
    "partial-pet",
    "oxford-pet-heads",
    "heads-54",
    "unseen-synthetic-dark",
    "coco-val2017-eye-pairs",
)


def checksum(file):
    return sha256(file.read_bytes()).hexdigest()


def check_table():
    report = json.loads((ROOT / "results/scenarios.json").read_text())
    assert checksum(ROOT / "model/papillon.pfl") == report["model_sha256"]
    assert checksum(ROOT / "runtime.c") == report["runtime_sha256"]
    assert checksum(ROOT / "runtime.h") == report["runtime_header_sha256"]
    for path, expected in report["manifest_sha256"].items():
        assert checksum(ROOT / path) == expected, path
    with (ROOT / "results/scenarios.csv").open() as stream:
        values = {r["scenario"]: r for r in csv.DictReader(stream)}
    for r in report["results"]:
        row = values[r["scenario"]]
        assert int(row["hits"]) == r["hits"] and int(row["photos"]) == r["photos"]
        assert (
            float(row["percent"])
            == r["percent"]
            == round(100 * r["hits"] / r["photos"], 2)
        )
    readme = (ROOT / "README.md").read_text()
    table = readme.split("<!-- results -->")[1].split("<!-- /results -->")[0]
    assert re.findall(r"([0-9]+[.][0-9]+)%", table) == [
        values[k]["percent"] for k in SCENARIOS
    ]


def check_package(folder):
    for name in ("LICENSE", "NOTICE"):
        assert (folder / name).read_bytes() == (ROOT / name).read_bytes()
    assert "license: apache-2.0" in (folder / "README.md").read_text().split("---")[1]
    entries = (folder / "SHA256SUMS").read_text().splitlines()
    for line in entries:
        expected, relative = line.split("  ", 1)
        assert checksum(folder / relative) == expected, relative
    assert (folder / "model/papillon.pfl").read_bytes() == (
        ROOT / "model/papillon.pfl"
    ).read_bytes()


def cli(root, *args):
    return json.loads(subprocess.check_output([sys.executable, *args], cwd=root))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    out = parser.parse_args().folder.resolve()
    model = out / "model"
    check_table()
    check_package(model)
    check_package(out / "space")
    state = torch.load(
        ROOT / "model/papillon.pt", map_location="cpu", weights_only=True
    )["state"]
    restored = load_file(model / "model.safetensors")
    assert state.keys() == restored.keys()
    for key in state:
        torch.testing.assert_close(state[key], restored[key], atol=0, rtol=0)
    c = cli(model, "predict.py", "example.jpg")
    fp = cli(
        model, "training/predict_fp32.py", "example.jpg", "--model", "model.safetensors"
    )
    assert c["in_frame"] and fp["in_frame"]
    assert abs(c["x"] - 0.59716) < 0.001 and abs(c["y"] - 0.3951) < 0.001
    assert fp == cli(ROOT, "training/predict_fp32.py", "web/examples/beach.jpg")
    assert len(list((out / "space/examples").iterdir())) == 12
    assert (out / "space/browser/papillon.wasm").read_bytes() == (
        ROOT / "browser/papillon.wasm"
    ).read_bytes()
    print("Release packages and scenario percentages verified.")


if __name__ == "__main__":
    main()
