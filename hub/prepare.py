"""Create local Hugging Face Model and static Space folders without network access."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import tempfile

import torch
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = (
    "beach.jpg",
    "cat.jpg",
    "person.png",
    "dog.jpg",
    "chelsea.png",
    "crew.jpg",
    "camera.png",
    "golden.jpg",
    "burmese.jpg",
    "ride.jpg",
    "shih.png",
    "tabby.png",
)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def copy(dest, source, target=None):
    path = ROOT / source
    if path.is_symlink() or not path.resolve().is_relative_to(ROOT):
        raise ValueError(source)
    out = dest / (target or source)
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, out)


def model(dest, state):
    for name in (
        "runtime.c",
        "runtime.h",
        "predict.py",
        "docs/architecture.png",
        "web/mark.svg",
        "model/papillon.pfl",
        "examples/focus.c",
    ):
        copy(dest, name)
    for name in (
        "native",
        "photo",
        "predict_fp32",
        "trials",
        "variants",
        "compare",
        "train",
    ):
        copy(dest, f"training/{name}.py")
    copy(dest, "web/examples/beach.jpg", "example.jpg")
    weights = dest / "model.safetensors"
    save_file(
        {k: v.contiguous() for k, v in state.items()},
        weights,
        metadata={"format": "pt"},
    )
    restored = load_file(weights)
    if restored.keys() != state.keys() or any(
        not torch.equal(v, restored[k]) for k, v in state.items()
    ):
        raise ValueError("Tensor round-trip failed")
    requirements = (ROOT / "requirements.txt").read_text().rstrip()
    (dest / "requirements.txt").write_text(requirements + "\nsafetensors==0.8.0\n")
    card = (ROOT / "hub/model.md").read_text()
    text = (ROOT / "README.md").read_text()
    table = text.split("<!-- results -->")[1].split("<!-- /results -->")[0].strip()
    if table not in card:
        raise ValueError("Model card results differ from README")
    (dest / "README.md").write_text(
        card.replace("](../", "](").replace('src="../web/', 'src="web/')
    )


def space(dest):
    dest.mkdir(parents=True, exist_ok=True)
    card = (ROOT / "hub/space.md").read_text()
    (dest / "README.md").write_text(card.replace("](../web/", "](").replace("](../LICENSE)", "](LICENSE)"))
    # Static Spaces redirect WASM and example images to the Hugging Face CDN.
    html = (ROOT / "web/index.html").read_text()
    for directive in ("connect-src", "img-src"):
        local = f"{directive} 'self'"
        if html.count(local) != 1:
            raise ValueError(f"Unexpected {directive} policy")
        html = html.replace(local, local + " https://*.cdn.hf.co")
    (dest / "index.html").write_text(html)
    for name in ("style.css", "mark.svg", "credits.html"):
        copy(dest, "web/" + name, name)
    for name in EXAMPLES:
        copy(dest, "web/examples/" + name, "examples/" + name)
    for name in ("browser/papillon.mjs", "browser/papillon.wasm", "model/papillon.pfl"):
        copy(dest, name)
    script = (ROOT / "web/main.mjs").read_text()
    for path in ("browser/papillon.mjs", "model/papillon.pfl"):
        if script.count("../" + path) != 1:
            raise ValueError(f"Unexpected reference to {path}")
        script = script.replace("../" + path, "./" + path)
    (dest / "main.mjs").write_text(script)


def prepare(out):
    if out.exists():
        raise FileExistsError(out)
    meta = json.loads((ROOT / "model/metadata.json").read_text())
    for name, expected in meta["sha256"].items():
        if digest(ROOT / "model" / name) != expected:
            raise ValueError(f"Checksum mismatch for {name}")
    checkpoint = torch.load(
        ROOT / "model/papillon.pt", map_location="cpu", weights_only=True
    )
    if checkpoint["architecture"] != "overlap":
        raise ValueError("Unexpected architecture")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp) / "hub"
        model(stage / "model", checkpoint["state"])
        space(stage / "space")
        for folder in (stage / "model", stage / "space"):
            for document in ("LICENSE", "NOTICE"):
                copy(folder, document)
            files = sorted(p for p in folder.rglob("*") if p.is_file())
            (folder / "SHA256SUMS").write_text(
                "".join(
                    f"{digest(p)}  {p.relative_to(folder).as_posix()}\n" for p in files
                )
            )
        stage.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    prepare(parser.parse_args().out)
