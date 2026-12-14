"""Run the controlled training series. Selection uses validation frames only."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import torch
from compare import decode, forward, hit, inputs, validation
from native import Native, compile_c
from trials import load

STUDY = Path("study")
POOL = Path("clean")
ARCHES = ("overlap", "base", "aligned", "pyramid", "context")


def digest(path):
    return hashlib.file_digest(path.open("rb"), "sha256").hexdigest()


def validate(name):
    folder = STUDY / name
    pt = folder / "best.pt"
    net = load(pt)
    native = Native(pt.with_suffix(".pfl"))
    config = json.loads((folder / "config.json").read_text())
    result = dict(
        name=name,
        config=config,
        weights={p.name: digest(p) for p in (pt, pt.with_suffix(".pfl"))},
        parameters=sum(p.numel() for p in net.parameters()),
        bytes=len(native.blob),
        workspace=native.size,
        epoch=torch.load(pt, weights_only=True)["epoch"],
    )
    for split in validation:
        x, boxes, _ = inputs(split)
        pred = decode(forward(net, x), 1.0)
        scores, xy = native.run(x.permute(0, 2, 3, 1).numpy(), prior=True)
        points = torch.from_numpy(xy)
        torch.testing.assert_close(
            points, decode(torch.from_numpy(scores), 1.0), rtol=0, atol=2e-6
        )
        result[split] = dict(
            n=len(x), fp32=int(hit(pred, boxes).sum()), c=int(hit(points, boxes).sum())
        )
    for kind in ("fp32", "c"):
        result[kind] = sum(
            weight * result[s][kind] / result[s]["n"]
            for s, weight in zip(validation, (0.75, 0.25), strict=True)
        )
    print(name, result["fp32"], result["c"], flush=True)
    return result


def train(
    name, arch, pool=POOL, epochs=10, lr=0.003, initial=None, weight=1.0, seed=143
):
    STUDY.mkdir(exist_ok=True)
    folder = STUDY / name
    args = [
        name,
        "--pool",
        str(pool),
        "--arch",
        arch,
        "--epochs",
        str(epochs),
        "--lr",
        str(lr),
        "--threads",
        "5",
        "--data-seed",
        str(seed),
        "--seed",
        str(seed),
        "--head-weight",
        str(weight),
    ]
    if initial:
        args.extend(["--init", str(STUDY / initial / "best.pt")])
    log = STUDY / (name + ".log")
    if not folder.exists():
        print("Training", *args, flush=True)
        with log.open("x") as f:
            subprocess.run(
                [sys.executable, "-u", "training/trials.py", *args],
                stdout=f,
                stderr=subprocess.STDOUT,
                check=True,
            )
        (folder / "arguments.json").write_text(json.dumps(args))
    if json.loads((folder / "arguments.json").read_text()) != args:
        raise ValueError("Existing training arguments differ: " + name)
    history = (folder / "history.jsonl").read_text().splitlines()
    if len(history) != epochs:
        raise ValueError("Incomplete run " + name)
    if not (folder / "best.pfl").exists():
        with log.open("a") as f:
            subprocess.run(
                [
                    sys.executable,
                    "training/export_model.py",
                    str(folder / "best.pt"),
                    "--calibration",
                    str(POOL / "calibration.json"),
                ],
                check=True,
                stdout=f,
                stderr=subprocess.STDOUT,
            )
    result = validate(name)
    manifest = pool / "pool.json"
    n = len(json.loads(manifest.read_text()))
    result.update(
        n=n,
        manifest=digest(manifest),
        steps=((n + 63) // 64) * epochs,
        seconds=sum(json.loads(line)["seconds"] for line in history),
    )
    (folder / "validation.json").write_text(json.dumps(result, indent=2))
    return result


def winner(results):
    return max(results, key=lambda r: r["fp32"])


def main():
    compile_c()
    results = [
        train("size25", "overlap", POOL / "25k"),
        train("size50", "overlap", POOL / "50k"),
    ]
    variants = [train("sizefull" if a == "overlap" else "full_" + a, a) for a in ARCHES]
    results.extend(variants)
    arch = winner(variants)["config"]["arch"]
    results.append(train("head2", arch, weight=2.0))
    best = winner(results)
    # Use the same selected checkpoint for both refinements.
    for suffix, weight in [("plain", 1.0), ("heads", 2.0)]:
        results.append(
            train(
                "refine_" + suffix,
                best["config"]["arch"],
                POOL / "curated",
                epochs=4,
                lr=0.00055,
                initial=best["name"],
                weight=weight,
            )
        )
    selected = winner(results)
    with (STUDY / "series-selection.json").open("x") as f:
        json.dump(dict(selected=selected["name"], runs=results), f, indent=2)
    print("Frozen", selected["name"], flush=True)


if __name__ == "__main__":
    torch.set_num_threads(4)
    main()
