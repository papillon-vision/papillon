"""Independent Papillon experiments. Only select and pets-val are used here."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from train import Block, augment, conv, dataset, evaluate, network, norm
from variants import VARIANTS, build_variant

D = Path("data")


def build(name):
    if name == "base":
        return network()
    if name == "overlap":
        return nn.Sequential(
            conv(3, 16, 5, 4, 2),
            conv(16, 24, 3, 1, 1),
            conv(24, 32, 3, 2, 1),
            *[Block(32) for _ in range(4)],
            nn.Conv2d(32, 1, 1),
        )
    if name in VARIANTS:
        return build_variant(name)
    raise ValueError(name)


def union(names):
    xx, bb = zip(*(dataset(D, n) for n in names))
    count = max(b.shape[1] for b in bb)
    return torch.cat(xx), torch.cat(
        [F.pad(b, (0, 0, 0, count - b.shape[1])) for b in bb]
    )


def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    net = build(ck.get("architecture", "base"))
    net.load_state_dict(ck["state"])
    return net.eval()


def scaled_pool(path):
    path = Path(path)
    records = json.loads((path / "pool.json").read_text())
    size = len(records)
    if (path / "pool.rgb").stat().st_size != size * 96 * 144 * 3:
        raise ValueError("Invalid image buffer")
    x = np.memmap(path / "pool.rgb", dtype=np.uint8, mode="c", shape=(size, 96, 144, 3))
    target = torch.zeros(size, max(len(r["boxes"]) for r in records), 4)
    for i, r in enumerate(records):
        target[i, : len(r["boxes"])] = torch.tensor(r["boxes"])
    return torch.from_numpy(x).permute(0, 3, 1, 2), target


def run(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    out = Path("study") / args.name
    out.mkdir(parents=True, exist_ok=False)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))
    x, b = scaled_pool(args.pool) if args.pool else union(args.sets)
    val = [dataset(D, k) for k in ("select", "pets-val")]
    net = build(args.arch)
    if args.init:
        net.load_state_dict(load(args.init).state_dict())
    if args.data_seed is not None:
        torch.manual_seed(args.data_seed)
    weights = None
    if args.head_weight != 1:
        if not args.pool or args.head_weight <= 0:
            raise ValueError("Head weighting needs a pool and a positive weight")
        rows = json.loads((Path(args.pool) / "pool.json").read_text())
        weights = torch.tensor(
            [
                args.head_weight
                if r["source"] == "oxford" or r["group"] == "pethead"
                else 1.0
                for r in rows
            ]
        )
    print(
        "start",
        vars(args),
        "samples",
        len(x),
        "parameters",
        sum(w.numel() for w in net.parameters()),
        flush=True,
    )
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.015)
    batch = 64
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        args.lr,
        epochs=args.epochs,
        steps_per_epoch=(len(x) + batch - 1) // batch,
        pct_start=0.16,
    )
    best = -1
    for epoch in range(1, args.epochs + 1):
        net.train()
        t = time.monotonic()
        total = 0
        for ids in torch.randperm(len(x)).split(batch):
            img, heat = augment(norm(x[ids]), b[ids])
            logits = net(img).flatten(1)
            if weights is None:
                loss = F.cross_entropy(logits, heat)
            else:
                per_image = F.cross_entropy(logits, heat, reduction="none")
                loss = (per_image * weights[ids]).sum() / weights[ids].sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 3.0)
            opt.step()
            sched.step()
            total += float(loss.detach()) * len(ids)
        a, p = [evaluate(net, ds)["hits"] for ds in val]
        score = 0.75 * a / len(val[0][0]) + 0.25 * p / len(val[1][0])
        saved = score > best
        if saved:
            best = score
            torch.save(
                dict(
                    state=net.state_dict(),
                    architecture=args.arch,
                    epoch=epoch,
                    score=score,
                ),
                out / "best.pt",
            )
        rec = dict(
            epoch=epoch,
            loss=round(total / len(x), 4),
            seconds=round(time.monotonic() - t, 2),
            select=a,
            pet_heads=p,
            score=round(score, 6),
            saved=saved,
        )
        with (out / "history.jsonl").open("a") as f:
            print(json.dumps(rec), file=f)
        print(rec, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("name")
    cli.add_argument("--arch", choices=["base", "overlap", *VARIANTS], default="base")
    cli.add_argument("--init")
    cli.add_argument("--threads", type=int, default=5)
    cli.add_argument("--pool", help="Pool directory with pool.json and pool.rgb, overrides --sets")
    cli.add_argument("--sets", nargs="+", default=["train", "pets-train", "extra"])
    cli.add_argument("--epochs", type=int, default=8)
    cli.add_argument("--lr", type=float, default=0.0015)
    cli.add_argument("--seed", type=int, default=143)
    cli.add_argument(
        "--data-seed",
        type=int,
        help="Reset RNG for comparable shuffles and augmentation",
    )
    cli.add_argument(
        "--head-weight",
        type=float,
        default=1.0,
        help="Loss multiplier for Oxford and pet heads",
    )
    run(cli.parse_args())
