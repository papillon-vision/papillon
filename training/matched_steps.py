"""Validation-only sensitivity analysis. These runs never enter model selection."""

import json
import numpy as np
import torch
from compare import decode, forward, hit, inputs, validation
from experiment import train, STUDY, POOL
from native import compile_c
from trials import load


def run():
    compile_c()
    pairs = []
    for seed in (143, 144, 145):
        medium = train(
            "size50" if seed == 143 else f"medium_{seed}",
            "overlap",
            POOL / "50k",
            seed=seed,
        )
        short = train(f"short_{seed}", "overlap", epochs=5, seed=seed)
        pairs.append([medium, short])
    rng = np.random.default_rng(143)
    # Resample the same validation images across seeds and both schedules.
    boot = np.zeros(10000)
    for split, weight in zip(validation, (0.75, 0.25), strict=True):
        x, b, _ = inputs(split)

        def hits(result):
            model = load(STUDY / result["name"] / "best.pt")
            return hit(decode(forward(model, x), 1.0), b).numpy().astype(float)

        delta = np.mean([hits(short) - hits(medium) for medium, short in pairs], axis=0)
        for i in range(0, len(boot), 500):
            boot[i : i + 500] += weight * delta[
                rng.integers(len(x), size=(500, len(x)))
            ].mean(1)
    result = dict(pairs=pairs, fp32_diff_95=np.quantile(boot, [0.025, 0.975]).tolist())
    (STUDY / "matched.json").write_text(json.dumps(result, indent=2))
    for kind in ("fp32", "c"):
        print(kind, [round(b[kind] - a[kind], 5) for a, b in pairs])
    print("Paired image bootstrap", result["fp32_diff_95"])


if __name__ == "__main__":
    torch.set_num_threads(4)
    run()
