# Training Papillon

Run commands from the repository root. The reference runs used Python 3.13, PyTorch 2.9.1 on CPU, NumPy 2.3.4, Pillow 12.0.0 and Clang on an Apple M1 Pro. Random seeds fix the sampling order. Different kernels or hardware can change the learned weights.

## Reproduce the selected model

Start with the [JPEG cache](DATA.md). Rebuilding the arrays needs about 9 GB in addition to the images. The published weights live under `model/`. Each training command creates a new directory under `study/` and refuses to overwrite an existing run.

```sh
python -m pip install -r requirements.txt
python training/replay.py --images /path/to/cache
python training/trials.py first --pool clean/50k --arch overlap --epochs 10 --lr .003 --threads 5 --seed 143 --data-seed 143
python training/trials.py second --pool clean/curated --init study/first/best.pt --arch overlap --epochs 4 --lr .00055 --head-weight 2 --threads 5 --seed 143 --data-seed 143
python training/export_model.py study/second/best.pt --calibration clean/calibration.json
python training/evaluate.py study/second/best.pt
```

Repeating both stages in a clean directory on the same Mac reproduced both weight files byte for byte. See [SHA-256 digests](model/metadata.json).

The reference checkpoints were epoch 10 in `size50` and epoch 2 in `refine_heads`. The second stage restarted AdamW with a new schedule. It doubled the loss weight for Oxford and manually marked pet heads, dividing each batch loss by the sum of its weights. A checkpoint stores model weights and selection metadata. It does not store optimizer state.

## Data and targets

Of 100,000 candidates, 13 were exact duplicates and two had nonstandard EXIF rotation. We compared images by source and ID, JPEG SHA-256 and SHA-256 of the final RGB pixels. We also compared cropped grayscale thumbnails and their reflections, then reviewed 53 candidate pairs across splits and 388 within training. Removing 181 repeated or closely related frames left 99,804. See the [screening thresholds](results/audit-summary.json) and [review decisions](results/audit-review.json). The screen may miss alternate crops and other views of the same subject.

The 25,000 and 50,000 image sets are nested. We grouped rows by source and annotation category, reserved the same 320 calibration images, then filled the largest proportional deficit at each draw using shuffled strata (NumPy seed 143). We wrote rows in original order. The 14,590-image refinement set contains the surviving examples from the earlier 14,634-image pool. Only the manifests in `clean/` define the training runs. The original splits in `data/` also provide calibration inputs and the eight evaluation sets.

For COCO images with two visible eyes, we centered a square at their midpoint and used the larger of four pixels and the inter-eye distance as its half-width. Less precise labels use visible facial landmarks. Open Images includes face and whole-animal boxes. Oxford supplies head boxes. A training target is the pixelwise maximum of Gaussian peaks at accepted box centers, normalized to sum to one. The standard deviation on each axis is 19% of the scaled box dimension, clipped to 0.56–1.65 grid cells.

## Network and optimization

![Intermediate activations and the final point for one image](docs/architecture.png)

*Papillon 144 on [Dog in Chacachacare](https://commons.wikimedia.org/wiki/File:Dog_in_Chacachacare.jpg) by Wilfredor (CC0). The figure shows an FP32 pass. The four example channels at each stage use separate color scales.*

The selected stem uses a 5 × 5 stride-four convolution followed by 3 × 3 convolutions at strides one and two. The channel counts are 16, 24 and 32. Four residual blocks each use a 3 × 3 convolution followed by a 1 × 1 projection. A final 1 × 1 layer produces the 18 × 12 score map. The network uses batch normalization and ReLU activations.

Input values are (RGB − 127.5) / 64. Augmentation includes random horizontal reflection, scale, translation, brightness and channel shifts. We minimize soft-label cross-entropy with AdamW, weight decay 0.015, a one-cycle learning rate schedule, a batch size of 64 and gradient norm clipping at 3. Each architecture gets the same data seed after initialization.

## Choose and export

For each epoch, the validation score is 0.75 × hits on `select` / 800 + 0.25 × hits on `pets-val` / 369. We save the highest FP32 score without a center penalty, keeping the first epoch on ties. We rank those checkpoints with the same single-pass decoder used for deployment. At each normalized cell center (x, y), subtract (2x − 1)² + (2y − 1)² to find the peak. Refine it with the weighted mean of the surrounding 3 × 3 cell centers, using softmax of the original logits multiplied by 1.3.

The exporter folds batch normalization into each convolution and quantizes weights to signed 8-bit values per output channel. The calibration set contains 192 training frames, 96 Oxford frames and 32 extra frames. We replaced one excluded Oxford duplicate with another training example. Intermediate activation scales use the 99.995th percentile. Dot products use integer accumulators. Scaling, residual additions and point decoding use floats.

## Compare or verify

`python training/experiment.py` runs the full ten-run selection procedure. It compares three sizes and five architectures, tests double weight on pet heads, then runs two refinements from the same checkpoint. Use a fresh study directory. The selection record is written before test evaluation. See the original [selection](results/selection.json), [histories](results/history/) and [benchmarks](results/BENCHMARKS.md).

```sh
python tests/smoke.py
python training/test_variants.py
python training/evaluate.py
python training/illustrate.py model/papillon.pt docs/architecture.png
node browser/test.mjs model/papillon.pfl data/select.npy data/pets-val.npy
```

The smoke test runs in a Git checkout or an extracted source archive. The variant test checks synthetic inputs against an independent implementation of the packed convolutions. Evaluation and the last command need the arrays produced by replay. The [browser guide](browser/README.md) covers rebuilding WebAssembly.

For the separate [matched update check](results/BENCHMARKS.md#equalizing-the-number-of-updates), run `python training/matched_steps.py` after the full series. It reuses the completed `size50` run and creates five additional runs, all evaluated on validation only.

## Reproduce the scenario table

The [scenario benchmark](results/SCENARIOS.md) reads verified JPEGs directly and needs no training run. It includes an additional evaluation of the same mixed photos with three target rules. Run it with the COCO validation photos in the `coco-val/` cache directory.

```sh
python training/scenarios.py --images /path/to/cache --include-dark
```

The [CSV](results/scenarios.csv) lists the image count, hits and percentage for each row. The [JSON report](results/scenarios.json) also records the model, runtime and manifest checksums.
