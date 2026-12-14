# Papillon scenario benchmark

Papillon `refine_heads` C placed its point inside an accepted box on **6,068 of 7,200 photos (84.28%)**. Each photo received one forward pass and one point from `pfl_point_prior`. The evaluated [PFL1 checkpoint](../model/papillon.pfl) has SHA-256 `4642e7b846719ae93033c639e4dc3d83727bfa684fffed19cc8e5a58bc2e3b97`.

| Scenario ID | Accepted target | Hits | Photos | Hit rate |
| --- | --- | ---: | ---: | ---: |
| `core-7200` | Primary targets in Unseen, Field and Blind | 6,068 | 7,200 | 84.28% |
| `face` | Human face | 1,899 | 2,250 | 84.40% |
| `group` | Any annotated human face in a group | 1,374 | 1,600 | 85.88% |
| `pet` | Annotated cat or dog | 2,147 | 2,250 | 95.42% |
| `mixed-face` | Human face in a scene with a person and a pet | 426 | 550 | 77.45% |
| `mixed-pet` | Cat or dog in the same mixed scenes | 146 | 550 | 26.55% |
| `mixed-either` | Human face, cat or dog in the same mixed scenes | 512 | 550 | 93.09% |
| `partial-pet` | Cat or dog next to a partially visible person | 222 | 550 | 40.36% |
| `heads-54` | Manually annotated cat or dog head | 50 | 54 | 92.59% |
| `oxford-pet-heads` | Oxford-IIIT Pet head box | 346 | 369 | 93.77% |
| `coco-val2017-eye-pairs` | Square around a visible human eye pair | 676 | 1,477 | 45.77% |
| `unseen-clean` | Primary targets in the original Unseen photos | 1,506 | 1,800 | 83.67% |
| `unseen-synthetic-dark` | The same Unseen targets after simulated low light | 1,297 | 1,800 | 72.06% |

[CSV results](scenarios.csv) · [JSON results with checksums and replay environment](scenarios.json)

## Targets and scoring

A hit means the point is inside at least one accepted box in padded-frame coordinates. Left and top edges are included. Right and bottom edges are excluded. Each photo contributes at most one hit per row. Rates are the hit count divided by the photo count and rounded to two decimal places.

`core-7200` pools Unseen (1,800 photos), Field (1,800) and Blind (3,600). Its five primary groups are `face`, `group`, `pet`, `mixed-face` and `partial-pet`. The supplemental mixed scores use [633 cat and dog boxes](mixed-pets.json) on the same 550 photos, sourced from Open Images annotations and projected into the normalized padded frame. The face and pet regions can overlap. A point in both counts once in `mixed-either`.

Pet boxes can cover the whole animal. `heads-54` and `oxford-pet-heads` specifically use head boxes. The [COCO val2017 subset](coco-val-eyes.json) was prepared after the checkpoint was fixed. Each square is centered on two visible human eyes, with a half-width of one inter-eye distance or four source pixels, whichever is larger. Any annotated eye-pair square can count. Its tighter target and different image selection limit direct comparisons with the face rows. See [data sources and annotation terms](../DATA.md#sources-and-terms).

## Simulated low light

The low-light run uses the same 1,800 photos and target boxes as `unseen-clean`. It produced 209 fewer hits, a drop of 11.61 percentage points.

1. Apply EXIF orientation to each original JPEG, fit it within 720 × 480 using Lanczos, and center it on RGB (127, 127, 127).
2. Convert to full-range BT.601 luma and 4:2:0 chroma, using the top-left sample of each 2 × 2 block for chroma. Round to the nearest byte with ties to even and clip to the byte range.
3. Set luma to `0.25 × Y + 3 + noise`, with independent Gaussian noise of standard deviation 5. Use NumPy PCG64 seeded by the first eight hexadecimal digits of the JPEG SHA-256. Generate the normal variates as `float32` in row-major order. Scale chroma excursions from 128 by 0.25. Round and clip to bytes again.
4. Expand each chroma sample across its 2 × 2 block, convert to RGB, and downsample to 144 × 96 with a box filter before running the C model.

The clean run uses the usual RGB preprocessing. The low-light score reflects both the synthetic dimming and noise and the 4:2:0 chroma round trip. The transformation simulates one level of reduced brightness across the padded frame. Real low-light photography brings different sensor noise, motion, exposure and camera processing. The benchmarks measure point placement in annotated regions. Eye-level focus, optical sharpness, absence of a subject and camera timing require separate measurements. The core splits were used during development.

## Reproduce

From the repository root, install NumPy 2.3.4 and Pillow 12.0.0 and make Clang available. The replay compiles the included C runtime in a temporary directory and verifies the checkpoint and each JPEG against its SHA-256. It scores directly from JPEGs. Use the [cache layout](../DATA.md#use-an-existing-cache), with COCO val2017 in `coco-val/`. Repeat `--images` to search additional caches. Add `--fetch` to download missing files to the first cache, including the Oxford archive when needed.

```sh
output_dir=$(mktemp -d)
python -B training/scenarios.py --images /path/to/cache --include-dark --output "$output_dir"
diff -u results/scenarios.csv "$output_dir/scenarios.csv"
```

Use `--include-dark` to run the additional low-light scenario from the original Unseen JPEGs. The reference run used arm64, Apple Clang 21.0.0, Python 3.13.18, NumPy 2.3.4, Pillow 12.0.0 and libjpeg-turbo 3.1.2. Differences in JPEG decoding, resampling, random-normal generation or floating-point calculations can change points close to target boundaries. The JSON records the runtime, checkpoint and manifest checksums as well as the runtime versions.
