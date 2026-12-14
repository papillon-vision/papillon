# Rebuilding the training data

Run from the repository root with the pinned NumPy and Pillow versions installed. The manifests contain image IDs, SHA-256 digests of the original JPEGs, group labels and normalized boxes. Training photographs and generated arrays stay local.

## Use an existing cache

```sh
python training/replay.py --images /path/to/cache
```

The cache layout is `<source>/<id>.jpg`. Source directories are `train` and `validation` for Open Images, `coco-train` for COCO 2017 and `oxford` for Oxford-IIIT Pet. Preserve case and leading zeros. Pass `--extra /path/to/second-cache` to search a second directory when the first lacks a file.

## Fetch missing files

```sh
python training/replay.py --images /path/to/cache --fetch
```

Expect a multi-gigabyte download on a cold cache. The script requests individual Open Images and COCO files. If any Oxford photos are missing, it streams the Oxford image archive (about 792 MB) and saves only requested JPEGs. It verifies each download against its manifest before adding it to the primary cache. The optional second cache is read-only.

Rerun the same command after an interruption. The script checks existing files and never overwrites them. A hash mismatch stops the build. Move the mismatched file aside and restore the original bytes. If the publisher removes or changes a file, exact replay requires a matching cached copy.

## Output

- `data/*.npy` contains the original split arrays, including the sources for calibration.
- `clean/pool.rgb` follows the screened training manifest. The `25k`, `50k` and `curated` subdirectories each have their own manifest and RGB file.
- `clean/calibration.json` fixes 320 training IDs shared by the pools.

The decoder applies EXIF orientation, fits the photo into a gray 720 × 480 canvas with Lanczos resampling and reduces it to 144 × 96 with a box filter. Each RGB file stores consecutive 41,472-byte frames in row-major order, with three unsigned bytes per pixel. Coordinates use the padded frame and start at the upper left.

Source directories do not determine the experimental split. Use the published manifests to preserve membership. Replay checks for exact overlap by source and ID, JPEG hash and decoded pixels across training and the eight held-out sets. Similar scenes can remain.

## Sources and terms

- [Open Images V5](https://storage.googleapis.com/openimages/web/download_v5.html). Google LLC licenses the annotations under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We selected boxes and transformed them to the padded frame. Some pet heads were marked by hand. The [dataset license notes](https://storage.googleapis.com/openimages/web/factsfigures.html) list images under CC BY 2.0 and recommend checking each image's license.
- [COCO 2017](https://cocodataset.org/#download), Lin et al. We selected boxes and derived face regions from keypoints. The COCO Consortium releases annotations under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [COCO terms](https://cocodataset.org/#termsofuse) direct image users to the applicable Flickr terms.
- [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/), Parkhi, Vedaldi, Zisserman and Jawahar, *Cats and Dogs* (2012). We converted the head boxes from VOC XML, transformed their coordinates and split images within each breed. These adapted annotations retain [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

Image copyrights remain with the respective owners. Check the source terms before reusing or distributing photographs.

## Separate eye-pair evaluation

The [COCO val2017 manifest](results/coco-val-eyes.json) uses the same annotation terms as COCO train2017. It was built after model selection. Use a separate `coco-val/` directory in the JPEG cache. To verify the published C checkpoint on this subset, run

```sh
python training/holdout.py --images /path/to/cache --fetch
```

Omit `--fetch` if all 1,477 JPEGs are available. See [target construction and results](results/BENCHMARKS.md#new-images-after-selection).

The [mixed-scene pet boxes](results/mixed-pets.json) supplement the primary face targets on 550 Open Images photos. The animal boxes are adapted from Google LLC’s Open Images annotations under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We selected cat and dog boxes and mapped them to the padded canvas. See [the three scoring rules](results/SCENARIOS.md#targets-and-scoring).
