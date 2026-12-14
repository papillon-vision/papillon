<img src="web/mark.svg" width="84" height="84" align="right" alt="Papillon · Sunny AF">

# Papillon

Papillon is a family of compact neural networks for autofocus target selection in cameras and embedded systems. Given a preview frame, the network suggests a single focus point. The camera uses that point to measure focus and drive the lens.

[Try the demo](https://huggingface.co/spaces/NikitaPFE/papillon) · [Model weights](https://huggingface.co/NikitaPFE/papillon) · [Run locally](#run-locally) · [C interface](docs/inference.md#native-c) · [Browser API](browser/README.md) · [Reproduce the results](results/SCENARIOS.md#reproduce)

## Papillon 144

Papillon 144 selects a focus point for **people, dogs and cats**. In one pass, it scores an 18 × 12 grid on a 144 × 96 RGB image. It then uses the scores around the strongest location to refine the point.

![Papillon 144 in six stages, from the RGB input through feature maps and peak selection to the focus point on the dog’s face](docs/architecture.png)

*One FP32 pass on [Dog in Chacachacare](https://commons.wikimedia.org/wiki/File:Dog_in_Chacachacare.jpg) by Wilfredor (CC0). [How the network works](TRAINING.md#network-and-optimization).*

## Run locally

With Python 3.13 and Clang installed, run these commands from the repository root.

```sh
python -m pip install numpy==2.3.4 Pillow==12.0.0
python predict.py web/examples/beach.jpg
```

```json
{"x": 0.59716, "y": 0.3951, "in_frame": true}
```

Multiply `x` by the photo width and `y` by its height after EXIF rotation. The origin is the top left. If the point falls in the padding, `in_frame` is false. Papillon always picks a point, even in an empty scene.

For the browser demo, run `python -m http.server 8000 --bind 127.0.0.1` and open [localhost:8000/web/](http://localhost:8000/web/). Photos and camera frames stay in your browser.

[Native C and PyTorch examples](docs/inference.md) · [Browser API](browser/README.md) · [Example photos and credits](web/credits.html)

## Results

The table reports hit rates for the quantized C model. A hit means the point landed inside an accepted box. The main benchmark covers 7,200 photos. The three rows for people with pets use the same photos and change which target counts.

<!-- results -->
| Scene or test | Hit rate |
| --- | ---: |
| **Overall** | **84.28%** |
| Single face | 84.40% |
| Group of people, any face | 85.88% |
| Cat or dog | 95.42% |
| Person with a pet, face target | 77.45% |
| Person with a pet, pet target | 26.55% |
| Person with a pet, either target | 93.09% |
| Partially visible person, pet target | 40.36% |
| Pet heads, Oxford-IIIT Pet | 93.77% |
| Pet heads, hand-labeled set | 92.59% |
| Simulated low light | 72.06% |
| Visible eye pairs, COCO val2017 | 45.77% |
<!-- /results -->

When both a face and a pet are visible, Papillon tends to pick the face. A pet box can cover the whole animal. The last four rows use separate tests or altered inputs. These results measure point placement. Lens sharpness and camera latency remain untested.

[Scenario definitions, sample sizes and reproduction](results/SCENARIOS.md)

## How we trained Papillon 144

We compared five network architectures on up to 99,804 photos. The selected network has three convolutional layers, four residual blocks and a final projection, with 53,217 trainable parameters.

For each training photo, we placed a Gaussian peak at the center of each target box. We combined the peaks into a probability map and trained the network to match it using cross-entropy and AdamW with a one-cycle learning rate schedule.

We trained from scratch for ten epochs on 50,000 photos, then fine-tuned for four epochs on 14,590 photos. During fine-tuning, pet head annotations carried twice the usual weight. The two stages shared 7,341 photos.

The second fine-tuning epoch had the highest validation score. General scenes contributed 75% of that score and pet heads contributed 25%. We fixed the checkpoint before the final comparison, though we had used the core benchmarks in earlier experiments.

We quantized the weights to eight bits for the [C runtime](runtime.c). The [model file](model/papillon.pfl) is 55,344 bytes and the workspace is 62,848 bytes, excluding input, output and stack.

[Training recipe](TRAINING.md) · [Data sources and terms](DATA.md) · [Experiment results](results/BENCHMARKS.md) · [PyTorch checkpoint](model/papillon.pt) · [Checksums](model/metadata.json) · [Hub packages](hub/README.md)

## License

Papillon’s original code and model weights are available under the [Apache License 2.0](LICENSE). See [data sources](DATA.md#sources-and-terms) and [photo credits](web/credits.html) for the separate terms that apply to annotations and example images.
