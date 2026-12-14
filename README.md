<img src="web/mark.svg" width="68" height="68" align="right" alt="Papillon · Sunny AF">

# Papillon

Papillon is a family of compact neural networks for autofocus target selection in cameras and embedded systems. The network suggests a point in the preview frame. The camera uses it to measure focus and drive the lens.

[**Try the demo**](https://huggingface.co/spaces/NikitaPFE/papillon) · [Model weights](https://huggingface.co/NikitaPFE/papillon) · [Run locally](#run-locally) · [C interface](docs/inference.md#native-c) · [Browser API](browser/README.md) · [Training](#how-we-trained-papillon-144) · [Results](#results)

## Papillon 144

Papillon 144 selects a single focus point for **people, dogs and cats**. It scores an 18 × 12 grid in one pass and refines the strongest location using the surrounding cells.

![53,217 trainable parameters, 54.05 KiB model file, 61.38 KiB workspace, 144 × 96 RGB input and 84.28% hit rate](docs/specifications.png)

The C model hit the target on **6,068 of 7,200 photos**. Workspace excludes input, output and stack.

![Four examples showing the RGB input, score map and predicted focus point for a cat, a dog, a portrait and a person with a dog](docs/predictions.png)

*Warmer colors indicate higher scores within each frame. The yellow ring marks the final prediction. In the last photo, Papillon picked the dog. The benchmark counted a miss because the target was the person’s face.*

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

## Inside the network

Three convolutions reduce the input to an 18 × 12 grid. Four residual blocks preserve that resolution. A final 1 × 1 convolution assigns a score to each cell.

![Papillon 144 in six stages, from the RGB input through feature maps and peak selection to the focus point on the dog’s face](docs/architecture.png)

*One FP32 pass on [Dog in Chacachacare](https://commons.wikimedia.org/wiki/File:Dog_in_Chacachacare.jpg) by Wilfredor (CC0). [Layer dimensions and point decoding](TRAINING.md#network-and-optimization).*

The decoder gives a slight preference to peaks near the center. It then computes a weighted average of cell centers in the winning 3 × 3 neighborhood.

## Results

A hit means the C model’s point landed inside an accepted box. The three rows for people with pets use the same 550 photos and change which target counts. Pet boxes can cover the whole animal. The last four rows use separate tests or altered inputs. These tests measure point placement. Lens sharpness and camera latency remain untested.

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

[Scenario definitions and sample sizes](results/SCENARIOS.md) · [Reproduce the results](results/SCENARIOS.md#reproduce)

## How we trained Papillon 144

We trained from scratch for ten epochs on 50,000 photos, then fine-tuned for four epochs on 14,590 photos. The two stages shared 7,341 photos. During fine-tuning, pet head annotations carried twice the usual weight.

For each photo, we combined Gaussian peaks at the target centers into a probability map. We trained the network to match that map using cross-entropy and AdamW with a one-cycle learning rate schedule.

![Training loss fell from 4.35 to 3.57. The weighted FP32 validation score peaked at 83.99% in the second fine-tuning epoch.](docs/training.png)

We kept the **second fine-tuning epoch**. Training loss kept falling, but the validation score peaked there. General scenes contributed 75% of the score and pet heads contributed 25%.

The chart shows FP32 validation scores without the center penalty. We ranked saved checkpoints with the penalty enabled and fixed the choice before the final comparison. We had used the core benchmarks in earlier experiments.

### Training set size and architecture

![Training on 25,000, 50,000 and 99,804 photos with the Overlap network, plus hit rates and model sizes for five architectures](docs/experiments.png)

*Both comparisons use the same 7,200 photos. Each run lasted ten epochs, so larger datasets also meant more optimizer steps. The dots on the right span a scale of 82% to 85.5%.*

With the Overlap network, increasing the training set from 50,000 to 99,804 photos changed the hit count by just three. We fine-tuned the 50,000-image checkpoint.

Context had the highest hit rate on the main C benchmark. On the separate Oxford-IIIT Pet head test, the selected model placed **346 of 369** points inside a head box, compared with **297 of 369** for Context.

### Quantization

We quantized the weights to eight bits for the [C runtime](runtime.c). The [model file](model/papillon.pfl) occupies 55,344 bytes and the workspace uses 62,848 bytes, excluding input, output and stack. On the same 7,200 photos, the hit rate went from 84.47% in FP32 to 84.28% in C.

[Training recipe](TRAINING.md) · [Data sources and terms](DATA.md) · [Experiment results](results/BENCHMARKS.md) · [PyTorch checkpoint](model/papillon.pt) · [Checksums](model/metadata.json) · [Hub packages](hub/README.md)

## License

Papillon’s original code and model weights are available under the [Apache License 2.0](LICENSE). See [data sources](DATA.md#sources-and-terms) and [photo credits](web/credits.html) for the separate terms that apply to annotations and example images.

<details>
<summary>Photo credits for the figures</summary>

- [Chelsea](https://scikit-image.org/docs/0.24.x/api/skimage.data.html#skimage.data.chelsea) by Stefan van der Walt and [Dog in Chacachacare](https://commons.wikimedia.org/wiki/File:Dog_in_Chacachacare.jpg) by Wilfredor, [CC0](https://creativecommons.org/publicdomain/zero/1.0/).
- [Eileen Collins](https://scikit-image.org/docs/0.24.x/api/skimage.data.html#skimage.data.astronaut) by NASA via scikit-image, U.S. public domain.
- [IMG_5828.JPG](https://www.flickr.com/photos/psharpley/2078470600) by browniesfordinner, [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/), via Open Images. We resized the photo and marked the predicted point.

</details>
