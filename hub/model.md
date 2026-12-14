---
license: apache-2.0
library_name: pytorch
tags:
- computer-vision
- image-localization
- photography
- pytorch
- embedded
- webassembly
---

<img src="../web/mark.svg" width="84" height="84" align="right" alt="Papillon · Sunny AF">

# Papillon

Papillon is a family of compact models for photography. Papillon 144 predicts one focus point for **people, dogs and cats**. It returns a point even when the scene is empty. Use it to suggest where a camera or photo editor should focus. The camera still controls the lens.

[Try the demo](https://huggingface.co/spaces/NikitaPFE/papillon) · [Source code](https://github.com/papillon-vision/papillon) · [Training recipe](https://github.com/papillon-vision/papillon/blob/main/TRAINING.md)

![Feature maps, peak selection and focus point](../docs/architecture.png)

[Dog in Chacachacare](https://commons.wikimedia.org/wiki/File:Dog_in_Chacachacare.jpg) by Wilfredor, CC0. The figure shows an FP32 pass.

## Run locally

Download the repository and run these commands from its root. The first example uses the quantized model and needs Python 3.13 and Clang.

```sh
python -m pip install numpy==2.3.4 Pillow==12.0.0
python predict.py example.jpg
```

```json
{"x": 0.59716, "y": 0.3951, "in_frame": true}
```

The origin is the top left of the photo after EXIF rotation. Multiply the coordinates by the oriented width and height to get pixels. A point in the padding returns `in_frame=false`.

For FP32 inference with the bundled PyTorch architecture, run

```sh
python -m pip install -r requirements.txt
python training/predict_fp32.py example.jpg --model model.safetensors
```

`model.safetensors` contains the FP32 state dictionary. `model/papillon.pfl` contains the folded and quantized network. The [C header](../runtime.h) describes the native interface. The generated `SHA256SUMS` file covers both formats and the inference code.

## Model and training

The network has 53,217 trainable parameters. Three convolutions and four residual blocks reduce a 144 × 96 RGB input to an 18 × 12 score map. A quadratic center penalty selects the peak. A softmax over its 3 × 3 neighborhood refines the point.

The reference preprocessing fits the photo inside a gray 720 × 480 frame using Lanczos, then reduces it with a box filter. The C model uses 55,344 bytes of weights and 62,848 bytes of workspace, excluding the input, outputs and stack.

We trained from random weights for ten epochs on 50,000 photos. We then fine-tuned for four epochs on 14,590 photos with double loss weight on pet heads. We kept the checkpoint from the second fine-tuning epoch. The stages shared 7,341 photos. Training used AdamW, batches of 64, one-cycle schedules and cross-entropy over Gaussian targets. Peak learning rates were 0.003 and 0.00055.

Annotations came from [Open Images](https://storage.googleapis.com/openimages/web/download_v5.html), [COCO](https://cocodataset.org/) and [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/). We used face and animal boxes, facial keypoints and pet head boxes. We checked for exact duplicates and reviewed visually similar frames.

## Evaluation

We selected the checkpoint by weighting two validation hit rates, 75% for general scenes and 25% for pet heads. A hit means the point falls inside an accepted box. The main benchmark contains 7,200 photos. The last four rows use separate tests or altered inputs. The mixed-scene rows evaluate different targets in the same photos.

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

In mixed scenes the main benchmark expects a human face. When only part of a person is visible, it expects the animal. Some boxes cover an entire animal. A hit there does not establish eye accuracy. The stress test uses synthetically darkened frames. We reused benchmarks during development and have no measurements of optical sharpness or camera latency.

Quantization can change which peak wins. A point may land outside the photo or on a different subject than the photographer intended. There is no confidence threshold or subject tracking.

## License

The [Apache License 2.0](../LICENSE) covers the original code and weights. The sample photo is CC0.
