---
license: apache-2.0
title: Papillon
emoji: 🦋
colorFrom: green
colorTo: gray
sdk: static
models:
- NikitaPFE/papillon
app_file: index.html
short_description: Try a focus point predictor for people, cats and dogs.
---

# Papillon

Papillon 144 selects a focus point for people, dogs and cats. Choose a sample, open a local photo or start the camera. The marker shows one suggested focus point. The model always returns a point, including on empty scenes.

The demo runs the C model through WebAssembly in your browser. The app does not upload photos or video frames. Camera access depends on browser permissions. The browser's image decoding and resize filter may shift the point relative to the Python example.

[Model weights](https://huggingface.co/NikitaPFE/papillon) · [Source code](https://github.com/papillon-vision/papillon) · [Photo credits](../web/credits.html)

## License

The [Apache License 2.0](../LICENSE) covers the original code and weights. The sample photos retain their individual licenses.
