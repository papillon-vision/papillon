# Running Papillon

The C and WebAssembly runtimes read the same PFL1 file. The PyTorch checkpoint contains the floating-point network before export. The [model metadata](../model/metadata.json) lists both SHA-256 digests.

## Coordinate system

1. Apply EXIF orientation and convert to RGB.
2. Scale the photo proportionally with Lanczos to fit 720 × 480. Center it on a canvas filled with RGB (127, 127, 127). Put an odd extra pixel on the right or bottom.
3. Reduce the canvas to 144 × 96 with a box filter. The C API expects unsigned RGB bytes, red first, with no padding between rows.
4. Decode one point with the center prior. Multiply the normalized coordinates by (720, 480), subtract the top-left padding and divide by the resized photo dimensions. Keep the coordinates unclipped. Values outside [0, 1) indicate padding.

[photo.py](../training/photo.py) implements this mapping. A browser may use a different image decoder or resampler. Test runtime parity with identical RGB bytes.

## Native C

Use a little-endian target with 32-bit IEEE floats. Compile the [sample](../examples/focus.c) from the repository root and send it a single frame. The sample prints coordinates in the **padded frame**.

```sh
clang -std=c11 -O3 -ffp-contract=off runtime.c examples/focus.c -lm -o focus
python -c 'import sys; from training.photo import prepare; sys.stdout.buffer.write(prepare("web/examples/beach.jpg")[0].tobytes())' | ./focus model/papillon.pfl
```

Pass trusted model bytes and their length to `pfl_run` with a separate `PFLWork` per concurrent call. Pass the 216 output scores to `pfl_point_prior`. Both functions return zero on success. The sample uses static buffers for one call at a time. See [runtime.h](../runtime.h).

| Allocation | Bytes |
| --- | ---: |
| PFL1 file, shared | 55,344 |
| Workspace per call | 62,848 |
| Input bytes | 41,472 |
| Scores and two output coordinates | 872 |

These counts exclude the stack, camera integration and resizing. The sample reserves a larger buffer for reading weights from disk. In an embedded application the model can reside in read-only memory.

## PyTorch

```sh
python -m pip install -r requirements.txt
python training/predict_fp32.py web/examples/beach.jpg
```

This command and `python predict.py web/examples/beach.jpg` both report normalized coordinates in the oriented **source photo**. Small differences are expected because the C runtime quantizes weights and activations. If two distant peaks have similar scores, quantization can change which one wins.

## WebAssembly

The [browser API](../browser/README.md) supports photos, video and packed RGB buffers. The demo processes frames locally and requests camera permission only when the user starts the camera.
