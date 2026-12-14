# Papillon in the browser

Serve `papillon.mjs`, `papillon.wasm` and trusted PFL1 weights over HTTP.
The module loads the WebAssembly file from its own directory by default.
Pass a second URL to `loadPapillon` to override that path.

```js
import { loadPapillon } from "./browser/papillon.mjs";

const model = await loadPapillon("./model/papillon.pfl");
const image = document.querySelector("img");
await image.decode();
const { x, y, in_frame } = model.predict(image);
```

`predict` accepts an image, canvas or video with a decoded frame.
Coordinates are fractions of the original width and height measured from
the top left. If the point falls in the padding, `in_frame` is false and
the coordinates remain unclipped. Use same-origin or CORS-enabled images.

The browser fits the frame into a gray 720 × 480 canvas and applies a 5 × 5
box filter to obtain 144 × 96 pixels. The browser's image decoder and
high-quality canvas resize can differ from Pillow's decoder and Lanczos
filter. For a direct comparison, pass the same 41,472 RGB bytes to
`model.predictRGB(bytes)` and C. The JavaScript result includes a copy
of the 216 scores and the point in the 144 × 96 frame.

## Build and verify

Run from the project root with Zig 0.14.1, a native C compiler and Node.js.

```sh
./browser/build.sh
node browser/test.mjs model/papillon.pfl
node browser/test.mjs model/papillon.pfl data/select.npy data/pets-val.npy
```

Set `ZIG` or `CC` to override the compiler paths. The first test uses
synthetic frames. The second also reads local NumPy arrays, if prepared.
Both compare every logit bit for bit and require point coordinates to
agree within 0.000002. WebAssembly uses JavaScript's `Math.exp` for the
decoder. The canvas test supplies simulated pixels to check the box
filter and coordinate transform independently of browser resizing.
