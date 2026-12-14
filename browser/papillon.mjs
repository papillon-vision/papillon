const width = 144, height = 96;
const inputBytes = width * height * 3;
const defaultWasm = new URL("./papillon.wasm", import.meta.url);

async function readURL(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Papillon request failed (HTTP ${response.status})`);
  return response.arrayBuffer();
}

// Match Python's round() at exact half-pixel boundaries.
function roundEven(value) {
  const lower = Math.floor(value);
  return value - lower === 0.5 ? lower + (lower % 2) : Math.round(value);
}

// Reproduce the 5:1 BOX reduction in two passes, rounding each to 8 bits.
function reduce(rgba, rgb) {
  let dest = 0;
  for (let y = 0; y < 480; y += 5) {
    for (let x = 0; x < 720; x += 5) {
      for (let channel = 0; channel < 3; ++channel) {
        let sum = 0;
        for (let j = 0; j < 5; ++j) {
          const i = ((y + j) * 720 + x) * 4 + channel;
          const row = rgba[i] + rgba[i+4] + rgba[i+8] + rgba[i+12] + rgba[i+16];
          sum += Math.round(row / 5);
        }
        rgb[dest++] = Math.round(sum / 5);
      }
    }
  }
}

function canvasContext() {
  const canvas = typeof OffscreenCanvas === "function"
    ? new OffscreenCanvas(720, 480)
    : document.createElement("canvas");
  canvas.width = 720;
  canvas.height = 480;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) throw new Error("Canvas 2D is unavailable");
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  return ctx;
}

/** Load trusted PFL1 weights and a private WebAssembly instance. */
export async function loadPapillon(modelURL, wasmURL = defaultWasm) {
  if (!modelURL) throw new TypeError("A PFL1 URL is required");
  const [weights, code] = await Promise.all([readURL(modelURL), readURL(wasmURL)]);
  const { instance } = await WebAssembly.instantiate(code, { env: { expf: Math.exp } });
  const api = instance.exports;
  const buffer = api.memory.buffer;
  const length = weights.byteLength;
  if (length > api.model_capacity()) throw new Error("PFL1 file too large");
  new Uint8Array(buffer, api.model_addr(), length).set(new Uint8Array(weights));
  const rgb = new Uint8Array(buffer, api.input_addr(), inputBytes);
  const scores = new Float32Array(buffer, api.output_addr(), 18 * 12);
  const xy = new Float32Array(buffer, api.point_addr(), 2);
  let ctx;

  function run() {
    const status = api.predict(length);
    if (status !== 0) throw new Error(`PFL1 inference failed (${status})`);
  }
  run(); // Reject malformed models before returning a predictor.

  function predictRGB(bytes) {
    if (!(bytes instanceof Uint8Array || bytes instanceof Uint8ClampedArray)
        || bytes.length !== inputBytes) {
      throw new TypeError("Expected 144 × 96 packed RGB (41,472 bytes)");
    }
    rgb.set(bytes);
    run();
    return { x: xy[0], y: xy[1], in_frame: true, scores: scores.slice() };
  }

  function predict(source) {
    const w = source.videoWidth ?? source.naturalWidth ?? source.width;
    const h = source.videoHeight ?? source.naturalHeight ?? source.height;
    if (!(w > 0 && h > 0)) throw new Error("No decoded frame available");
    const scale = Math.min(720 / w, 480 / h);
    const sw = Math.max(1, roundEven(w * scale));
    const sh = Math.max(1, roundEven(h * scale));
    const left = Math.floor((720 - sw) / 2);
    const top = Math.floor((480 - sh) / 2);
    ctx ??= canvasContext();
    ctx.fillStyle = "#7f7f7f";
    ctx.fillRect(0, 0, 720, 480);
    ctx.drawImage(source, left, top, sw, sh);
    reduce(ctx.getImageData(0, 0, 720, 480).data, rgb);
    run();
    const x = (xy[0] * 720 - left) / sw;
    const y = (xy[1] * 480 - top) / sh;
    return { x, y, in_frame: x >= 0 && x < 1 && y >= 0 && y < 1 };
  }

  return { predictRGB, predict };
}
