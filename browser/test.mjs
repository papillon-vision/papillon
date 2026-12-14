import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { basename, join } from "node:path";
import { fileURLToPath } from "node:url";
import { loadPapillon } from "./papillon.mjs";

const [modelPath, ...samples] = process.argv.slice(2);
if (!modelPath) throw new Error("Usage: node browser/test.mjs model.pfl [frames.npy ...]");
const dir = fileURLToPath(new URL(".", import.meta.url));
const frameSize = 144 * 96 * 3;
const dataURL = bytes => "data:application/octet-stream;base64," + bytes.toString("base64");
const wasmURL = dataURL(readFileSync(join(dir, "papillon.wasm")));
const weights = readFileSync(modelPath);
const model = await loadPapillon(dataURL(weights), wasmURL);
await assert.rejects(loadPapillon(dataURL(weights.subarray(0, 36)), wasmURL), /inference/);
assert.throws(() => model.predictRGB(new Uint8Array(1)), /packed RGB/);
assert.throws(() => model.predictRGB(new Float32Array(frameSize)), /packed RGB/);
assert.throws(() => model.predict({ videoWidth: 0, videoHeight: 0 }), /decoded/);

function synthetic() {
  const frames = [0, 127, 255].map(c => Buffer.alloc(frameSize, c));
  const checker = Buffer.alloc(frameSize);
  let state = 143;
  for (let i = 0; i < frameSize; ++i) {
    checker[i] = ((Math.floor(i / 3) + Math.floor(i / 432)) % 2) * 255;
  }
  frames.push(checker);
  for (let n = 0; n < 12; ++n) {
    const noise = Buffer.alloc(frameSize);
    for (let i = 0; i < frameSize; ++i) {
      state = (Math.imul(1664525, state) + 1013904223) >>> 0;
      noise[i] = state >>> 24;
    }
    frames.push(noise);
  }
  return Buffer.concat(frames);
}

// The prepared arrays are NumPy v1, uint8, NHWC, C order.
function loadFrames(path) {
  const file = readFileSync(path);
  assert.equal(file.subarray(0, 8).toString("latin1"), "\x93NUMPY\x01\x00");
  const offset = 10 + file.readUInt16LE(8);
  const header = file.toString("ascii", 10, offset);
  assert.match(header, /'descr': '\|u1'/);
  assert.match(header, /'fortran_order': False/);
  const shape = header.match(/'shape': \((\d+), 96, 144, 3\)/);
  assert.ok(shape && Number(shape[1]) > 0);
  assert.equal(file.length - offset, Number(shape[1]) * frameSize);
  return file.subarray(offset);
}

function compare(exe, frames, label) {
  const count = frames.length / frameSize;
  const expected = execFileSync(exe, [modelPath], {
    input: frames, maxBuffer: count * 218 * 4 + 4096,
  });
  assert.equal(expected.length, count * 218 * 4);
  let maxError = 0;
  for (let n = 0; n < count; ++n) {
    const frame = frames.subarray(n * frameSize, (n + 1) * frameSize);
    const { scores, x, y, in_frame } = model.predictRGB(frame);
    const start = n * 218 * 4;
    const logits = expected.subarray(start, start + 216 * 4);
    assert.equal(scores.length, 216);
    assert.ok(logits.equals(Buffer.from(scores.buffer)), `Logit mismatch in ${label} frame ${n}`);
    assert.ok(in_frame && x >= 0 && x < 1 && y >= 0 && y < 1);
    maxError = Math.max(maxError, Math.abs(x - expected.readFloatLE(start + 864)),
                       Math.abs(y - expected.readFloatLE(start + 868)));
  }
  assert.ok(maxError <= 2e-6, `Decoder error ${maxError}`);
  console.log(`${label}: ${count} frames, ${count * 216} bit-identical logits, max coordinate error ${maxError}`);
}

// Simulate the already resized canvas to isolate BOX reduction and inverse mapping.
function checkCanvas() {
  const rgba = new Uint8ClampedArray(720 * 480 * 4);
  const rgb = new Uint8Array(frameSize);
  for (let i = 0; i < rgb.length; ++i) rgb[i] = i % 251;
  for (let y = 0; y < 480; ++y) {
    for (let x = 0; x < 720; ++x) {
      const src = (Math.floor(y / 5) * 144 + Math.floor(x / 5)) * 3;
      const dest = (y * 720 + x) * 4;
      rgba.set(rgb.subarray(src, src + 3), dest);
      rgba[dest + 3] = 255;
    }
  }
  let rect;
  globalThis.OffscreenCanvas = class {
    getContext() { return this; }
    fillRect() { assert.equal(this.fillStyle, "#7f7f7f"); }
    drawImage(source, ...args) { rect = args; }
    getImageData() { return { data: rgba }; }
  };
  const { x, y } = model.predictRGB(rgb);
  for (const [source, expected] of [
    [{ naturalWidth: 1440, naturalHeight: 960 }, [0, 0, 720, 480]],
    [{ videoWidth: 1920, videoHeight: 1080 }, [0, 37, 720, 405]],
    [{ width: 401, height: 960 }, [260, 0, 200, 480]],
    [{ width: 1, height: 10000 }, [359, 0, 1, 480]],
  ]) {
    const result = model.predict(source);
    assert.deepEqual(rect, expected);
    const u = (x * 720 - rect[0]) / rect[2];
    const v = (y * 480 - rect[1]) / rect[3];
    assert.deepEqual(result, { x: u, y: v, in_frame: u >= 0 && u < 1 && v >= 0 && v < 1 });
  }
}

const temp = mkdtempSync(join(tmpdir(), "papillon-"));
try {
  const exe = join(temp, "reference");
  const parent = join(dir, "..");
  execFileSync(process.env.CC || "cc", [
    "-std=c11", "-O3", "-ffp-contract=off", "-I", parent,
    join(parent, "runtime.c"), join(dir, "reference.c"), "-o", exe, "-lm",
  ]);
  compare(exe, synthetic(), "synthetic");
  for (const path of samples) compare(exe, loadFrames(path), basename(path));
  checkCanvas();
  console.log("Canvas geometry and input checks passed");
} finally {
  rmSync(temp, { recursive: true, force: true });
}
