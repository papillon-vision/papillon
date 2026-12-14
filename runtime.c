/* Experimental PFL1 reader. Little-endian 32-bit IEEE floats, RGB 144x96. */
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "runtime.h"
size_t pfl_bytes(void) { return sizeof(PFLWork); }
static float scalar(const uint8_t *p) {
  float a;
  memcpy(&a, p, 4);
  return a;
}
int pfl_run(const uint8_t *blob, size_t length, const uint8_t *rgb,
            PFLWork *work, float *output) {
  if (!blob || length < 8 || !rgb || !work || !output ||
      memcmp(blob, "PFL1", 4))
    return -1;
  uint32_t layers;
  memcpy(&layers, blob + 4, 4);
  if (layers != 11 && layers != 12)
    return -1;
  const uint8_t *p = blob + 8, *src = rgb, *skip = NULL;
  const uint8_t *end = blob + length;
  int width = 144, height = 96, channels = 3;
  for (uint32_t ix = 0; ix < layers; ix++) {
    if (end - p < 12)
      return -2;
    int in = p[0], out = p[1], k = p[2], step = p[3], pad = p[4], add = p[5],
        last = p[6];
    float carry = scalar(p + 8);
    if (in != channels || out < 1 || out > 32 || k < 1 || k > 5 || step < 1 ||
        step > 4 || pad > 2 || add > 1 || last != (ix == layers - 1) ||
        !isfinite(carry))
      return -3;
    int w = (width + 2 * pad - k) / step + 1,
        h = (height + 2 * pad - k) / step + 1, sz = in * k * k;
    if (w < 1 || h < 1 || w * h * out > 36 * 24 * 24 || sz > 320 ||
        end - p < 12 + out * (8 + sz))
      return -4;
    if (last && (w != 18 || h != 12 || out != 1))
      return -5;
    if (add && (ix < 2 || skip == NULL || step != 1 || w != 18 || h != 12 ||
                out != 32))
      return -6;
    const uint8_t *params = p + 12;
    const int8_t *weights = (const int8_t *)(params + out * 8);
    float scale[32], bias[32];
    for (int c = 0; c < out; c++) {
      scale[c] = scalar(params + 8 * c);
      bias[c] = scalar(params + 8 * c + 4);
    }
    p += 12 + out * (sz + 8);
    uint8_t *dest = work->plane[ix % 3];
    for (int y = 0; y < h; y++)
      for (int x = 0; x < w; x++) {
        int j = 0;
        for (int r = 0; r < k; r++)
          for (int t = 0; t < k; t++) {
            int sy = step * y + r - pad, sx = step * x + t - pad;
            if ((unsigned)sy >= (unsigned)height ||
                (unsigned)sx >= (unsigned)width) {
              memset(work->tile + j, 0, in * sizeof(int16_t));
            } else {
              const uint8_t *line = src + in * (sy * width + sx);
              if (ix == 0)
                for (int c = 0; c < in; c++)
                  work->tile[j + c] = 2 * line[c] - 255;
              else
                for (int c = 0; c < in; c++)
                  work->tile[j + c] = line[c];
            }
            j += in;
          }
        for (int c = 0; c < out; c++) {
          int q = (y * w + x) * out + c;
          const int8_t *kernel = weights + sz * c;
          int acc = 0;
          for (int i = 0; i < sz; i++)
            acc += work->tile[i] * kernel[i];
          float v = scale[c] * acc + bias[c];
          if (add)
            v += carry * skip[q];
          if (!isfinite(v))
            return -7;
          if (last)
            output[q] = v;
          else
            dest[q] = v <= 0 ? 0 : v >= 255 ? 255 : (uint8_t)(v + .5f);
        }
      }
    skip = (width == 18 && height == 12 && channels == 32) ? src : NULL;
    src = dest;
    width = w;
    height = h;
    channels = out;
  }
  return p == end ? 0 : -8;
}
static int decode(const float *scores, float *xy, float center) {
  if (!scores || !xy)
    return -1;
  int peak = 0;
  float best = -INFINITY;
  for (int i = 0; i < 216; i++) {
    if (!isfinite(scores[i]))
      return -2;
    float u = ((i % 18 + .5f) / 18 - .5f) * 2,
          v = ((i / 18 + .5f) / 12 - .5f) * 2;
    float value = scores[i] - center * (u * u + v * v);
    if (value > best) {
      peak = i;
      best = value;
    }
  }
  int cx = peak % 18, cy = peak / 18;
  float x = 0, y = 0, s = 0;
  for (int j = cy - 1; j <= cy + 1; j++)
    for (int i = cx - 1; i <= cx + 1; i++) {
      if ((unsigned)j >= 12 || (unsigned)i >= 18)
        continue;
      float v = expf(1.3f * (scores[j * 18 + i] - scores[peak]));
      s += v;
      x += v * (i + .5f);
      y += v * (j + .5f);
    }
  xy[0] = x / (s * 18);
  xy[1] = y / (s * 12);
  return 0;
}

int pfl_point(const float *scores, float *xy) { return decode(scores, xy, 0); }
int pfl_point_prior(const float *scores, float *xy) {
  return decode(scores, xy, 1);
}
