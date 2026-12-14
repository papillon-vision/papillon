#include "runtime.h"
#include <string.h>

/* Each instance has private storage. PFL1 accepts at most 12 records,
   each with a 12-byte header, 32 channels and up to 320 coefficients. */
static uint8_t model[8 + 12 * (12 + 32 * (8 + 320))];
static uint8_t pixels[144 * 96 * 3];
static PFLWork work;
static float scores[216], point[2];

#define EXPORT(name) __attribute__((export_name(#name)))

EXPORT(model_addr) uint8_t *model_addr(void) { return model; }
EXPORT(model_capacity) size_t model_capacity(void) { return sizeof model; }
EXPORT(input_addr) uint8_t *input_addr(void) { return pixels; }
EXPORT(output_addr) float *output_addr(void) { return scores; }
EXPORT(point_addr) float *point_addr(void) { return point; }

EXPORT(predict) int predict(size_t length) {
    if (length > sizeof model) return -1;
    int status = pfl_run(model, length, pixels, &work, scores);
    return status ? status : pfl_point_prior(scores, point);
}

void *memset(void *dest, int c, size_t length) {
    uint8_t *p = dest;
    for (size_t i = 0; i < length; ++i) p[i] = (uint8_t)c;
    return dest;
}

void *memcpy(void *restrict dest, const void *restrict src, size_t length) {
    uint8_t *p = dest;
    const uint8_t *q = src;
    for (size_t i = 0; i < length; ++i) p[i] = q[i];
    return dest;
}

int memcmp(const void *a, const void *b, size_t length) {
    const uint8_t *p = a, *q = b;
    for (size_t i = 0; i < length; ++i) {
        if (p[i] != q[i]) return p[i] - q[i];
    }
    return 0;
}
