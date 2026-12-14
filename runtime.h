#ifndef PAPILLON_RUNTIME_H
#define PAPILLON_RUNTIME_H
#include <stddef.h>
#include <stdint.h>
typedef struct {
  uint8_t plane[3][36 * 24 * 24];
  int16_t tile[320];
} PFLWork;
size_t pfl_bytes(void);
/* RGB is a row-major buffer of 144 x 96 pixels. Supply 216 output floats. */
int pfl_run(const uint8_t *blob, size_t length, const uint8_t *rgb,
            PFLWork *work, float *output);
/* Both decoders return normalized (x,y) in the padded input, origin at top
 * left. */
int pfl_point(const float *scores, float *xy);
int pfl_point_prior(const float *scores, float *xy);
#endif
