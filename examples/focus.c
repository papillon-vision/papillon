/* Pass one packed RGB frame on stdin and the path to trusted PFL1 weights. */
#include "../runtime.h"
#include <stdio.h>

static uint8_t weights[128 * 1024];
static uint8_t frame[144 * 96 * 3];
static PFLWork work;

int main(int argc, char **argv) {
  if (argc != 2) {
    fprintf(stderr, "Usage: focus model/papillon.pfl < frame.rgb\n");
    return 1;
  }
  FILE *file = fopen(argv[1], "rb");
  if (!file) {
    perror(argv[1]);
    return 1;
  }
  size_t size = fread(weights, 1, sizeof weights, file);
  int complete = feof(file) && !ferror(file);
  if (fclose(file) || !complete || !size) {
    fprintf(stderr, "Could not read model\n");
    return 1;
  }
  if (fread(frame, 1, sizeof frame, stdin) != sizeof frame) {
    fprintf(stderr, "Expected 41,472 packed RGB bytes\n");
    return 1;
  }
  float scores[216], xy[2];
  int rc = pfl_run(weights, size, frame, &work, scores);
  if (!rc)
    rc = pfl_point_prior(scores, xy);
  if (rc) {
    fprintf(stderr, "Inference failed (%d)\n", rc);
    return 1;
  }
  printf("%.7f %.7f\n", xy[0], xy[1]);
  return 0;
}
