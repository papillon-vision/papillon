/* Native oracle for test.mjs. Read packed RGB frames from standard input. */
#include "runtime.h"
#include <stdio.h>

int main(int argc, char **argv) {
    static PFLWork work;
    static uint8_t rgb[144 * 96 * 3], weights[128 * 1024];
    float result[216 + 2];
    if (argc != 2) return 1;
    FILE *file = fopen(argv[1], "rb");
    if (!file) return 2;
    size_t length = fread(weights, 1, sizeof weights, file);
    if (!feof(file) || ferror(file) || fclose(file)) return 3;
    for (;;) {
        size_t got = fread(rgb, 1, sizeof rgb, stdin);
        if (!got && feof(stdin)) return 0;
        if (got != sizeof rgb) return 4;
        if (pfl_run(weights, length, rgb, &work, result)) return 5;
        if (pfl_point_prior(result, result + 216)) return 6;
        if (fwrite(result, sizeof result, 1, stdout) != 1) return 7;
    }
}
