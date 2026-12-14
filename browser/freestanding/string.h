#ifndef PAPILLON_WASM_STRING_H
#define PAPILLON_WASM_STRING_H
#include <stddef.h>

void *memset(void *, int, size_t);
void *memcpy(void *restrict, const void *restrict, size_t);
int memcmp(const void *, const void *, size_t);
#endif
