#ifndef PAPILLON_WASM_MATH_H
#define PAPILLON_WASM_MATH_H
#define INFINITY __builtin_inff()
#define isfinite(x) __builtin_isfinite(x)

#define expf wasm_expf
__attribute__((import_module("env"), import_name("expf"))) float expf(float);
#endif
