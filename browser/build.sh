#!/bin/sh
set -eu
cd "$(dirname "$0")"
"${ZIG:-zig}" cc -target wasm32-freestanding -std=c11 -O3 -ffp-contract=off \
    -ffreestanding -nostdlib -Wall -Wextra -Werror -I.. -Ifreestanding \
    -Wl,-z,stack-size=8192 -Wl,--no-entry -Wl,--export-memory -Wl,--strip-all \
    ../runtime.c bridge.c -o papillon.wasm
chmod 644 papillon.wasm
