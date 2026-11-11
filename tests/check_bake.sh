#!/usr/bin/env bash
# bake gate: a 2-layer BF16 GGUF baked by src/bake.mojo must equal the dense dW = -lam v v^T W oracle.
set -euo pipefail
cd "$(dirname "$0")/.."; W=.work/bake-check; rm -rf $W; mkdir -p $W
G=${MOJO_GGUF_CORE:-$HOME/Projects/mojo/mojo-gguf-core}/src
mojo build -I src -I "$G" src/bake.mojo -o .work/bake 2> $W/build.err || { cat $W/build.err; echo "FAIL build: bake"; exit 1; }
mojo build -I "$G" tests/check_bake.mojo -o $W/check 2> $W/build.err || { cat $W/build.err; echo "FAIL build: check_bake"; exit 1; }
$W/check gen $W
.work/bake $W/t.gguf $W/ablate.bin || { echo "FAIL run: bake"; exit 1; }
$W/check cmp $W
