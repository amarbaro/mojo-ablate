#!/usr/bin/env bash
# fit gate (4 parts + planted defects + Metis-shape timing). Every run builds the binaries it tests.
# (i) ident: Cg = 0, m = 0, Cb full rank -> u = -lam w; bake v2 equals bake v1 byte for byte (F32 F16 BF16) and
# the v1 dense oracle to 1e-9 (F32).
# (ii) rand: fit u against the numpy Float64 oracle, v2 bake (plain, norm) <= 0.5 ulp, F32 F16 BF16.
# (iii) mutants: swapped Cg/Cb, missing lam, transposed (reversed) u must FAIL.
# (iv) sub: healthy inputs in a known subspace -> |dW x| on healthy inputs <= 1 % of the v1 edit's.
set -euo pipefail
cd "$(dirname "$0")/.."; W=.work/fit-check; rm -rf $W; mkdir -p $W
fail() { echo "FAIL $1: $2" >&2; exit 1; }
G=${MOJO_GGUF_CORE:-$HOME/Projects/mojo/mojo-libs/libs/gguf-core}/src
CAP="systemd-run --user --scope -q -p MemoryMax=4G"
rm -f $W/fit $W/bake $W/chk
mojo build -I src -I "$G" src/fit.mojo -o $W/fit > $W/build.log 2>&1 || { cat $W/build.log; fail build fit; }
mojo build -I src -I "$G" src/bake.mojo -o $W/bake > $W/build.log 2>&1 || { cat $W/build.log; fail build bake; }
mojo build -I "$G" tests/check_fit.mojo -o $W/chk > $W/build.log 2>&1 || { cat $W/build.log; fail build check_fit; }
O="python3 tools/fit-oracle.py"
runfit() { # DIR LOGAB_A LOGM_A LOGAB_F LOGM_F [GOOD BAD V1]
  local D=$1; shift; local L=("$@")
  $CAP $W/fit "${L[4]:-$D/good.bin}" "${L[5]:-$D/bad.bin}" "${L[6]:-$D/v1.abl}" $D/t.gguf $D/out.abl "${L[0]}" "${L[1]}" "${L[2]}" "${L[3]}" > $D/fit.log 2>&1 || { cat $D/fit.log; fail run "fit $D"; }
}
bakeit() { # DIR ABL norm?
  cp $1/t.gguf $1/b.gguf; $W/bake $1/b.gguf $2 ${3:-} > $1/bake.log 2>&1 || { cat $1/bake.log; fail run "bake $1"; }
}
for t in 0 1 30; do
  # (i)
  D=$W/i$t; mkdir -p $D; $W/chk gen $D $t ident
  runfit $D 0 -12 0 -12
  $O v1 $D; $O fit $D 0 -12 0 -12
  $W/chk cmpu $D 1e-6
  cp $D/t.gguf $D/t.orig; bakeit $D $D/out.abl; cp $D/b.gguf $D/t.gguf
  [ $t = 0 ] && $W/chk cmpb $D 0 wantI.f64 abs
  cp $D/t.orig $D/b.gguf; $W/bake $D/b.gguf $D/v1.abl > $D/bake1.log 2>&1 || fail run "bake v1 $D"
  cmp $D/b.gguf $D/t.gguf || fail gate "type $t: bake v2 differs from bake v1"
  echo "PASS ident type $t: bake v2 == bake v1 byte for byte"
  # (ii)
  D=$W/r$t; mkdir -p $D; $W/chk gen $D $t rand
  runfit $D 1 -3 2 -4
  $O fit $D 1 -3 2 -4; $W/chk cmpu $D 1e-5
  $O bake $D $D/out.abl
  for n in P N; do
    bakeit $D $D/out.abl $([ $n = N ] && echo norm); cp $D/t.gguf $D/t.orig; cp $D/b.gguf $D/t.gguf
    $W/chk cmpb $D $t want$n.f64 ulp; cp $D/t.orig $D/t.gguf
  done
done
# (iii) mutants on the F32 random case
D=$W/r0
runfit $D 1 -3 2 -4 $D/bad.bin $D/good.bin $D/v1.abl
$W/chk cmpu $D 1e-5 > $D/m1.log 2>&1 && fail gate "swapped Cg/Cb passed"
runfit $D 1 -3 2 -4
head -c 16 /dev/zero > $D/v1z.abl; tail -c +17 $D/v1.abl >> $D/v1z.abl
runfit $D 1 -3 2 -4 $D/good.bin $D/bad.bin $D/v1z.abl
$W/chk cmpu $D 1e-5 > $D/m2.log 2>&1 && fail gate "missing lam passed"
runfit $D 1 -3 2 -4
$O bake $D $D/out.abl; $W/chk mutate $D
cp $D/t.gguf $D/b.gguf; $W/bake $D/b.gguf $D/mut.abl > $D/m3b.log 2>&1 || fail run "bake of the mutated u"
cp $D/b.gguf $D/t.gguf
$W/chk cmpb $D 0 wantP.f64 ulp > $D/m3.log 2>&1 && fail gate "transposed u passed"
echo "PASS mutants: swapped Cg/Cb, missing lam, transposed u all caught"
# (iv)
D=$W/sub; mkdir -p $D; $W/chk gen $D 0 sub
runfit $D 4 -6 4 -6
$W/chk sub $D
# Metis-shape timing: L 5, H 1024, IA 1024, IF 2816; 1000 good and 300 bad random records of 19200 floats
M=$W/metis; mkdir -p $M
$W/chk rnd $M/good.bin 1000 19200; $W/chk rnd $M/bad.bin 300 19200; $W/chk rndv1 $M/v1.abl 5 1024
$CAP $W/fit $M/good.bin $M/bad.bin $M/v1.abl $HOME/Projects/mojo/mojo-baro/.work/mx/gate/metis-73m-x4096.gguf $M/out.abl 0 -3 0 -3 > $M/fit.log 2>&1 || { cat $M/fit.log; fail run "fit metis shape"; }
tail -n 1 $M/fit.log
echo "PASS check_fit"
