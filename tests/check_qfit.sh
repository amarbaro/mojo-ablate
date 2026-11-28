#!/usr/bin/env bash
# qfit gate (item Q): src/qfit.mojo against tools/qfit-oracle.py (numpy, float64) on a random case (dW and its rank-3
# truncation), an identity case (X_g empty, m -> 0, X_b square full rank: dW X_b = BETA T_b), the bake of the R stacked v2
# edits against the dense sum (<= 0.5 ulp per edit), `tb` (T_b bit exact) and `slice`. Planted defects that must FAIL: a
# transposed solve (QFIT_MUTANT=transpose, both cases), a bake that skips the last pair.
set -euo pipefail
cd "$(dirname "$0")/.."; W=.work/qfit-check; rm -rf $W; mkdir -p $W
fail() { echo "FAIL $1: $2" >&2; exit 1; }
G=${MOJO_GGUF_CORE:-$HOME/Projects/mojo/mojo-libs/libs/gguf-core}/src
O=tools/qfit-oracle.py
rm -f .work/qfit $W/bake
mojo build -I src -I "$G" src/qfit.mojo -o .work/qfit > $W/build.log 2>&1 || { cat $W/build.log; fail build "qfit"; }
mojo build -I src -I "$G" src/bake.mojo -o $W/bake > $W/build-bake.log 2>&1 || { cat $W/build-bake.log; fail build "bake"; }
for k in random ident; do mkdir -p $W/$k; python3 -I $O gen $W/$k $k; done
# random case: R 3 of rank 6
D=$W/random
.work/qfit $D/XB.bin $D/TB.bin $D/XG.bin $D/model.gguf $D/out.abl 3 0 -3 1.7 > $D/qfit.log 2>&1 || { cat $D/qfit.log; fail run "qfit random"; }
python3 -I $O fit $D 3 0 -3 1.7
QFIT_MUTANT=transpose .work/qfit $D/XB.bin $D/TB.bin $D/XG.bin $D/model.gguf $D/mut.abl 3 0 -3 1.7 > $D/mut.log 2>&1 || true
cp $D/mut.r1.abl $D/hold.r1.abl; mkdir -p $W/m; cp $D/XB.bin $D/TB.bin $D/XG.bin $D/model.gguf $W/m/
for p in 1 2 3; do cp $D/mut.r$p.abl $W/m/out.r$p.abl; done
python3 -I $O fit $W/m 3 0 -3 1.7 > $W/m/oracle.log 2>&1 && fail gate "transposed-solve mutant passed (random)"
# identity case: full rank 6 <= 8
I=$W/ident
.work/qfit $I/XB.bin $I/TB.bin $I/XG.bin $I/model.gguf $I/out.abl 6 0 -14 1.5 > $I/qfit.log 2>&1 || { cat $I/qfit.log; fail run "qfit ident"; }
python3 -I $O fit $I 6 0 -14 1.5 ident
QFIT_MUTANT=transpose .work/qfit $I/XB.bin $I/TB.bin $I/XG.bin $I/model.gguf $W/m/out.abl 6 0 -14 1.5 > $I/mut.log 2>&1 || true
cp $I/XB.bin $I/TB.bin $I/XG.bin $I/model.gguf $W/m/
python3 -I $O fit $W/m 6 0 -14 1.5 ident > $W/m/oracle2.log 2>&1 && fail gate "transposed-solve mutant passed (identity)"
# bake: the 3 stacked edits in sequence equal the dense sum
cp $D/model.gguf $D/baked.gguf
for p in 1 2 3; do $W/bake $D/baked.gguf $D/out.r$p.abl > $D/bake$p.log 2>&1 || { cat $D/bake$p.log; fail run "bake pair $p"; }; done
python3 -I $O bake $D 3
cp $D/model.gguf $D/short.gguf
for p in 1 2; do $W/bake $D/short.gguf $D/out.r$p.abl > /dev/null; done
cp $D/baked.gguf $D/good.gguf; cp $D/short.gguf $D/baked.gguf
python3 -I $O bake $D 3 > $D/short.log 2>&1 && fail gate "bake without the last pair passed"
cp $D/good.gguf $D/baked.gguf
# defaults: the short form R BETA equals A 3, M -4 byte for byte, and differs from A 0 (a default of 0 must FAIL here)
.work/qfit $D/XB.bin $D/TB.bin $D/XG.bin $D/model.gguf $D/def.abl 3 1.7 > $D/def.log 2>&1 || { cat $D/def.log; fail run "qfit short form"; }
.work/qfit $D/XB.bin $D/TB.bin $D/XG.bin $D/model.gguf $D/a3.abl 3 3 -4 1.7 > /dev/null 2>&1 || fail run "qfit A 3"
for p in 1 2 3; do cmp -s $D/def.r$p.abl $D/a3.r$p.abl || fail defaults "short form pair $p is not A 3, M -4"; done
cmp -s $D/def.r1.abl $D/out.r1.abl && fail gate "short form equals A 0, M -3: the defaults are not applied"
# tb: T_b rows bit exact; slice
.work/qfit tb $D/model.gguf $D/fires.tsv $D/TB2.bin > $D/tb.log || { cat $D/tb.log; fail run tb; }
python3 -I $O tb $D
.work/qfit slice $D/rec.bin 40 7 12 $D/sl.bin > $D/sl.log || { cat $D/sl.log; fail run slice; }
python3 -I $O slice $D 40 7 12
echo "PASS check_qfit: dW and rank-3 truncation = numpy (1e-6), identity dW X_b = BETA T_b, 3 stacked v2 bakes = the replayed edits (0.5 ulp) and the dense sum (summed half-ulps), tb bit exact, slice exact, transposed-solve and short-bake mutants caught"
