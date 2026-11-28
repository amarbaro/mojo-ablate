#!/usr/bin/env bash
# bake gate: 2-layer F32, F16 and BF16 GGUFs baked by src/bake.mojo (plain and norm) must equal the Float64 dense
# oracle; planted defects: a plain bake checked against the norm oracle and an unbaked file must FAIL. Q8_0: bytes equal
# tools/q8-oracle.py (plain and norm, v1 and v2, exact ties), mutants (half to even, max scale, requantize all) caught,
# params KEEPROWS 0.25 leaves the untouched rows byte-identical.
set -euo pipefail
cd "$(dirname "$0")/.."; W=.work/bake-check; rm -rf $W; mkdir -p $W
G=${MOJO_GGUF_CORE:-$HOME/Projects/mojo/mojo-libs/libs/gguf-core}/src
rm -f .work/bake
mojo build -I src -I "$G" src/bake.mojo -o .work/bake > $W/build.log 2>&1 || { cat $W/build.log; echo "FAIL build: bake"; exit 1; }
mojo build -I "$G" tests/check_bake.mojo -o $W/check > $W/build.log 2>&1 || { cat $W/build.log; echo "FAIL build: check_bake"; exit 1; }
for t in 0 1 30; do
  for n in 0 1; do D=$W/$t-$n; mkdir -p $D; $W/check gen $D $t
    $W/check cmp $D $t $n > $D/unbaked.log 2>&1 && { echo "FAIL gate: unbaked type $t passed"; exit 1; }
    .work/bake $D/t.gguf $D/ablate.bin $([ $n = 1 ] && echo norm) > $D/bake.log || { cat $D/bake.log; echo "FAIL run: bake type $t norm $n"; exit 1; }
    $W/check cmp $D $t $n
    $W/check cmp $D $t $((1 - n)) > $D/cross.log 2>&1 && { echo "FAIL gate: type $t norm $n passed the other oracle"; exit 1; }
  done
done
P=$W/p; mkdir -p $W/q8; rm -f .work/params
mojo build src/params.mojo -o .work/params > $W/build.log 2>&1 || { cat $W/build.log; echo "FAIL build: params"; exit 1; }
$W/check q8gen $W/q8
Q=$W/q8; O=tools/q8-oracle.py
python3 $O v2 $Q $Q/v2.bin; python3 $O ties2 $Q $Q/ties2.bin
PAR="1.5 0.5 1 0.5 1.0 0.5 1 0.5"
.work/params $Q/dirs.bin 2 8 $Q/v1.bin $PAR; .work/params $Q/dirs.bin 2 8 $Q/keep.bin $PAR 0.25
# case: src gguf, tensors list, ablate file, norm|plain, extra oracle flags
q8case() {
  local c=$1 src=$2 tl=$3 ab=$4 mode=$5; shift 5
  cp $Q/$src.gguf $Q/$c.gguf
  .work/bake $Q/$c.gguf $Q/$ab.bin $([ $mode = norm ] && echo norm) > $Q/$c.log 2>&1 || { cat $Q/$c.log; echo "FAIL run: bake Q8_0 $c"; exit 1; }
  grep 'Q8_0 rows' $Q/$c.log | head -1
  python3 $O check $Q/$src.gguf $Q/$c.gguf $Q/$tl.tensors $Q/$ab.bin $mode "$@" || { echo "FAIL gate: Q8_0 $c"; exit 1; }
}
for m in plain norm; do
  q8case v1-$m q8 q8 v1 $m; q8case v2-$m q8 q8 v2 $m
done
q8case tiesb ties ties ties2 plain
q8case keep q8 q8 keep norm --untouched
for mu in max; do
  python3 $O check $Q/q8.gguf $Q/v1-plain.gguf $Q/q8.tensors $Q/v1.bin plain --mutant $mu > $Q/mut-$mu.log 2>&1 && { echo "FAIL gate: Q8_0 mutant $mu passed"; exit 1; }
done
python3 $O check $Q/ties.gguf $Q/tiesb.gguf $Q/ties.tensors $Q/ties2.bin plain --mutant even > $Q/mut-ties.log 2>&1 && { echo "FAIL gate: ties mutant even passed"; exit 1; }
python3 $O check $Q/q8.gguf $Q/keep.gguf $Q/q8.tensors $Q/keep.bin norm --mutant all > $Q/mut-keep.log 2>&1 && { echo "FAIL gate: keep mutant all passed"; exit 1; }
python3 $O check $Q/q8.gguf $Q/q8.gguf $Q/q8.tensors $Q/v1.bin plain > $Q/mut-unbaked.log 2>&1 && { echo "FAIL gate: unbaked Q8_0 passed"; exit 1; }
echo "PASS check_bake: 3 types x 2 modes, Q8_0 v1/v2 x plain/norm + ties equal the oracle, mutants caught, KEEPROWS rows untouched"
