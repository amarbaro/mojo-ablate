#!/usr/bin/env bash
# extras gate: cert (the closed form against the dense difference of a real bake; a norm bake, a foreign ablate file
# and an empty input must not pass), proj (hand case), onset-rows (hand case: periodic, early row, healthy, aperiodic).
set -euo pipefail
cd "$(dirname "$0")/.."; W=.work/extras-check; rm -rf $W; mkdir -p $W/p $W/n
G=${MOJO_GGUF_CORE:-$HOME/Projects/mojo/mojo-libs/libs/gguf-core}/src
fail() { echo "FAIL $1: $2"; exit 1; }
for t in cert bake proj; do rm -f .work/$t
  mojo build -I src -I "$G" src/$t.mojo -o .work/$t > $W/$t.build.log 2>&1 || { cat $W/$t.build.log; fail build $t; }; done
mojo build -I "$G" tests/check_bake.mojo -o $W/check > $W/check.build.log 2>&1 || { cat $W/check.build.log; fail build check_bake; }
f32() { perl -e 'print pack("f<*", @ARGV)' -- "$@"; }
# cert: 2 layers, ffn_down 3 x 5; records are 2 x 5 floats
$W/check gen $W/p 0; $W/check gen $W/n 0; cp $W/p/t.gguf $W/base.gguf
f32 1 0 2 -1 .5  0 1 1 0 -2   .25 3 -1 2 0  1 1 1 1 1 > $W/good.bin
f32 2 2 0 1 -1  1 0 0 3 1 > $W/bad.bin
.work/cert form $W/base.gguf $W/p/ablate.bin $W/good.bin $W/bad.bin > $W/form.txt
.work/bake $W/p/t.gguf $W/p/ablate.bin > /dev/null; .work/bake $W/n/t.gguf $W/n/ablate.bin norm > /dev/null
.work/cert diff $W/base.gguf $W/p/t.gguf $W/good.bin $W/bad.bin > $W/diff.txt
.work/cert diff $W/base.gguf $W/n/t.gguf $W/good.bin $W/bad.bin > $W/diffn.txt
perl -e 'local $/; my @f = unpack("f<*", <STDIN>); $f[$_] *= 2 for 0..3; print pack("f<*", @f)' < $W/p/ablate.bin > $W/ab2.bin
.work/cert form $W/base.gguf $W/ab2.bin $W/good.bin $W/bad.bin > $W/form2.txt
close() { [ "$(wc -l < "$1")" = 2 ] && paste -d' ' "$1" "$2" | awk '{ for (c = 6; c <= 8; c += 2) { a = $c; b = $(c + 12); d = a - b
  if (d < 0) d = -d; m = (a > b ? a : b); if (m <= 0 || d / m > 1e-4) bad = 1 } } END { exit bad }'; }
close $W/form.txt $W/diff.txt || fail cert "form $(tr '\n' ';' < $W/form.txt) diff $(tr '\n' ';' < $W/diff.txt)"
close $W/form.txt $W/diffn.txt && fail gate "cert: the norm bake matched the plain form"
close $W/form2.txt $W/diff.txt && fail gate "cert: doubled lambdas matched the bake"
: > $W/empty.bin; .work/cert form $W/base.gguf $W/p/ablate.bin $W/empty.bin $W/bad.bin > /dev/null 2>&1 && fail gate "cert: empty input passed"
# proj: 1 layer, H 2; good mean (1, 0), bad mean (2, 2), v (0, 1): |d| sqrt 5, d.v 2, cos 2 / sqrt 5
f32 1 0 1 0 > $W/g.bin; f32 1 2 3 2 > $W/b.bin; f32 0 1 > $W/v.bin
.work/proj $W/g.bin $W/b.bin $W/v.bin 2 1 > $W/proj.txt
awk '{ if (($4 - 2.2360680) ^ 2 > 1e-10 || ($6 - 2) ^ 2 > 1e-10 || ($8 - 0.8944272) ^ 2 > 1e-10) exit 1 }' $W/proj.txt || fail proj "$(cat $W/proj.txt)"
f32 1 0 > $W/v2.bin; .work/proj $W/g.bin $W/b.bin $W/v2.bin 2 1 | awk '{ exit ($6 - 2) ^ 2 < 1e-10 }' || fail gate "proj: another direction gave the same dot"
# onset-rows, NPRED 14: row 1 period 3 from index 3; row 2 healthy; row 3 aperiodic; row 4 period 1 from index 9
printf '%s\n' '{"i":1,"ids":[9,9],"gen":[5,6,7,1,2,3,1,2,3,1,2,3,1,2]}' '{"i":2,"ids":[8],"gen":[4,4,9]}' \
  '{"i":3,"ids":[1],"gen":[1,2,3,4,5,6,7,8,9,10,11,12,13,14]}' '{"i":4,"ids":[3],"gen":[21,22,23,24,25,26,27,28,29,7,7,7,7,7]}' > $W/run.jsonl
tools/onset-rows.sh $W/run.jsonl 14 > $W/rows.tsv 2> $W/rows.err
printf 'O\t4\t9,9,5,6,7\t1\nO\t9\t3,21,22,23,24,25,26,27,28,29\t7\nE\t5\t3,21,22,23,24,25,26,27,28,29\t26\nH\t2\t8,4,4\t9\n' > $W/rows.want
cmp -s $W/rows.tsv $W/rows.want || fail onset "got $(tr '\n\t' '; ' < $W/rows.tsv)"
grep -qx 'onset: 3 runaways, 2 O, 1 E, 1 H, 1 without a period, median index 2' $W/rows.err || fail onset "$(cat $W/rows.err)"
echo "PASS check_extras: cert form = bake diff, 3 cert mutants caught; proj; onset-rows"
