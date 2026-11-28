#!/usr/bin/env bash
# patch gate, on the 2-layer F32 fixture of check_bake: `from` (the v1 edit as a v2 patch bakes like the plain v1
# bake, not like the norm one), `neg` (bake then bake the negated patch moves the ffn_down output back; baking the
# patch twice does not), `inter` (a patch with itself adds up, with its negation cancels; a cut file fails).
set -euo pipefail
cd "$(dirname "$0")/.."; W=.work/patch-check; rm -rf $W; mkdir -p $W/a
G=${MOJO_GGUF_CORE:-$HOME/Projects/mojo/mojo-libs/libs/gguf-core}/src
fail() { echo "FAIL $1: $2"; exit 1; }
for t in patch bake cert; do rm -f $W/$t
  mojo build -I src -I "$G" src/$t.mojo -o $W/$t > $W/$t.build.log 2>&1 || { cat $W/$t.build.log; fail build $t; }; done
mojo build -I "$G" tests/check_bake.mojo -o $W/check > $W/check.build.log 2>&1 || { cat $W/check.build.log; fail build check_bake; }
f32() { perl -e 'print pack("f<*", @ARGV)' -- "$@"; }
$W/check gen $W/a 0; cp $W/a/t.gguf $W/base.gguf
f32 1 0 2 -1 .5  0 1 1 0 -2   .25 3 -1 2 0  1 1 1 1 1 > $W/good.bin; f32 2 2 0 1 -1  1 0 0 3 1 > $W/bad.bin
# from
$W/patch from $W/a/ablate.bin $W/base.gguf $W/p.abl > /dev/null
$W/bake $W/a/t.gguf $W/p.abl > /dev/null
# u is stored as f32, so the v2 bake is not ulp-equal to the v1 bake where the edit cancels a weight; the bar is the
# ffn_down output: the two bakes differ by <= 1e-10 of what the edit moves, and the v1 norm bake does not pass it.
move() { $W/cert diff "${2:-$W/base.gguf}" "$1" $W/good.bin $W/bad.bin | awk '{ s += $6 } END { print s + 0 }'; }
cp $W/base.gguf $W/v1.gguf; $W/bake $W/v1.gguf $W/a/ablate.bin > /dev/null
cp $W/base.gguf $W/v1n.gguf; $W/bake $W/v1n.gguf $W/a/ablate.bin norm > /dev/null
e=$(move $W/a/t.gguf); d=$(move $W/a/t.gguf $W/v1.gguf); dn=$(move $W/a/t.gguf $W/v1n.gguf)
awk -v e="$e" 'BEGIN { exit !(e > 0) }' || fail from "the bake moved nothing"
awk -v d="$d" -v e="$e" 'BEGIN { exit !(d <= 1e-10 * e) }' || fail from "v2 bake is $d away from the v1 bake, the edit moves $e"
awk -v d="$dn" -v e="$e" 'BEGIN { exit !(d > 1e-4 * e) }' || fail gate "from: the v1 norm bake passed ($dn of $e)"
# neg
$W/patch neg $W/p.abl $W/n.abl > /dev/null
cp $W/a/t.gguf $W/twice.gguf; $W/bake $W/a/t.gguf $W/n.abl > /dev/null; $W/bake $W/twice.gguf $W/p.abl > /dev/null
r=$(move $W/a/t.gguf); t=$(move $W/twice.gguf)
awk -v r="$r" -v e="$e" 'BEGIN { exit !(r <= 1e-10 * e) }' || fail neg "left $r of an edit that moved $e"
awk -v t="$t" -v e="$e" 'BEGIN { exit !(t > 2 * e) }' || fail gate "neg: the patch baked twice moved $t, the edit $e"
# inter
$W/patch inter $W/p.abl $W/p.abl $W/good.bin > $W/self.txt; $W/patch inter $W/p.abl $W/n.abl $W/good.bin > $W/anti.txt
[ "$(wc -l < $W/self.txt)" = 4 ] || fail inter "$(wc -l < $W/self.txt) lines for 2 layers"
awk '{ if (($6 - 1) ^ 2 > 1e-10 || ($8 - 1) ^ 2 > 1e-10 || ($5 == "ffn" && ($10 - 1) ^ 2 > 1e-10) || ($5 == "attn" && $10 != "-")) exit 1 }' $W/self.txt || fail inter "self: $(tr '\n' ';' < $W/self.txt)"
awk '{ if (($6 - 1) ^ 2 > 1e-10 || ($8 + 1) ^ 2 > 1e-10 || ($5 == "ffn" && ($10 + 1) ^ 2 > 1e-10)) exit 1 }' $W/anti.txt || fail inter "anti: $(tr '\n' ';' < $W/anti.txt)"
head -c 40 $W/p.abl > $W/cut.abl; $W/patch inter $W/p.abl $W/cut.abl > /dev/null 2>&1 && fail gate "inter: a cut file passed"
echo "PASS check_patch: from is $d from the v1 bake, neg leaves $r of $e, inter self 1 anti -1; 4 mutants caught"
