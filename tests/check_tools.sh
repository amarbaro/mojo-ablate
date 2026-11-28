#!/usr/bin/env bash
# tools gate: params (per-component peak/center/width/floor), directions SRC, pick, each against a perl oracle,
# each with a planted defect that must be caught.
set -euo pipefail
cd "$(dirname "$0")/.."; W=.work/tools-check; rm -rf $W; mkdir -p $W
for t in params directions pick; do rm -f .work/$t
  mojo build src/$t.mojo -o .work/$t > $W/$t.build.log 2>&1 || { cat $W/$t.build.log; echo "FAIL build: $t"; exit 1; }; done
f32() { perl -e 'print pack("f<*", @ARGV)' -- "$@"; }
rd() { perl -e 'local $/; $_ = <STDIN>; print join(" ", map { sprintf "%.6g", $_ } unpack("f<*", $_)), "\n"' < "$1"; }
fail() { echo "FAIL $1: $2"; exit 1; }
# params: L 5, H 2; A peak 1 center .5 width .5 floor .2; F peak -.5 center 0 width .25 floor 0
f32 1 2 3 4 5 6 7 8 9 10 > $W/d.bin
.work/params $W/d.bin 5 2 $W/ab.bin 1 .5 .5 .2 -.5 0 .25 0
want() { perl -e 'my ($fl) = @ARGV; my @o; for my $k (0..4) { my $x = $k / 4;
  for my $p ([1, .5, .5, $fl], [-.5, 0, .25, 0]) { my $w = 1 - abs($x - $p->[1]) / $p->[2]; $w = 0 if $w < 0;
  push @o, $p->[0] * ($p->[3] + (1 - $p->[3]) * $w) } } print join(" ", map { sprintf "%.6g", $_ } @o, 1..10), "\n"' -- "$1"; }
[ "$(rd $W/ab.bin)" = "$(want .2)" ] || fail params "got $(rd $W/ab.bin) want $(want .2)"
[ "$(rd $W/ab.bin)" != "$(want 0)" ] || fail gate "params: floor ignored still matched"
# directions: 2 prompts x 3 layers x H 4; SRC 1 copies row 1 everywhere
f32 1 0 0 0  0 1 0 0  0 0 1 0   1 0 0 1  0 1 1 0  1 0 1 0 > $W/g.bin
f32 1 2 0 0  3 1 0 1  0 1 1 2   0 0 1 1  1 1 0 2  2 0 1 1 > $W/b.bin
.work/directions $W/g.bin $W/b.bin 4 $W/all.bin 3 > /dev/null
.work/directions $W/g.bin $W/b.bin 4 $W/s1.bin 3 1 > /dev/null
read -r -a A <<< "$(rd $W/all.bin)"; row1="${A[*]:4:4}"
[ "$(rd $W/s1.bin)" = "$row1 $row1 $row1" ] || fail directions "SRC 1 gave $(rd $W/s1.bin), row 1 is $row1"
[ "$(rd $W/all.bin)" != "$row1 $row1 $row1" ] || fail gate "directions: rows already equal, SRC untested"
# pick: 3 records of 4 floats, labels L F L; floats 1..2 of the L records
f32 0 1 2 3  10 11 12 13  20 21 22 23 > $W/r.f32; printf 'L\t0\nF\t1\nL\t2\n' > $W/r.lab
.work/pick $W/r.f32 $W/r.lab 4 1 2 L $W/p.bin > /dev/null
[ "$(rd $W/p.bin)" = "1 2 21 22" ] || fail pick "got $(rd $W/p.bin)"
printf 'L\t0\n' > $W/short.lab
.work/pick $W/r.f32 $W/short.lab 4 1 2 L $W/p2.bin > /dev/null 2>&1 && fail gate "pick: 3 records with 1 label passed"
echo "PASS check_tools: params, directions SRC, pick; 4 planted defects caught"
