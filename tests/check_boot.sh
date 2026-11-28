#!/usr/bin/env bash
# boot gate: tools/boot.sh against surg-eval's point values of a real run, run = base, a synthetic KEEP of exactly 0.5
# over 200 healthy rows (binomial half-width ~0.069), determinism, and a mutant that resamples without replacement.
set -euo pipefail
cd "$(dirname "$0")/.."; W=.work/boot-check; rm -rf $W; mkdir -p $W
fail() { echo "FAIL $1: $2"; exit 1; }
AB=${AB_T:-$HOME/Projects/mojo/mojo-ablate/.work/mx/surg/runs/ab-T-dev.jsonl} BD=${BDEV:-.work/ev/surg/b-dev.jsonl}
[ -s "$AB" ] && [ -s "$BD" ] || fail input "$AB or $BD missing"
near() { awk -v a="$1" -v b="$2" -v t="${3:-0.0006}" 'BEGIN { d = a - b; exit !((d < 0 ? -d : d) <= t) }'; }
# (1) ab-T point values equal 33 / 0.556 / 0.845 (surg-eval's RA, KEEP, CLOSE)
tools/boot.sh "$AB" "$BD" > $W/abT.tsv
read -r _ ra _ _ kp _ _ cl _ _ < $W/abT.tsv
pt="33 / $kp / $cl"
[ "$ra" = 33 ] && near "$kp" 0.556 && near "$cl" 0.845 || fail point "RA $ra KEEP $kp CLOSE $cl, want 33 0.556 0.845"
# (2) run = base: KEEP [1, 1]
tools/boot.sh "$BD" "$BD" > $W/base.tsv
read -r _ _ _ _ kp klo khi _ _ _ < $W/base.tsv
[ "$kp" = 1.000 ] && [ "$klo" = 1.000 ] && [ "$khi" = 1.000 ] || fail base "KEEP $kp [$klo, $khi]"
# (3) synthetic: 200 healthy rows (gen [i,7]), 66 runaways (1000 tokens); the run keeps exactly half the healthy gens
jq -nc '(range(1; 201) | {i: ., ntc: 1, gen: [., 7]}), (range(201; 267) | {i: ., ntc: 1, gen: [range(1000)]})' > $W/sb.jsonl
jq -c 'if .i <= 200 and .i % 2 == 0 then .gen = [.i, 9] else . end' $W/sb.jsonl > $W/sr.jsonl
half() { local f=$1; read -r _ _ _ _ kp klo khi _ _ _ < "$f"
  near "$kp" 0.5 && awk -v l="$klo" -v h="$khi" 'BEGIN { w = (h - l) / 2; exit !(w >= 0.055 && w <= 0.085) }'; }
tools/boot.sh $W/sr.jsonl $W/sb.jsonl > $W/half.tsv
half $W/half.tsv || fail halfwidth "$(cat $W/half.tsv)"
# (4) same seed twice = same bytes; another seed moves the interval
tools/boot.sh $W/sr.jsonl $W/sb.jsonl > $W/half2.tsv; cmp -s $W/half.tsv $W/half2.tsv || fail seed "same seed, different bytes"
tools/boot.sh $W/sr.jsonl $W/sb.jsonl 8 > $W/half8.tsv; cmp -s $W/half.tsv $W/half8.tsv && fail seed "another seed gave the same bytes"
# paired: run1 = half-kept run, run2 = base-like run; RA diff 0, KEEP diff -0.5 (run2 keeps all)
tools/boot.sh $W/sr.jsonl $W/sb.jsonl 7 $W/sb.jsonl > $W/pair.tsv
[ "$(wc -l < $W/pair.tsv)" = 3 ] || fail pair "$(cat $W/pair.tsv)"
read -r _ dra _ _ dk dlo dhi _ _ _ <<< "$(sed -n 3p $W/pair.tsv)"
[ "$dra" = 0 ] && near "$dk" -0.5 && near "$dlo" -0.57 0.04 && near "$dhi" -0.43 0.04 || fail pair "$(sed -n 3p $W/pair.tsv)"
# (5) mutant: every resample takes each row once (without replacement) -> zero width -> (3) must fail
sed 's/j = int(rand() \* nr) + 1/j = k/' tools/boot.sh > $W/boot-mut.sh; chmod +x $W/boot-mut.sh
cmp -s tools/boot.sh $W/boot-mut.sh && fail gate "the mutant sed changed nothing"
$W/boot-mut.sh $W/sr.jsonl $W/sb.jsonl > $W/mut.tsv
half $W/mut.tsv && fail gate "mutant without replacement passed the half-width check: $(cat $W/mut.tsv)"
echo "PASS check_boot: ab-T $pt, base [1, 1], half-width ok, deterministic, paired, mutant caught"
