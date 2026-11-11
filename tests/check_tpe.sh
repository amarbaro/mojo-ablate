#!/usr/bin/env bash
# TPE must beat random on a seeded 4D bowl, over 8 seeds, by mean best value.
set -euo pipefail
cd "$(dirname "$0")/.."; W=.work/tpetest; mkdir -p $W
mojo build -I src src/tpe.mojo -o .work/tpe 2> $W/build.err || { cat $W/build.err; echo "FAIL build: tpe"; exit 1; }
run() { local st=$1 s=$2; local f=$W/$st.$s; rm -f $f
  for i in $(seq 40); do p=$(.work/tpe $f $st $s 0,1 0,1 0,1 0,1)
    echo "$p $(echo $p | awk '{print ($1-.3)^2+($2-.7)^2+($3-.2)^2+($4-.6)^2}')" >> $f; done
  sort -g -k5 $f | head -1 | awk '{print $5}'; }
t=0; r=0; for s in 1 2 3 4 5 6 7 8; do t=$(awk -v a=$t -v b=$(run 10 $s) 'BEGIN{print a+b}'); r=$(awk -v a=$r -v b=$(run 99 $s) 'BEGIN{print a+b}'); done
echo "tpe $t random $r"; awk -v a=$t -v b=$r 'BEGIN{exit !(a<b)}' || { echo "FAIL tpe: not better than random"; exit 1; }
echo PASS check_tpe
