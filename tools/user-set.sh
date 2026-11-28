#!/usr/bin/env bash
# user-set.sh B-DEV.jsonl QFILE OUT [ROWS.jsonl]: the user-route split for run-trials.sh ROUTE=user. (iTools survey: none fits.)
# B-DEV: the base user-route run (per row i = line of QFILE, gen). Runaways = gen length >= NPRED (1000): all of them.
# Healthy rows: 60, picked with awk srand(5) (the smallest random keys), listed in id order.
# Split: with ROWS.jsonl (metis-set.sh rows, field t = tune), a row goes where its t flag says, so the tune rows that
# fed the directions and module inputs never land in hold; 30 healthy rows are picked on each side. Without ROWS,
# within each class in id order even positions go to tune and odd to hold.
# Writes OUT/user-{tune,hold}.q.txt (the questions), .idx (original i per line, same order); prints per-split counts.
set -euo pipefail
fail() { echo "FAIL $1: $2" >&2; exit 1; }
BD=${1:?B-DEV.jsonl} Q=${2:?QFILE} O=${3:?OUT} ROWS=${4:-} NPRED=${NPRED:-1000}
[ -s "$BD" ] && [ -s "$Q" ] || fail input "$BD or $Q missing"
mkdir -p "$O"; rm -f "$O"/user-{tune,hold}.{q.txt,idx}
byt=0; : > "$O/tflag.tsv"
if [ -n "$ROWS" ]; then byt=1; jq -r '[.i, (if .t then 0 else 1 end)] | @tsv' "$ROWS" | sort -n > "$O/tflag.tsv"; fi
jq -r --argjson n "$NPRED" '[.i, ((.gen | length) >= $n)] | @tsv' "$BD" | sort -n > "$O/classes.tsv"
awk -F'\t' -v o="$O" -v byt="$byt" 'BEGIN { srand(5) }
  FILENAME ~ /tflag/ { tf[$1] = $2; next }
  FILENAME !~ /classes/ { q[FNR] = $0; next }
  { if (byt && !($1 in tf)) { print "FAIL rows: no t flag for row " $1 > "/dev/stderr"; exit 1 }
    if ($2 == "true") run[++nr] = $1; else { hid[++nh] = $1; key[$1] = rand() } }
  END {
    for (side = 0; side < (byt ? 2 : 1); side++) for (c = 0; c < (byt ? 30 : 60); c++) { best = 0
      for (j = 1; j <= nh; j++) { h = hid[j]
        if ((h in pk) || (byt && tf[h] != side)) continue
        if (!best || key[h] < key[best]) best = h }
      if (best) pk[best] = 1 }
    for (j = 1; j <= nr; j++) put(run[j], byt ? tf[run[j]] : (j - 1) % 2, "R")
    for (j = 1; j <= nh; j++) if (hid[j] in pk) put(hid[j], byt ? tf[hid[j]] : (m++) % 2, "H")
    for (s = 0; s < 2; s++) printf "%s: %d runaways + %d healthy\n", (s ? "hold" : "tune"), cnt[s, "R"] + 0, cnt[s, "H"] + 0
  }
  function put(i, s, c) { f = o "/user-" (s ? "hold" : "tune"); if (!(i in q)) { print "FAIL qfile: no line " i > "/dev/stderr"; exit 1 }
    print q[i] >> (f ".q.txt"); print i >> (f ".idx"); cnt[s, c]++ }' "$O/tflag.tsv" "$Q" "$O/classes.tsv"
rm -f "$O/classes.tsv" "$O/tflag.tsv"
