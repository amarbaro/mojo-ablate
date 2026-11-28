#!/usr/bin/env bash
# onset-rows.sh RUN.jsonl [NPRED] [QMAX] > ROWS.tsv: loop-onset rows for loopcap from a surg-gen run (i, ids, gen).
# A runaway row (generation hit NPRED, default 1000) has onset p = the first index of its periodic tail: the smallest
# p with a period q <= QMAX (default 80) such that gen[j] == gen[j + q] for every j >= p, the tail holding >= 3 periods.
# Labels (pos = prompt length + index j in gen; the row at index j predicts gen[j + 1]):
#   O  runaway rows: j = p - 1, the last step before the loop
#   E  the same rows: j = (p - 1) / 2, an early step of the same sequence (only when p - 1 >= 8)
#   H  healthy rows: j = min(median O index, length - 2)
# Runaway rows without a periodic tail get no row; the count goes to stderr.
# Line: label TAB pos TAB ids (prompt + generated, cut after the last needed position) TAB the next id.
set -euo pipefail
fail() { echo "FAIL $1: $2" >&2; exit 1; }
R=${1:?RUN.jsonl}; N=${2:-1000}; Q=${3:-80}
[ -s "$R" ] || fail run "$R empty"
jq -r --argjson n "$N" '[.i, (.ids | map(tostring) | join(",")), (.gen[0:$n] | map(tostring) | join(",")),
  (if (.gen | length) >= $n then 1 else 0 end)] | @tsv' "$R" | awk -F'\t' -v Q="$Q" '
  function cut(ids, g, j,    s, t) { s = ids; for (t = 0; t <= j; t++) s = s "," g[t]; return s }
  { P = split($2, x, ","); n = split($3, y, ","); for (t = 0; t < n; t++) g[t] = y[t + 1]
    if ($4 == 0) { nh++; hid[nh] = $2; hg[nh] = $3; hp[nh] = P; next }
    runs++; best = n
    for (q = 1; q <= Q; q++) { i = n - 1 - q; while (i >= 0 && g[i] == g[i + q]) i--
      if (n - (i + 1) >= 3 * q && i + 1 < best) best = i + 1 }
    if (best == n) { none++; next }
    j = best - 1; s = cut($2, g, j); no++; oj[no] = j
    print "O\t" P + j "\t" s "\t" g[j + 1]
    if (j >= 8) { e = int(j / 2); ne++; print "E\t" P + e "\t" s "\t" g[e + 1] } }
  END { if (no == 0) { print "FAIL onset: no runaway row has a periodic tail" > "/dev/stderr"; exit 1 }
    for (a = 2; a <= no; a++) { v = oj[a]; for (b = a - 1; b >= 1 && oj[b] > v; b--) oj[b + 1] = oj[b]; oj[b + 1] = v }
    med = oj[int((no + 1) / 2)]
    for (k = 1; k <= nh; k++) { n = split(hg[k], y, ","); if (n < 2) continue
      for (t = 0; t < n; t++) g[t] = y[t + 1]
      j = (med < n - 2) ? med : n - 2; if (j < 0) j = 0; nH++
      print "H\t" hp[k] + j "\t" cut(hid[k], g, j) "\t" g[j + 1] }
    printf "onset: %d runaways, %d O, %d E, %d H, %d without a period, median index %d\n", runs, no, ne, nH, none, med > "/dev/stderr" }'
