#!/usr/bin/env bash
# boot.sh RUN.jsonl B-DEV.jsonl [SEED] [RUN2.jsonl]: bootstrap intervals of a user-route run.
# Per row flags are surg-eval's (NPRED 1000): ra (gen length >= NPRED), same (gen equals the base gen cut at NPRED),
# ok (under the cap with one call), base ra. NB (2000) resamples of the rows with replacement (awk srand(SEED), default 7);
# 95 % percentile interval (2.5 / 97.5) of RA (count), KEEP and CLOSE (shares among the resampled base-healthy rows).
# Point values are surg-eval's. One TSV line per run: name RA lo hi KEEP lo hi CLOSE lo hi. With RUN2 the same resamples
# add a line `A-B` with paired intervals of RA1 - RA2 and KEEP1 - KEEP2 (CLOSE columns "-").
# (code-reuse find, iTools survey: no bootstrap tool exists.)
set -euo pipefail
fail() { echo "FAIL $1: $2" >&2; exit 1; }
R=${1:?RUN.jsonl} BD=${2:?B-DEV.jsonl} SEED=${3:-7} R2=${4:-} NPRED=${NPRED:-1000} NB=${NB:-2000}
flags() { # RUN -> "i ra ok same bra" per row, sorted by i
  jq -rs --slurpfile b "$BD" --argjson n "$NPRED" '
    def ra: (.gen | length) >= $n; def n01: if . then 1 else 0 end;
    ($b | map({key: (.i | tostring), value: (.gen[0:$n] as $g | . + {gen: $g})}) | from_entries) as $B
    | .[] | . as $r | $B[.i | tostring] as $o
    | [.i, ($r | ra | n01), ((($r | ra | not) and .ntc == 1) | n01), ($r.gen == $o.gen | n01), ($o | ra | n01)] | @tsv' "$1" \
    | sort -n || fail flags "$1 against $BD"; }
F1=$(mktemp); F2=""; trap 'rm -f "$F1" "$F2"' EXIT; flags "$R" > "$F1"
if [ -n "$R2" ]; then F2=$(mktemp); flags "$R2" > "$F2"; fi
[ -s "$F1" ] || fail flags "no rows"
awk -F'\t' -v seed="$SEED" -v nb="$NB" -v n1="$(basename "$R" .jsonl)" -v n2="$(basename "${R2:-x}" .jsonl)" '
  function sortv(a, m,   i, j, t) { for (i = 2; i <= m; i++) { t = a[i]; for (j = i - 1; j >= 1 && a[j] > t; j--) a[j + 1] = a[j]; a[j + 1] = t } }
  function lo(a) { return a[int(0.025 * nb) + 1] }
  function hi(a) { return a[int(0.975 * nb)] }
  FNR == 1 { f++ }
  { ra[f, FNR] = $2; ok[f, FNR] = $3; same[f, FNR] = $4; bra[f, FNR] = $5; n[f] = FNR }
  END {
    nr = n[1]; if (f == 2 && n[2] != nr) { print "FAIL rows: the two runs differ in row count" > "/dev/stderr"; exit 1 }
    for (q = 1; q <= f; q++) { r0 = h0 = s0 = c0 = 0
      for (k = 1; k <= nr; k++) { r0 += ra[q, k]; if (!bra[q, k]) { h0++; s0 += same[q, k]; c0 += ok[q, k] } }
      pr[q] = r0; pk[q] = h0 ? s0 / h0 : 1; pc[q] = h0 ? c0 / h0 : 1 }
    srand(seed)
    for (b = 1; b <= nb; b++) {
      for (q = 1; q <= f; q++) r[q] = h[q] = s[q] = c[q] = 0
      for (k = 1; k <= nr; k++) { j = int(rand() * nr) + 1
        for (q = 1; q <= f; q++) { r[q] += ra[q, j]; if (!bra[q, j]) { h[q]++; s[q] += same[q, j]; c[q] += ok[q, j] } } }
      for (q = 1; q <= f; q++) { A[q, b] = r[q]; K[q, b] = h[q] ? s[q] / h[q] : 1; C[q, b] = h[q] ? c[q] / h[q] : 1 }
      if (f == 2) { dA[b] = r[1] - r[2]; dK[b] = (h[1] ? s[1] / h[1] : 1) - (h[2] ? s[2] / h[2] : 1) }
    }
    for (q = 1; q <= f; q++) { for (b = 1; b <= nb; b++) { x[b] = A[q, b]; y[b] = K[q, b]; z[b] = C[q, b] }
      sortv(x, nb); sortv(y, nb); sortv(z, nb)
      printf "%s\t%d\t%d\t%d\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\n", (q == 1 ? n1 : n2), pr[q], lo(x), hi(x), pk[q], lo(y), hi(y), pc[q], lo(z), hi(z) }
    if (f == 2) { for (b = 1; b <= nb; b++) { x[b] = dA[b]; y[b] = dK[b] } sortv(x, nb); sortv(y, nb)
      printf "%s-%s\t%d\t%d\t%d\t%.3f\t%.3f\t%.3f\t-\t-\t-\n", n1, n2, pr[1] - pr[2], lo(x), hi(x), pk[1] - pk[2], lo(y), hi(y) }
  }' "$F1" ${F2:+"$F2"}
