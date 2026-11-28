#!/usr/bin/env bash
# proof.sh OUT RESULTS.tsv ARM CONTROL...: writes OUT/proof.tsv beside OUT/manifest.tsv (item P; .work/verify reads it).
# RESULTS.tsv = surg-eval results (name qset rows RA MC KEEP CLOSE FIX, FIX = fixed/runaways); the last line of ARM and of
# every CONTROL (the arm's random controls, 3 or more) is copied. Env: BOOT = tools/boot.sh output (arm and controls),
# CERT = `cert diff BASE EDIT GOOD BAD` output. Rows (key TAB fields): base_sha256, set_sha256:FILE, bake_mode, arm,
# result TAB arm|control TAB surg-eval fields, boot TAB boot.sh fields, specificity = FIX arm / mean FIX controls (999 when
# the controls fixed none and the arm did, 0 when the arm fixed none), cert TAB layer TAB good TAB bad TAB sel,
# tool_sha256:NAME. A flat TSV: the undo, stacking and interference work reads it.
set -euo pipefail
fail() { echo "FAIL $1: $2" >&2; exit 1; }
O=${1:?OUT} RES=${2:?RESULTS.tsv} ARM=${3:?ARM}; shift 3
[ $# -ge 1 ] || fail controls "no CONTROL name"
M=$O/manifest.tsv P=$O/proof.tsv; [ -s "$M" ] || fail manifest "$M missing"; [ -s "$RES" ] || fail results "$RES missing"
role() { local l; l=$(awk -F'\t' -v n="$2" '$1 == n { l = $0 } END { print l }' "$RES"); [ -n "$l" ] || fail results "no line for $2 in $RES"
  printf 'result\t%s\t%s\n' "$1" "$l"; }
{ role arm "$ARM"; for c in "$@"; do role control "$c"; done; } > "$P.res"
{ awk -F'\t' '$1 == "model_sha256" { print "base_sha256\t" $2 } $1 ~ /^set_sha256:/ || $1 == "bake_mode" { print }' "$M"
  printf 'arm\t%s\n' "$ARM"; cat "$P.res"
  if [ -n "${BOOT:-}" ]; then [ -s "$BOOT" ] || fail boot "$BOOT missing"; awk '{ print "boot\t" $0 }' "$BOOT"; fi
  if [ -n "${CERT:-}" ]; then [ -s "$CERT" ] || fail cert "$CERT missing"
    awk '/^layer/ { printf "cert\t%s\t%s\t%s\t%s\n", $2, $6, $8, $10 }' "$CERT"; fi
  awk -F'\t' '{ split($10, f, "/"); if ($2 == "arm") a = f[1]; else { s += f[1]; n++ } }
    END { m = n ? s / n : 0; v = (m > 0) ? a / m : ((a > 0) ? 999 : 0); printf "specificity\t%.4f\n", v }' "$P.res"
  awk -F'\t' '$1 ~ /^bin_sha256:/ { sub(/^bin_sha256:/, "", $1); print "tool_sha256:" $1 "\t" $2 }' "$M"
} > "$P.tmp"
mv "$P.tmp" "$P"; rm -f "$P.res"; echo "PASS proof $P"
