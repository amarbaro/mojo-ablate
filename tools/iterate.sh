#!/usr/bin/env bash
# iterate.sh MODEL.gguf ROWS.tsv LAB ABLATE.bin ROUNDS OUT [norm]: does the direction come back after the edit?
# Round 0 captures the base model. Round r bakes the round's ablate file into the working copy (edits stack),
# recaptures the same rows with loopcap and prints, per layer, d.v of the new rows against ABLATE.bin's directions and
# its share of the base d.v. Then `directions` fits new directions on the recaptured rows; with ABLATE.bin's lambdas
# they are the next round's edit.
# ROWS.tsv: loopcap rows. LAB: one label per record (F good, L bad), e.g. metis-set.sh's tune.lab.
# Env: LOOPCAP (binary), L (5), H (1024), REC (19200 floats per record), OFF (14080, where the residuals start). CPU only.
set -euo pipefail
fail() { echo "FAIL $1: $2" >&2; exit 1; }
M=${1:?MODEL} ROWS=${2:?ROWS.tsv} LAB=${3:?LAB} AB=${4:?ABLATE.bin} R=${5:?ROUNDS} O=${6:?OUT} NORM=${7:-}
B=$(cd "$(dirname "$0")/.." && pwd)/.work; L=${L:-5} H=${H:-1024} REC=${REC:-19200} OFF=${OFF:-14080}
[ -x "${LOOPCAP:-}" ] || fail loopcap "set LOOPCAP to the loopcap binary"
for t in bake pick directions proj; do [ -x "$B/$t" ] || fail build "$B/$t missing"; done
[ "$(stat -c %s "$AB")" = $(((2 * L + L * H) * 4)) ] || fail ablate "$AB does not hold $L layers of $H"
mkdir -p "$O"; cp --reflink=auto "$M" "$O/m.gguf"; trap 'rm -f "$O/m.gguf"' EXIT
tail -c $((L * H * 4)) "$AB" > "$O/v0.bin"
cap() { "$LOOPCAP" cap "$O/m.gguf" "$ROWS" "$O/r$1" > "$O/r$1.cap.log" 2>&1 || fail cap "$(tail -1 "$O/r$1.cap.log")"
  "$B/pick" "$O/r$1.f32" "$LAB" "$REC" "$OFF" $((L * H)) F "$O/good$1.bin" > /dev/null
  "$B/pick" "$O/r$1.f32" "$LAB" "$REC" "$OFF" $((L * H)) L "$O/bad$1.bin" > /dev/null; rm -f "$O/r$1.f32"
  "$B/proj" "$O/good$1.bin" "$O/bad$1.bin" "$O/v0.bin" "$H" "$L" > "$O/proj$1.txt"; }
cap 0; ab=$AB
for ((r = 1; r <= R; r++)); do
  "$B/bake" "$O/m.gguf" "$ab" $NORM > "$O/bake$r.log" || fail bake "$(tail -1 "$O/bake$r.log")"
  cap "$r"
  paste -d' ' "$O/proj0.txt" "$O/proj$r.txt" | awk -v r="$r" '{ printf "round %d layer %d dot %.4f base %.4f share %.3f\n", r, $2, $14, $6, ($6 != 0 ? $14 / $6 : 0) }'
  "$B/directions" "$O/good$r.bin" "$O/bad$r.bin" "$H" "$O/v$r.bin" "$L" > /dev/null
  head -c $((2 * L * 4)) "$AB" > "$O/ab$r.bin"; cat "$O/v$r.bin" >> "$O/ab$r.bin"; ab=$O/ab$r.bin
done
