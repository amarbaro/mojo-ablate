#!/usr/bin/env bash
# doctor.sh RUN.jsonl MODEL.gguf OUT: `ablate doctor` steps 1 and 2, from a surg-gen run to the tune/hold split.
# RUN: per row i, ids, gen, ntc (raw replies in RUN.d/<i>.raw, needed for the loopcap rows). NPRED (env, default 1000).
# Step 1, classes: cap (gen length >= NPRED), multi (ntc > 1, not cap), healthy (the rest). `periodic` = the cap rows
#   with a periodic tail (the onset-rows.sh rule); it is a count inside cap, not a fourth class.
#   No cap and no multi row -> `FAIL doctor: nothing to fix`, exit 1.
# Step 2, split: per class, rows in id order alternate tune (position even) and hold (rules.md line 4). Per-split class
#   counts print before the capture rows are made. Writes OUT/:
#   rows.jsonl (i, class, t), tune.idx, hold.idx, loopcap.tsv (F and L rows of tune rows, surg-rows.sh rule),
#   onset.tsv (O, E, H rows of the tune cap and healthy rows, onset-rows.sh), doctor.tsv (key TAB value: model sha256 ...).
# DOCTOR_MUTANT=parity splits by id parity across classes (gate use only). SURGROWS overrides the surg-rows.sh path.
# DOCTOR_STEPS (default 1-2: stop after the split; 1-3: also the search and controls; 1-4: also proof and report).
# Step 3, search: per pair a capture with LOOPCAP (`LOOPCAP cap MODEL ROWS.tsv OUTPREFIX` writes OUTPREFIX.f32, REC floats
#   per row, ffn_down input at [0, L*FFN) and residuals from OFF; iterate.sh's contract) -> pair-X/set/{good,bad}.bin
#   (pair F: F good, L bad, from loopcap.tsv; pair O: E good, O bad, from onset.tsv; O is skipped without onset rows) plus
#   the trial-set files of DOCTOR_SET (a dir; or DOCTOR_QFILE: user-set.sh builds one from the split) -> tools/ablate.sh
#   (which fits the directions) into arm-X/ (env L H VOCAB required, as ablate.sh takes them) -> each arm scored by SCORE
#   (default tools/metis-eval.sh; `SCORE NAME ABLATE.bin [norm]` with W=OUT, appends a surg-eval line to OUT/results.tsv and
#   leaves the run in OUT/surg/runs/NAME-dev.jsonl). Arm names DF, DO. The winner (most FIX, F on a tie) gets three
#   controls DX-R1..3: perl srand 1, 2, 3 unit directions per layer with the winner's best-trial lambdas, norm bake as NORM.
# Step 4: boot.sh of the winner and the controls (against RUN), `cert diff` (CERTBIN) on the winner, tools/proof.sh, `bake
#   --verify`, then OUT/report.md (classes, arms, specificity, bootstrap, cert, verify). A failed verify still writes the
#   report, then `FAIL verify`, exit 1. OUT/winner -> arm-X/ holds ablate file, manifest, proof.
set -euo pipefail
fail() { echo "FAIL $1: $2" >&2; exit 1; }
R=${1:?RUN.jsonl} M=${2:?MODEL.gguf} O=${3:?OUT} N=${NPRED:-1000}
ST=${DOCTOR_STEPS:-1-2}
case $ST in 1-2|1-3|1-4) ;; *) fail steps "DOCTOR_STEPS=$ST: use 1-2, 1-3 or 1-4";; esac
T=$(cd "$(dirname "$0")" && pwd)
SR=${SURGROWS:-$HOME/Projects/mojo/mojo-neuron-lanes/metis-surgery/scripts/surg-rows.sh}
[ -s "$R" ] || fail run "$R empty"
[ -s "$M" ] || fail model "$M missing"
mkdir -p "$O"; rm -f "$O"/rows.jsonl "$O"/{tune,hold}.idx "$O"/{loopcap,onset}.tsv "$O"/doctor.tsv "$O"/{results,boot}.tsv "$O"/cert.txt "$O"/report.md
rm -rf "$O"/pair-* "$O"/arm-* "$O"/ctl "$O"/surg "$O"/winner; : > "$O/classes.txt"
say() { echo "$*" | tee -a "$O/classes.txt"; }
mut=${DOCTOR_MUTANT:-}
jq -c --argjson n "$N" --arg mut "$mut" -s '
  map({i, class: (if (.gen | length) >= $n then "cap" elif .ntc > 1 then "multi" else "healthy" end)}) | sort_by(.i)
  | (if $mut == "parity" then map(. + {t: (.i % 2 == 0)})
     else group_by(.class) | map(to_entries | map(.value + {t: (.key % 2 == 0)})) | add | sort_by(.i) end) | .[]' "$R" > "$O/rows.jsonl"
cnt() { jq -s --arg c "$1" '[.[] | select(.class == $c)] | length' "$O/rows.jsonl"; }
cap=$(cnt cap); multi=$(cnt multi); healthy=$(cnt healthy)
[ $((cap + multi)) -gt 0 ] || fail doctor "nothing to fix"
per=0
if [ "$cap" -gt 0 ]; then
  jq -c --argjson n "$N" 'select((.gen | length) >= $n)' "$R" > "$O/cap.run.jsonl"
  per=$("$T/onset-rows.sh" "$O/cap.run.jsonl" "$N" 2> "$O/cap.onset.err" | grep -c '^O' || true)
fi
say "classes: cap $cap periodic $per multi $multi healthy $healthy"
for s in tune hold; do
  f=true; [ "$s" = hold ] && f=false
  jq -r --argjson f "$f" 'select(.t == $f) | .i' "$O/rows.jsonl" > "$O/$s.idx"
  say "$s: $(jq -s -r --argjson f "$f" '[.[] | select(.t == $f)] | group_by(.class) | map("\(.[0].class) \(length)") | join(" ")' "$O/rows.jsonl")"
done
# capture rows: the tune subset as its own run, raw replies through a symlink
jq -c -s --slurpfile r "$O/rows.jsonl" '($r | map(select(.t) | .i)) as $t | .[] | select(.i as $i | $t | index($i))' "$R" > "$O/tune.run.jsonl"
rm -f "$O/tune.run.jsonl.d"; [ -d "$R.d" ] || fail raw "$R.d missing"; ln -s "$(cd "$R.d" && pwd)" "$O/tune.run.jsonl.d"
[ -x "$SR" ] || fail surgrows "$SR not executable"
"$SR" "$O/tune.run.jsonl" "$N" > "$O/loopcap.tsv"
jq -c -s --slurpfile r "$O/rows.jsonl" '($r | map(select(.t and .class != "multi") | .i)) as $t | .[] | select(.i as $i | $t | index($i))' "$R" > "$O/tune.onset.jsonl"
if [ "$per" -gt 0 ]; then "$T/onset-rows.sh" "$O/tune.onset.jsonl" "$N" > "$O/onset.tsv" 2> "$O/onset.err"; else : > "$O/onset.tsv"; fi
sha=$(sha256sum "$M" | cut -d' ' -f1)
printf 'model\t%s\nsha256\t%s\nrun\t%s\nnpred\t%s\ncap\t%s\nperiodic\t%s\nmulti\t%s\nhealthy\t%s\n' "$M" "$sha" "$R" "$N" "$cap" "$per" "$multi" "$healthy" > "$O/doctor.tsv"
echo "doctor: $(wc -l < "$O/loopcap.tsv") loopcap rows, $(wc -l < "$O/onset.tsv") onset rows, out $O"
[ "$ST" != 1-2 ] || exit 0

# ---- step 3: search per pair, scoring, controls
B=$(cd "$T/.." && pwd)/.work
L=${L:?L} H=${H:?H} VOCAB=${VOCAB:?VOCAB}; FFN=${FFN:-2816} REC=${REC:-19200} OFF=${OFF:-14080}
LOOPCAP=${LOOPCAP:?LOOPCAP}; SCORE=${SCORE:-$T/metis-eval.sh}; BAKE=${BAKE:-$B/bake}; CERTBIN=${CERTBIN:-$B/cert}
nm=""; [ "${NORM:-1}" != 1 ] || nm=norm
for x in "$LOOPCAP" "$SCORE" "$B/pick" "$B/params"; do [ -x "$x" ] || fail binary "$x missing"; done
SETB=${DOCTOR_SET:-}
if [ -z "$SETB" ]; then
  [ -n "${DOCTOR_QFILE:-}" ] || fail set "set DOCTOR_SET (trial set dir) or DOCTOR_QFILE (user-route questions)"
  SETB=$O/set; "$T/user-set.sh" "$R" "$DOCTOR_QFILE" "$SETB" "$O/rows.jsonl" > "$O/user-set.log" || fail set "user-set.sh: $(tail -1 "$O/user-set.log")"
fi
[ -d "$SETB" ] && [ ! -e "$SETB/modin-good.bin" ] || fail set "$SETB: not a dir, or holds modin files (controls are not fitted)"
pair() { # NAME ROWS.tsv GOODLABEL BADLABEL: capture, good.bin / bad.bin (+ cert records), the trial set, ablate.sh, score
  local p=$O/pair-$1 f
  mkdir -p "$p/set"; cut -f1 "$2" > "$p/lab"
  "$LOOPCAP" cap "$M" "$2" "$p/cap" > "$p/cap.log" 2>&1 || fail capture "$1: $(tail -1 "$p/cap.log")"
  pk() { "$B/pick" "$p/cap.f32" "$p/lab" "$REC" "$1" "$2" "$3" "$4" > /dev/null || fail pick "$1: $4"; [ -s "$4" ] || fail pick "$4 empty (no $3 rows)"; }
  pk "$OFF" $((L * H)) "$3" "$p/set/good.bin"; pk "$OFF" $((L * H)) "$4" "$p/set/bad.bin"
  pk 0 $((L * FFN)) "$3" "$p/cgood.bin"; pk 0 $((L * FFN)) "$4" "$p/cbad.bin"; rm -f "$p/cap.f32"
  for f in "$SETB"/*; do [ -e "$p/set/$(basename "$f")" ] || ln -s "$(readlink -f "$f")" "$p/set/$(basename "$f")"; done
  echo "step ablate $1"
  "$T/ablate.sh" "$M" "$p/set" "$O/arm-$1" > "$O/arm-$1.out" 2> "$O/arm-$1.err" || fail ablate "$1: $(tail -1 "$O/arm-$1.err")"
  W=$O "$SCORE" "D$1" "$O/arm-$1/best.bin" $nm > /dev/null || fail score "D$1"
}
pair F "$O/loopcap.tsv" F L
if [ -s "$O/onset.tsv" ]; then pair O "$O/onset.tsv" E O; else echo "pair O skipped: no onset rows"; fi
win=$(awk -F'\t' '$1 ~ /^D[FO]$/ { split($8, f, "/"); if (w == "" || f[1] > b) { b = f[1]; w = $1 } } END { print substr(w, 2) }' "$O/results.tsv")
[ -n "$win" ] || fail score "no arm line in $O/results.tsv"
A=$O/arm-$win; read -r -a bt <<< "$("$T/run-trials.sh" best "$A/trials.log" 8)"
[ "${#bt[@]}" -ge 8 ] || fail winner "$A/trials.log has no best trial"
[ "$(stat -c %s "$A/dirs.bin")" = $((L * H * 4)) ] || fail winner "$A/dirs.bin is not $L layers of $H"
mkdir -p "$O/ctl"; ctl=()
for s in 1 2 3; do
  perl -e 'srand($ARGV[0]); for (1..$ARGV[1]) { my @v = map { sqrt(-2 * log(1 - rand())) * cos(6.283185307179586 * rand()) } 1..$ARGV[2]; my $n = 0; $n += $_ ** 2 for @v; $n = sqrt $n; print pack("f<*", map { $_ / $n } @v) }' "$s" "$L" "$H" > "$O/ctl/dirs-R$s.bin"
  "$B/params" "$O/ctl/dirs-R$s.bin" "$L" "$H" "$O/ctl/R$s.v1" "${bt[@]:0:8}" > /dev/null || fail params "control $s"
  W=$O "$SCORE" "D$win-R$s" "$O/ctl/R$s.v1" $nm > /dev/null || fail score "D$win-R$s"; ctl+=("D$win-R$s")
done
echo "arms: $(awk -F'\t' '$1 ~ /^D/ { printf "%s FIX %s; ", $1, $8 }' "$O/results.tsv") winner D$win"
[ "$ST" = 1-4 ] || exit 0

# ---- step 4: bootstrap, certificate, proof, verify, report
for n in "D$win" "${ctl[@]}"; do
  [ -s "$O/surg/runs/$n-dev.jsonl" ] || fail boot "no run $O/surg/runs/$n-dev.jsonl"
  "$T/boot.sh" "$O/surg/runs/$n-dev.jsonl" "$R" 7 >> "$O/boot.tsv" || fail boot "$n"
done
[ -x "$CERTBIN" ] || fail binary "$CERTBIN missing"
"$CERTBIN" diff "$M" "$A/model.gguf" "$O/pair-$win/cgood.bin" "$O/pair-$win/cbad.bin" > "$O/cert.txt" 2> "$O/cert.err" || fail cert "$(tail -1 "$O/cert.err")"
BOOT=$O/boot.tsv CERT=$O/cert.txt "$T/proof.sh" "$A" "$O/results.tsv" "D$win" "${ctl[@]}" > /dev/null || fail proof "D$win"
vr=PASS; "$BAKE" --verify "$A/manifest.tsv" > "$O/verify.out" 2>&1 || vr=FAIL
ln -sfn "arm-$win" "$O/winner"
{ echo "# ablate doctor report"; echo
  echo "model \`$M\`, sha256 \`$(awk -F'\t' '$1 == "sha256" { print $2 }' "$O/doctor.tsv")\`, run \`$R\`, winner D$win"; echo
  echo "## Class counts"; echo; sed 's/^/    /' "$O/classes.txt"; echo
  echo "## Arm table"; echo; echo "| name | qset | rows | RA | MC | KEEP | CLOSE | FIX |"; echo "|---|---|---|---|---|---|---|---|"
  awk -F'\t' '$1 ~ /^D/ { printf "| %s | %s | %s | %s | %s | %s | %s | %s |\n", $1, $2, $3, $4, $5, $6, $7, $8 }' "$O/results.tsv"; echo
  echo "## Specificity"; echo
  awk -F'\t' '$1 == "result" { split($10, f, "/"); if ($2 == "arm") a = f[1]; else { s += f[1]; n++ } }
    $1 == "specificity" { v = $2 } END { printf "FIX of D'"$win"' %d / mean FIX of %d controls %.3f = specificity %s (the proof needs 2 or more)\n", a, n, (n ? s / n : 0), v }' "$A/proof.tsv"; echo
  echo "## Bootstrap intervals"; echo; echo "95 percent, ${NB:-2000} resamples of the rows (tools/boot.sh): name RA lo hi KEEP lo hi CLOSE lo hi"; echo; sed 's/^/    /' "$O/boot.tsv"; echo
  echo "## Certificate"; echo; echo "cert diff of the winner on the pair's ffn_down-input records:"; echo; sed 's/^/    /' "$O/cert.txt"; echo
  echo "## bake --verify"; echo; sed 's/^/    /' "$O/verify.out"; echo; echo "status: $vr"; } > "$O/report.md"
[ "$vr" = PASS ] || fail verify "$(tail -1 "$O/verify.out") (report $O/report.md)"
echo "PASS doctor report $O/report.md"
