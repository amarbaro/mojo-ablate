#!/usr/bin/env bash
# check_doctor.sh (CPU): tools/doctor.sh on the Metis dev base run. 34 cap rows and 34 periodic; per-class split counts
# equal an independent jq recount (17 + 17 cap); a run with no failing row fails with `FAIL doctor: nothing to fix`;
# a parity-split mutant is caught by the count check. Scratch: .work/ev/j/.
set -euo pipefail
fail() { echo "FAIL $1: $2" >&2; exit 1; }
B=$(cd "$(dirname "$0")/.." && pwd); D=$B/tools/doctor.sh
RUN=${RUN:-$B/.work/ev/surg/b-dev.jsonl}; MODEL=${MODEL:-$HOME/Projects/mojo/mojo-baro/.work/mx/gate/metis-73m-x4096.gguf}
W=$B/.work/ev/j; mkdir -p "$W"
[ -s "$RUN" ] || fail input "$RUN missing"

# independent recount from the run alone: per class, tune = positions 0,2,.. (ceil n/2), hold = floor n/2
exp=$(jq -r -s '[.[] | {i, c: (if (.gen | length) >= 1000 then "cap" elif .ntc > 1 then "multi" else "healthy" end)}]
  | group_by(.c) | map({c: .[0].c, n: length}) | map("\(.c) \((.n + 1) / 2 | floor) \(.n / 2 | floor)") | join(";")' "$RUN")
tune_exp=$(tr ';' '\n' <<< "$exp" | awk '$2 > 0 { printf "%s%s %d", (s++ ? " " : ""), $1, $2 }')
hold_exp=$(tr ';' '\n' <<< "$exp" | awk '$3 > 0 { printf "%s%s %d", (s++ ? " " : ""), $1, $3 }')
echo "recount: tune [$tune_exp] hold [$hold_exp]"

# check OUTDIR: run doctor on RUN, compare to the recount; prints the stdout lines
run_doc() { "$D" "$RUN" "$MODEL" "$1" > "$1.log" 2>&1 || { cat "$1.log" >&2; fail doctor "exit non-zero on $RUN"; }; }
run_doc "$W/real"
grep -q '^classes: cap 34 periodic 34 ' "$W/real.log" || fail classes "want cap 34 periodic 34: $(grep '^classes' "$W/real.log")"
[ "$(grep '^tune:' "$W/real.log")" = "tune: $tune_exp" ] || fail split "tune line: $(grep '^tune:' "$W/real.log") vs [$tune_exp]"
[ "$(grep '^hold:' "$W/real.log")" = "hold: $hold_exp" ] || fail split "hold line: $(grep '^hold:' "$W/real.log") vs [$hold_exp]"
cap_t=$(jq -s '[.[] | select(.class == "cap" and .t)] | length' "$W/real/rows.jsonl")
cap_h=$(jq -s '[.[] | select(.class == "cap" and (.t | not))] | length' "$W/real/rows.jsonl")
[ "$cap_t" = 17 ] && [ "$cap_h" = 17 ] || fail split "cap tune $cap_t hold $cap_h, want 17 + 17"
[ "$(wc -l < "$W/real/tune.idx")" = "$(jq -s '[.[] | select(.t)] | length' "$W/real/rows.jsonl")" ] || fail idx "tune.idx rows"
[ -s "$W/real/loopcap.tsv" ] && [ -s "$W/real/onset.tsv" ] || fail capture "loopcap.tsv or onset.tsv empty"
# capture rows come from tune rows only: every L/F/O row's ids start with a tune row's prompt
[ "$(cut -f1 "$W/real/loopcap.tsv" | sort -u | tr -d '\n')" = CFL ] || [ "$(cut -f1 "$W/real/loopcap.tsv" | sort -u | tr -d '\n')" = FL ] || fail capture "loopcap labels"
sha=$(sha256sum "$MODEL" | cut -d' ' -f1)
[ "$(awk -F'\t' '$1 == "sha256" { print $2 }' "$W/real/doctor.tsv")" = "$sha" ] || fail model "doctor.tsv sha256"
echo "real: $(grep '^classes' "$W/real.log"); $(wc -l < "$W/real/loopcap.tsv") loopcap, $(wc -l < "$W/real/onset.tsv") onset rows"

# no failing row: a copy of the healthy rows only (short gen, one call)
jq -c -s '.[] | select((.gen | length) < 1000 and .ntc <= 1)' "$RUN" > "$W/clean.jsonl"
rc=0; "$D" "$W/clean.jsonl" "$MODEL" "$W/clean" > "$W/clean.log" 2>&1 || rc=$?
[ "$rc" != 0 ] || fail synthetic "doctor exited 0 on a run with no failing row"
[ "$(cat "$W/clean.log")" = "FAIL doctor: nothing to fix" ] || fail synthetic "message: $(cat "$W/clean.log")"

# mutant: id-parity split across classes must differ from the recount
rc=0; DOCTOR_MUTANT=parity "$D" "$RUN" "$MODEL" "$W/mut" > "$W/mut.log" 2>&1 || rc=$?
if [ "$(grep '^tune:' "$W/mut.log")" = "tune: $tune_exp" ] && [ "$(grep '^hold:' "$W/mut.log")" = "hold: $hold_exp" ]; then
  fail mutant "parity split passed the count check"
fi
echo "mutant caught: $(grep '^tune:' "$W/mut.log")"

# ---- steps 3 and 4 on a tiny synthetic run: 2-layer F32 GGUF, stub spark / packer / loopcap / surg-rows / score / cert;
# the real directions, params, tpe, kl, bake, verify, pick, boot, proof, ablate. Run rows: 1-6 cap (periodic tail from
# index 10), 7-9 two calls, 10-12 healthy. Stub score: arm DF fixes 8, DO 3, a control STUB_CTL (default 1) of 6.
S=$W/syn; rm -rf "$S"; mkdir -p "$S/run.jsonl.d" "$S/set" "$S/g" "$B/.work"
G=${MOJO_GGUF_CORE:-$HOME/Projects/mojo/mojo-libs/libs/gguf-core}/src; BIN=$B/.work
for t in tpe params kl bake directions verify pick; do rm -f "$BIN/$t"
  mojo build -I "$B/src" -I "$G" "$B/src/$t.mojo" -o "$BIN/$t" > "$S/$t.build.log" 2>&1 || { cat "$S/$t.build.log" >&2; fail build "$t"; }; done
mojo build -I "$G" "$B/tests/check_bake.mojo" -o "$S/check" > "$S/cb.build.log" 2>&1 || { cat "$S/cb.build.log" >&2; fail build check_bake; }
"$S/check" gen "$S/g" 0 > /dev/null; cp "$S/g/t.gguf" "$S/base.gguf"; rm -rf "$S/g"
jq -nc '(range(1; 13)) as $i | {i: $i, ids: [1, 2, 3], ntc: (if $i >= 7 and $i <= 9 then 2 else 1 end),
  gen: (if $i <= 6 then ([range(10; 20)] + [range(0; 20) | (. % 2) + 1]) else [5, 6] end)}' > "$S/run.jsonl"
cat > "$S/stub-spark" <<'EOF'
#!/usr/bin/env bash
echo '{"ready":true,"stub":1}'
while read -r q; do id=$(jq .id <<< "$q")
  if jq -e 'has("top_logprobs")' <<< "$q" > /dev/null; then perl -e 'print pack("f<*", 1, 2, 3, 4)' > "$BARO_DUMP_LOGITS_DIR/row-0.bin"
    echo "generated: 5"; echo '{"done":true,"finish":"length","n":1}'; continue; fi
  if [ $((id % 2)) = 1 ]; then echo "generated: $id 7 7"; echo '{"done":true,"finish":"length","n":3}'
  else echo "generated: $id 7"; echo '{"done":true,"finish":"stop","n":2}'; fi
done
EOF
printf '#!/usr/bin/env bash\necho base > "$2/mode"\n' > "$S/stub-pack"
printf '#!/usr/bin/env bash\njq -r .i "$1" | while read -r i; do printf "F\\t3\\t1,2,3\\t4\\nL\\t5\\t1,2,3,4,5\\t6\\n"; done\n' > "$S/stub-sr"
cat > "$S/stub-cap" <<'EOF'
#!/usr/bin/env bash
perl -e 'open F, $ARGV[0] or die; while (<F>) { my ($l) = split /\t/; my $b = ($l =~ /^[LO]$/); $k++;
  print pack("f<*", map { ($b ? 2 : 1) * sin($_ * $k + ($b ? 1.7 : 0)) } 1..$ARGV[1]) }' "$3" "$REC" > "$4.f32"
EOF
cat > "$S/stub-score" <<'EOF'
#!/usr/bin/env bash
n=$1; mkdir -p "$W/surg/runs"; echo "$n $2" >> "$W/score.calls"
case $n in *-R*) f=${STUB_CTL:-1};; DF) f=8;; DO) f=3;; *) f=0;; esac
printf '%s\tdev\t12\t6\t0\t0.9\t0.9\t%s/6\n' "$n" "$f" >> "$W/results.tsv"; cp "$STUB_RUN" "$W/surg/runs/$n-dev.jsonl"
EOF
printf '#!/usr/bin/env bash\necho "layer 0 lam 1.0 good 2.0 bad 1.0 sel 0.5 rel 0.1"; echo "layer 1 lam 1.0 good 4.0 bad 2.0 sel 0.5 rel 0.2"\n' > "$S/stub-cert"
chmod +x "$S"/stub-*; mkdir -p "$S/basepack"; echo base > "$S/basepack/mode"
for s in tune:1 hold:21; do n=${s%:*}; a=${s#*:}
  for i in $(seq $a $((a + 7))); do echo "{\"id\":$i,\"prompt\":[1,2]}"; done > "$S/set/$n.jsonl"
  for i in $(seq $((a + 1)) 2 $((a + 7))); do echo "{\"id\":$i,\"prompt\":[1,2]}"; done > "$S/set/$n.kl.jsonl"; done
export L=2 H=3 VOCAB=4 FFN=4 REC=14 OFF=8 NPRED=30 TRIALS=2 STARTUP=1 NB=40 BARO_PY=bash ENGINE=$S/stub-spark PACK=$S/basepack PACKER=$S/stub-pack \
  LOOPCAP=$S/stub-cap SCORE=$S/stub-score CERTBIN=$S/stub-cert SURGROWS=$S/stub-sr DOCTOR_SET=$S/set STUB_RUN=$S/run.jsonl
dr() { local d=$1; shift; env "$@" "$D" "$S/run.jsonl" "$S/base.gguf" "$S/$d" > "$S/$d.log" 2> "$S/$d.err"; }
# DOCTOR_STEPS unset: steps 1-2 only; a bad value fails
dr d12 || fail steps "default run failed: $(tail -1 "$S/d12.err")"
grep -q '^classes: cap 6 periodic 6 multi 3 healthy 3$' "$S/d12.log" || fail steps "classes line: $(grep '^classes' "$S/d12.log")"
[ -s "$S/d12/loopcap.tsv" ] && [ ! -e "$S/d12/pair-F" ] && [ ! -e "$S/d12/results.tsv" ] && [ ! -e "$S/d12/report.md" ] || fail steps "DOCTOR_STEPS unset ran past step 2"
rc=0; dr dbad DOCTOR_STEPS=5 || rc=$?; [ "$rc" != 0 ] && grep -q '^FAIL steps' "$S/dbad.err" || fail steps "DOCTOR_STEPS=5 was accepted"
# steps 1-4
dr d14 DOCTOR_STEPS=1-4 || fail doctor "steps 1-4 failed: $(tail -1 "$S/d14.err")"
D4=$S/d14; RP=$D4/report.md
for s in "Class counts" "Arm table" "Specificity" "Bootstrap intervals" "Certificate" "bake --verify"; do grep -q "^## $s" "$RP" || fail report "no section $s"; done
grep -q 'cap 6 periodic 6 multi 3 healthy 3' "$RP" && grep -q 'winner DF' "$RP" && grep -q 'specificity 8.0000' "$RP" && grep -q '^status: PASS' "$RP" \
  && grep -qx '    exact' "$RP" && grep -q '^    layer 1 lam' "$RP" || fail report "content: $(grep -E 'winner|specificity|status' "$RP")"
[ "$(grep -c '^| D' "$RP")" = 5 ] || fail report "arm table rows: $(grep '^| D' "$RP")"
[ "$(awk -F'\t' '$1 == "specificity" { print $2 }' "$D4/arm-F/proof.tsv")" = 8.0000 ] && [ "$(readlink "$D4/winner")" = arm-F ] || fail proof "proof.tsv or winner link"
[ -d "$D4/arm-O" ] && [ -s "$D4/pair-O/set/good.bin" ] || fail pairs "pair O not built"
# controls: the winner's lambdas (first 2L floats), their own unit directions, three different seeds
for s in 1 2 3; do c=$D4/ctl/R$s.v1
  cmp -s -n $((2 * L * 4)) "$c" "$D4/arm-F/best.bin" || fail controls "R$s lambdas differ from the winner's"
  cmp -s "$c" "$D4/arm-F/best.bin" && fail controls "R$s equals the winner's file"
  [ "$(perl -e 'local $/; open F, $ARGV[0]; binmode F; my @v = unpack("f<*", <F>); my $ok = (@v == 6); for my $l (0, 1) { my $n = 0; $n += $v[$l * 3 + $_] ** 2 for 0..2; $ok &&= abs($n - 1) < 1e-5 } print $ok ? "unit" : "bad"' "$D4/ctl/dirs-R$s.bin")" = unit ] || fail controls "R$s is not a unit direction per layer"
done
cmp -s "$D4/ctl/dirs-R1.bin" "$D4/ctl/dirs-R2.bin" && fail controls "seeds 1 and 2 gave the same directions"
[ "$(wc -l < "$D4/score.calls")" = 5 ] || fail controls "score calls: $(cat "$D4/score.calls")"
# mutant: every control fixes as much as the arm -> specificity 1, verify fails, the report still holds the verdict
rc=0; dr d14m DOCTOR_STEPS=1-4 STUB_CTL=8 || rc=$?
[ "$rc" != 0 ] && grep -q '^FAIL verify' "$S/d14m.err" || fail mutant "controls equal to the arm did not fail verify (rc $rc)"
[ "$(awk -F'\t' '$1 == "specificity" { print $2 }' "$S/d14m/arm-F/proof.tsv")" = 1.0000 ] && grep -q '^status: FAIL' "$S/d14m/report.md" || fail mutant "specificity 1.0000 or status FAIL missing"
echo "synthetic: steps 1-4 end to end (winner DF, specificity 8.0000, exact), controls checked, mutant specificity 1.0000 fails verify, default stops at step 2"
echo "PASS check_doctor"
