#!/usr/bin/env bash
# trials gate (offline, CPU): tools/run-trials.sh with a stub spark whose answers depend on the pack it is given, stub
# bake / packer / fit / cert / surg-gen, the real tpe, params and kl. Checks: (a) a zero edit scores the base rate with
# keep 1; (b) an edit with keep 0.5 and the base rate scores worse than base; (c) the score formula; (d) mutant KW=0
# fails (b); (e) ROUTE=user the same (a), (b) and the mutant; (f) FIT=1 calls fit with the 4 extra dims and bakes its
# output; (g) cert columns; the real cert output parses; user-set.sh counts (and a mutant).
set -euo pipefail
cd "$(dirname "$0")/.."; W=$PWD/.work/trials-check; rm -rf "$W"; mkdir -p "$W"
fail() { echo "FAIL $1: $2"; exit 1; }
G=${MOJO_GGUF_CORE:-$HOME/Projects/mojo/mojo-libs/libs/gguf-core}/src
for t in tpe params kl cert bake; do rm -f .work/$t
  mojo build -I src -I "$G" src/$t.mojo -o .work/$t > "$W/$t.build.log" 2>&1 || { cat "$W/$t.build.log"; fail build $t; }; done
# stubs: the mode (base / zero / plant) travels bake -> copy -> packer -> pack -> spark
cat > "$W/stub-spark" <<'EOF'
#!/usr/bin/env bash
mode=$(cat "$BARO_PACK/mode"); echo '{"ready":true,"stub":1}'
while read -r q; do id=$(jq .id <<< "$q")
  if jq -e 'has("top_logprobs")' <<< "$q" > /dev/null; then perl -e 'print pack("f<*", 1, 2, 3, 4)' > "$BARO_DUMP_LOGITS_DIR/row-0.bin"
    echo "generated: 5"; echo '{"done":true,"finish":"length","n":1}'; continue; fi
  if [ $((id % 2)) = 1 ]; then echo "generated: $id 7 7"; echo '{"done":true,"finish":"length","n":3}'
  elif [ "$mode" = plant ] && [ $((id % 4)) = 0 ]; then echo "generated: 9 9"; echo '{"done":true,"finish":"stop","n":2}'
  else echo "generated: $id 7"; echo '{"done":true,"finish":"stop","n":2}'; fi
done
EOF
cat > "$W/stub-bake" <<'EOF'
#!/usr/bin/env bash
echo "$*" >> "$STUB_LOG/bake.args"; echo "mode=$STUB_MODE" >> "$1"
EOF
cat > "$W/stub-pack" <<'EOF'
#!/usr/bin/env bash
grep '^mode=' "$1" | tail -1 | cut -d= -f2 > "$2/mode"
EOF
cat > "$W/stub-fit" <<'EOF'
#!/usr/bin/env bash
echo "$*" >> "$STUB_LOG/fit.args"; cp "$3" "$5"
EOF
cat > "$W/stub-cert" <<'EOF'
#!/usr/bin/env bash
echo "layer 0 lam 1.0 good 2.0 bad 1.0 sel 0.5 rel 0.1"; echo "layer 1 lam 1.0 good 4.0 bad 2.0 sel 0.5 rel 0.2"
EOF
cat > "$W/stub-gg" <<'EOF'
#!/usr/bin/env bash
mode=$(grep '^mode=' "$1" | tail -1 | cut -d= -f2); echo "NGL=$NGL NPRED=$NPRED" >> "$STUB_LOG/gg.env"; k=0
while read -r q; do k=$((k + 1)); o=${q#q}
  if [ $((o % 2)) = 1 ]; then g=$(jq -nc --argjson o "$o" --argjson n "$NPRED" '[range($n) | $o]')
  elif [ "$mode" = plant ] && [ $((o % 4)) = 0 ]; then g='[9,9]'; else g="[$o,7]"; fi
  echo "{\"i\":$k,\"ntc\":1,\"gen\":$g}"; done < "$2" > "$3"
EOF
chmod +x "$W"/stub-*; export STUB_LOG=$W
mkdir -p "$W/basepack"; echo base > "$W/basepack/mode"; printf 'MODEL\n' > "$W/model.gguf"; head -c 64 /dev/zero > "$W/dirs.bin"
# spark set: tune ids 1-8, hold ids 21-28, odd ids run away; KL rows = the even ids
SET=$W/set; mkdir -p "$SET"
for s in tune:1 hold:21; do n=${s%:*}; a=${s#*:}
  for i in $(seq $a $((a + 7))); do echo "{\"id\":$i,\"prompt\":[1,2]}"; done > "$SET/$n.jsonl"
  for i in $(seq $((a + 1)) 2 $((a + 7))); do echo "{\"id\":$i,\"prompt\":[1,2]}"; done > "$SET/$n.kl.jsonl"; done
# user set: same ids as questions q<i>; BDEV = the base run (odd: runaway of NPRED 5 tokens, even: [i,7])
USET=$W/uset; mkdir -p "$USET"; NP=5
for s in tune:1 hold:21; do n=${s%:*}; a=${s#*:}; seq $a $((a + 7)) | sed 's/^/q/' > "$USET/user-$n.q.txt"; seq $a $((a + 7)) > "$USET/user-$n.idx"; done
jq -nc --argjson n $NP '(range(1; 31) | {i: ., ntc: 1, gen: (if . % 2 == 1 then [range($n) | 1] else [., 7] end)})' > "$W/bdev.jsonl"
rt() { # NAME N SETDIR [ENV=..]...: one run into $W/NAME
  local name=$1 n=$2 sd=$3; shift 3; rm -rf "$W/$name"
  env BAKE="$W/stub-bake" FITBIN="$W/stub-fit" CERTBIN="$W/stub-cert" SURGGEN="$W/stub-gg" PACKER="$W/stub-pack" BARO_PY=bash "$@" \
    tools/run-trials.sh "$W/stub-spark" "$W/basepack" "$W/dirs.bin" 2 4 4 "$n" 1 "$sd" "$W/$name" "$W/model.gguf" > "$W/$name.out" 2> "$W/$name.err" \
    || { cat "$W/$name.err"; fail run "$name"; }; }
col() { awk -F'\t' -v c="$2" '{ v = $c } END { print v }' "$W/$1/trials.tsv"; }   # last trial's column
base_rate() { cut -d' ' -f1 "$W/$1/base-tune.res"; }
near() { awk -v a="$1" -v b="$2" 'BEGIN { d = a - b; exit !((d < 0 ? -d : d) < 1e-6) }'; }
worse() { awk -v a="$1" -v b="$2" 'BEGIN { exit !(a > b + 0.5) }'; }   # (b): the planted score exceeds base by the keep penalty
# (a) zero edit, spark route
rt za 2 "$SET" STUB_MODE=zero
near "$(base_rate za)" 0.5 || fail a "base rate $(base_rate za)"
near "$(col za 3)" 0.5 && near "$(col za 4)" 0 && near "$(col za 5)" 1 && near "$(col za 6)" "$(base_rate za)" || fail a "zero edit: $(tail -1 "$W/za/trials.tsv")"
grep -Eq 'best hold rate kl keep score secs: 0.5 0(.0)? 1 0.5 ' "$W/za.out" || fail a "hold line: $(tail -1 "$W/za.out")"
awk -F'\t' 'NF != 11 || $8 < 0 || $9 < 0 { exit 1 }' "$W/za/trials.tsv" || fail a "trials.tsv columns (bake, repack seconds)"
grep -q ' norm$' "$W/bake.args" || fail a "bake without norm by default"
# (b) planted edit: keep 0.5, rate unchanged
rt zb 1 "$SET" STUB_MODE=plant
near "$(col zb 3)" "$(base_rate zb)" && near "$(col zb 5)" 0.5 || fail b "plant: $(tail -1 "$W/zb/trials.tsv")"
worse "$(col zb 6)" "$(base_rate zb)" || fail b "planted edit did not score worse: $(tail -1 "$W/zb/trials.tsv")"
# (c) formula on fixed numbers: 0.3 + 10 * (0.05 - 0.02) + 2 * (0.8 - 0.5) = 1.2; no penalty at keep >= 0.8, KL <= budget
near "$(tools/run-trials.sh score 0.3 0.05 0.5)" 1.2 || fail c "score 0.3 0.05 0.5 = $(tools/run-trials.sh score 0.3 0.05 0.5)"
near "$(tools/run-trials.sh score 0.3 0.01 0.9)" 0.3 || fail c "no-penalty case"
near "$(KW=5 KEEP_BAR=0.9 tools/run-trials.sh score 0.1 0 0.5)" 2.1 || fail c "KW / KEEP_BAR override"
# (d) mutant KW=0: (b) must fail
rt zd 1 "$SET" STUB_MODE=plant KW=0
worse "$(col zd 6)" "$(base_rate zd)" && fail d "mutant KW=0 still passed (b)"
# (e) user route
: > "$W/gg.env"; rt ua 2 "$USET" STUB_MODE=zero ROUTE=user BDEV="$W/bdev.jsonl" NPRED=$NP
near "$(base_rate ua)" 0.5 || fail e "user base rate $(base_rate ua)"
near "$(col ua 3)" 0.5 && near "$(col ua 4)" 0 && near "$(col ua 5)" 1 && near "$(col ua 6)" 0.5 || fail e "user zero edit: $(tail -1 "$W/ua/trials.tsv")"
grep -qx "NGL=99 NPRED=$NP" "$W/gg.env" || fail e "surg-gen env: $(head -1 "$W/gg.env")"
rt ub 1 "$USET" STUB_MODE=plant ROUTE=user BDEV="$W/bdev.jsonl" NPRED=$NP
near "$(col ub 3)" 0.5 && near "$(col ub 5)" 0.5 && worse "$(col ub 6)" "$(base_rate ub)" || fail e "user plant: $(tail -1 "$W/ub/trials.tsv")"
rt ud 1 "$USET" STUB_MODE=plant ROUTE=user BDEV="$W/bdev.jsonl" NPRED=$NP KW=0
worse "$(col ud 6)" "$(base_rate ud)" && fail e "user mutant KW=0 still passed (b)"
[ "$(col ua 9)" = 0 ] || fail e "user route repacked ($(col ua 9) s)"
# (f) FIT=1: 4 more dims, fit before bake
printf 'GOOD' > "$W/good.in"; printf 'BAD' > "$W/bad.in"; : > "$W/fit.args"; : > "$W/bake.args"
rt zf 1 "$SET" STUB_MODE=zero FIT=1 GOODIN="$W/good.in" BADIN="$W/bad.in"
[ "$(wc -w < "$W/zf/trials.tsv")" -ge 12 ] && [ "$(awk -F'\t' '{ n = split($2, a, " "); print n }' "$W/zf/trials.tsv")" = 12 ] || fail f "trial params are not 12 dims"
read -r -a fa < "$W/fit.args"
[ "${#fa[@]}" = 9 ] && [ "${fa[0]}" = "$W/good.in" ] && [ "${fa[1]}" = "$W/bad.in" ] && [ "${fa[2]}" = "$W/zf/ab.bin" ] && [ "${fa[3]}" = "$W/model.gguf" ] \
  && [ "${fa[4]}" = "$W/zf/ab2.bin" ] || fail f "fit args: ${fa[*]}"
read -r -a p12 < <(cut -f2 "$W/zf/trials.tsv" | head -1)
[ "${fa[5]}" = "${p12[8]}" ] && [ "${fa[8]}" = "${p12[11]}" ] || fail f "fit dims ${fa[*]:5} are not the trial's last 4 (${p12[*]:8})"
grep -q "ab2.bin" "$W/bake.args" || fail f "bake did not take fit's output: $(cat "$W/bake.args")"
# (g) cert columns: the stub's 2 layers sum to good 6, sel 1; without CERT_* the columns are -
rt zg 1 "$SET" STUB_MODE=zero CERT_GOOD="$W/good.in" CERT_BAD="$W/bad.in"
[ "$(col zg 10)" = 6 ] && [ "$(col zg 11)" = 1 ] || fail g "cert columns $(col zg 10) $(col zg 11)"
[ "$(col za 10)" = - ] && [ "$(col za 11)" = - ] || fail g "cert columns without CERT_*: $(col za 10) $(col za 11)"
# (g1) CERT_MAX pre-screen: the stub's good move 6 > 5 skips the pass and scores failed (rate 1, keep 0); 7 > 6 runs it
rt zc 1 "$SET" STUB_MODE=zero CERT_GOOD="$W/good.in" CERT_BAD="$W/bad.in" CERT_MAX=5
[ "$(col zc 3)" = 1 ] && [ "$(col zc 5)" = 0 ] || fail g1 "CERT_MAX 5 did not skip: rate $(col zc 3) keep $(col zc 5)"
rt zd 1 "$SET" STUB_MODE=zero CERT_GOOD="$W/good.in" CERT_BAD="$W/bad.in" CERT_MAX=7
[ "$(col zd 5)" = 1 ] || fail g1 "CERT_MAX 7 skipped a trial under it: keep $(col zd 5)"
# (g2) the real cert output parses: base -> edited copy moves the output, base -> base moves nothing
mojo build -I "$G" tests/check_bake.mojo -o "$W/check" > "$W/cb.build.log" 2>&1 || { cat "$W/cb.build.log"; fail build check_bake; }
mkdir -p "$W/p"; "$W/check" gen "$W/p" 0; cp "$W/p/t.gguf" "$W/base.gguf"
f32() { perl -e 'print pack("f<*", @ARGV)' -- "$@"; }
f32 1 0 2 -1 .5  0 1 1 0 -2   .25 3 -1 2 0  1 1 1 1 1 > "$W/g.bin"; f32 2 2 0 1 -1  1 0 0 3 1 > "$W/b.bin"
.work/bake "$W/p/t.gguf" "$W/p/ablate.bin" > /dev/null
read -r rg rs <<< "$(.work/cert diff "$W/base.gguf" "$W/p/t.gguf" "$W/g.bin" "$W/b.bin" | tools/run-trials.sh certsum)"
read -r zg0 zs0 <<< "$(.work/cert diff "$W/base.gguf" "$W/base.gguf" "$W/g.bin" "$W/b.bin" | tools/run-trials.sh certsum)"
awk -v a="$rg" -v b="$zg0" 'BEGIN { exit !(a > 0 && b == 0) }' || fail g2 "real cert: edited good $rg, unedited good $zg0"
# (h) user-set.sh: 266 rows, 34 runaways (i = 1 or i % 8 == 0); tune 17 + 30, hold 17 + 30, disjoint, idx matches the questions
jq -nc --argjson n $NP '(range(1; 267) | {i: ., ntc: 1, gen: (if . == 1 or . % 8 == 0 then [range($n) | 1] else [., 7] end)})' > "$W/ubd.jsonl"
seq 1 266 | sed 's/^/q/' > "$W/ubd.q.txt"
us() { NPRED=$NP "${1:-tools/user-set.sh}" "$W/ubd.jsonl" "$W/ubd.q.txt" "$2"; }
us tools/user-set.sh "$W/us1" > "$W/us1.out"; us tools/user-set.sh "$W/us2" > /dev/null
[ "$(cat "$W/us1.out")" = "$(printf 'tune: 17 runaways + 30 healthy\nhold: 17 runaways + 30 healthy')" ] || fail h "counts: $(cat "$W/us1.out")"
cmp -s "$W/us1/user-tune.idx" "$W/us2/user-tune.idx" || fail h "not deterministic"
for s in tune hold; do [ "$(wc -l < "$W/us1/user-$s.q.txt")" = 47 ] && [ "$(sed 's/^/q/' "$W/us1/user-$s.idx")" = "$(cat "$W/us1/user-$s.q.txt")" ] || fail h "$s q/idx"; done
[ "$(cat "$W"/us1/user-{tune,hold}.idx | sort | uniq -d | wc -l)" = 0 ] || fail h "tune and hold share rows"
sed 's/% 2/% 3/g' tools/user-set.sh > "$W/user-set-mut.sh"; chmod +x "$W/user-set-mut.sh"
[ "$(us "$W/user-set-mut.sh" "$W/us3")" = "$(cat "$W/us1.out")" ] && fail h "mutant (alternate by 3) gave the same counts"
printf '1 1 0.33953\n2 2 0.276483\n3 3 0.226415\n4 4 1.5\n5 5 0.226415\n' > "$W/best.log"
b=$(LC_ALL=de_DE.UTF-8 tools/run-trials.sh best "$W/best.log" 2); [ "$b" = "3 3 0.226415" ] || fail best "got '$b' under de_DE"
mb=$(LC_ALL=de_DE.UTF-8 sort -g -k3 "$W/best.log" | head -1); [ "$mb" != "3 3 0.226415" ] || fail best "the locale mutant is not caught here"
echo "PASS check_trials: best under de_DE (locale mutant caught), CERT_MAX pre-screen, zero edit = base, keep 0.5 worse, formula, KW=0 mutant caught (spark and user), FIT dims, cert columns, user-set"
