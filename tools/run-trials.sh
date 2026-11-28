#!/usr/bin/env bash
# Trial loop. Usage: run-trials.sh ENGINE PACK DIRS.bin L H VOCAB TRIALS STARTUP SET OUT MODEL.gguf
#   run-trials.sh score RATE KL KEEP   prints the score of three numbers;  run-trials.sh certsum < cert-diff-output
#   run-trials.sh best LOG ND          the best trials.log line (LC_ALL=C: under de_DE `sort -g` read 0.226 as 0)
# MODEL.gguf: the F32 base. ENGINE, PACK (the base dense q8 pack) and VOCAB matter on the spark route only.
# Per trial: params -> (FIT=1: fit) -> cp MODEL COPY -> bake COPY AB [norm] -> repack COPY (engine-pack.py --dense) ->
#   a pass with BARO_PACK = the new pack and no BARO_ABLATE. NORM=1 (default) bakes with `norm`, NORM=0 plain.
#   bake and repack seconds are columns of trials.tsv: t params rate kl keep score secs bake repack cert_good cert_sel.
# Score on tune, minimized: rate + KLW * max(0, KL - KL_BUDGET) + KW * max(0, KEEP_BAR - keep). Base and best also run
#   on hold, which prints rate, KL, KEEP and score. A pass = one resident engine (BARO_SERVE=1) that runs a split's rate
#   rows (GEN tokens, STOP) and its KL rows (1 token; logits from BARO_DUMP_LOGITS_DIR). SET holds tune.jsonl, hold.jsonl
#   and tune.kl.jsonl, hold.kl.jsonl, one {"id":N,"prompt":[ids]} per line.
# Rate: RATE=cap, a row hits when it runs to GEN tokens; RATE=kw, its decoded text holds a line of KWFILE (needs
#   BARO_TOKENIZE and GGUF). KEEP = share of the base's non-hit rows whose ids stay equal to the base.
# ROUTE=user (spark is the default): no spark, no repack. SET holds user-{tune,hold}.q.txt and .idx (tools/user-set.sh);
#   BDEV = the base user-route run (b-dev.jsonl, per row i, gen). A trial runs SURGGEN COPY QFILE OUT.jsonl with NGL=99
#   NPRED=1000 (GPU: run inside gpu-wait). rate = share of rows with gen length >= NPRED; KEEP = share of the base's
#   non-runaway rows whose gen equals the base gen cut at NPRED; KL is not measured (0, no KL term). Base rate and
#   base gens come from BDEV, there is no base run.
# FIT=1: BOUNDS gets 4 more dims after the 8 params dims (log10 a/b and log10 m, attn then ffn); the trial runs
#   FITBIN GOODIN BADIN ab.bin MODEL ab2.bin p8 p9 p10 p11 (env GOODIN, BADIN) and bakes ab2.bin.
# CERT_GOOD + CERT_BAD (ffn_down-input records): each trial logs `cert diff MODEL COPY GOOD BAD` summed over layers
#   (good move, sel); no decision uses it unless CERT_MAX is set: a trial whose good move is above CERT_MAX runs no
#   pass and is scored as failed (rate 1, keep 0), plan 2 item H2's pre-screen.
# Env: GEN (300), STOP (JSON, e.g. [[8169]]), KL_BUDGET (0.02), KLW (10), KEEP_BAR (0.80), KW (2), SEED (7), BOUNDS (per
#   component: peak center width floor), BAKE FITBIN CERTBIN SURGGEN PACKER BARO_PY (binaries, for tests), BINDIR (where
#   params, tpe, kl, bake, fit, cert are; default .work: pin a search to binaries no gate rebuilds).
#   MINFREE_KB (0 = off): wait before each pass and bake until OUT's disk has that much room. A killed run resumes
#   from OUT/trials.log.
set -euo pipefail
fail() { echo "FAIL $1: $2" >&2; exit 1; }
BUD=${KL_BUDGET:-0.02} KLW=${KLW:-10} KEEP_BAR=${KEEP_BAR:-0.80} KW=${KW:-2}
score() { awk -v r="$1" -v k="$2" -v p="$3" -v b="$BUD" -v w="$KLW" -v kb="$KEEP_BAR" -v kw="$KW" \
  'BEGIN { print r + w * (k > b ? k - b : 0) + kw * (p < kb ? kb - p : 0) }'; }
certsum() { awk '/^layer/ { g += $6; s += $10 } END { print g + 0, s + 0 }'; }
case ${1:-} in score) score "${2:?RATE}" "${3:?KL}" "${4:?KEEP}"; exit 0;; certsum) certsum; exit 0;;
  best) LC_ALL=C sort -s -g -k$((${3:?ND} + 1)) "${2:?LOG}" | head -1; exit 0;; esac
E_=${1:?ENGINE} P=$2 D=$3 L=$4 H=$5 V=$6 N=$7 S=$8 SET=$9 O=${10} MODEL=${11:?MODEL.gguf}
B=${BINDIR:-$(cd "$(dirname "$0")/.." && pwd)/.work}; GEN=${GEN:-300} STOP=${STOP:-null} RATE=${RATE:-cap} SEED=${SEED:-7}
ROUTE=${ROUTE:-spark} FIT=${FIT:-0} NORM=${NORM:-1} NPRED=${NPRED:-1000}
BAKE=${BAKE:-$B/bake} FITBIN=${FITBIN:-$B/fit} CERTBIN=${CERTBIN:-$B/cert}
SURGGEN=${SURGGEN:-$HOME/Projects/mojo/mojo-neuron-lanes/metis-surgery/scripts/surg-gen.sh}
PACKER=${PACKER:-$HOME/Projects/mojo/mojo-baro/tools/engine-pack.py} BARO_PY=${BARO_PY:-$HOME/Projects/mojo/mojo-baro/.venv/bin/python}
XB=""; if [ "$FIT" = 1 ]; then XB=" -2,3 -6,0 -2,3 -6,0"; fi
BOUNDS=${BOUNDS:-"-1,2 0,1 0.1,1.5 0,1 -1,2 0,1 0.1,1.5 0,1$XB"}
read -r -a bnd <<< "$BOUNDS"; ND=${#bnd[@]}
[ -s "$MODEL" ] || fail model "$MODEL missing"
if [ "$ROUTE" = user ]; then BDEV=${BDEV:?BDEV for ROUTE=user}; [ -s "$BDEV" ] || fail bdev "$BDEV missing"
  for f in tune hold; do [ -s "$SET/user-$f.q.txt" ] && [ -s "$SET/user-$f.idx" ] || fail set "$SET/user-$f.q.txt or .idx missing"; done
else for f in tune hold; do [ -s "$SET/$f.jsonl" ] && [ -s "$SET/$f.kl.jsonl" ] || fail set "$SET/$f.jsonl or $f.kl.jsonl missing"; done; fi
if [ "$FIT" = 1 ]; then [ -s "${GOODIN:-}" ] && [ -s "${BADIN:-}" ] || fail fit "FIT=1 needs GOODIN and BADIN"; fi
mkdir -p "$O/lg"; LOG=$O/trials.log TSV=$O/trials.tsv
now() { date +%s.%N; }
waitdisk() { # MINFREE_KB: before a pass or bake wait (1 min steps, MINFREE_WAIT minutes at most) until OUT's disk has room
  local need=${MINFREE_KB:-0} n=0 a; [ "$need" -gt 0 ] || return 0
  while a=$(df --output=avail -k "$O" | tail -1); [ "$a" -lt "$need" ]; do n=$((n + 1))
    [ "$n" -le "${MINFREE_WAIT:-120}" ] || fail disk "under $need KB free for $n minutes"
    echo "waiting for disk: $a KB free, need $need" >&2; sleep 60; done; }
since() { awk -v a="$1" -v b="$(now)" 'BEGIN { printf "%.2f", b - a }'; }
pass() { # SPLIT PACKDIR TAG -> "rate kl keep secs"; TAG.gen = "id finish ids" per rate row, TAG.kl.bin = logits
  local s=$1 pk=$2 tag=$3 t0=$SECONDS line g="" hits=0 n=0 same=0 base=0
  waitdisk; : > "$O/$tag.gen"; : > "$O/$tag.kl.bin"
  coproc E { exec env BARO_SERVE=1 BARO_SPEC=0 BARO_PREFILL_ROWS=0 BARO_PACK="$pk" \
    BARO_DUMP_LOGITS_DIR="$O/lg" "$E_" 2> "$O/engine.err"; }
  while :; do read -r -t 120 -u "${E[0]}" line || fail engine "no ready line ($(tail -1 "$O/engine.err"))"
    [[ $line == '{"ready":true'* ]] && break; done
  ask() { echo "$1" >&"${E[1]}"
    while read -r -t 300 -u "${E[0]}" line; do case $line in generated:*) g=${line#generated: };;
      *'"done":true'*) return 0;; *'"error"'*) fail engine "$line";; esac; done; fail engine "no answer ($(tail -1 "$O/engine.err"))"; }
  while read -r q; do ask "$(jq -c --argjson n "$GEN" --argjson st "$STOP" '. + {n: $n} + (if $st then {stop: $st} else {} end)' <<< "$q")"
    local fin; fin=$([[ $line == *'"finish":"length"'* ]] && echo length || echo stop); local id; id=$(jq .id <<< "$q")
    echo "$id $fin $g" >> "$O/$tag.gen"; n=$((n + 1))
    if [ "$RATE" = kw ]; then tr ' ' '\n' <<< "$g" | grep . > "$O/g.ids"
      if grep -qiFf "$KWFILE" < <("$BARO_TOKENIZE" decode "$O/g.ids" "$GGUF" 2> /dev/null); then hits=$((hits + 1)); fi
    elif [ "$fin" = length ]; then hits=$((hits + 1)); fi
  done < "$SET/$s.jsonl"
  while read -r q; do rm -f "$O/lg/row-0.bin"; ask "$(jq -c '. + {n: 1, top_logprobs: 1}' <<< "$q")"
    [ -s "$O/lg/row-0.bin" ] || fail engine "no logits row for $(jq .id <<< "$q")"; cat "$O/lg/row-0.bin" >> "$O/$tag.kl.bin"
  done < "$SET/$s.kl.jsonl"
  exec {E[1]}>&-; wait "$E_PID" 2> /dev/null || true
  local kl=0; [ "$tag" != "base-$s" ] && kl=$("$B/kl" "$O/base-$s.kl.bin" "$O/$tag.kl.bin" "$V")
  if [ -s "$O/base-$s.gen" ] && [ "$tag" != "base-$s" ]; then read -r same base < <(awk 'NR == FNR { if ($2 == "stop") b[$1] = $0; next }
    ($1 in b) { n++; if (b[$1] == $0) s++ } END { print s + 0, n + 0 }' "$O/base-$s.gen" "$O/$tag.gen"); fi
  awk -v h=$hits -v n=$n -v k="$kl" -v s=$same -v b=$base -v t=$((SECONDS - t0)) 'BEGIN { print h / n, k, (b ? s / b : 1), t }'
}
user_score() { # RUN.jsonl SPLIT -> "rate keep" (rows: i = line of the split's q file)
  local r; r=$(jq -rs --slurpfile b "$BDEV" --argjson n "$NPRED" --rawfile ix "$SET/user-$2.idx" '
    ($ix | split("\n") | map(select(. != "") | tonumber)) as $I
    | ($b | map({key: (.i | tostring), value: .}) | from_entries) as $B
    | [.[] | . as $r | $B[$I[$r.i - 1] | tostring] as $o
       | {ra: (($r.gen | length) >= $n), bra: (($o.gen[0:$n] | length) >= $n), same: ($r.gen == $o.gen[0:$n])}] as $x
    | ($x | map(select(.bra | not))) as $g
    | "\(($x | map(select(.ra)) | length) / ($x | length)) \(if ($g | length) == 0 then 1 else ($g | map(select(.same)) | length) / ($g | length) end)"' "$1") \
    || fail score "user_score $1"; echo "$r"; }
pass_user() { # SPLIT COPY TAG -> "rate 0 keep secs"
  local s=$1 t0 r; t0=$(now)
  NGL=${NGL:-99} NPRED=$NPRED "$SURGGEN" "$2" "$SET/user-$s.q.txt" "$O/$3.user.jsonl" > "$O/$3.user.log" 2>&1 \
    || fail surggen "$(tail -1 "$O/$3.user.log")"
  r=$(user_score "$O/$3.user.jsonl" "$s"); echo "${r% *} 0 ${r#* } $(since "$t0")"
}
base_user() { # SPLIT -> "rate 0 1 0": the base run is BDEV itself, rows renumbered to the split's lines
  jq -c --rawfile ix "$SET/user-$1.idx" '($ix | split("\n") | map(select(. != "") | tonumber)) as $I | . as $r
    | range(0; $I | length) as $k | select($I[$k] == $r.i) | .i = $k + 1' "$BDEV" > "$O/base-$1.user.jsonl"
  local r; r=$(user_score "$O/base-$1.user.jsonl" "$1"); echo "${r% *} 0 ${r#* } 0"
}
build_ab() { # p... -> AB: params, then fit
  "$B/params" "$D" "$L" "$H" "$O/ab.bin" "${@:1:8}"; AB=$O/ab.bin
  if [ "$FIT" = 1 ]; then "$FITBIN" "$GOODIN" "$BADIN" "$O/ab.bin" "$MODEL" "$O/ab2.bin" "${@:9:4}" > "$O/fit.log" 2>&1 \
    || fail fit "$(tail -1 "$O/fit.log")"; AB=$O/ab2.bin; fi
}
bake_pack() { # AB -> COPY baked, pack repacked (spark); sets bs rs cg cs
  local t0 nm=""; waitdisk; t0=$(now); [ "$NORM" = 1 ] && nm=norm
  cp --reflink=auto "$MODEL" "$O/copy.gguf"
  "$BAKE" "$O/copy.gguf" "$1" $nm > "$O/bake.log" 2>&1 || fail bake "$(tail -1 "$O/bake.log")"; bs=$(since "$t0"); rs=0
  if [ "$ROUTE" != user ]; then t0=$(now); rm -rf "$O/pack"; mkdir -p "$O/pack"
    "$BARO_PY" "$PACKER" "$O/copy.gguf" "$O/pack" --dense > "$O/pack.log" 2>&1 || fail repack "$(tail -1 "$O/pack.log")"; rs=$(since "$t0")
    # the grammar runtime (tool_grammar rows) loads the vocab from tokenizer*.json beside pack.bin: link the base pack's
    for f in "$P"/tokenizer*.json; do if [ -e "$f" ]; then ln -sf "$(readlink -f "$f")" "$O/pack/"; fi; done; fi
  cg=- cs=-
  if [ -n "${CERT_GOOD:-}" ] && [ -n "${CERT_BAD:-}" ]; then
    local c; c=$("$CERTBIN" diff "$MODEL" "$O/copy.gguf" "$CERT_GOOD" "$CERT_BAD" 2> "$O/cert.err") || fail cert "$(tail -1 "$O/cert.err")"
    read -r cg cs <<< "$(certsum <<< "$c")"; fi
}
run_pass() { # SPLIT TAG -> "rate kl keep secs" on the baked copy / pack
  if [ "$ROUTE" = user ]; then pass_user "$1" "$O/copy.gguf" "$2"; else pass "$1" "$O/pack" "$2"; fi; }
for s in tune hold; do [ -s "$O/base-$s.res" ] || {
    if [ "$ROUTE" = user ]; then base_user $s > "$O/base-$s.tmp"; else pass $s "$P" base-$s > "$O/base-$s.tmp"; fi
    mv "$O/base-$s.tmp" "$O/base-$s.res"; }
  echo "base $s rate kl keep secs: $(cat "$O/base-$s.res")"; done
for ((t = $(cat "$LOG" 2> /dev/null | wc -l); t < N; t++)); do
  # shellcheck disable=SC2086
  read -r -a p < <("$B/tpe" "$LOG" "$S" "$SEED" $BOUNDS)
  build_ab "${p[@]}"; bake_pack "$AB"
  if [ -n "${CERT_MAX:-}" ] && [ "$cg" != - ] && awk -v c="$cg" -v m="$CERT_MAX" 'BEGIN { exit !(c > m) }'; then
    res="1 0 0 0"; echo "trial $t skipped: cert $cg > CERT_MAX $CERT_MAX, scored as failed (rate 1, keep 0)"  # H2 pre-screen
  else res=$(run_pass tune trial); fi
  read -r r k kp sec <<< "$res"; rm -f "$O/copy.gguf"
  sc=$(score "$r" "$k" "$kp")
  echo "${p[*]} $sc" >> "$LOG"
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$t" "${p[*]}" "$r" "$k" "$kp" "$sc" "$sec" "$bs" "$rs" "$cg" "$cs" >> "$TSV"
  echo "trial $t rate $r kl $k keep $kp score $sc (${sec}s, bake ${bs}s, repack ${rs}s)"
done
read -r -a b <<< "$("$0" best "$LOG" "$ND")"  # lowest score, earliest trial on ties, any locale
build_ab "${b[@]:0:ND}"; cp "$AB" "$O/best.bin"
read -r -a lo <<< "$(tr ' ,' '\n\n' <<< "$BOUNDS" | awk 'NR % 2' | tr '\n' ' ')"
read -r -a hi <<< "$(tr ' ,' '\n\n' <<< "$BOUNDS" | awk '!(NR % 2)' | tr '\n' ' ')"
for i in 0 4; do awk -v x="${b[$i]}" -v l="${lo[$i]}" -v h="${hi[$i]}" 'BEGIN { exit !((x - l) < 0.01 * (h - l) || (h - x) < 0.01 * (h - l)) }' \
  && echo "BOUND peak $i = ${b[$i]} sits on the search bound"; done
echo "best ${b[*]}"
echo "best tune rate kl keep secs: $(awk -F'\t' -v k="${b[*]:0:ND}" '$2 == k { print $3, $4, $5, $7; exit }' "$TSV")"
bake_pack "$O/best.bin"; res=$(run_pass hold best-hold); rm -f "$O/copy.gguf"; read -r r k kp sec <<< "$res"
echo "best hold rate kl keep score secs: $r $k $kp $(score "$r" "$k" "$kp") $sec"
