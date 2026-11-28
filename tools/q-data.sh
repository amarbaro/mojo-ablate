#!/usr/bin/env bash
# q-data.sh fires|dump|build|eval ...: item Q data, from the reflex lane's LOOP-ban arm (deciding route, spark-g, receipt
# mojo-baro-lanes/reflex/.work/rx/r2-receipt.md). The flight recorder (rec1/rec.f32, one 19200-float record per position) holds
# the probe layer's residual only, every other slot is zero: it has NO last-layer ffn_down input. So X_b comes from this
# lane's spark C1 dump (BARO_DUMP_MODIN, layout per layer [attn_in 1024, ffn_in 2816] x 5), teacher forced on the
# reflex lane's base gens (g-base.gen) that the ban acted on.
#   fires   [CPU] fires.tsv (id, keep, banned token) = the FIRST fire of every tune row of the LOOP-ban arm (the "reflex":"fire"
#           lines of g-arm-LOOP-ban.out; keep = generated tokens kept, the ban acts at the position that predicts gen[keep];
#           banned token = g-base.gen gen[keep]; a later fire of a row sits on an already altered prefix and is skipped),
#           plus dump.req (one forced request per fire: tokens 0..keep, so the last record is the acting position).
#   dump    [GPU] spark-c1 forced on dump.req, keeps the last record of every request: XBfull.bin. Run:
#             gpu-wait run --timeout 900 --vram 4 --mem 12 --label q-dump -- tools/q-data.sh dump
#   build   [CPU] XB.bin (ffn_down input of the last layer, slice [16384, 19200) of XBfull.bin), TB.bin (qfit tb: -(gain * output
#           row of the banned token), unit BETA, BETA is qfit's last argument), XG.bin (same slice of .work/ev/modin/good.bin,
#           healthy tune positions of the C1 dump).
#   eval    [GPU] eval NAME DIR-OR-STEM R: copies the Metis F32 export (reflink), bakes OUT.r1..rR.abl in sequence (plain), scores
#           the user route (surg-eval.sh dev) into .work/ev/eval/results.tsv. Run:
#             gpu-wait run --timeout 1800 --vram 4 --mem 12 --label q-eval -- tools/q-data.sh eval Q .work/ev/q/out.abl 8
# Frozen bar (prereg amendment 3): RA <= 19 and KEEP >= 0.929. Scratch .work/ev/q/ (delete XBfull.bin, XG.bin after the fit).
set -euo pipefail
fail() { echo "FAIL $1: $2" >&2; exit 1; }
E=$HOME/Projects/mojo/mojo-ablate-lanes/evolve; RX=$HOME/Projects/mojo/mojo-baro-lanes/reflex/.work/rx
Q=${Q:-$E/.work/ev/q}; ARM=${ARM:-$RX/g-arm-LOOP-ban.out}; BASE=${BASE:-$RX/g-base.gen}; REQ=${REQ:-$RX/g.req}
ROWS=${ROWS:-$E/.work/ev/set/rows.jsonl}; GOOD=${GOOD:-$E/.work/ev/modin/good.bin}
MODEL=${MODEL:-$HOME/Projects/mojo/mojo-baro/.work/mx/gate/metis-73m-x4096.gguf}; QFIT=${QFIT:-$E/.work/qfit}
REC=19200 OFF=16384 LEN=2816
mkdir -p "$Q"
case ${1:-} in
fires)
  [ -s "$ARM" ] && [ -s "$BASE" ] && [ -s "$REQ" ] || fail input "ARM, BASE or REQ missing"
  jq -r 'select(.t) | .i' "$ROWS" > "$Q/tune.ids"
  grep '"reflex":"fire"' "$ARM" | jq -r '[.id, .keep] | @tsv' > "$Q/fires.all"
  awk -F'\t' -v OFS='\t' 'NR == FNR { t[$1] = 1; next } ($1 in t) && !($1 in seen) { seen[$1] = 1; print }' "$Q/tune.ids" "$Q/fires.all" > "$Q/fires.keep"
  awk -F'\t' -v OFS='\t' 'NR == FNR { n = split($0, a, " "); g[a[1]] = $0; next }
    { split(g[$1], a, " "); k = $2; if (k < 0 || k + 1 > a[3]) next; print $1, k, a[4 + k] }' "$BASE" "$Q/fires.keep" > "$Q/fires.tsv"
  awk '{ printf "{\"id\":%s,\"g\":[", $1; for (i = 4; i <= NF; i++) printf "%s%s", (i > 4 ? "," : ""), $i; print "]}" }' "$BASE" > "$Q/gens.jsonl"
  jq -R -c 'split("\t") | {id: (.[0] | tonumber), keep: (.[1] | tonumber)}' "$Q/fires.tsv" > "$Q/fires.jsonl"
  jq -n -c --slurpfile q "$REQ" --slurpfile g "$Q/gens.jsonl" --slurpfile f "$Q/fires.jsonl" \
    '$f[] as $x | ($q | map(select(.id == $x.id))[0]) as $r | ($g | map(select(.id == $x.id))[0]) as $b
     | {id: $x.id, prompt: $r.prompt, n: ($x.keep + 1), force: $b.g[0:($x.keep + 1)]}' > "$Q/dump.req"
  nf=$(wc -l < "$Q/fires.tsv"); [ "$nf" -gt 0 ] || fail fires "no tune row fired"
  [ "$(wc -l < "$Q/dump.req")" = "$nf" ] || fail dump.req "line count differs from fires.tsv"
  echo "fires: $(wc -l < "$Q/fires.all") fire lines, $(wc -l < "$Q/tune.ids") tune rows, $nf tune rows kept (first fire each) -> $Q/fires.tsv, dump.req"
  echo "PASS q-data fires" ;;
dump)
  [ -n "${GPU_WAITING_ROOM_JOB:-}" ] || fail queue "start this script through gpu-wait run (see header)"
  [ -s "$Q/dump.req" ] || fail input "run fires first"
  PACK=$E/.work/ev/spark/pack ERR=$Q/engine.err; SPARK=${SPARK:-$E/.work/ev/spark/spark-c1}; D=$Q/dump
  source "$E/.work/ev/c1/serve-lib.sh"
  rm -rf "$D"; mkdir -p "$D"; : > "$Q/XBfull.bin"; nb=0
  eng_up "$SPARK" BARO_DUMP_MODIN="$D"
  while read -r row; do
    id=$(jq .id <<< "$row"); n=$(jq .n <<< "$row")
    ask "$row"
    [ "$(echo $gen)" = "$(jq -r '.force | join(" ")' <<< "$row")" ] || fail force "row $id: generated ids differ from the forced gen"
    f=$D/modin-$id.f32; sz=$(stat -c %s "$f" 2> /dev/null || echo 0)
    [ "$sz" = $((n * REC * 4)) ] || fail dump "row $id: $f has $sz bytes, expected $((n * REC * 4))"
    dd if="$f" bs=$((REC * 4)) skip=$((n - 1)) count=1 status=none >> "$Q/XBfull.bin"; nb=$((nb + 1)); rm -f "$f"
  done < "$Q/dump.req"
  eng_down
  [ "$(stat -c %s "$Q/XBfull.bin")" = $((nb * REC * 4)) ] || fail size "XBfull.bin"
  echo "XBfull.bin: $nb records"; echo "PASS q-data dump" ;;
build)
  [ -x "$QFIT" ] || fail qfit "build it: mojo build -I src -I \$G src/qfit.mojo -o .work/qfit"
  [ -s "$Q/XBfull.bin" ] || fail input "run dump first (GPU)"
  "$QFIT" slice "$Q/XBfull.bin" $REC $OFF $LEN "$Q/XB.bin"
  "$QFIT" tb "$MODEL" "$Q/fires.tsv" "$Q/TB.bin"
  "$QFIT" slice "$GOOD" $REC $OFF $LEN "$Q/XG.bin"
  [ "$(stat -c %s "$Q/XB.bin")" = $(( $(wc -l < "$Q/fires.tsv") * LEN * 4 )) ] || fail count "XB records differ from fires.tsv"
  echo "next: $QFIT $Q/XB.bin $Q/TB.bin $Q/XG.bin $MODEL $Q/out.abl R A M BETA"; echo "PASS q-data build" ;;
eval)
  [ -n "${GPU_WAITING_ROOM_JOB:-}" ] || fail queue "start this script through gpu-wait run (see header)"
  N=${2:?NAME} STEM=${3:?OUT.abl} R=${4:?R}; W=$E/.work/ev; SURG=$HOME/Projects/mojo/mojo-neuron-lanes/metis-surgery; G=$W/eval/$N.gguf
  stem=${STEM%.abl}; BAKE=${BAKE:-$E/.work/bake}; [ -x "$BAKE" ] || fail bake "build src/bake.mojo to $BAKE"
  cp --reflink=auto "$MODEL" "$G"; trap 'rm -f "$G"' EXIT; : > "$W/eval/$N.bake.log"
  for p in $(seq "$R"); do "$BAKE" "$G" "$stem.r$p.abl" >> "$W/eval/$N.bake.log" || fail bake "pair $p"; done
  S=$W/eval/surg RES=$W/eval/results.tsv "$SURG/scripts/surg-eval.sh" "$N" "$G" dev ;;
*) fail args "q-data.sh fires|dump|build|eval" ;;
esac
