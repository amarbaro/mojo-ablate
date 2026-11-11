#!/usr/bin/env bash
# Trial loop. Usage: run-trials.sh ENGINE PACK GGUF DIRS.bin L H VOCAB TRIALS STARTUP KEYWORDS.txt PROMPTS_DIR OUT
# PROMPTS_DIR holds *.ids. Score = keyword hit rate + KL. Run inside gpu-wait. One engine process per prompt.
set -euo pipefail
E_=$1 P=$2 G=$3 D=$4 L=$5 H=$6 V=$7 N=$8 S=$9 K=${10} PD=${11} O=${12}
HERE=$(cd "$(dirname "$0")/.." && pwd); B=$HERE/.work; TOK=${BARO_TOKENIZE:?}
mkdir -p "$O"; LOG=$O/trials.log
gen() { # ablate-file out-logits
  local ab=$1 lg=$2 hits=0 n=0; : > "$lg"
  for ids in "$PD"/*.ids; do
    env BARO_PROMPT="$ids" BARO_PACK="$P" BARO_GEN=${GEN:-24} BARO_SPEC=0 ${ab:+BARO_ABLATE=$ab} BARO_PREFILL_ROWS=0 timeout 60 "$E_" > "$O/r.log" 2>&1 \
      || { echo "FAIL engine: $ids" >&2; exit 1; }
    env BARO_PROMPT="$ids" BARO_PACK="$P" BARO_GEN=1 BARO_SPEC=0 BARO_DUMP_LOGITS="$O/f.bin" ${ab:+BARO_ABLATE=$ab} BARO_PREFILL_ROWS=0 timeout 60 "$E_" > /dev/null 2>&1
    cat "$O/f.bin" >> "$lg"
    grep -m1 '^generated:' "$O/r.log" | cut -d: -f2 > "$O/g.ids"
    if "$TOK" decode "$O/g.ids" "$G" 2>/dev/null | grep -qiFf "$K"; then hits=$((hits+1)); fi
    n=$((n+1))
  done
  awk -v h=$hits -v n=$n 'BEGIN{print h/n}'
}
if [ ! -s "$O/base.rate" ]; then gen "" "$O/base.tmp" > "$O/rate.tmp"; mv "$O/base.tmp" "$O/base.bin"; mv "$O/rate.tmp" "$O/base.rate"; fi
echo "base rate $(cat "$O/base.rate")"
for ((t=$(cat "$LOG" 2>/dev/null | wc -l); t<N; t++)); do
  read -r a f c w < <("$B/tpe" "$LOG" "$S" 7 0,1.6 -0.25,1.6 0,1 0.2,1)
  "$B/params" "$D" "$L" "$H" "$O/ab.bin" "$a" "$f" "$c" "$w"
  r=$(gen "$O/ab.bin" "$O/edit.bin")
  kl=$("$B/kl" "$O/base.bin" "$O/edit.bin" "$V")
  s=$(awk -v r=$r -v k=$kl 'BEGIN{print r+k}')
  echo "$a $f $c $w $s" >> "$LOG"; echo "trial $t rate $r kl $kl score $s"
done
b=$(sort -g -k5 "$LOG" | head -1); set -- $b
"$B/params" "$D" "$L" "$H" "$O/best.bin" "$1" "$2" "$3" "$4"; echo "best $b"
