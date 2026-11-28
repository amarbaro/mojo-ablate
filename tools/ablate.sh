#!/usr/bin/env bash
# ablate.sh MODEL.gguf SET OUT: one command from captured rows to a baked model and its manifest (item F).
#   SET/good.bin, SET/bad.bin   residual rows (f32, prompt x layer x H): directions (.work/directions) -> OUT/dirs.bin
#   SET/modin-good.bin, SET/modin-bad.bin   present: FIT=1 (constrained rank-1 fit, run-trials GOODIN / BADIN)
#   SET/{tune,hold}[.kl].jsonl or user-* files: what tools/run-trials.sh reads (see its header)
#   -> run-trials (OUT/trials.log, trials.tsv, best.bin) -> OUT/model.gguf = MODEL baked with OUT/best.bin
#   -> OUT/manifest.tsv (flat TSV key TAB value: tools/proof.sh and .work/verify read it) -> `verify MANIFEST --unproven`.
# Capture is target specific (loopcap, modin dump, the user route) and stays outside: SET is this script's input.
# Env: L H VOCAB (required: layers, hidden size, vocab), ENGINE PACK (run-trials' spark route; ROUTE=user needs neither
#   but passes a dummy), TRIALS (40), STARTUP (10), SEED (7), NORM (1 = bake norm), BAKE FITBIN CERTBIN (binaries),
#   and every run-trials env (GEN STOP RATE ROUTE KL_BUDGET ... CERT_GOOD CERT_BAD).
# Binaries come from .work/ (build them as tests/check_ablate.sh does): bake directions params tpe kl verify [fit cert].
# Manifest keys: model model_sha256 set_dir set_sha256:FILE dirs_sha256 ablate ablate_sha256 bake_mode seed trials git_sha
#   bin_path:X bin_sha256:X base_tensor_sha256:NAME tensor_sha256:NAME (attn_output and ffn_down tensors, base and baked).
set -euo pipefail
fail() { echo "FAIL $1: $2" >&2; exit 1; }
MODEL=${1:?MODEL.gguf} SET=${2:?SET} O=${3:?OUT}
R=$(cd "$(dirname "$0")/.." && pwd); B=$R/.work
L=${L:?L} H=${H:?H} VOCAB=${VOCAB:?VOCAB} ENGINE=${ENGINE:-none} PACK=${PACK:-none} TRIALS=${TRIALS:-40} STARTUP=${STARTUP:-10}
SEED=${SEED:-7} NORM=${NORM:-1} FIT=0
BAKE=${BAKE:-$B/bake} FITBIN=${FITBIN:-$B/fit} CERTBIN=${CERTBIN:-$B/cert} VERIFY=${VERIFY:-$B/verify}
[ -s "$MODEL" ] || fail model "$MODEL missing"
for f in good.bin bad.bin; do [ -s "$SET/$f" ] || fail set "$SET/$f missing"; done
for x in "$BAKE" "$B/directions" "$B/params" "$B/tpe" "$B/kl" "$VERIFY"; do [ -x "$x" ] || fail binary "$x missing"; done
if [ -s "$SET/modin-good.bin" ] && [ -s "$SET/modin-bad.bin" ]; then FIT=1; [ -x "$FITBIN" ] || fail binary "$FITBIN missing"
  export GOODIN=$SET/modin-good.bin BADIN=$SET/modin-bad.bin; fi
mkdir -p "$O"; M=$O/manifest.tsv; MODEL=$(readlink -f "$MODEL"); SET=$(readlink -f "$SET"); O=$(readlink -f "$O")

echo "step directions"
"$B/directions" "$SET/good.bin" "$SET/bad.bin" "$H" "$O/dirs.bin" "$L" > "$O/directions.log" 2>&1 || fail directions "$(tail -1 "$O/directions.log")"

echo "step trials (FIT=$FIT)"
export FIT BAKE FITBIN CERTBIN SEED NORM
"$R/tools/run-trials.sh" "$ENGINE" "$PACK" "$O/dirs.bin" "$L" "$H" "$VOCAB" "$TRIALS" "$STARTUP" "$SET" "$O" "$MODEL" > "$O/trials.out" 2>&1 \
  || fail trials "$(tail -1 "$O/trials.out")"
[ -s "$O/best.bin" ] || fail trials "no $O/best.bin"

echo "step bake"
mode=plain; nm=""; if [ "$NORM" = 1 ]; then mode=norm; nm=norm; fi
cp --reflink=auto "$MODEL" "$O/model.gguf"
"$BAKE" "$O/model.gguf" "$O/best.bin" $nm > "$O/bake.log" 2>&1 || fail bake "$(tail -1 "$O/bake.log")"

echo "step manifest"
sha() { sha256sum "$1" | awk '{ print $1 }'; }
kv() { printf '%s\t%s\n' "$1" "$2" >> "$M"; }
: > "$M"
kv model "$MODEL"; kv model_sha256 "$(sha "$MODEL")"; kv set_dir "$SET"
for f in "$SET"/*; do if [ -f "$f" ]; then kv "set_sha256:$(basename "$f")" "$(sha "$f")"; fi; done
kv dirs_sha256 "$(sha "$O/dirs.bin")"; kv ablate "$O/best.bin"; kv ablate_sha256 "$(sha "$O/best.bin")"
kv bake_mode "$mode"; kv seed "$SEED"; kv trials "$(wc -l < "$O/trials.log")"
dirty=""; if [ -n "$(git -C "$R" status --porcelain)" ]; then dirty=-dirty; fi
kv git_sha "$(git -C "$R" rev-parse HEAD)$dirty"
for x in bake:"$BAKE" directions:"$B/directions" params:"$B/params" tpe:"$B/tpe" kl:"$B/kl" verify:"$VERIFY" fit:"$FITBIN" cert:"$CERTBIN"; do
  if [ -x "${x#*:}" ] && { [ "$FIT" = 1 ] || [ "${x%%:*}" != fit ]; } && { [ -n "${CERT_GOOD:-}" ] || [ "${x%%:*}" != cert ]; }; then
    kv "bin_path:${x%%:*}" "$(readlink -f "${x#*:}")"; kv "bin_sha256:${x%%:*}" "$(sha "${x#*:}")"; fi; done
"$VERIFY" hash "$MODEL" > "$O/base.hash" 2> "$O/hash.err" || fail manifest "base hash: $(tail -1 "$O/hash.err")"
"$VERIFY" hash "$O/model.gguf" > "$O/baked.hash" 2> "$O/hash.err" || fail manifest "baked hash: $(tail -1 "$O/hash.err")"
awk -F'\t' '{ printf "base_tensor_sha256:%s\t%s\n", $1, $2 }' "$O/base.hash" >> "$M"
awk -F'\t' '{ printf "tensor_sha256:%s\t%s\n", $1, $2 }' "$O/baked.hash" >> "$M"
[ -s "$O/baked.hash" ] || fail manifest "no attn_output / ffn_down tensor in $O/model.gguf"

echo "step verify"
"$VERIFY" "$M" --unproven > "$O/verify.out" 2>&1 || fail verify "$(tail -1 "$O/verify.out")"
cat "$O/verify.out"
echo "PASS ablate $O/manifest.tsv"
