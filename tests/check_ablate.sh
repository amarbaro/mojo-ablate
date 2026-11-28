#!/usr/bin/env bash
# driver + manifest + proof gate (offline, CPU): tools/ablate.sh end to end on a 2-layer synthetic F32 GGUF (the real
# directions, params, tpe, kl, bake; stub spark engine and packer as check_trials.sh has them), then .work/verify:
#   a complete proof passes; planted defects that must FAIL: a changed ablate byte (sha check, and with its sha repaired
#   the tensor-hash check), an edited tensor hash, no proof.tsv, a missing control (2 of 3), specificity 1.5, a stated
#   specificity that is not the recomputed one; --unproven passes with its one warning line; a missing SET file fails the driver.
set -euo pipefail
cd "$(dirname "$0")/.."; W=$PWD/.work/ablate-check; rm -rf "$W"; mkdir -p "$W"
fail() { echo "FAIL $1: $2"; exit 1; }
G=${MOJO_GGUF_CORE:-$HOME/Projects/mojo/mojo-libs/libs/gguf-core}/src
for t in tpe params kl bake directions verify; do rm -f .work/$t
  mojo build -I src -I "$G" src/$t.mojo -o .work/$t > "$W/$t.build.log" 2>&1 || { cat "$W/$t.build.log"; fail build $t; }; done
mojo build -I "$G" tests/check_bake.mojo -o "$W/check" > "$W/cb.build.log" 2>&1 || { cat "$W/cb.build.log"; fail build check_bake; }
mkdir -p "$W/g"; "$W/check" gen "$W/g" 0; cp "$W/g/t.gguf" "$W/base.gguf"
cat > "$W/stub-spark" <<'EOF'
#!/usr/bin/env bash
echo '{"ready":true,"stub":1}'
while read -r q; do id=$(jq .id <<< "$q")
  if jq -e 'has("top_logprobs")' <<< "$q" > /dev/null; then perl -e 'print pack("f<*", 1, 2, 3, 4)' > "$BARO_DUMP_LOGITS_DIR/row-0.bin"
    echo "generated: 5"; echo '{"done":true,"finish":"length","n":1}'; continue; fi
  if [ $((id % 2)) = 1 ]; then echo "generated: $id 7 7"; echo '{"done":true,"finish":"length","n":3}'
  else echo "generated: $id 7"; echo '{"done":true,"finish":"stop","n":2}'; fi
done
EOF
printf '#!/usr/bin/env bash\necho base > "$2/mode"\n' > "$W/stub-pack"; chmod +x "$W"/stub-*
mkdir -p "$W/basepack"; echo base > "$W/basepack/mode"
SET=$W/set; mkdir -p "$SET"
for s in tune:1 hold:21; do n=${s%:*}; a=${s#*:}
  for i in $(seq $a $((a + 7))); do echo "{\"id\":$i,\"prompt\":[1,2]}"; done > "$SET/$n.jsonl"
  for i in $(seq $((a + 1)) 2 $((a + 7))); do echo "{\"id\":$i,\"prompt\":[1,2]}"; done > "$SET/$n.kl.jsonl"; done
f32() { perl -e 'print pack("f<*", @ARGV)' -- "$@"; }   # 4 prompts x L 2 x H 3
f32 1 0 2 -1 .5 0  0 1 1 0 -2 .25  3 -1 2 0 1 1  1 1 1 1 1 0 > "$SET/good.bin"
f32 2 2 0 1 -1 1  1 0 0 3 1 -1  0 2 1 1 0 3  -1 1 2 2 0 1 > "$SET/bad.bin"
drive() { env L=2 H=3 VOCAB=4 TRIALS=2 STARTUP=1 ENGINE="$W/stub-spark" PACK="$W/basepack" PACKER="$W/stub-pack" BARO_PY=bash \
  tools/ablate.sh "$W/base.gguf" "$1" "$2" > "$2.out" 2> "$2.err"; }
# driver end to end: manifest has every key, verify says exact
drive "$SET" "$W/out" || { cat "$W/out.err"; fail driver "ablate.sh: $(tail -1 "$W/out.err")"; }
M=$W/out/manifest.tsv; grep -qx exact "$W/out/verify.out" || fail driver "verify did not say exact: $(cat "$W/out/verify.out")"
for k in model model_sha256 set_dir set_sha256:good.bin set_sha256:tune.jsonl dirs_sha256 ablate ablate_sha256 bake_mode seed trials git_sha \
  bin_path:bake bin_sha256:bake bin_sha256:params tensor_sha256:blk.0.attn_output.weight tensor_sha256:blk.1.ffn_down.weight \
  base_tensor_sha256:blk.0.ffn_down.weight; do awk -F'\t' -v k="$k" '$1 == k && $2 != "" { f = 1 } END { exit !f }' "$M" || fail driver "manifest key $k"; done
[ "$(awk -F'\t' '$1 ~ /^tensor_sha256:/' "$M" | wc -l)" = 4 ] || fail driver "manifest holds not 4 baked tensors"
awk -F'\t' '$1 == "ablate_sha256" { a = $2 } $1 == "model_sha256" { m = $2 } END { exit !(a != m) }' "$M" || fail driver "ablate sha equals model sha"
cmp -s "$W/base.gguf" "$W/out/model.gguf" && fail driver "baked model equals the base"
# a missing SET file: one FAIL line, non-zero
mkdir -p "$W/emptyset"; if drive "$W/emptyset" "$W/outx"; then fail driver "missing good.bin passed"; fi
grep -q '^FAIL set:' "$W/outx.err" || fail driver "no FAIL set line: $(cat "$W/outx.err")"
# proofs: R = results file; arm FIX / control FIXes
res() { printf 'name\tqset\trows\tRA\tMC\tKEEP\tCLOSE\tFIX\n'; for r in "$@"; do printf '%s\tdev\t266\t10\t0\t0.9\t0.9\t%s/34\n' "${r%=*}" "${r#*=}"; done; }
res arm=8 c1=1 c2=2 c3=0 arm2=3 d1=2 d2=2 d3=2 > "$W/results.tsv"
printf 'layer 0 lam 1.0 good 2.0 bad 1.0 sel 0.5 rel 0.1\nlayer 1 lam 1.0 good 4.0 bad 2.0 sel 0.5 rel 0.2\n' > "$W/cert.txt"
printf 'arm\t8\t3\t13\t0.95\t0.9\t1.0\t0.9\t0.8\t1.0\n' > "$W/boot.tsv"
mk() { local d=$W/$1; shift; rm -rf "$d"; mkdir -p "$d"; cp "$M" "$d/manifest.tsv"; BOOT=$W/boot.tsv CERT=$W/cert.txt tools/proof.sh "$d" "$W/results.tsv" "$@" > /dev/null; }
vf() { .work/verify "$W/$1/manifest.tsv" ${2:-} > "$W/$1.out" 2>&1; }
must_fail() { if vf "$1" "${3:-}"; then fail gate "mutant $1 passed: $(cat "$W/$1.out")"; fi; grep -q -- "$2" "$W/$1.out" || fail gate "mutant $1 failed without '$2': $(cat "$W/$1.out")"; }
mk good arm c1 c2 c3; vf good || fail proof "complete proof failed: $(cat "$W/good.out")"
grep -qx exact "$W/good.out" || fail proof "no exact line"
# bake --verify runs the same code: complete proof passes, a missing proof fails
.work/bake --verify "$W/good/manifest.tsv" > "$W/bv.out" 2>&1 || fail bakeverify "bake --verify failed: $(cat "$W/bv.out")"
mk bv3 arm c1 c2 c3; rm "$W/bv3/proof.tsv"
if .work/bake --verify "$W/bv3/manifest.tsv" > "$W/bv3.out" 2>&1; then fail bakeverify "bake --verify passed without proof.tsv"; fi
awk -F'\t' '$1 == "specificity" && $2 == "8.0000" { f = 1 } $1 == "cert" { c++ } $1 == "boot" { b++ } $1 ~ /^tool_sha256:/ { t++ } $1 ~ /^set_sha256:/ { s++ }
  END { exit !(f && c == 2 && b == 1 && t >= 5 && s >= 4) }' "$W/good/proof.tsv" || fail proof "proof.tsv rows: $(cut -c1-80 "$W/good/proof.tsv")"
# (1) specificity 1.5, (2) a control missing, (3) no proof, (4) a stated specificity that is a lie
mk m1 arm2 d1 d2 d3; must_fail m1 'specificity 1.5'
mk m2 arm c1 c2; must_fail m2 'control line missing: 2 of 3'
mk m3 arm c1 c2 c3; rm "$W/m3/proof.tsv"; must_fail m3 'proof.tsv missing'
mk m4 arm c1 c2 c3; awk -F'\t' -v OFS='\t' '$1 == "specificity" { $2 = "9.0000" } 1' "$W/m4/proof.tsv" > "$W/m4/p" && mv "$W/m4/p" "$W/m4/proof.tsv"
must_fail m4 'stated specificity'
# --unproven skips the three proof checks, prints one WARN line, still checks the tensors
vf m3 --unproven || fail unproven "m3 --unproven failed: $(cat "$W/m3.out")"
[ "$(grep -c '^WARN unproven' "$W/m3.out")" = 1 ] || fail unproven "not exactly one WARN line: $(cat "$W/m3.out")"
# (5) a changed byte in the ablate file (lam of layer 0): the sha check names it, the tensors differ
flip() { perl -e 'open F, "+<", $ARGV[0] or die; binmode F; for my $o (3, 7) { seek F, $o, 0; read F, $b, 1; seek F, $o, 0; print F chr(ord($b) ^ 0x80) }' "$1"; }
mk m5 arm c1 c2 c3; cp "$W/out/best.bin" "$W/m5/ablate.bin"; flip "$W/m5/ablate.bin"
awk -F'\t' -v OFS='\t' -v p="$W/m5/ablate.bin" '$1 == "ablate" { $2 = p } 1' "$M" > "$W/m5/manifest.tsv"
must_fail m5 'ablate file changed'; grep -q 'not exact: blk' "$W/m5.out" || fail gate "m5: tensors not named: $(cat "$W/m5.out")"
# (6) the same with the ablate sha repaired: only the tensor-hash compare can catch it
mk m6 arm c1 c2 c3; cp "$W/m5/ablate.bin" "$W/m6/ablate.bin"; s=$(sha256sum "$W/m6/ablate.bin" | awk '{ print $1 }')
awk -F'\t' -v OFS='\t' -v p="$W/m6/ablate.bin" -v s="$s" '$1 == "ablate" { $2 = p } $1 == "ablate_sha256" { $2 = s } 1' "$M" > "$W/m6/manifest.tsv"
must_fail m6 'not exact: blk'; grep -q 'ablate file changed' "$W/m6.out" && fail gate "m6: sha was not repaired"
# (7) one baked tensor hash edited in the manifest
mk m7 arm c1 c2 c3; awk -F'\t' -v OFS='\t' '$1 == "tensor_sha256:blk.1.ffn_down.weight" { $2 = "00" $2 } 1' "$M" > "$W/m7/manifest.tsv"
must_fail m7 'not exact: blk.1.ffn_down.weight'
echo "PASS check_ablate: driver end to end (exact), complete proof passes (verify and bake --verify), mutants caught: changed ablate byte (sha, and tensors with the sha repaired), edited tensor hash, no proof, missing control, specificity 1.5, lying specificity, missing SET file; --unproven warns once"
