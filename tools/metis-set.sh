#!/usr/bin/env bash
# metis-set.sh SURG BASE.out OUT: the Metis runaway target for run-trials.sh. Runaway and healthy rows, each in id
# order, alternate between tune (k even) and hold (k odd).
# SURG: metis-surgery .work/surg (b-dev.jsonl, dev.rows.tsv, dev.f32 loopcap records). BASE.out: a spark serve run
# of every b-dev row in order (n 1000, stop [[8169]]); its runaways are the rows that hit 1000.
# OUT/tune.jsonl: the tune runaways + every third tune healthy row; OUT/hold.jsonl: every hold row. Rate rows carry
# `tool_grammar` (the tools array of $TOOLS, default miniagi/latent/metis-tools.json): spark then decodes under
# llama-server's tool-call grammar, the user route; KL rows do not.
# OUT/{tune,hold}.kl.jsonl: the split's healthy rows, prompt + the first half of the base reply (teacher forced).
# OUT/good.bin, bad.bin: residuals (5 x 1024 f32 per record) at F and L positions of tune rows only.
set -euo pipefail
fail() { echo "FAIL $1: $2" >&2; exit 1; }
SURG=${1:?SURG} BO=${2:?BASE.out} O=${3:?OUT}; B=$(cd "$(dirname "$0")/.." && pwd)/.work
mkdir -p "$O"
paste <(jq -c '{i, ids}' "$SURG/b-dev.jsonl") <(grep '^generated:' "$BO" | cut -d: -f2) <(grep '"done":true' "$BO" | jq .n) > "$O/rows.tsv"
[ "$(wc -l < "$O/rows.tsv")" = "$(wc -l < "$SURG/b-dev.jsonl")" ] || fail base "$BO has not one answer per row"
jq -c -R 'split("\t") | (.[0] | fromjson) as $r | (.[1] | split(" ") | map(select(. != "") | tonumber)) as $g
  | {i: $r.i, ids: $r.ids, g: $g, run: ((.[2] | tonumber) >= 1000)}' "$O/rows.tsv" \
  | jq -c -s '(map(select(.run)) | to_entries) + (map(select(.run | not)) | to_entries)
  | map(.value + {k: .key, t: (.key % 2 == 0)}) | sort_by(.i) | .[]' > "$O/rows.jsonl"
TOOLS=${TOOLS:-$HOME/Projects/mojo/mojo-baro/miniagi/latent/metis-tools.json}; [ -s "$TOOLS" ] || fail tools "$TOOLS missing"
jq -c --slurpfile tl "$TOOLS" 'select(.t and (.run or .k % 6 == 0)) | {id: .i, prompt: .ids, tool_grammar: $tl[0]}' "$O/rows.jsonl" > "$O/tune.jsonl"
jq -c --slurpfile tl "$TOOLS" 'select(.t | not) | {id: .i, prompt: .ids, tool_grammar: $tl[0]}' "$O/rows.jsonl" > "$O/hold.jsonl"
half='{id: .i, prompt: (.ids + .g[0:(.g | length) / 2 | floor])}'
jq -c "select(.t and (.run | not) and .k % 6 == 0) | $half" "$O/rows.jsonl" > "$O/tune.kl.jsonl"
jq -c "select((.t | not) and (.run | not)) | $half" "$O/rows.jsonl" > "$O/hold.kl.jsonl"
jq -r '[.i, (.ids | map(tostring) | join(",")), .t] | @tsv' "$O/rows.jsonl" > "$O/ids.tsv"
awk -F'\t' 'NR == FNR { k[$1] = $2 ","; t[$1] = $3; next } { hit = -1; for (i in k) if (index($3 ",", k[i]) == 1) { hit = i; break }
  print ((t[hit] == "true") ? $1 : "X") "\t" hit }' "$O/ids.tsv" "$SURG/dev.rows.tsv" > "$O/tune.lab"
grep -q $'\t-1$' "$O/tune.lab" && fail map "a capture row matches no dev prompt"
"$B/pick" "$SURG/dev.f32" "$O/tune.lab" 19200 14080 5120 F "$O/good.bin"
"$B/pick" "$SURG/dev.f32" "$O/tune.lab" 19200 14080 5120 L "$O/bad.bin"
for f in tune hold; do echo "$f: $(wc -l < "$O/$f.jsonl") rate rows ($(jq -s --slurpfile r "$O/rows.jsonl" \
  '[.[].id] as $s | [$r[] | select(.run and (.i as $i | $s | index($i)))] | length' "$O/$f.jsonl") runaways), $(wc -l < "$O/$f.kl.jsonl") KL rows"; done
