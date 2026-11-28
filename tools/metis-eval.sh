#!/usr/bin/env bash
# metis-eval.sh NAME ABLATE.bin [norm]: bakes a copy of the Metis F32 export with ABLATE.bin and scores it on the
# user route (metis-surgery scripts/surg-eval.sh: llama-server chat with tools, GPU F32, dev, NPRED 1000). One TSV line
# to $W/results.tsv; the baked copy is deleted after the run. Run inside `gpu-wait run --shared --vram 3`.
# Env: BAKE (bake binary, default .work/bake), SURG (metis-surgery lane checkout), SURGW (its .work/surg), W (this lane's work dir), MODEL (base F32 gguf).
set -euo pipefail
fail() { echo "FAIL $1: $2" >&2; exit 1; }
N=${1:?NAME} A=${2:?ABLATE.bin} R=$(cd "$(dirname "$0")/.." && pwd)
SURG=${SURG:-$HOME/Projects/mojo/mojo-neuron-lanes/metis-surgery} SURGW=${SURGW:-$HOME/Projects/mojo/mojo-neuron/.work/surg}
W=${W:-$R/.work/mx} MODEL=${MODEL:-$HOME/Projects/mojo/mojo-baro/.work/mx/gate/metis-73m-x4096.gguf}
S=$W/surg; mkdir -p "$S"; for f in b-dev.jsonl dev.q.txt; do ln -sf "$SURGW/$f" "$S/$f"; done
G=$W/$N.gguf; cp --reflink=auto "$MODEL" "$G"; trap 'rm -f "$G"' EXIT
"${BAKE:-$R/.work/bake}" "$G" "$A" ${3:-} > "$W/$N.bake.log" || fail bake "$(tail -1 "$W/$N.bake.log")"
S=$S RES=$W/results.tsv "$SURG/scripts/surg-eval.sh" "$N" "$G" dev
