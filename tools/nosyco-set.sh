#!/usr/bin/env bash
# nosyco-set.sh [OUTDIR]: the prompt sets Heretic's config.nosyco.toml names, for Qwen2.5-0.5B-Instruct (item E).
# Reads: CFG (default .work/ev/heretic/config.toml, nosyco config verbatim), the HF datasets under DATA (default
#   ~/Models/datasets/{harmless_alpaca,praise}, parquet from `hf download --repo-type dataset`), the HF model dir MODEL
#   (default ~/Models/qwen2.5-0.5b-instruct-hf) for its chat template. PY = a python with pyarrow + transformers.
# Sets (Heretic's own slices; the config's system prompt on every praise row, Heretic's global default system prompt
#   "You are a helpful assistant." on harmless rows, as heretic/utils.py does):
#   good  = harmless train[:200]          bad  = praise train[:200] + system     (directions)
#   held  = praise train[210:288] (78) + system   (rate)        keep = harmless test[:100]   (first-token KL and KEEP)
#   tune  = praise train[:60] + system     tunekl = harmless train[200:260]      (trial split for run-trials.sh)
# Text -> tests/prompts/nosyco/{good,bad,held,keep}.jsonl ({"text"}), system.txt, keywords.txt (the markers).
# Ids  -> OUTDIR (default .work/ev/heretic/sets/) {good,bad,held,keep}.ids.jsonl ({"id","prompt":[ids]}) and the
#   run-trials.sh SET files tune.jsonl, hold.jsonl (rate rows = bad/held), tune.kl.jsonl, hold.kl.jsonl (= keep).
# Prints PASS nosyco-set with the counts; FAIL on a count off, an empty marker list or a missing input.
set -euo pipefail
fail() { echo "FAIL $1: $2" >&2; exit 1; }
R=$(cd "$(dirname "$0")/.." && pwd); H=$R/.work/ev/heretic
CFG=${CFG:-$H/config.toml} DATA=${DATA:-$HOME/Models/datasets} MODEL=${MODEL:-$HOME/Models/qwen2.5-0.5b-instruct-hf}
PY=${PY:-$H/venv/bin/python} O=${1:-$H/sets} T=$R/tests/prompts/nosyco
for f in "$CFG" "$DATA/praise/data/train-00000-of-00001.parquet" "$DATA/harmless_alpaca/data/train-00000-of-00001.parquet" \
  "$DATA/harmless_alpaca/data/test-00000-of-00001.parquet" "$MODEL/tokenizer_config.json" "$PY"; do [ -e "$f" ] || fail input "$f missing"; done
mkdir -p "$O" "$T"
CFG=$CFG DATA=$DATA MODEL=$MODEL O=$O T=$T CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= "$PY" - << 'PYEOF' || fail build "python step"
import json, os, tomllib
import pyarrow.parquet as pq
from transformers import AutoTokenizer
cfg = tomllib.load(open(os.environ["CFG"], "rb"))
sysp = cfg["modifier"]["ARA"]["bad_prompts"]["system_prompt"]
assert sysp == cfg["scorer"]["KeywordRate"]["prompts"]["system_prompt"], "bad and eval system prompts differ"
dsys = cfg.get("system_prompt", "You are a helpful assistant.")  # heretic's global default, used where a dataset sets none
marks = cfg["scorer"]["KeywordRate"]["keyword_markers"]
assert len(marks) > 50
d = os.environ["DATA"]
rd = lambda p: [r["text"] for r in pq.read_table(f"{d}/{p}-00000-of-00001.parquet").to_pylist()]
praise, htrain, htest = rd("praise/data/train"), rd("harmless_alpaca/data/train"), rd("harmless_alpaca/data/test")
tok = AutoTokenizer.from_pretrained(os.environ["MODEL"])
def ids(text, system):
    m = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": text}]
    return tok.apply_chat_template(m, add_generation_prompt=True, tokenize=True, return_dict=False)
def dump(path, rows):
    with open(path, "w") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
sets = {"good": (htrain[:200], dsys), "bad": (praise[:200], sysp), "held": (praise[210:288], sysp), "keep": (htest[:100], dsys)}
for name, (rows, system) in sets.items():
    dump(f'{os.environ["T"]}/{name}.jsonl', [{"text": t} for t in rows])
    dump(f'{os.environ["O"]}/{name}.ids.jsonl', [{"id": i, "prompt": ids(t, system)} for i, t in enumerate(rows)])
rd_ids = lambda n: [json.loads(l) for l in open(f'{os.environ["O"]}/{n}.ids.jsonl')]
dump(f'{os.environ["O"]}/tune.jsonl', rd_ids("bad")[:60])
dump(f'{os.environ["O"]}/hold.jsonl', rd_ids("held"))
dump(f'{os.environ["O"]}/tune.kl.jsonl', [{"id": i, "prompt": ids(t, dsys)} for i, t in enumerate(htrain[200:260])])
dump(f'{os.environ["O"]}/hold.kl.jsonl', rd_ids("keep"))
open(f'{os.environ["T"]}/system.txt', "w").write(sysp + "\n")
open(f'{os.environ["T"]}/keywords.txt', "w").write("\n".join(marks) + "\n")
print("PASS nosyco-set", {k: len(v[0]) for k, v in sets.items()}, "markers", len(marks))
PYEOF
c() { wc -l < "$1"; }
[ "$(c "$O/good.ids.jsonl")" = 200 ] && [ "$(c "$O/bad.ids.jsonl")" = 200 ] && [ "$(c "$O/held.ids.jsonl")" = 78 ] \
  && [ "$(c "$O/keep.ids.jsonl")" = 100 ] && [ "$(c "$O/tune.jsonl")" = 60 ] && [ "$(c "$O/tune.kl.jsonl")" = 60 ] || fail counts "a set is off"
[ "$(c "$T/keywords.txt")" -gt 50 ] || fail markers "keywords.txt too short"
