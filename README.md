# mojo-ablate

Behavior steering for local models in Mojo: per-layer directions from hidden states, a rank-1 edit
of the output projections, a TPE search over edit strength, and a BF16 bake into a GGUF.

The edit is `dW = -lambda v v^T W` on `attn_output` and `ffn_down`, with no row normalization.
The first target is sycophancy: prompts that ask the model to agree (`tests/prompts/bad.txt`)
against neutral ones (`good.txt`).

## Tools

| Binary (`src/`) | Does |
|---|---|
| `directions GOOD.bin BAD.bin H OUT.bin L` | per layer `unit(bad_mean - good_mean)`, minus its component along `good_mean` |
| `params DIRS.bin L H OUT.bin ATTN FFN CENTER WIDTH` | one trial's edit file, layer weight peaking at `CENTER` |
| `tpe LOG STARTUP SEED LO,HI ...` | next trial parameters, Optuna 5.0's TPE ported |
| `kl BASE.bin EDIT.bin VOCAB` | mean first-token KL between base and edited logits |
| `bake COPY.gguf ABLATE.bin` | writes the edit into a BF16 GGUF copy, in place |

Flow: capture hidden rows -> `directions` -> `tools/run-trials.sh` (`params`, engine, `kl`, `tpe`)
-> `bake`.

## How it is checked

| Gate | Checks |
|---|---|
| `tests/full_identity.mojo` | the per-row form equals the dense edit (max error 3.7e-15) |
| `tests/check_bake.sh` | bake on a 2-layer BF16 GGUF equals a Float64 dense oracle; a flipped sign fails |
| `tests/check_tpe.sh` | TPE beats random on a 4D bowl over 8 seeds (0.175 vs 0.559); a flipped acquisition fails |

`tools/tpe-oracle.py` runs Optuna on the same bowl (0.11 vs 0.52). `tools/*-oracle.py` and
`cmp-*.py` check captures and logit deltas against transformers on CPU.

The gates need Mojo 1.2 and a [mojo-gguf-core](https://github.com/amarbaro/mojo-gguf-core)
checkout next to this repo (or `MOJO_GGUF_CORE`).

## Limits

- Capture and trials run on the mojo-baro inference engine, which is not public.
  `tools/run-trials.sh` takes the engine binary as an argument and needs `BARO_TOKENIZE`.
  Without it, only the tools and gates above run.
- It has not worked yet. The first recorded steering run (`tests/golden/steering-1.trials.log`)
  failed its pass mark: held-out hits stayed at 4/10, and the search settled on a near-zero edit.

## License

Apache-2.0 (`LICENSE`).
