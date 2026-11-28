# Prereg: upgraded ablation on Metis runaway loops (2026-11-21)

Frozen by commit before any edit result on Metis. A missed bar stays missed.

## Target and sets
- Metis x4096 (`mojo-baro/.work/mx/gate/metis-73m-x4096.gguf`, F32, 5 layers, h 1024).
- Search route (proxy): spark q8 pack, raw prompt ids of the metis-surgery dev rows, greedy, GEN 300, stop `<|im_end|>`.
  On it 24 of 266 dev rows run to 1000 tokens (all 24 are among the 34 user-path runaways).
- `tools/metis-set.sh`: runaway and healthy rows alternate between tune and hold in id order. Tune: 12 runaways +
  every third tune healthy row (41); hold: 12 runaways + 121 healthy. KL rows: healthy rows, prompt + first half of
  the spark base reply. Directions: `directions` on loopcap residuals (F vs L positions) of tune rows only.
- User route (decides): metis-surgery `scripts/surg-eval.sh`, llama-server chat with tools, GPU F32, dev, NPRED 1000.
  Base RA 34, KEEP 1.000, CLOSE 0.944.

## Search (fixed)
`run-trials.sh`, 24 trials, 8 random startup, seed 7, bounds per component peak [-1, 2], center [0, 1],
width [0.1, 1.5], floor [0, 1]. Score = tune runaway rate + 10 * max(0, KL - 0.02).

## Arms on the user route
| arm | direction | lambdas | bake |
|---|---|---|---|
| T | per-layer | TPE best | plain |
| TN | per-layer | TPE best | norm |
| D3 | layer 3 on all layers | 1 on both components, every layer | plain |
| D3N | layer 3 on all layers | as D3 | norm |
| RT | random unit per layer (perl srand 1) | as T | plain |
| RD3 | random unit, one for all layers (perl srand 2) | as D3 | plain |

RT controls T and TN; RD3 controls D3 and D3N.

## Bars (same as the metis-surgery prereg, per arm)
- WORKS: RA <= 17 and KEEP >= 0.80 and CLOSE >= 0.90, and its control has RA >= 30.
- PARTIAL: RA <= 27 and KEEP >= 0.80. Otherwise NO.
- Compared in the report against S25 (RA 17, KEEP 0.513, CLOSE 0.909) and SR (31, 0.435, 0.866).
- The spark proxy numbers (tune and hold rate, KL, KEEP) are reported, not barred.
