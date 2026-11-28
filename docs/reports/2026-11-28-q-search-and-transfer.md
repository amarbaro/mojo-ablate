# Item Q settings search and patch transfer (2026-11-28, after the evolve report)

Both tests ran on the user route of `docs/reports/2026-11-28-evolve.md` (266 dev rows, base 34 runaways). Rules were
written into the scripts before any run (`.work/qs/search.sh`, `.work/n3/run.sh`).

## Q settings search: the chosen rule changes nothing; one setting is better post hoc

Grid: healthy-Gram weight log10 a in {0, 1, 2, 3}, BETA in {13, 17.393, 22}; M -4, R 8 and the fit data as in the
frozen run. Rule: on the 133 tune rows, lowest RA among settings with KEEP >= 0.85, a tie to the higher KEEP.

- By the rule the frozen setting (a 0, BETA 17.393) and a 1 tie at tune RA 10, KEEP 0.887. No setting reaches RA <= 17.
- Post hoc: a 3, BETA 17.393 scores RA 18, KEEP 0.944, CLOSE 0.918, FIX 21/34 on all rows (hold rows: RA 7, KEEP
  0.932) against the frozen run's RA 18, KEEP 0.832 (hold: RA 8, KEEP 0.778). It was seen on all rows before it was
  picked, so it is not a result against the frozen Q bar (RA <= 19, KEEP >= 0.929); it is the setting to preregister.
- The effect is not one cell: at a 3, KEEP is 0.966, 0.944, 0.935 for the three BETA values; at a 0 it is 0.879,
  0.832, 0.763.
- The rule was badly designed: it minimised RA above a KEEP floor and ignored a KEEP gain of 0.11 for one tune runaway.

Receipt: `.work/qs/grid.tsv` (12 settings, tune, hold and all rows).

## Patch transfer to another checkpoint: fails

Edits fit on Metis 73M x4096, baked unchanged into `metis-63m-400m.gguf`, scored against that model's own base
(11 runaways). Bar: an edit removes a third of them at KEEP >= 0.80 and the random edit does not.

| model | RA | KEEP | CLOSE | FIX |
|---|---|---|---|---|
| no edit, second run | 11 | 0.996 | 1.000 | 0/11 |
| + arm O | 15 | 0.914 | 0.984 | 0/11 |
| + Q (a 3, BETA 17.393) | 11 | 0.839 | 0.988 | 3/11 |
| + random (RO1) | 12 | 0.961 | 0.996 | 0/11 |

No edit meets the bar. Arm O adds 4 runaways. The Q patch fixes 3 and creates 3. With 11 runaways the test has little
power. A patch belongs to the weights it was fit on; nothing further is built on transfer. Receipt: `.work/n3/`.
