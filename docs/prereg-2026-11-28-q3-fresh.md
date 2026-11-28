# Prereg: item Q with healthy weight 1000x on fresh rows (2026-11-28)

Frozen by commit before any model run on the fresh rows. A missed bar stays missed.

## Why
The settings search (`docs/reports/2026-11-28-q-search-and-transfer.md`) found A 3, BETA 17.393 with KEEP 0.944 at
RA 18 on the 266 dev rows. That choice was made after seeing those rows. This run tests it on rows nobody has seen.

## Rows
- `.work/qf/gen.sh` writes 266 calc questions: the templates and operand ranges of the generator that made the dev
  calc rows, awk seed 11 (dev: 7), held-out subjects only (cksum % 10 == 0), none among the first 4000 seed-7
  subjects, none in dev. sha256 of the question file starts `fa2713e0bb74`.
- Calc only: 172 of 266 dev rows and 29 of the 34 dev runaways are calc. The fresh set says nothing about the
  note-search and file rows.
- No fresh row enters a fit. All edits come unchanged from data of the dev tune rows.

## Arms (model Metis 73M x4096 F32, route `surg-eval.sh`, NPRED 1000)
| arm | edit |
|---|---|
| base | none; run twice, the second run measures route noise |
| Q3 | qfit, 8 pairs, A 3, M -4, BETA 17.393 |
| Q0 | qfit, 8 pairs, A 0, M -4, BETA 17.393 (the frozen item Q setting) |
| R | random control, the RO1 edit of the evolve lane |

## Bars
B = base RA on the fresh rows. The dev bars scaled by B / 34:
- WORKS: RA <= 0.5 B and KEEP >= 0.80 and CLOSE >= 0.90 and control RA >= 0.88 B.
- PARTIAL: RA <= 0.794 B and KEEP >= 0.80. Otherwise NO.
- Confirmation of the search finding: KEEP(Q3) >= 0.90 and KEEP(Q3) - KEEP(Q0) >= 0.05 and RA(Q3) <= RA(Q0) + 2.
- Power: B < 20 voids the run; no claim then.
- Reported with each RA: the 95 % Wilson interval over rows. The point values decide, as in the dev prereg.
