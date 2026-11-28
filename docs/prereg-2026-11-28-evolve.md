# Prereg: evolve lane on Metis runaway loops (2026-11-28)

Frozen by commit before any edit result in this lane. A missed bar stays missed. Plan:
`docs/plans/2026-11-28-evolve.md`.

## Target, route, bars
- Target, user route, base numbers and bars are those of `docs/prereg-2026-11-21-upgrade.md` (Metis x4096 F32,
  metis-surgery `surg-eval.sh`, dev 266 rows, NPRED 1000; base RA 34, KEEP 1.000, CLOSE 0.944).
- WORKS: RA <= 17 and KEEP >= 0.80 and CLOSE >= 0.90 and control RA >= 30.
- PARTIAL: RA <= 27 and KEEP >= 0.80. Otherwise NO.

## Arms
| arm | direction | edit | bake |
|---|---|---|---|
| K | per-layer learned | v1 rank 1, `dW = -lam v v^T W` | norm |
| C | per-layer learned | constrained fit (v, u), `dW = v u^T` | plain |
| CN | per-layer learned | constrained fit | norm |
| RC | random unit per layer, three seeds | fit and lambdas of the better of C, CN | as that arm |

Directions and the input moments C_g, C_b come from tune rows only.

## Search (fixed)
- 24 trials, 8 random startup, seed 7, on the route that passed the A2 proxy gate, or the fallback (user route,
  `metis-eval.sh` per trial on all 34 runaways + 60 healthy rows split by class); the report names which.
- Score, minimized: rate + KLW * max(0, KL - budget) + 2 * max(0, 0.80 - keep).

## Proxy validity (A2, frozen)
On base the proxy flags at least 30 of the 34 user-route runaways, and on old arm T (`.work/mx/T.bin`) it shows
16 to 26 new loops (user route: 21).

## Claims
- Method claim "the fit beats rank 1": the better of C, CN has KEEP higher than K by more than the bootstrap
  interval half-width, at RA not higher than K's.
- Head to head (E): "better than Heretic on this target" needs a lower held-out rate at KEEP not lower, both
  outside the bootstrap interval; otherwise the report says tie or worse.
- Speed (C2): a zero-edit trial pass <= 1.15 x a no-edit pass.
- Statistics: bootstrap 95 % interval, 2000 resamples over rows, fixed seed, for RA, KEEP, CLOSE of every arm.

## Amendment 1 (plan 2, `docs/plans/2026-11-28-evolve-2.md`), before any of its results
- Arm O in S2: directions from O (last step before a periodic tail) against E (early step, same sequence) rows of
  tune rows only, norm bake, same search as arm K. Arm OH (O against H) only if O beats K on tune. Fewer than 8 O
  rows on tune: "too few", no fit. Bars as for every arm.
- H2: `run-trials.sh` logs `cert` per trial; after S1, Spearman rho of cert against KEEP over the 24 trials. Only if
  rho <= -0.7 does S2 use cert as a pre-screen (a trial whose cert is above the worst trial that kept KEEP >= 0.80 is
  skipped and scored as failed). Otherwise the report says the certificate does not track KEEP on this target.
- H3: `tools/iterate.sh`, 2 rounds, on the best S2 arm. If any layer shows share >= 0.30 after round 1, arm I = the
  two stacked edits, scored on the user route; else no arm I.
- I: the direct Q8_0 edit is within KEEP -0.02 and RA +2 of "edit F32, then quantize" on the user route.

## Amendment 3 (plan 3 item Q, after `DONE reflex-r2`, before any Q bake)
- Runtime reflex = lane reflex R2 LOOP-ban (baro 6701d33, receipt mojo-baro-lanes/reflex/.work/rx/r2-receipt.md,
  spark `tool_grammar` route): RA strict 16, KEEP 0.979, FIX 17/33.
- The reflex acts by a logit ban after a rewind, not at a module output. Attribution: the change is compiled as a
  push of the final residual away from the banned token's output row, written by the last layer's `ffn_down`
  (the module that writes last into the residual); the fit is plan 3's closed form, top r <= 8 directions.
- Bar: the baked model on the user route has RA <= 19 (16 + 3) and KEEP >= 0.929 (0.979 - 0.05). A miss is a miss.

## Amendment 2 (C2 measured before any trial)
- Full spark repack (`engine-pack.py --dense`, Metis) 1.07 s + bake 0.24 s = 1.31 s <= 2 s: trials bake per trial
  and repack; no runtime ablate, one code path for v1, v2 and norm.
