#!/usr/bin/env python3
"""Oracle: Optuna TPE vs random on check_tpe's 4D bowl, 40 trials, 10 startup, 8 seeds.

Prints the summed best values, the same numbers tests/check_tpe.sh compares.
"""
import optuna

optuna.logging.set_verbosity(optuna.logging.WARNING)
C = (0.3, 0.7, 0.2, 0.6)


def bowl(t):
    return sum((t.suggest_float(f"x{i}", 0, 1) - c) ** 2 for i, c in enumerate(C))


def best(sampler):
    s = optuna.create_study(sampler=sampler)
    s.optimize(bowl, n_trials=40)
    return s.best_value


for name, mk in (("tpe", lambda s: optuna.samplers.TPESampler(n_startup_trials=10, seed=s)),
                 ("tpe-mv", lambda s: optuna.samplers.TPESampler(n_startup_trials=10, seed=s, multivariate=True)),
                 ("random", lambda s: optuna.samplers.RandomSampler(seed=s))):
    print(name, round(sum(best(mk(s)) for s in range(1, 9)), 4))
