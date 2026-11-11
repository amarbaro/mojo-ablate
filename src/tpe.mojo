"""TPE suggest: reads a trial log, prints the next parameters.

Usage: tpe LOG STARTUP SEED LO,HI LO,HI ...
Log lines: p1 ... pn score (lower is better). Each dimension is sampled independently,
from Optuna 5.0's TPE: Parzen estimators over the best ceil(n/10) (at most 25) against the rest,
24 candidates, the best log l - log g wins.
"""
from std.collections import List
from std.math import erf, exp, log, sqrt
from std.os.path import exists
from std.random import random_float64, randn_float64, seed
from std.sys import argv


struct Parzen(Movable):
    """Optuna 5.0 univariate Parzen estimator: one truncated normal per observation, plus a prior
    at the range centre with sigma = range; sigma = larger neighbour gap (end kernels use their
    inner gap), clipped to [range / min(100, n + 2), range]; equal weights."""

    var mu: List[Float64]
    var sigma: List[Float64]
    var lo: Float64
    var hi: Float64

    def __init__(out self, obs: List[Float64], lo: Float64, hi: Float64):
        self.lo = lo
        self.hi = hi
        var n = len(obs)
        var s = obs.copy()
        sort(s)
        var e = List[Float64](length=n + 2, fill=lo)
        for i in range(n):
            e[i + 1] = s[i]
        e[n + 1] = hi
        var sg = List[Float64](length=n, fill=0.0)
        for i in range(n):
            sg[i] = max(e[i + 1] - e[i], e[i + 2] - e[i + 1])
        if n + 2 >= 4:
            sg[0] = e[2] - e[1]
            sg[n - 1] = e[n] - e[n - 1]
        var mn = (hi - lo) / min(100.0, Float64(n + 2))
        self.mu = List[Float64]()
        self.sigma = List[Float64]()
        for i in range(n):
            self.mu.append(s[i])
            self.sigma.append(min(hi - lo, max(mn, sg[i])))
        self.mu.append(0.5 * (lo + hi))
        self.sigma.append(hi - lo)

    def sample(self) -> Float64:
        var k = min(len(self.mu) - 1, Int(random_float64() * Float64(len(self.mu))))
        for _ in range(64):
            var x = randn_float64(self.mu[k], self.sigma[k])
            if x >= self.lo and x <= self.hi:
                return x
        return random_float64(self.lo, self.hi)

    def log_pdf(self, x: Float64) -> Float64:
        var p = 0.0
        for k in range(len(self.mu)):
            var m = self.mu[k]
            var sd = self.sigma[k]
            var mass = 0.5 * (erf((self.hi - m) / (sd * sqrt(2.0))) - erf((self.lo - m) / (sd * sqrt(2.0))))
            var z = (x - m) / sd
            p += exp(-0.5 * z * z) / (sd * 2.5066282746310002 * max(mass, 1e-300))
        return log(max(p / Float64(len(self.mu)), 1e-300))


def suggest(good: List[Float64], bad: List[Float64], lo: Float64, hi: Float64) -> Float64:
    var l = Parzen(good, lo, hi)
    var g = Parzen(bad, lo, hi)
    var best = lo
    var best_r = -1e308
    for _ in range(24):
        var c = l.sample()
        var r = l.log_pdf(c) - g.log_pdf(c)
        if r > best_r:
            best_r = r
            best = c
    return best


def main() raises:
    var a = argv()
    var startup = Int(a[2])
    var dims = len(a) - 4
    var rows = List[List[Float64]]()
    if exists(String(a[1])):
        for line in open(String(a[1]), "r").read().split("\n"):
            var row = List[Float64]()
            for w in line.split():
                row.append(Float64(String(w)))
            if len(row) == dims + 1:
                row.append(0.0)
                rows.append(row^)
    seed((Int(a[3]) * 1000003 + len(rows)) * 2654435761 % 4294967291)
    for _ in range(64):
        _ = random_float64()
    var n = len(rows)
    var scores = List[Float64]()
    for r in rows:
        scores.append(r[dims])
    sort(scores)
    var ng = min(25, (n + 9) // 10)
    var cut = scores[max(0, ng - 1)] if n > 0 else 0.0
    var line = String()
    for d in range(dims):
        var pair = String(a[4 + d]).split(",")
        var lo = Float64(String(pair[0]))
        var hi = Float64(String(pair[1]))
        var v: Float64
        if n < startup:
            v = random_float64(lo, hi)
        else:
            var good = List[Float64]()
            var bad = List[Float64]()
            for r in rows:
                if r[dims] <= cut:
                    good.append(r[d])
                else:
                    bad.append(r[d])
            v = suggest(good, bad, lo, hi)
        line += String(v) + " "
    print(line)
