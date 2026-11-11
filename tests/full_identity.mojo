"""Row-preserving ablation has an exact per-row form that needs no SVD.

Checks y' from the dense edited matrix against the O(H) trial form:
  y'[i] = s[i] * (y[i] / n[i] - lam * v[i] * dot(u, x))
  s[i]  = n[i] / sqrt(1 - 2 * lam * v[i] * a[i] + (lam * v[i])^2 * uu)
with n = row norms, R = W / n, u = v^T R, a = R u, uu = dot(u, u).
"""
from std.math import sqrt
from std.random import random_float64, seed
from std.sys import exit

comptime H = 8
comptime D = 5


def dot(a: List[Float64], b: List[Float64]) -> Float64:
    var s = 0.0
    for i in range(len(a)):
        s += a[i] * b[i]
    return s


def rnd(n: Int) -> List[Float64]:
    var r = List[Float64]()
    for _ in range(n):
        r.append(random_float64(-1.0, 1.0))
    return r^


def run_case(lam: Float64) -> Float64:
    var w = List[List[Float64]]()
    for _ in range(H):
        w.append(rnd(D))
    var v = rnd(H)
    var vn = sqrt(dot(v, v))
    for i in range(H):
        v[i] /= vn
    var x = rnd(D)
    var n = List[Float64]()
    var r = List[List[Float64]]()
    for i in range(H):
        n.append(sqrt(dot(w[i], w[i])))
        var row = w[i].copy()
        for j in range(D):
            row[j] /= n[i]
        r.append(row^)
    var u = List[Float64]()
    for j in range(D):
        var s = 0.0
        for i in range(H):
            s += v[i] * r[i][j]
        u.append(s)
    var ux = dot(u, x)
    var uu = dot(u, u)
    var worst = 0.0
    for i in range(H):
        var e = r[i].copy()
        for j in range(D):
            e[j] -= lam * v[i] * u[j]
        var en = sqrt(dot(e, e))
        var dense = n[i] * dot(e, x) / en
        var y = dot(w[i], x)
        var li = lam * v[i]
        var s = n[i] / sqrt(1.0 - 2.0 * li * dot(r[i], u) + li * li * uu)
        var fast = s * (y / n[i] - li * ux)
        worst = max(worst, abs(dense - fast))
    return worst


def main():
    seed(7)
    var worst = 0.0
    for c in range(1000):
        worst = max(worst, run_case(Float64(c % 20) * 0.1 - 0.5))
    print("max abs error", worst)
    if worst > 1e-12:
        print("FAIL full_identity: error above 1e-12")
        exit(1)
    print("PASS full_identity")
