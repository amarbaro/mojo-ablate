"""How much of a direction the captured rows still hold.

Usage: proj GOOD.bin BAD.bin DIRS.bin H L
GOOD and BAD are f32 rows ordered prompt, layer (as `directions` reads them); DIRS holds L rows of H.
Per layer, with d = bad_mean - good_mean: |d|, d.v and cos(d, v). After an edit, d.v against the base's d.v is
the share of the direction that came back.
"""
from std.collections import List
from std.math import sqrt
from std.sys import argv
from directions import load, layer_means


def main() raises:
    var a = argv()
    if len(a) != 6:
        raise Error("usage: proj GOOD.bin BAD.bin DIRS.bin H L")
    var h = Int(a[4])
    var l = Int(a[5])
    var g = load(String(a[1]))
    var b = load(String(a[2]))
    var v = load(String(a[3]))
    if len(v) != l * h or len(g) == 0 or len(b) == 0 or len(g) % (l * h) != 0 or len(b) % (l * h) != 0:
        raise Error("proj: file sizes do not fit " + String(l) + " layers of " + String(h))
    var good = layer_means(g, l, h)
    var bad = layer_means(b, l, h)
    for k in range(l):
        var dd = 0.0
        var dv = 0.0
        var vv = 0.0
        for i in range(h):
            var d = bad[k * h + i] - good[k * h + i]
            var x = Float64(v[k * h + i])
            dd += d * d
            dv += d * x
            vv += x * x
        print("layer", k, "norm", sqrt(dd), "dot", dv, "cos", dv / sqrt(dd * vv) if dd * vv > 0.0 else 0.0)
