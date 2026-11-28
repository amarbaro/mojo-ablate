"""Per-layer steering directions from captured hidden rows.

Usage: directions GOOD.bin BAD.bin H OUT.bin L [SRC]
Inputs are f32 rows ordered prompt, layer; L is the layer count.
Output is L rows: unit(bad_mean - good_mean), with the component along
good_mean removed. SRC: every row is layer SRC's direction.
"""
from std.collections import List
from std.math import sqrt
from std.sys import argv


def load(path: String) raises -> List[Float32]:
    var b = open(path, "r").read_bytes()
    var n = len(b) // 4
    var out = List[Float32](length=n, fill=0.0)
    var src = b.unsafe_ptr().bitcast[Float32]()
    for i in range(n):
        out[i] = src[i]
    return out^


def layer_means(rows: List[Float32], l: Int, h: Int) -> List[Float64]:
    var n = len(rows) // (l * h)
    var m = List[Float64](length=l * h, fill=0.0)
    for i in range(len(rows)):
        m[i % (l * h)] += Float64(rows[i]) / Float64(n)
    return m^


def unit(mut x: List[Float64], at: Int, h: Int):
    var s = 0.0
    for i in range(h):
        s += x[at + i] * x[at + i]
    s = sqrt(s)
    for i in range(h):
        x[at + i] /= s


def main() raises:
    var a = argv()
    var h = Int(a[3])
    var l = Int(a[5])
    var good = layer_means(load(String(a[1])), l, h)
    var bad = layer_means(load(String(a[2])), l, h)
    var d = List[Float64](length=l * h, fill=0.0)
    for i in range(l * h):
        d[i] = bad[i] - good[i]
    var out = List[Float32](length=l * h, fill=0.0)
    for k in range(l):
        var at = k * h
        unit(d, at, h)
        unit(good, at, h)
        var p = 0.0
        for i in range(h):
            p += d[at + i] * good[at + i]
        for i in range(h):
            d[at + i] -= p * good[at + i]
        unit(d, at, h)
        for i in range(h):
            out[at + i] = Float32(d[at + i])
    if len(a) > 6:
        var s = Int(a[6]) * h
        for i in range(l * h):
            out[i] = out[s + i % h]
    with open(String(a[4]), "w") as f:
        f.write_bytes(Span[UInt8](unsafe_ptr=out.unsafe_ptr().bitcast[UInt8](), length=l * h * 4))
    print("PASS directions", l, h)
