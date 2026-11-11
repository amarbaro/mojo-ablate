"""Mean first-token KL(base || edit). Usage: kl BASE.bin EDIT.bin VOCAB; files hold N rows of VOCAB f32 logits."""
from std.collections import List
from std.math import exp, log
from std.sys import argv


def logsoftmax(p: Pointer[Float32, _], n: Int) -> List[Float64]:
    var top = Float64(p[0])
    for i in range(n):
        top = max(top, Float64(p[i]))
    var s = 0.0
    for i in range(n):
        s += exp(Float64(p[i]) - top)
    var r = List[Float64](length=n, fill=0.0)
    for i in range(n):
        r[i] = Float64(p[i]) - top - log(s)
    return r^


def main() raises:
    var a = argv()
    var v = Int(a[3])
    var x = open(String(a[1]), "r").read_bytes()
    var y = open(String(a[2]), "r").read_bytes()
    var rows = len(x) // (v * 4)
    if len(y) != len(x) or rows == 0:
        raise Error("kl: size mismatch")
    var p = x.unsafe_ptr().unsafe_bitcast[Float32]()
    var q = y.unsafe_ptr().unsafe_bitcast[Float32]()
    var total = 0.0
    for r in range(rows):
        var lp = logsoftmax(p + r * v, v)
        var lq = logsoftmax(q + r * v, v)
        for i in range(v):
            total += exp(lp[i]) * (lp[i] - lq[i])
    print(total / Float64(rows))
