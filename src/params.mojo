"""Writes a BARO_ABLATE file from one trial's parameters.

Usage: params DIRS.bin L H OUT.bin A_PEAK A_CENTER A_WIDTH A_FLOOR F_PEAK F_CENTER F_WIDTH F_FLOOR [KEEPROWS]
Per component (A attn_output, F ffn_down), at x = k / (L - 1):
peak * (floor + (1 - floor) * max(0, 1 - |x - center| / width)).
KEEPROWS, a fraction in (0, 1]: per layer only the ceil(KEEPROWS * H) rows with the largest |v| keep v, the others get 0
(bake leaves a Q8_0 row with v = 0 byte for byte).
"""
from std.collections import List
from std.sys import argv


def main() raises:
    var a = argv()
    var l = Int(a[2])
    var lam = List[Float32](length=2 * l, fill=0.0)
    for c in range(2):
        var p = List[Float64]()
        for q in range(4):
            p.append(Float64(a[5 + 4 * c + q]))
        for k in range(l):
            var x = Float64(k) / Float64(max(l - 1, 1))
            var w = max(0.0, 1.0 - abs(x - p[1]) / p[2])
            lam[2 * k + c] = Float32(p[0] * (p[3] + (1.0 - p[3]) * w))
    var d = open(String(a[1]), "r").read_bytes()
    if len(a) > 13:
        var fr = Float64(a[13])
        if not (fr > 0.0 and fr <= 1.0):
            raise Error("params: KEEPROWS must be in (0, 1], got " + String(a[13]))
        var v = d.unsafe_ptr().unsafe_bitcast[Float32]()
        var h = len(d) // 4 // l
        var keep = Int(fr * Float64(h))
        if Float64(keep) < fr * Float64(h):
            keep += 1
        for k in range(l):
            var on = List[Bool](length=h, fill=False)
            for _ in range(keep):
                var best = -1
                for i in range(h):
                    if not on[i] and (best < 0 or abs(v[k * h + i]) > abs(v[k * h + best])):
                        best = i
                on[best] = True
            for i in range(h):
                if not on[i]:
                    v[k * h + i] = 0.0
    with open(String(a[4]), "w") as f:
        f.write_bytes(Span[UInt8](unsafe_ptr=lam.unsafe_ptr().unsafe_bitcast[UInt8](), length=2 * l * 4))
        f.write_bytes(d)
