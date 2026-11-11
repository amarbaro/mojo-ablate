"""Writes a BARO_ABLATE file from one trial's parameters.

Usage: params DIRS.bin L H OUT.bin ATTN FFN CENTER WIDTH
Weight per layer: max * (1 - |k/(L-1) - center| / width), floored at 0.
"""
from std.collections import List
from std.sys import argv


def main() raises:
    var a = argv()
    var l = Int(a[2])
    var attn = Float32(Float64(a[5]))
    var ffn = Float32(Float64(a[6]))
    var center = Float64(a[7])
    var width = Float64(a[8])
    var lam = List[Float32](length=2 * l, fill=0.0)
    for k in range(l):
        var w = max(0.0, 1.0 - abs(Float64(k) / Float64(l - 1) - center) / width)
        lam[2 * k] = attn * Float32(w)
        lam[2 * k + 1] = ffn * Float32(w)
    var d = open(String(a[1]), "r").read_bytes()
    with open(String(a[4]), "w") as f:
        f.write_bytes(Span[UInt8](unsafe_ptr=lam.unsafe_ptr().unsafe_bitcast[UInt8](), length=2 * l * 4))
        f.write_bytes(d)
