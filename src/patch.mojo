"""Tools on version-2 ablate files ("ABL2": u32 L, then per layer and component u32 out, u32 in, f32 v[out],
f32 u[in]; the edit is W += v u^T). A v2 file is a patch: an absolute change for one model.

Usage: patch from V1.abl MODEL.gguf OUT.abl   the plain v1 edit of MODEL as a patch (u = -lam W^T v); F32 tensors
       patch neg IN.abl OUT.abl                 the patch that undoes IN after a plain bake (u -> -u)
       patch inter A.abl B.abl [FFNIN.bin]      per layer and component cos(v_a, v_b) and cos(u_a, u_b); with FFNIN
           (records of L x IN f32, the ffn_down inputs) also, for ffn_down,
           x = 2 (v_a.v_b) E[(u_a.x)(u_b.x)] / (|v_a|^2 E[(u_a.x)^2] + |v_b|^2 E[(u_b.x)^2]):
           0 = the two edits do not meet on these inputs, 1 = they add up, -1 = they cancel.
Undo is not bit-exact: every bake rounds to the tensor type, so an unbaked tensor can differ from the base in the last bit.
"""
from std.collections import List
from std.math import sqrt
from std.memory import bitcast
from std.sys import argv
from gguf import Gguf


def sections(ab: List[UInt8]) raises -> List[Int]:
    """Word offset of every (out, in, v, u) block, checked against the file length."""
    var w = ab.unsafe_ptr().unsafe_bitcast[UInt32]()
    var n = len(ab) // 4
    if n < 2 or len(ab) % 4 != 0 or w[0] != 0x324C4241:
        raise Error("patch: not an ABL2 file")
    var out = List[Int]()
    var at = 2
    for _ in range(2 * Int(w[1])):
        if at + 2 > n or at + 2 + Int(w[at]) + Int(w[at + 1]) > n:
            raise Error("patch: ABL2 file is truncated")
        out.append(at)
        at += 2 + Int(w[at]) + Int(w[at + 1])
    if at != n:
        raise Error("patch: ABL2 file has trailing bytes")
    return out^


def save(path: String, o: List[UInt32]) raises:
    with open(path, "w") as f:
        f.write_bytes(Span[UInt8](unsafe_ptr=o.unsafe_ptr().unsafe_bitcast[UInt8](), length=len(o) * 4))


def from_v1(v1: String, model: String, dst: String) raises:
    var ab = open(v1, "r").read_bytes()
    var f = ab.unsafe_ptr().unsafe_bitcast[Float32]()
    var m = Gguf(model)
    var l = m.int(m.find(m.str(m.find("general.architecture")) + ".block_count"))
    var h = (len(ab) // 4 - 2 * l) // l
    if len(ab) != (2 * l + l * h) * 4:
        raise Error("patch: V1 file size does not fit " + String(l) + " layers")
    var o: List[UInt32] = [UInt32(0x324C4241), UInt32(l)]
    for k in range(l):
        for c in range(2):
            var name = "blk." + String(k) + (".attn_output.weight" if c == 0 else ".ffn_down.weight")
            var t = m.tensor(name)
            if t < 0 or m.tensors[t].ttype != 0 or m.tensors[t].dims[1] != h:
                raise Error("patch: " + name + " missing, not F32, or not " + String(h) + " rows")
            var cols = m.tensors[t].dims[0]
            var b = m.data(t)
            var w = b.unsafe_ptr().unsafe_bitcast[Float32]()
            var u = List[Float64](length=cols, fill=0.0)
            for i in range(h):
                var s = -Float64(f[2 * k + c]) * Float64(f[2 * l + k * h + i])
                for j in range(cols):
                    u[j] += s * Float64(w[i * cols + j])
            o.append(UInt32(h))
            o.append(UInt32(cols))
            for i in range(h):
                o.append(bitcast[DType.uint32](f[2 * l + k * h + i]))
            for j in range(cols):
                o.append(bitcast[DType.uint32](Float32(u[j])))
    save(dst, o)
    print("PASS patch from", l, "layers")


def neg(src: String, dst: String) raises:
    var ab = open(src, "r").read_bytes()
    var w = ab.unsafe_ptr().unsafe_bitcast[UInt32]()
    var o = List[UInt32](length=len(ab) // 4, fill=0)
    for i in range(len(o)):
        o[i] = w[i]
    for at in sections(ab):
        for j in range(Int(w[at + 1])):
            o[at + 2 + Int(w[at]) + j] ^= 0x80000000
    save(dst, o)
    print("PASS patch neg")


def dot(a: Pointer[Float32, _], b: Pointer[Float32, _], n: Int) -> Float64:
    var s = 0.0
    for i in range(n):
        s += Float64(a[i]) * Float64(b[i])
    return s


def sq(a: Pointer[Float32, _], n: Int) -> Float64:
    var s = 0.0
    for i in range(n):
        s += Float64(a[i]) * Float64(a[i])
    return s


def inter(pa: String, pb: String, pin: String) raises:
    var a = open(pa, "r").read_bytes()
    var b = open(pb, "r").read_bytes()
    var sa = sections(a)
    var sb = sections(b)
    var wa = a.unsafe_ptr().unsafe_bitcast[UInt32]()
    var wb = b.unsafe_ptr().unsafe_bitcast[UInt32]()
    var fa = a.unsafe_ptr().unsafe_bitcast[Float32]()
    var fb = b.unsafe_ptr().unsafe_bitcast[Float32]()
    if len(sa) != len(sb):
        raise Error("patch: the two files differ in layer count")
    var x = List[UInt8]()
    if pin != "":
        x = open(pin, "r").read_bytes()
    var fx = x.unsafe_ptr().unsafe_bitcast[Float32]()
    var l = len(sa) // 2
    for s in range(len(sa)):
        var out = Int(wa[sa[s]])
        var inn = Int(wa[sa[s] + 1])
        if Int(wb[sb[s]]) != out or Int(wb[sb[s] + 1]) != inn:
            raise Error("patch: block " + String(s) + " differs in shape")
        var va = fa.unsafe_offset(sa[s] + 2)
        var vb = fb.unsafe_offset(sb[s] + 2)
        var ua = fa.unsafe_offset(sa[s] + 2 + out)
        var ub = fb.unsafe_offset(sb[s] + 2 + out)
        var na = sq(va, out)
        var nb = sq(vb, out)
        var vv = sqrt(na * nb)
        var uu = sqrt(sq(ua, inn) * sq(ub, inn))
        var meet = "-"
        if pin != "" and s % 2 == 1:
            var n = len(x) // (4 * l * inn)
            if n == 0 or len(x) != n * 4 * l * inn:
                raise Error("patch: input file holds " + String(len(x)) + " bytes, a record is " + String(4 * l * inn))
            var aa = 0.0
            var bb = 0.0
            var cross = 0.0
            for r in range(n):
                var xr = fx.unsafe_offset((r * l + s // 2) * inn)
                var da = dot(ua, xr, inn)
                var db = dot(ub, xr, inn)
                aa += da * da
                bb += db * db
                cross += da * db
            var den = na * aa + nb * bb
            meet = String(2.0 * dot(va, vb, out) * cross / den if den > 0.0 else 0.0)
        print("layer", s // 2, "comp", "attn" if s % 2 == 0 else "ffn", "cosv", dot(va, vb, out) / vv if vv > 0.0 else 0.0,
              "cosu", dot(ua, ub, inn) / uu if uu > 0.0 else 0.0, "x", meet)


def main() raises:
    var a = argv()
    if len(a) == 5 and a[1] == "from":
        from_v1(String(a[2]), String(a[3]), String(a[4]))
    elif len(a) == 4 and a[1] == "neg":
        neg(String(a[2]), String(a[3]))
    elif (len(a) == 4 or len(a) == 5) and a[1] == "inter":
        inter(String(a[2]), String(a[3]), String(a[4]) if len(a) == 5 else "")
    else:
        raise Error("usage: patch from V1.abl MODEL.gguf OUT.abl | patch neg IN.abl OUT.abl | patch inter A.abl B.abl [FFNIN.bin]")
