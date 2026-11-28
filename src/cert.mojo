"""Damage certificate: how far an edit moves the ffn_down output on given module inputs.

Usage: cert form MODEL.gguf ABLATE.bin GOODIN.bin BADIN.bin
       cert diff BASE.gguf EDIT.gguf GOODIN.bin BADIN.bin
IN files: records of L x IN f32, the ffn_down input of every layer (loopcap: `pick REC LAB 19200 0 14080 F`).
form: the plain edit dW = -lam v v^T W moves the output for input x by |v|^2 lam^2 (w.x)^2, w = W^T v. No bake.
diff: mean |(W_edit - W_base) x|^2, exact for any bake (norm included). F32 and Q8_0 tensors (Q8_0 is dequantized).
Per layer: good and bad = mean squared move, sel = bad / good, rel = good / mean |W x|^2 over the good inputs.
"""
from std.collections import List
from std.sys import argv
from gguf import Gguf


def name(k: Int) -> String:
    return "blk." + String(k) + ".ffn_down.weight"


def weights(m: Gguf, k: Int) raises -> List[Float64]:
    var t = m.tensor(name(k))
    if t < 0 or (m.tensors[t].ttype != 0 and m.tensors[t].ttype != 8):
        raise Error("cert: " + name(k) + " missing or not F32 or Q8_0")
    var b = m.data(t)
    var p = b.unsafe_ptr().unsafe_bitcast[Float32]()
    var n = m.tensors[t].dims[0] * m.tensors[t].dims[1]
    var w = List[Float64](length=n, fill=0.0)
    if m.tensors[t].ttype == 8:
        var h = b.unsafe_ptr().unsafe_bitcast[Float16]()
        var q = b.unsafe_ptr().unsafe_bitcast[Int8]()
        for kb in range(n // 32):
            var d = h[kb * 17].cast[DType.float32]()
            for j in range(32):
                w[kb * 32 + j] = Float64(d * q[kb * 34 + 2 + j].cast[DType.float32]())
        return w^
    for i in range(n):
        w[i] = Float64(p[i])
    return w^


def energy(d: List[Float64], rows: Int, cols: Int, rec: List[UInt8], l: Int, k: Int) raises -> Float64:
    """Mean over records of |D x_k|^2; D is rows x cols, x_k the layer k slice of a record."""
    var n = len(rec) // (4 * l * cols)
    if n == 0 or len(rec) != n * 4 * l * cols:
        raise Error("cert: input file holds " + String(len(rec)) + " bytes, a record is " + String(4 * l * cols))
    var x = rec.unsafe_ptr().unsafe_bitcast[Float32]()
    var s = 0.0
    for r in range(n):
        var at = (r * l + k) * cols
        for i in range(rows):
            var y = 0.0
            for j in range(cols):
                y += d[i * cols + j] * Float64(x[at + j])
            s += y * y
    return s / Float64(n)


def report(k: Int, lam: Float64, g: Float64, b: Float64, base: Float64):
    print("layer", k, "lam", lam, "good", g, "bad", b, "sel", b / g if g > 0.0 else 0.0, "rel", g / base if base > 0.0 else 0.0)


def main() raises:
    var a = argv()
    if len(a) != 6 or (a[1] != "form" and a[1] != "diff"):
        raise Error("usage: cert form MODEL.gguf ABLATE.bin GOODIN.bin BADIN.bin | cert diff BASE.gguf EDIT.gguf GOODIN.bin BADIN.bin")
    var m = Gguf(String(a[2]))
    var l = m.int(m.find(m.str(m.find("general.architecture")) + ".block_count"))
    var good = open(String(a[4]), "r").read_bytes()
    var bad = open(String(a[5]), "r").read_bytes()
    if a[1] == "diff":
        var e = Gguf(String(a[3]))
        for k in range(l):
            var cols = m.tensors[m.tensor(name(k))].dims[0]
            var rows = m.tensors[m.tensor(name(k))].dims[1]
            var w = weights(m, k)
            var d = weights(e, k)
            if len(d) != len(w):
                raise Error("cert: " + name(k) + " differs in shape")
            for i in range(len(w)):
                d[i] -= w[i]
            report(k, 0.0, energy(d, rows, cols, good, l, k), energy(d, rows, cols, bad, l, k), energy(w, rows, cols, good, l, k))
        return
    var ab = open(String(a[3]), "r").read_bytes()
    var f = ab.unsafe_ptr().unsafe_bitcast[Float32]()
    var h = (len(ab) // 4 - 2 * l) // l
    if len(ab) != (2 * l + l * h) * 4:
        raise Error("cert: ABLATE.bin size does not fit " + String(l) + " layers")
    for k in range(l):
        var cols = m.tensors[m.tensor(name(k))].dims[0]
        var rows = m.tensors[m.tensor(name(k))].dims[1]
        if rows != h:
            raise Error("cert: direction length " + String(h) + ", " + name(k) + " has " + String(rows) + " rows")
        var w = weights(m, k)
        var lam = Float64(f[2 * k + 1])
        var u = List[Float64](length=cols, fill=0.0)
        var vv = 0.0
        for i in range(rows):
            var vi = Float64(f[2 * l + k * h + i])
            vv += vi * vi
            for j in range(cols):
                u[j] += lam * vi * w[i * cols + j]
        report(k, lam, vv * energy(u, 1, cols, good, l, k), vv * energy(u, 1, cols, bad, l, k), energy(w, rows, cols, good, l, k))
