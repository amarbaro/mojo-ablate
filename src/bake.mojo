"""Applies dW = -lam v v^T W in place to a copied BF16 GGUF.

Usage: bake COPY.gguf ABLATE.bin ; attn_output and ffn_down are edited, row = output index.
"""
from std.collections import List
from std.sys import argv
from gguf import Gguf

comptime BF16 = 30


def edit(path: String, m: Gguf, name: String, lam: Float32, v: Pointer[Float32, _]) raises:
    if lam == 0.0:
        return
    var t = m.tensor(name)
    if t < 0:
        raise Error("bake: no tensor: " + name)
    if m.tensors[t].ttype != BF16:
        raise Error("bake: not bf16: " + name)
    var cols = m.tensors[t].dims[0]
    var rows = m.tensors[t].dims[1]
    var at = m.data_offset + m.tensors[t].offset
    var f = open(path, "rw")
    f.seek(at, 0)
    var b = f.read_bytes(rows * cols * 2)
    var w = b.unsafe_ptr().unsafe_bitcast[BFloat16]()
    var u = List[Float32](length=cols, fill=0.0)
    for i in range(rows):
        for j in range(cols):
            u[j] += v[i] * Float32(w[i * cols + j])
    for i in range(rows):
        for j in range(cols):
            w[i * cols + j] = BFloat16(Float32(w[i * cols + j]) - lam * v[i] * u[j])
    f.seek(at, 0)
    f.write_bytes(Span[UInt8](unsafe_ptr=b.unsafe_ptr(), length=len(b)))
    f.close()


def main() raises:
    var a = argv()
    var path = String(a[1])
    var m = Gguf(path)
    var k = m.find(m.str(m.find("general.architecture")) + ".block_count")
    if k < 0:
        raise Error("bake: no block_count")
    var l = m.int(k)
    var ab = open(String(a[2]), "r").read_bytes()
    var lam = ab.unsafe_ptr().unsafe_bitcast[Float32]()
    var h = (len(ab) // 4 - 2 * l) // l
    for k in range(l):
        var v = lam + 2 * l + k * h
        edit(path, m, "blk." + String(k) + ".attn_output.weight", lam[2 * k], v)
        edit(path, m, "blk." + String(k) + ".ffn_down.weight", lam[2 * k + 1], v)
    print("PASS bake", l, "layers")
