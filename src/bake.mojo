"""Applies dW = -lam v v^T W in place to a copied F32, F16 or BF16 GGUF.

Usage: bake COPY.gguf ABLATE.bin [norm] ; attn_output and ffn_down are edited, row = output index.
ABLATE.bin v1 (`params`): f32 lam[2L], f32 v[L * H]. v2 (`fit`): "ABL2", u32 L, per layer and component (attn, ffn)
u32 out, u32 in, f32 v[out], f32 u[in]; the edit is W += v u^T.
norm (v1): the edit acts on the row-normalized matrix and every row is rescaled to its old norm
(the per-row form `tests/full_identity.mojo` proves). norm (v2): after the add every row is rescaled to the norm it
had before the add. Q8_0: dequantize, edit in Float64 as for the float types, requantize every row with v != 0 by
ggml's quantize_row_q8_0_ref (blocks of 32: amax, d = amax / 127, fp16 d, q = roundf(x / d)); other rows keep their
bytes. Per tensor it prints the requant error next to the edit's own move (Frobenius norms). Other types are refused.
"""
from std.collections import List
from std.math import sqrt
from std.sys import argv, size_of
from gguf import Gguf
from verify import verify

comptime F32 = 0
comptime F16 = 1
comptime Q8_0 = 8
comptime BF16 = 30


def load[dt: DType](b: List[UInt8]) -> List[Float64]:
    var p = b.unsafe_ptr().unsafe_bitcast[Scalar[dt]]()
    var n = len(b) // size_of[dt]()
    var w = List[Float64](length=n, fill=0.0)
    for k in range(n):
        w[k] = p[k].cast[DType.float64]()
    return w^


def store[dt: DType](mut b: List[UInt8], w: List[Float64]):
    var p = b.unsafe_ptr().unsafe_bitcast[Scalar[dt]]()
    for k in range(len(w)):
        p[k] = w[k].cast[dt]()


def q8_load(b: List[UInt8], n: Int) -> List[Float64]:
    var h = b.unsafe_ptr().unsafe_bitcast[Float16]()
    var q = b.unsafe_ptr().unsafe_bitcast[Int8]()
    var w = List[Float64](length=n, fill=0.0)
    for k in range(n // 32):
        var d = h[k * 17].cast[DType.float32]()
        for j in range(32):
            w[k * 32 + j] = Float64(d * q[k * 34 + 2 + j].cast[DType.float32]())
    return w^


def q8_row(mut b: List[UInt8], w: List[Float64], i: Int, cols: Int) -> Float64:
    """Requantizes row i of w (ggml quantize_row_q8_0_ref, Float32 steps); returns |dequantized - w|^2 of the row."""
    var h = b.unsafe_ptr().unsafe_bitcast[Float16]()
    var q = b.unsafe_ptr().unsafe_bitcast[Int8]()
    var e = 0.0
    for kb in range(cols // 32):
        var at = i * cols + kb * 32
        var blk = at // 32
        var amax = Float32(0.0)
        for j in range(32):
            amax = max(amax, abs(w[at + j].cast[DType.float32]()))
        var d = amax / Float32(127.0)
        var inv = Float32(0.0)
        if d != 0.0:
            inv = Float32(1.0) / d
        var dh = d.cast[DType.float16]()
        h[blk * 17] = dh
        var dq = dh.cast[DType.float32]()
        for j in range(32):
            var x = w[at + j].cast[DType.float32]() * inv
            var r = Float32(Int(x))
            if x - r >= 0.5:
                r += 1.0
            elif x - r <= -0.5:
                r -= 1.0
            q[blk * 34 + 2 + j] = r.cast[DType.int8]()
            var y = Float64(dq * r) - w[at + j]
            e += y * y
    return e


def edit(path: String, m: Gguf, name: String, lam: Float64, v: Pointer[Float32, _], norm: Bool, u2a: Int, two: Bool) raises:
    if lam == 0.0:
        return
    var t = m.tensor(name)
    if t < 0:
        raise Error("bake: no tensor: " + name)
    var tt = m.tensors[t].ttype
    var u2 = Pointer[Float32, MutAnyOrigin](unsafe_from_address=u2a)
    if tt != F32 and tt != F16 and tt != BF16 and tt != Q8_0:
        raise Error("bake: " + name + " has ggml type " + String(tt) + "; only F32, F16, BF16 and Q8_0 bake")
    var cols = m.tensors[t].dims[0]
    var rows = m.tensors[t].dims[1]
    var q8 = tt == Q8_0
    if q8 and cols % 32 != 0:
        raise Error("bake: " + name + " has " + String(cols) + " columns, Q8_0 needs a multiple of 32")
    var at = m.data_offset + m.tensors[t].offset
    var f = open(path, "rw")
    f.seek(at, 0)
    var b = f.read_bytes(rows * cols // 32 * 34 if q8 else rows * cols * (4 if tt == F32 else 2))
    var w = q8_load(b, rows * cols) if q8 else (load[DType.float32](b) if tt == F32 else (load[DType.float16](b) if tt == F16 else load[DType.bfloat16](b)))
    var w0 = w.copy() if q8 else List[Float64]()
    var n = List[Float64](length=rows, fill=1.0)
    if two:
        for i in range(rows):
            var s = 0.0
            var s2 = 0.0
            for j in range(cols):
                s += w[i * cols + j] * w[i * cols + j]
                w[i * cols + j] += Float64(v[i]) * Float64(u2[j])
                s2 += w[i * cols + j] * w[i * cols + j]
            if norm and s2 > 0.0:
                for j in range(cols):
                    w[i * cols + j] *= sqrt(s / s2)
    elif norm:
        for i in range(rows):
            var s = 0.0
            for j in range(cols):
                s += w[i * cols + j] * w[i * cols + j]
            n[i] = sqrt(s) if s > 0.0 else 1.0
            for j in range(cols):
                w[i * cols + j] /= n[i]
    var u = List[Float64](length=cols, fill=0.0)
    for i in range(rows):
        for j in range(cols if not two else 0):
            u[j] += Float64(v[i]) * w[i * cols + j]
    for i in range(rows if not two else 0):
        var li = lam * Float64(v[i])
        var s = 0.0
        for j in range(cols):
            w[i * cols + j] -= li * u[j]
            s += w[i * cols + j] * w[i * cols + j]
        if norm and s > 0.0:
            for j in range(cols):
                w[i * cols + j] *= n[i] / sqrt(s)
    if q8:
        var err = 0.0
        var move = 0.0
        var nrow = 0
        for i in range(rows):
            if v[i] == 0.0:
                continue
            nrow += 1
            err += q8_row(b, w, i, cols)
            for j in range(cols):
                move += (w[i * cols + j] - w0[i * cols + j]) ** 2
        print("bake", name, "Q8_0 rows", nrow, "of", rows, "requant_err", sqrt(err), "edit_move", sqrt(move))
    elif tt == F32:
        store[DType.float32](b, w)
    elif tt == F16:
        store[DType.float16](b, w)
    else:
        store[DType.bfloat16](b, w)
    f.seek(at, 0)
    f.write_bytes(Span(b))
    f.close()


def main() raises:
    var a = argv()
    if len(a) > 2 and String(a[1]) == "--verify":  # bake --verify MANIFEST [--unproven] (src/verify.mojo)
        verify(String(a[2]), len(a) > 3 and String(a[3]) == "--unproven")
        return
    var path = String(a[1])
    var norm = len(a) > 3 and String(a[3]) == "norm"
    var m = Gguf(path)
    var k = m.find(m.str(m.find("general.architecture")) + ".block_count")
    if k < 0:
        raise Error("bake: no block_count")
    var l = m.int(k)
    var ab = open(String(a[2]), "r").read_bytes()
    var f32 = ab.unsafe_ptr().unsafe_bitcast[Float32]()
    var w32 = ab.unsafe_ptr().unsafe_bitcast[UInt32]()
    if len(ab) >= 8 and w32[unsafe_offset=0] == 0x324C4241:
        if Int(w32[unsafe_offset=1]) != l:
            raise Error("bake: ABL2 file has " + String(w32[unsafe_offset=1]) + " layers, model has " + String(l))
        var at = 2
        for k in range(l):
            for c in range(2):
                if at + 2 > len(ab) // 4:
                    raise Error("bake: ABL2 file is truncated")
                var out = Int(w32[unsafe_offset=at])
                var inn = Int(w32[unsafe_offset=at + 1])
                if at + 2 + out + inn > len(ab) // 4:
                    raise Error("bake: ABL2 file is truncated")
                var v = f32.unsafe_offset(at + 2)
                var u = f32.unsafe_offset(at + 2 + out)
                var nz = False
                for j in range(inn):
                    nz = nz or u[unsafe_offset=j] != 0.0
                var name = "blk." + String(k) + (".attn_output.weight" if c == 0 else ".ffn_down.weight")
                var t = m.tensor(name)
                if t >= 0 and (m.tensors[t].dims[1] != out or m.tensors[t].dims[0] != inn):
                    raise Error("bake: " + name + " is " + String(m.tensors[t].dims[1]) + "x" + String(m.tensors[t].dims[0]) + ", ABL2 has " + String(out) + "x" + String(inn))
                edit(path, m, name, 1.0 if nz else 0.0, v, norm, Int(u), True)
                at += 2 + out + inn
        if at != len(ab) // 4:
            raise Error("bake: ABL2 file has trailing bytes")
        print("PASS bake", l, "layers", "norm" if norm else "plain", "v2")
        return
    var lam = f32
    var h = (len(ab) // 4 - 2 * l) // l
    if len(ab) != (2 * l + l * h) * 4:
        raise Error("bake: ABLATE.bin size does not fit " + String(l) + " layers")
    for k in range(l):
        var v = lam.unsafe_offset(2 * l + k * h)
        edit(path, m, "blk." + String(k) + ".attn_output.weight", Float64(lam[unsafe_offset=2 * k]), v, norm, 0, False)
        edit(path, m, "blk." + String(k) + ".ffn_down.weight", Float64(lam[unsafe_offset=2 * k + 1]), v, norm, 0, False)
    print("PASS bake", l, "layers", "norm" if norm else "plain")
