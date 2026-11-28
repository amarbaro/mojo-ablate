"""bake gate: `gen DIR TYPE` writes a 2-layer GGUF of ggml TYPE (0 F32, 1 F16, 30 BF16), its ABLATE.bin and the
expected tensors (Float64 dense oracle) for the plain edit (want0.bin) and the norm-preserving one (want1.bin);
`cmp DIR TYPE NORM` checks the baked file against wantNORM, 2 ulps of TYPE allowed. `q8gen DIR` writes the Q8_0
inputs (q8.gguf, ties.gguf, their .tensors offset lists, dirs.bin) that tools/q8-oracle.py checks the bake against.
"""
from std.math import sqrt
from std.sys import argv, size_of
from gguf import Gguf, Writer, T_UINT32

comptime L = 2
comptime H = 3


def tname(k: Int, n: Int) -> String:
    return "blk." + String(k) + (".attn_output" if n == 0 else ".ffn_down") + ".weight"


def cols(n: Int) -> Int:
    return 4 + n


def weight(k: Int, n: Int, i: Int, j: Int) -> Float64:
    return Float64(((k * 7 + n * 5 + i * 3 + j * 11) % 17) - 8) / 8.0


def direction(k: Int, i: Int) -> Float64:
    return Float64(Float32(Float64((k + 1) * (i + 2) % 5 - 2) / 3.0))


def lam(k: Int, n: Int) -> Float64:
    return 0.5 + 0.25 * Float64(k) - 0.125 * Float64(n)


def rnd[dt: DType](x: Float64) -> Float64:
    return x.cast[dt]().cast[DType.float64]()


def stored(tt: Int, x: Float64) -> Float64:
    return rnd[DType.float32](x) if tt == 0 else (rnd[DType.float16](x) if tt == 1 else rnd[DType.bfloat16](x))


def to_bytes[dt: DType](x: List[Float64]) -> List[UInt8]:
    var out = List[UInt8](length=len(x) * size_of[dt](), fill=0)
    var p = out.unsafe_ptr().unsafe_bitcast[Scalar[dt]]()
    for i in range(len(x)):
        p[i] = x[i].cast[dt]()
    return out^


def from_bytes[dt: DType](b: Span[UInt8, _], e: Int) -> Float64:
    return b.unsafe_ptr().unsafe_bitcast[Scalar[dt]]()[e].cast[DType.float64]()


def oracle(w: List[Float64], c: Int, lm: Float64, v: List[Float64], norm: Bool) -> List[Float64]:
    var r = w.copy()
    var n = List[Float64](length=H, fill=1.0)
    if norm:
        for i in range(H):
            var s = 0.0
            for j in range(c):
                s += w[i * c + j] * w[i * c + j]
            n[i] = sqrt(s)
            for j in range(c):
                r[i * c + j] = w[i * c + j] / n[i]
    var out = List[Float64]()
    for i in range(H):
        var e = List[Float64]()
        var s = 0.0
        for j in range(c):
            var u = 0.0
            for q in range(H):
                u += v[q] * r[q * c + j]
            e.append(r[i * c + j] - lm * v[i] * u)
            s += e[j] * e[j]
        for j in range(c):
            out.append(e[j] * n[i] / sqrt(s) if norm else e[j])
    return out^


def save_f64(path: String, x: List[Float64]) raises:
    with open(path, "w") as f:
        f.write_bytes(Span(to_bytes[DType.float64](x)))


def gen(d: String, tt: Int) raises:
    var w = Writer()
    w.add_str("general.architecture", "t")
    w.add_int("t.block_count", T_UINT32, L)
    var ab = List[Float32]()
    for k in range(L):
        for n in range(2):
            ab.append(Float32(lam(k, n)))
    for k in range(L):
        for i in range(H):
            ab.append(Float32(direction(k, i)))
    var want0 = List[Float64]()
    var want1 = List[Float64]()
    for k in range(L):
        var v = List[Float64]()
        for i in range(H):
            v.append(direction(k, i))
        for n in range(2):
            var c = cols(n)
            var wt = List[Float64](length=H * c, fill=0.0)
            for e in range(H * c):
                wt[e] = stored(tt, weight(k, n, e // c, e % c))
            var raw = to_bytes[DType.float32](wt) if tt == 0 else (to_bytes[DType.float16](wt) if tt == 1 else to_bytes[DType.bfloat16](wt))
            w.add_tensor(tname(k, n), [c, H], tt, Span(raw))
            want0 += oracle(wt, c, Float64(Float32(lam(k, n))), v, False)
            want1 += oracle(wt, c, Float64(Float32(lam(k, n))), v, True)
    w.save(d + "/t.gguf")
    with open(d + "/ablate.bin", "w") as f:
        f.write_bytes(Span[UInt8](unsafe_ptr=ab.unsafe_ptr().unsafe_bitcast[UInt8](), length=len(ab) * 4))
    save_f64(d + "/want0.bin", want0)
    save_f64(d + "/want1.bin", want1)


comptime QH = 8


def q8_tensor(seed: Int, rows: Int, cols: Int, ties: Bool) -> List[UInt8]:
    """Pseudo-random Q8_0 bytes (|q| <= 100, so a requantize moves the scale); ties: row 0 block 0 has d 1, q 127, 2, -2."""
    var out = List[UInt8](length=rows * cols // 32 * 34, fill=0)
    var h = out.unsafe_ptr().unsafe_bitcast[Float16]()
    var q = out.unsafe_ptr().unsafe_bitcast[Int8]()
    for blk in range(rows * cols // 32):
        h[blk * 17] = (Float16(0.01) * Float16(1 + (blk + seed) % 7))
        for j in range(32):
            q[blk * 34 + 2 + j] = Int8(((blk * 32 + j) * 37 + seed * 11) % 201 - 100)
    if ties:
        h[0] = Float16(1.0)
        q[2] = 127
        q[3] = 2
        q[4] = -2
    return out^


def q8gen(d: String) raises:
    """t.gguf: 2 layers, attn_output 64 cols and ffn_down 96 cols, QH rows; ties.gguf: 1 layer, 3 rows; dirs.bin."""
    for g in range(2):
        var w = Writer()
        w.add_str("general.architecture", "t")
        var l = 2 if g == 0 else 1
        var rows = QH if g == 0 else 3
        w.add_int("t.block_count", T_UINT32, l)
        for k in range(l):
            for n in range(2):
                var raw = q8_tensor(k * 2 + n + 1, rows, 64 if n == 0 else 96, g == 1)
                w.add_tensor(tname(k, n), [64 if n == 0 else 96, rows], 8, Span(raw))
        w.save(d + ("/q8.gguf" if g == 0 else "/ties.gguf"))
        var m = Gguf(d + ("/q8.gguf" if g == 0 else "/ties.gguf"))
        with open(d + ("/q8.tensors" if g == 0 else "/ties.tensors"), "w") as f:
            for k in range(l):
                for n in range(2):
                    var t = m.tensor(tname(k, n))
                    f.write(tname(k, n), " ", m.data_offset + m.tensors[t].offset, " ", rows, " ", m.tensors[t].dims[0], "\n")
    var dv = List[Float32]()
    for k in range(2):
        for i in range(QH):
            dv.append(Float32(((k + 1) * (i * 5 + 3)) % 11 - 5) + 0.25)
    with open(d + "/dirs.bin", "w") as f:
        f.write_bytes(Span[UInt8](unsafe_ptr=dv.unsafe_ptr().unsafe_bitcast[UInt8](), length=len(dv) * 4))


def cmp(d: String, tt: Int, norm: Int) raises:
    var m = Gguf(d + "/t.gguf")
    var raw = open(d + "/want" + String(norm) + ".bin", "r").read_bytes()
    var want = raw.unsafe_ptr().unsafe_bitcast[Float64]()
    var eps = 2.0 ** -23 if tt == 0 else (2.0 ** -10 if tt == 1 else 2.0 ** -7)
    var at = 0
    var bad = 0
    var changed = 0
    var worst = 0.0
    for k in range(L):
        for n in range(2):
            var c = cols(n)
            var t = m.data(m.tensor(tname(k, n)))
            for e in range(H * c):
                var g = from_bytes[DType.float32](t, e) if tt == 0 else (from_bytes[DType.float16](t, e) if tt == 1 else from_bytes[DType.bfloat16](t, e))
                var err = abs(g - want[at]) / (abs(want[at]) * eps + 1e-12)
                worst = max(worst, err)
                if err > 2.0:
                    bad += 1
                if g != stored(tt, weight(k, n, e // c, e % c)):
                    changed += 1
                at += 1
    if bad > 0 or changed == 0:
        raise Error("FAIL bake type " + String(tt) + " norm " + String(norm) + ": " + String(bad) + " of " + String(at) + " off, " + String(changed) + " changed")
    print("PASS check_bake type", tt, "norm", norm, ":", at, "values,", changed, "changed, worst", worst, "ulp")


def main() raises:
    var a = argv()
    if a[1] == "gen":
        gen(String(a[2]), Int(a[3]))
    elif a[1] == "q8gen":
        q8gen(String(a[2]))
    else:
        cmp(String(a[2]), Int(a[3]), Int(a[4]))
