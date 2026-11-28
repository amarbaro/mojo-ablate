"""Fit gate helper (2 layers, H 3, attn_output in 4, ffn_down in 5, GGUF type 0 F32, 1 F16, 30 BF16).
gen DIR TYPE CASE  writes t.gguf, v1.abl, good.bin, bad.bin, weights.f64 (stored tensors as Float64), meta.txt.
  CASE ident: dyadic W, v and lam, good inputs all zero; rand: random everything; sub: healthy inputs lie in a
  subspace (attn coords 2 and 3 are 0, ffn coords 3 and 4 are 0).
cmpu DIR RELTOL        u of DIR/out.abl against DIR/want_u.f64.
cmpb DIR TYPE WANT KIND  baked DIR/t.gguf against the Float64 file DIR/WANT; KIND ulp (<= 0.5 ulp of TYPE) or abs (<= 1e-9).
sub DIR                rms of v (u . x) over healthy inputs against the same for the v1 edit lam v (w . x) must be <= 1 %.
mutate DIR             DIR/out.abl with every u reversed, written to DIR/mut.abl.
rnd OUT N LEN          N records of LEN random f32 (the Metis timing run); rndv1 OUT L H writes a v1 file, lam 0.8.
"""
from std.math import floor, log2, sqrt
from std.random import random_float64, seed
from std.sys import argv, size_of
from gguf import Gguf, Writer, T_UINT32

comptime L = 2
comptime H = 3
comptime NR = 60
comptime REC = 18


def cols(n: Int) -> Int:
    return 4 + n


def tname(k: Int, n: Int) -> String:
    return "blk." + String(k) + (".attn_output" if n == 0 else ".ffn_down") + ".weight"


def rnd[dt: DType](x: Float64) -> Float64:
    return x.cast[dt]().cast[DType.float64]()


def stored(tt: Int, x: Float64) -> Float64:
    return rnd[DType.float32](x) if tt == 0 else (rnd[DType.float16](x) if tt == 1 else rnd[DType.bfloat16](x))


def to_bytes[dt: DType](x: List[Float64]) -> List[UInt8]:
    var out = List[UInt8](length=len(x) * size_of[dt](), fill=0)
    var p = out.unsafe_ptr().unsafe_bitcast[Scalar[dt]]()
    for i in range(len(x)):
        p[unsafe_offset=i] = x[i].cast[dt]()
    return out^


def from_bytes[dt: DType](b: Span[UInt8, _], e: Int) -> Float64:
    return b.unsafe_ptr().unsafe_bitcast[Scalar[dt]]()[unsafe_offset=e].cast[DType.float64]()


def bell() -> Float64:
    return random_float64(-1.0, 1.0) + random_float64(-1.0, 1.0) + random_float64(-1.0, 1.0)


def write_f32(path: String, x: List[Float32]) raises:
    with open(path, "w") as f:
        f.write_bytes(Span[UInt8](unsafe_ptr=x.unsafe_ptr().unsafe_bitcast[UInt8](), length=len(x) * 4))


def write_f64(path: String, x: List[Float64]) raises:
    with open(path, "w") as f:
        f.write_bytes(Span(to_bytes[DType.float64](x)))


def read_f64(path: String) raises -> List[Float64]:
    var b = open(path, "r").read_bytes()
    var p = b.unsafe_ptr().unsafe_bitcast[Float64]()
    var x = List[Float64](length=len(b) // 8, fill=0.0)
    for i in range(len(x)):
        x[i] = p[unsafe_offset=i]
    return x^


def read_f32(path: String) raises -> List[Float32]:
    var b = open(path, "r").read_bytes()
    var p = b.unsafe_ptr().unsafe_bitcast[Float32]()
    var x = List[Float32](length=len(b) // 4, fill=0.0)
    for i in range(len(x)):
        x[i] = p[unsafe_offset=i]
    return x^


def gen(d: String, tt: Int, kase: String) raises:
    seed(11)
    var dy = kase == "ident"
    var w = Writer()
    w.add_str("general.architecture", "t")
    w.add_int("t.block_count", T_UINT32, L)
    var wall = List[Float64]()
    for k in range(L):
        for n in range(2):
            var c = cols(n)
            var wt = List[Float64](length=H * c, fill=0.0)
            for e in range(H * c):
                var x = Float64(((k * 7 + n * 5 + (e // c) * 3 + (e % c) * 11) % 17) - 8) / 8.0 if dy else bell()
                wt[e] = stored(tt, x)
            var raw = to_bytes[DType.float32](wt) if tt == 0 else (to_bytes[DType.float16](wt) if tt == 1 else to_bytes[DType.bfloat16](wt))
            w.add_tensor(tname(k, n), [c, H], tt, Span(raw))
            wall += wt^
    w.save(d + "/t.gguf")
    write_f64(d + "/weights.f64", wall)
    var ab = List[Float32]()
    for k in range(L):
        for n in range(2):
            ab.append(Float32(0.5 + 0.25 * Float64(k) - 0.125 * Float64(n)))
    for k in range(L):
        for i in range(H):
            ab.append(Float32(Float64((k + 1) * (i + 2) % 5 - 2) / 4.0 if dy else random_float64(-1.0, 1.0)))
    write_f32(d + "/v1.abl", ab)
    var good = List[Float32](length=NR * REC, fill=0.0)
    var bad = List[Float32](length=NR * REC, fill=0.0)
    for r in range(NR):
        for k in range(L):
            for q in range(9):
                var j = k * 9 + q  # q < 4: attn coordinate q, else ffn coordinate q - 4
                var cd = q if q < 4 else q - 4
                var live = cd < 2 if q < 4 else cd < 3
                if kase != "ident" and (kase != "sub" or live):
                    good[r * REC + j] = Float32(0.7 * bell())
                bad[r * REC + j] = Float32(bell() * (1.0 + Float64(cd % 3)))
    write_f32(d + "/good.bin", good)
    write_f32(d + "/bad.bin", bad)
    with open(d + "/meta.txt", "w") as f:
        f.write("2 3 4 5\n")


def blocks(path: String, mut vs: List[List[Float32]], mut us: List[List[Float32]]) raises:
    var b = open(path, "r").read_bytes()
    var wd = b.unsafe_ptr().unsafe_bitcast[UInt32]()
    var fl = b.unsafe_ptr().unsafe_bitcast[Float32]()
    if wd[unsafe_offset=0] != 0x324C4241 or Int(wd[unsafe_offset=1]) != L:
        raise Error("FAIL cmp: " + path + " is not an ABL2 file of " + String(L) + " layers")
    var at = 2
    for _ in range(2 * L):
        var out = Int(wd[unsafe_offset=at])
        var inn = Int(wd[unsafe_offset=at + 1])
        var v = List[Float32]()
        var u = List[Float32]()
        for i in range(out):
            v.append(fl[unsafe_offset=at + 2 + i])
        for j in range(inn):
            u.append(fl[unsafe_offset=at + 2 + out + j])
        vs.append(v^)
        us.append(u^)
        at += 2 + out + inn
    if at * 4 != len(b):
        raise Error("FAIL cmp: " + path + " has trailing or missing bytes")


def cmpu(d: String, tol: Float64) raises:
    var vs = List[List[Float32]]()
    var us = List[List[Float32]]()
    blocks(d + "/out.abl", vs, us)
    var want = read_f64(d + "/want_u.f64")
    var at = 0
    var worst = 0.0
    for b in range(2 * L):
        var mx = 0.0
        for j in range(len(us[b])):
            mx = max(mx, abs(want[at + j]))
        for j in range(len(us[b])):
            worst = max(worst, abs(Float64(us[b][j]) - want[at + j]) / (max(mx, 1e-30) * tol))
        at += len(us[b])
    if worst > 1.0:
        raise Error("FAIL cmpu: u off by " + String(worst * tol) + " of the block max (limit " + String(tol) + ")")
    print("PASS cmpu: worst", worst * tol, "of the block max, limit", tol)


def cmpb(d: String, tt: Int, want_file: String, kind: String) raises:
    var m = Gguf(d + "/t.gguf")
    var want = read_f64(d + "/" + want_file)
    var mant = 23 if tt == 0 else (10 if tt == 1 else 7)
    var minulp = 2.0 ** -149 if tt == 0 else (2.0 ** -24 if tt == 1 else 2.0 ** -133)
    var at = 0
    var worst = 0.0
    var changed = 0
    var wall = read_f64(d + "/weights.f64")
    for k in range(L):
        for n in range(2):
            var t = m.data(m.tensor(tname(k, n)))
            for e in range(H * cols(n)):
                var g = from_bytes[DType.float32](t, e) if tt == 0 else (from_bytes[DType.float16](t, e) if tt == 1 else from_bytes[DType.bfloat16](t, e))
                var err = abs(g - want[at])
                if kind == "ulp":
                    var x = abs(want[at])
                    var ulp = max(2.0 ** (floor(log2(x)) - Float64(mant)), minulp) if x > 0.0 else minulp
                    err /= ulp
                    worst = max(worst, err)
                else:
                    worst = max(worst, err)
                if g != wall[at]:
                    changed += 1
                at += 1
    var lim = 0.5001 if kind == "ulp" else 1e-9
    if worst > lim or changed == 0:
        raise Error("FAIL cmpb " + want_file + " type " + String(tt) + ": worst " + String(worst) + " " + kind + " (limit " + String(lim) + "), " + String(changed) + " changed")
    print("PASS cmpb", want_file, "type", tt, ":", at, "values,", changed, "changed, worst", worst, kind)


def sub(d: String) raises:
    var vs = List[List[Float32]]()
    var us = List[List[Float32]]()
    blocks(d + "/out.abl", vs, us)
    var ab = read_f32(d + "/v1.abl")
    var wall = read_f64(d + "/weights.f64")
    var good = read_f32(d + "/good.bin")
    var e2 = 0.0
    var e1 = 0.0
    var wat = 0
    for k in range(L):
        for n in range(2):
            var c = cols(n)
            var lm = Float64(ab[2 * k + n])
            var w = List[Float64](length=c, fill=0.0)
            for i in range(H):
                for j in range(c):
                    w[j] += Float64(ab[2 * L + k * H + i]) * wall[wat + i * c + j]
            wat += H * c
            var b = 2 * k + n
            for r in range(NR):
                var ux = 0.0
                var wx = 0.0
                for j in range(c):
                    var x = Float64(good[r * REC + k * 9 + (0 if n == 0 else 4) + j])
                    ux += Float64(us[b][j]) * x
                    wx += w[j] * x
                for i in range(H):
                    e2 += (Float64(vs[b][i]) * ux) ** 2
                    e1 += (lm * Float64(vs[b][i]) * wx) ** 2
    var ratio = sqrt(e2 / e1)
    if ratio > 0.01:
        raise Error("FAIL sub: healthy-input response is " + String(ratio) + " of the v1 edit (limit 0.01)")
    print("PASS sub: |dW x| on healthy inputs", ratio, "of the v1 edit (limit 0.01)")


def mutate(d: String) raises:
    var b = open(d + "/out.abl", "r").read_bytes()
    var wd = b.unsafe_ptr().unsafe_bitcast[UInt32]()
    var fl = b.unsafe_ptr().unsafe_bitcast[Float32]()
    var at = 2
    for _ in range(2 * L):
        var out = Int(wd[unsafe_offset=at])
        var inn = Int(wd[unsafe_offset=at + 1])
        var base = at + 2 + out
        for j in range(inn // 2):
            var t = fl[unsafe_offset=base + j]
            fl[unsafe_offset=base + j] = fl[unsafe_offset=base + inn - 1 - j]
            fl[unsafe_offset=base + inn - 1 - j] = t
        at += 2 + out + inn
    with open(d + "/mut.abl", "w") as f:
        f.write_bytes(Span(b))


def main() raises:
    var a = argv()
    var cmd = String(a[1])
    if cmd == "gen":
        gen(String(a[2]), Int(a[3]), String(a[4]))
    elif cmd == "cmpu":
        cmpu(String(a[2]), Float64(a[3]))
    elif cmd == "cmpb":
        cmpb(String(a[2]), Int(a[3]), String(a[4]), String(a[5]))
    elif cmd == "sub":
        sub(String(a[2]))
    elif cmd == "rnd":
        seed(5)
        var x = List[Float32](length=Int(a[3]) * Int(a[4]), fill=0.0)
        for i in range(len(x)):
            x[i] = Float32(0.5 * bell())
        write_f32(String(a[2]), x)
    elif cmd == "rndv1":
        seed(6)
        var l = Int(a[3])
        var x = List[Float32](length=2 * l + l * Int(a[4]), fill=0.8)
        for i in range(2 * l, len(x)):
            x[i] = Float32(random_float64(-1.0, 1.0) / 32.0)
        write_f32(String(a[2]), x)
    elif cmd == "mutate":
        mutate(String(a[2]))
    else:
        raise Error("check_fit: unknown command " + cmd)
