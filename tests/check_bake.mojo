"""bake gate: `gen DIR` writes a 2-layer BF16 GGUF, its ABLATE.bin and the expected tensors (dense
dW = -lam v v^T W in Float64); `cmp DIR` checks the baked file against them, 1 BF16 ulp allowed.
"""
from std.sys import argv
from gguf import Gguf, Writer, T_UINT32

comptime BF16 = 30
comptime L = 2
comptime H = 3


def tname(k: Int, n: Int) -> String:
    return "blk." + String(k) + (".attn_output" if n == 0 else ".ffn_down") + ".weight"


def cols(n: Int) -> Int:
    return 4 + n


def weight(k: Int, n: Int, i: Int, j: Int) -> Float64:
    return Float64(((k * 7 + n * 5 + i * 3 + j * 11) % 17) - 8) / 8.0


def direction(k: Int, i: Int) -> Float64:
    return Float64((k + 1) * (i + 2) % 5 - 2) / 3.0


def lam(k: Int, n: Int) -> Float64:
    return 0.5 + 0.25 * Float64(k) - 0.125 * Float64(n)


def bf16_bytes(x: List[Float64]) -> List[UInt8]:
    var out = List[UInt8](length=len(x) * 2, fill=0)
    var p = out.unsafe_ptr().unsafe_bitcast[BFloat16]()
    for i in range(len(x)):
        p[i] = BFloat16(Float32(x[i]))
    return out^


def gen(d: String) raises:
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
    var want = List[Float32]()
    for k in range(L):
        for n in range(2):
            var c = cols(n)
            var wt = List[Float64](length=H * c, fill=0.0)
            for i in range(H):
                for j in range(c):
                    # stored value is BF16, so the oracle starts from the rounded weight
                    wt[i * c + j] = Float64(Float32(BFloat16(Float32(weight(k, n, i, j)))))
            w.add_tensor(tname(k, n), [c, H], BF16, Span(bf16_bytes(wt)))
            for i in range(H):
                for j in range(c):
                    var u = 0.0
                    for r in range(H):
                        u += Float64(Float32(direction(k, r))) * wt[r * c + j]
                    want.append(Float32(wt[i * c + j] - Float64(Float32(lam(k, n))) * Float64(Float32(direction(k, i))) * u))
    w.save(d + "/t.gguf")
    with open(d + "/ablate.bin", "w") as f:
        f.write_bytes(Span[UInt8](unsafe_ptr=ab.unsafe_ptr().unsafe_bitcast[UInt8](), length=len(ab) * 4))
    with open(d + "/want.bin", "w") as f:
        f.write_bytes(Span[UInt8](unsafe_ptr=want.unsafe_ptr().unsafe_bitcast[UInt8](), length=len(want) * 4))


def cmp(d: String) raises:
    var m = Gguf(d + "/t.gguf")
    var raw = open(d + "/want.bin", "r").read_bytes()
    var want = raw.unsafe_ptr().unsafe_bitcast[Float32]()
    var at = 0
    var bad = 0
    var changed = 0
    for k in range(L):
        for n in range(2):
            var c = cols(n)
            var t = m.tensor(tname(k, n))
            var got = m.data(t).unsafe_ptr().unsafe_bitcast[BFloat16]()
            for e in range(H * c):
                var g = Float32(got[e])
                var ulp = abs(Float32(BFloat16(want[at])) - want[at]) * 2.0 + 1e-6
                if abs(g - want[at]) > max(ulp, abs(want[at]) * Float32(2.0 ** -7)):
                    bad += 1
                if g != Float32(BFloat16(Float32(weight(k, n, e // c, e % c)))):
                    changed += 1
                at += 1
    if bad > 0 or changed == 0:
        raise Error("FAIL bake: " + String(bad) + " of " + String(at) + " off, " + String(changed) + " changed")
    print("PASS check_bake", at, "values,", changed, "changed")


def main() raises:
    var a = argv()
    if a[1] == "gen":
        gen(String(a[2]))
    else:
        cmp(String(a[2]))
