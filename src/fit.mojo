"""Constrained rank-1 fit: for every attn_output and ffn_down matrix W (row = output index) and the unit direction v of
its layer, solves  (a Cg + b Cb + m I) u = -b lam Cb w  with w = W^T v, b = 1, a = 10^LOGAB, m = 10^LOGM trace(Cg) / in.
The edit is dW = v u^T; u = -lam w (the old edit) is the case Cg = 0, m = 0.

Usage: fit GOODIN.bin BADIN.bin V1.abl MODEL.gguf OUT.abl LOGAB_A LOGM_A LOGAB_F LOGM_F
GOODIN / BADIN: f32 records, one per position; per layer k the attn_output input (IA floats) then the ffn_down input
(IF floats). Streamed: Cg and Cb are accumulated in one pass (lower triangles, Float64) and never hold the rows.
V1.abl: what `params` wrote (f32 lam[2L], then f32 v[L * H]); lam per layer and component comes from it.
OUT.abl (version 2): "ABL2", u32 L, then per layer, per component (attn, ffn): u32 out, u32 in, f32 v[out], f32 u[in].
A component with lam 0 is written with u = 0.
"""
from max.algorithm import parallelize
from std.collections import List
from std.math import sqrt
from std.sys import argv
from std.time import perf_counter_ns
from gguf import Gguf

comptime FP = MutPointer[Float64, MutAnyOrigin]
comptime XP = MutPointer[Float32, MutAnyOrigin]
comptime NW = 8  # physical cores: more workers cost ~200 us per dispatch (mojocv core.mojo)
comptime BLK = 64  # records per streamed block


def fp(l: List[Float64]) -> FP:
    return FP(unsafe_from_address=Int(l.unsafe_ptr()))


def dotp(a: FP, b: FP, n: Int) -> Float64:
    var s = SIMD[DType.float64, 4](0.0)
    var j = 0
    while j + 4 <= n:
        s += a.unsafe_load[width=4](j) * b.unsafe_load[width=4](j)
        j += 4
    var t = s.reduce_add()
    while j < n:
        t += a[unsafe_offset=j] * b[unsafe_offset=j]
        j += 1
    return t


def accrow(cp: FP, xp: XP, n: Int, off: Int, nr: Int, rec: Int, i: Int):
    """C[i, 0..i] += x_i * x[0..i] for every record of the block."""
    for r in range(nr):
        var xr = r * rec + off
        var xi = Float64(xp[unsafe_offset=xr + i])
        if xi == 0.0:
            continue
        var ro = i * n
        var j = 0
        while j + 4 <= i + 1:
            var cv = cp.unsafe_load[width=4](ro + j)
            var xv = xp.unsafe_load[width=4](xr + j).cast[DType.float64]()
            cp.unsafe_store(ro + j, cv + xi * xv)
            j += 4
        while j <= i:
            cp[unsafe_offset=ro + j] += xi * Float64(xp[unsafe_offset=xr + j])
            j += 1


def accumulate(path: String, mut cs: List[List[Float64]], l: Int, ia: Int, iff: Int) raises -> Int:
    var rec = l * (ia + iff)
    var cnt = 0
    with open(path, "r") as f:
        while True:
            var blk = f.read_bytes(BLK * rec * 4)
            if len(blk) == 0:
                break
            if len(blk) % (rec * 4) != 0:
                raise Error("fit: " + path + " is not a whole number of " + String(rec) + "-float records")
            var nr = len(blk) // (rec * 4)
            var xp = XP(unsafe_from_address=Int(blk.unsafe_ptr()))
            for idx in range(2 * l):
                var k = idx // 2
                var n = ia if idx % 2 == 0 else iff
                var off = k * (ia + iff) + (0 if idx % 2 == 0 else ia)
                var cp = fp(cs[idx])
                def pair(t: Int) {imm cp, imm xp, imm n, imm off, imm nr, imm rec}:
                    accrow(cp, xp, n, off, nr, rec, t)
                    if n - 1 - t != t:
                        accrow(cp, xp, n, off, nr, rec, n - 1 - t)
                parallelize(pair, (n + 1) // 2, NW)
            cnt += nr
            _ = len(blk)
    return cnt


def chol(l: FP, n: Int) raises:
    """In-place lower Cholesky of the row-major lower triangle of l."""
    for j in range(n):
        var rj = l + j * n
        var s = l[unsafe_offset=j * n + j] - dotp(rj, rj, j)
        if s <= 0.0:
            raise Error("fit: matrix not positive definite at pivot " + String(j) + " (raise LOGM)")
        var d = sqrt(s)
        l[unsafe_offset=j * n + j] = d
        if n - 1 - j < 64:
            for i in range(j + 1, n):
                l[unsafe_offset=i * n + j] = (l[unsafe_offset=i * n + j] - dotp(l + i * n, rj, j)) / d
        else:
            def col(w: Int) {imm l, imm n, imm j, imm d, imm rj}:
                var i = j + 1 + w
                while i < n:
                    l[unsafe_offset=i * n + j] = (l[unsafe_offset=i * n + j] - dotp(l + i * n, rj, j)) / d
                    i += NW
            parallelize(col, NW, NW)


def solve(l: FP, n: Int, mut b: List[Float64]):
    """b := (L L^T)^-1 b."""
    for i in range(n):
        b[i] = (b[i] - dotp(l + i * n, fp(b), i)) / l[unsafe_offset=i * n + i]
    for i in range(n - 1, -1, -1):
        b[i] /= l[unsafe_offset=i * n + i]
        for j in range(i):
            b[j] -= l[unsafe_offset=i * n + j] * b[i]


def wtv[dt: DType](d: Span[UInt8, _], rows: Int, cols: Int, v: XP) -> List[Float64]:
    var p = d.unsafe_ptr().unsafe_bitcast[Scalar[dt]]()
    var w = List[Float64](length=cols, fill=0.0)
    for i in range(rows):
        var vi = Float64(v[unsafe_offset=i])
        for j in range(cols):
            w[j] += vi * p[unsafe_offset=i * cols + j].cast[DType.float64]()
    return w^


def rss_mb() -> Float64:
    try:
        for ln in open("/proc/self/status", "r").read().split("\n"):
            if ln.startswith("VmHWM:"):
                return Float64(Int(String(ln.split()[1]))) / 1024.0
    except:
        pass
    return -1.0


def main() raises:
    var a = argv()
    if len(a) != 10:
        raise Error("FAIL args: fit GOODIN BADIN V1.abl MODEL.gguf OUT.abl LOGAB_A LOGM_A LOGAB_F LOGM_F")
    var t0 = perf_counter_ns()
    var m = Gguf(String(a[4]))
    var kb = m.find(m.str(m.find("general.architecture")) + ".block_count")
    if kb < 0:
        raise Error("fit: no block_count")
    var l = m.int(kb)
    var ta = m.tensor("blk.0.attn_output.weight")
    var tf = m.tensor("blk.0.ffn_down.weight")
    if ta < 0 or tf < 0:
        raise Error("fit: blk.0 has no attn_output or ffn_down")
    var ia = m.tensors[ta].dims[0]
    var iff = m.tensors[tf].dims[0]
    var h = m.tensors[ta].dims[1]
    var logab: List[Float64] = [Float64(a[6]), Float64(a[8])]
    var logm: List[Float64] = [Float64(a[7]), Float64(a[9])]
    var vb = open(String(a[3]), "r").read_bytes()
    if len(vb) != (2 * l + l * h) * 4:
        raise Error("fit: V1.abl size does not fit " + String(l) + " layers of H " + String(h))
    var lam = XP(unsafe_from_address=Int(vb.unsafe_ptr()))
    var cg = List[List[Float64]]()
    var cb = List[List[Float64]]()
    for idx in range(2 * l):
        var n = ia if idx % 2 == 0 else iff
        cg.append(List[Float64](length=n * n, fill=0.0))
        cb.append(List[Float64](length=n * n, fill=0.0))
    var ng = accumulate(String(a[1]), cg, l, ia, iff)
    var nb = accumulate(String(a[2]), cb, l, ia, iff)
    if ng == 0 or nb == 0:
        raise Error("fit: empty GOODIN or BADIN")
    var t1 = perf_counter_ns()
    var words = List[UInt32]()
    words.append(0x324C4241)  # "ABL2"
    words.append(UInt32(l))
    var resid = String("")
    for k in range(l):
        var v = XP(unsafe_from_address=Int(lam.unsafe_offset(2 * l + k * h)))
        for c in range(2):
            var idx = 2 * k + c
            var n = ia if c == 0 else iff
            var lm = Float64(lam[unsafe_offset=idx])
            var name = "blk." + String(k) + (".attn_output.weight" if c == 0 else ".ffn_down.weight")
            var u = List[Float64](length=n, fill=0.0)
            var rs = 0.0
            if lm != 0.0:
                var t = m.tensor(name)
                if t < 0:
                    raise Error("fit: no tensor: " + name)
                if m.tensors[t].dims[0] != n or m.tensors[t].dims[1] != h:
                    raise Error("fit: " + name + " shape differs from blk.0")
                var tt = m.tensors[t].ttype
                var d = m.data(t)
                var w: List[Float64]
                if tt == 0:
                    w = wtv[DType.float32](d, h, n, v)
                elif tt == 1:
                    w = wtv[DType.float16](d, h, n, v)
                elif tt == 30:
                    w = wtv[DType.bfloat16](d, h, n, v)
                else:
                    raise Error("fit: " + name + " has ggml type " + String(tt) + "; only F32, F16 and BF16")
                var sg = 1.0 / Float64(ng)
                var sb = 1.0 / Float64(nb)
                var tr = 0.0
                for i in range(n):
                    tr += cg[idx][i * n + i] * sg
                var aa = 10.0 ** logab[c]
                var mm = 10.0 ** logm[c] * tr / Float64(n)
                var am = List[Float64](length=n * n, fill=0.0)
                var cgp = fp(cg[idx])
                var cbp = fp(cb[idx])
                var ap = fp(am)
                for i in range(n):
                    for j in range(i + 1):
                        var e = aa * cgp[unsafe_offset=i * n + j] * sg + cbp[unsafe_offset=i * n + j] * sb
                        if i == j:
                            e += mm
                        ap[unsafe_offset=i * n + j] = e
                        ap[unsafe_offset=j * n + i] = e
                var rhs = List[Float64](length=n, fill=0.0)
                var rn = 0.0
                for i in range(n):
                    var s = 0.0
                    for j in range(n):
                        var cij = cbp[unsafe_offset=i * n + j] if j <= i else cbp[unsafe_offset=j * n + i]
                        s += cij * w[j]
                    rhs[i] = -lm * s * sb
                    rn += rhs[i] * rhs[i]
                var lc = am.copy()
                chol(fp(lc), n)
                for i in range(n):
                    u[i] = rhs[i]
                solve(fp(lc), n, u)
                var up = fp(u)
                var rr = 0.0
                for i in range(n):
                    var e = dotp(ap + i * n, up, n) - rhs[i]
                    rr += e * e
                rs = sqrt(rr / rn) if rn > 0.0 else sqrt(rr)
            resid += "k " + String(k) + " c " + ("attn" if c == 0 else "ffn") + " lam " + String(lm) + " resid " + String(rs) + "\n"
            words.append(UInt32(h))
            words.append(UInt32(n))
            var base = len(words)
            for _ in range(h + n):
                words.append(0)
            var pw = words.unsafe_ptr().unsafe_bitcast[Float32]()
            for i in range(h):
                pw[unsafe_offset=base + i] = v[unsafe_offset=i]
            for j in range(n):
                pw[unsafe_offset=base + h + j] = Float32(u[j])
    with open(String(a[5]), "w") as f:
        f.write_bytes(Span[UInt8](unsafe_ptr=words.unsafe_ptr().unsafe_bitcast[UInt8](), length=len(words) * 4))
    var t2 = perf_counter_ns()
    print(resid, end="")
    print("PASS fit", l, "layers, good", ng, "bad", nb, "records, accumulate", Float64(t1 - t0) / 1e9, "s, solve", Float64(t2 - t1) / 1e9, "s, total", Float64(t2 - t0) / 1e9, "s, peak RSS", rss_mb(), "MB")
