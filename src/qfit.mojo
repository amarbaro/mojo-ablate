"""Item Q, reflex compiler: fits the closed form  dW = BETA b T_b X_b^T (a X_g X_g^T + b X_b X_b^T + m I)^-1  for the last
layer's ffn_down (b = 1, Gram matrices averaged: X_g X_g^T / ng, X_b X_b^T / nb), then writes the top R singular pairs of dW as
R version-2 edits. Everything in Float64, one Cholesky.

Usage:
  qfit XB.bin TB.bin XG.bin MODEL.gguf OUT.abl R A M BETA
  qfit XB.bin TB.bin XG.bin MODEL.gguf OUT.abl R BETA      A = 3 (healthy Gram weighted 1000x), M = -4: the setting that
                                                           kept healthy replies on fresh rows (docs/reports/2026-11-28-q3-fresh.md)
  qfit tb MODEL.gguf FIRES.tsv TB.bin      T_b per fire row (FIRES.tsv: id, keep, banned token, tab separated), unit BETA
  qfit slice IN.bin REC OFF LEN OUT.bin    keep floats [OFF, OFF + LEN) of every REC-float record
XB, XG: f32 records of the ffn_down input (IN floats), TB: f32 records of the change of its output (H floats), one per
XB record. XG may be empty (the identity case). A = log10 a, M = log10 (m / (trace(Gram) / IN)), R <= 8, BETA scales T_b.
dW is H x IN with the row = output index. Pair p (1 based) is written to OUT.rP.abl (OUT.abl -> OUT.r1.abl ...): one v2 file
per pair, bake applies them in sequence (v = left vector times its singular value, u = right vector, every other
layer and component zero). A pair with a singular value under 1e-10 of the first is written as zeros.
T_b (tb): minus the banned token's row of the output matrix (output.weight, else the tied token_embd.weight) times the
output_norm gain, element wise: the direction in which the final residual lowers that logit (the rms factor is dropped).
Gate hook: env QFIT_MUTANT=transpose swaps the two triangular solves (tests/check_qfit.sh must see it fail).
"""
from max.algorithm import parallelize
from std.collections import List
from std.math import sqrt
from std.os import getenv
from std.sys import argv
from std.time import perf_counter_ns
from gguf import Gguf
from fit import accrow, chol, dotp, fp, NW, BLK, FP, XP


def gram(path: String, n: Int, mut c: List[Float64]) raises -> Int:
    """c (lower triangle, row major) += sum over the f32 records of x x^T."""
    var cnt = 0
    var cp = fp(c)
    with open(path, "r") as f:
        while True:
            var blk = f.read_bytes(BLK * n * 4)
            if len(blk) == 0:
                break
            if len(blk) % (n * 4) != 0:
                raise Error("qfit: " + path + " is not a whole number of " + String(n) + "-float records")
            var nr = len(blk) // (n * 4)
            var xp = XP(unsafe_from_address=Int(blk.unsafe_ptr()))

            def pair(t: Int) {imm cp, imm xp, imm n, imm nr}:
                accrow(cp, xp, n, 0, nr, n, t)
                if n - 1 - t != t:
                    accrow(cp, xp, n, 0, nr, n, n - 1 - t)

            parallelize(pair, (n + 1) // 2, NW)
            cnt += nr
            _ = len(blk)
    return cnt


def solve_p(l: FP, n: Int, b: FP, swap: Bool):
    """b := (L L^T)^-1 b. swap: the planted defect, back substitution first."""
    if swap:
        for i in range(n - 1, -1, -1):
            b[i] /= l[unsafe_offset=i * n + i]
            for j in range(i):
                b[j] -= l[unsafe_offset=i * n + j] * b[i]
        for i in range(n):
            b[i] = (b[i] - dotp(l + i * n, b, i)) / l[unsafe_offset=i * n + i]
        return
    for i in range(n):
        b[i] = (b[i] - dotp(l + i * n, b, i)) / l[unsafe_offset=i * n + i]
    for i in range(n - 1, -1, -1):
        b[i] /= l[unsafe_offset=i * n + i]
        for j in range(i):
            b[j] -= l[unsafe_offset=i * n + j] * b[i]


def jacobi(mut a: List[Float64], k: Int, mut v: List[Float64]):
    """Cyclic Jacobi on the symmetric k x k a (destroyed): eigenvalues on its diagonal, eigenvectors in the columns of v."""
    for i in range(k * k):
        v[i] = 0.0
    for i in range(k):
        v[i * k + i] = 1.0
    for _ in range(60):
        var off = 0.0
        var dn = 0.0
        for p in range(k):
            dn += a[p * k + p] * a[p * k + p]
            for q in range(p + 1, k):
                off += a[p * k + q] * a[p * k + q]
        if off <= 1e-32 * dn:
            break
        for p in range(k - 1):
            for q in range(p + 1, k):
                var apq = a[p * k + q]
                if apq == 0.0:
                    continue
                var th = (a[q * k + q] - a[p * k + p]) / (2.0 * apq)
                var t = (1.0 if th >= 0.0 else -1.0) / (abs(th) + sqrt(th * th + 1.0))
                var c = 1.0 / sqrt(t * t + 1.0)
                var s = t * c
                for r in range(k):
                    var x = a[r * k + p]
                    var y = a[r * k + q]
                    a[r * k + p] = c * x - s * y
                    a[r * k + q] = s * x + c * y
                for r in range(k):
                    var x = a[p * k + r]
                    var y = a[q * k + r]
                    a[p * k + r] = c * x - s * y
                    a[q * k + r] = s * x + c * y
                for r in range(k):
                    var x = v[r * k + p]
                    var y = v[r * k + q]
                    v[r * k + p] = c * x - s * y
                    v[r * k + q] = s * x + c * y


def orth(mut q: List[Float64], k: Int, n: Int):
    """Modified Gram-Schmidt (twice) of the k vectors of length n in q; a vector that vanishes becomes zero."""
    var qp = fp(q)
    for c in range(k):
        var n0 = sqrt(dotp(qp + c * n, qp + c * n, n))
        for _ in range(2):
            for d in range(c):
                var s = dotp(qp + c * n, qp + d * n, n)
                for i in range(n):
                    qp[unsafe_offset=c * n + i] -= s * qp[unsafe_offset=d * n + i]
        var nn = sqrt(dotp(qp + c * n, qp + c * n, n))
        var keep = nn > 1e-12 * n0 and nn > 1e-300
        for i in range(n):
            qp[unsafe_offset=c * n + i] = qp[unsafe_offset=c * n + i] / nn if keep else 0.0


def f64row[dt: DType](d: Span[UInt8, _], row: Int, cols: Int) -> List[Float64]:
    var p = d.unsafe_ptr().unsafe_bitcast[Scalar[dt]]()
    var w = List[Float64](length=cols, fill=0.0)
    for j in range(cols):
        w[j] = p[unsafe_offset=row * cols + j].cast[DType.float64]()
    return w^


def tensor_row(m: Gguf, name: String, row: Int) raises -> List[Float64]:
    var t = m.tensor(name)
    if t < 0:
        raise Error("qfit: no tensor: " + name)
    var cols = m.tensors[t].dims[0]
    if row < 0 or row >= (m.tensors[t].dims[1] if len(m.tensors[t].dims) > 1 else 1):
        raise Error("qfit: row " + String(row) + " outside " + name)
    var tt = m.tensors[t].ttype
    var d = m.data(t)
    if tt == 0:
        return f64row[DType.float32](d, row, cols)
    if tt == 1:
        return f64row[DType.float16](d, row, cols)
    if tt == 30:
        return f64row[DType.bfloat16](d, row, cols)
    raise Error("qfit: " + name + " has ggml type " + String(tt) + "; only F32, F16 and BF16")


def do_tb(a: List[String]) raises:
    var m = Gguf(a[2])
    var te = "output.weight" if m.tensor("output.weight") >= 0 else "token_embd.weight"
    var g = tensor_row(m, "output_norm.weight", 0)
    var h = len(g)
    var out = List[Float32]()
    var rows = 0
    for ln in open(a[3], "r").read().split("\n"):
        if ln.byte_length() == 0:
            continue
        var f = ln.split("\t")
        if len(f) < 3:
            raise Error("qfit: FIRES.tsv line without 3 fields: " + String(ln))
        var e = tensor_row(m, te, Int(String(f[2])))
        if len(e) != h:
            raise Error("qfit: " + te + " row length " + String(len(e)) + " differs from output_norm " + String(h))
        for j in range(h):
            out.append(Float32(-g[j] * e[j]))
        rows += 1
    with open(a[4], "w") as f:
        f.write_bytes(Span[UInt8](unsafe_ptr=out.unsafe_ptr().unsafe_bitcast[UInt8](), length=len(out) * 4))
    print("PASS qfit tb", rows, "rows of", h, "from", te)


def do_slice(a: List[String]) raises:
    var rec = Int(a[3])
    var off = Int(a[4])
    var ln = Int(a[5])
    if off < 0 or ln <= 0 or off + ln > rec:
        raise Error("qfit slice: [OFF, OFF + LEN) must lie inside REC")
    var cnt = 0
    with open(a[2], "r") as fi:
        with open(a[6], "w") as fo:
            while True:
                var blk = fi.read_bytes(256 * rec * 4)
                if len(blk) == 0:
                    break
                if len(blk) % (rec * 4) != 0:
                    raise Error("qfit slice: " + a[2] + " is not a whole number of " + String(rec) + "-float records")
                var nr = len(blk) // (rec * 4)
                var o = List[UInt8](length=nr * ln * 4, fill=0)
                for r in range(nr):
                    for b in range(ln * 4):
                        o[r * ln * 4 + b] = blk[r * rec * 4 + off * 4 + b]
                fo.write_bytes(Span(o))
                cnt += nr
    print("PASS qfit slice", cnt, "records of", ln)


def main() raises:
    var av = argv()
    var a = List[String]()
    for i in range(len(av)):
        a.append(String(av[i]))
    if len(a) > 1 and a[1] == "tb":
        if len(a) != 5:
            raise Error("FAIL args: qfit tb MODEL.gguf FIRES.tsv TB.bin")
        do_tb(a)
        return
    if len(a) > 1 and a[1] == "slice":
        if len(a) != 7:
            raise Error("FAIL args: qfit slice IN.bin REC OFF LEN OUT.bin")
        do_slice(a)
        return
    if len(a) == 8:  # R BETA: the defaults A 3, M -4
        var b = a[7]
        a[7] = "3"
        a.append("-4")
        a.append(b)
    if len(a) != 10:
        raise Error("FAIL args: qfit XB.bin TB.bin XG.bin MODEL.gguf OUT.abl R [A M] BETA")
    var t0 = perf_counter_ns()
    var swap = getenv("QFIT_MUTANT", "") == "transpose"
    var m = Gguf(a[4])
    var kb = m.find(m.str(m.find("general.architecture")) + ".block_count")
    if kb < 0:
        raise Error("qfit: no block_count")
    var l = m.int(kb)
    var name = "blk." + String(l - 1) + ".ffn_down.weight"
    var tf = m.tensor(name)
    if tf < 0:
        raise Error("qfit: no tensor: " + name)
    var n = m.tensors[tf].dims[0]
    var h = m.tensors[tf].dims[1]
    var r = Int(a[6])
    var logab = Float64(a[7])
    var logm = Float64(a[8])
    var beta = Float64(a[9])
    if r < 1 or r > 8:
        raise Error("qfit: R must be 1..8")
    var xb = open(a[1], "r").read_bytes()
    var tb = open(a[2], "r").read_bytes()
    if len(xb) == 0 or len(xb) % (n * 4) != 0:
        raise Error("qfit: " + a[1] + " is not a whole number of " + String(n) + "-float records")
    var nb = len(xb) // (n * 4)
    if len(tb) != nb * h * 4:
        raise Error("qfit: " + a[2] + " has " + String(len(tb)) + " bytes, want " + String(nb) + " records of " + String(h))
    var xbp = XP(unsafe_from_address=Int(xb.unsafe_ptr()))
    var tbp = XP(unsafe_from_address=Int(tb.unsafe_ptr()))
    var cg = List[Float64](length=n * n, fill=0.0)
    var cb = List[Float64](length=n * n, fill=0.0)
    var ng = gram(a[3], n, cg)
    var nb2 = gram(a[1], n, cb)
    if nb2 != nb:
        raise Error("qfit: XB changed while reading")
    var t1 = perf_counter_ns()
    var sg = 1.0 / Float64(ng) if ng > 0 else 0.0
    var sb = 1.0 / Float64(nb)
    var aa = 10.0 ** logab
    var cgp = fp(cg)
    var cbp = fp(cb)
    var am = List[Float64](length=n * n, fill=0.0)
    var ap = fp(am)
    var tr = 0.0
    for i in range(n):
        for j in range(i + 1):
            var e = aa * cgp[unsafe_offset=i * n + j] * sg + cbp[unsafe_offset=i * n + j] * sb
            ap[unsafe_offset=i * n + j] = e
            ap[unsafe_offset=j * n + i] = e
        tr += ap[unsafe_offset=i * n + i]
    var mm = 10.0 ** logm * tr / Float64(n)
    for i in range(n):
        ap[unsafe_offset=i * n + i] += mm
    # dW rows start as BETA sb (T_b X_b^T) rows, then each is multiplied by G^-1 from the right (G symmetric)
    var dw = List[Float64](length=h * n, fill=0.0)
    var dwp = fp(dw)
    var sc = beta * sb
    for s in range(nb):
        for i in range(h):
            var t = Float64(tbp[unsafe_offset=s * h + i]) * sc
            if t == 0.0:
                continue
            for j in range(n):
                dwp[unsafe_offset=i * n + j] += t * Float64(xbp[unsafe_offset=s * n + j])
    var rhs = dw.copy()
    var lc = am.copy()
    var lcp = fp(lc)
    chol(lcp, n)

    def rows(w: Int) {imm dwp, imm lcp, imm n, imm h, imm swap}:
        var i = w
        while i < h:
            solve_p(lcp, n, dwp + i * n, swap)
            i += NW

    parallelize(rows, NW, NW)
    var rn = 0.0
    var rr = 0.0
    var rhp = fp(rhs)
    for i in range(min(h, 4)):
        for j in range(n):
            var e = dotp(ap + j * n, dwp + i * n, n) - rhp[unsafe_offset=i * n + j]
            rr += e * e
            rn += rhp[unsafe_offset=i * n + j] * rhp[unsafe_offset=i * n + j]
    var resid = sqrt(rr / rn) if rn > 0.0 else sqrt(rr)
    var t2 = perf_counter_ns()
    var fro = 0.0
    for i in range(h * n):
        fro += dwp[unsafe_offset=i] * dwp[unsafe_offset=i]
    # top R singular pairs by subspace iteration on dW dW^T
    var k = min(r + 4, min(h, n))
    var q = List[Float64](length=k * h, fill=0.0)
    var z = List[Float64](length=k * n, fill=0.0)
    var y = List[Float64](length=k * h, fill=0.0)
    var seed = UInt64(88172645463325252)
    for i in range(k * h):
        seed = seed ^ (seed << 13)
        seed = seed ^ (seed >> 7)
        seed = seed ^ (seed << 17)
        q[i] = Float64(Int(seed >> 11)) / 9007199254740992.0 - 0.5
    orth(q, k, h)
    var qp = fp(q)
    var zp = fp(z)
    var yp = fp(y)
    var s2 = List[Float64](length=k * k, fill=0.0)
    var pv = List[Float64](length=k * k, fill=0.0)
    var sig = List[Float64](length=k, fill=0.0)
    var ord = List[Int]()
    var it = 0
    while True:

        def zc(c: Int) {imm dwp, imm qp, imm zp, imm n, imm h}:
            for j in range(n):
                zp[unsafe_offset=c * n + j] = 0.0
            for i in range(h):
                var qi = qp[unsafe_offset=c * h + i]
                for j in range(n):
                    zp[unsafe_offset=c * n + j] += qi * dwp[unsafe_offset=i * n + j]

        parallelize(zc, k, NW)
        for c in range(k):
            for d in range(k):
                s2[c * k + d] = dotp(zp + c * n, zp + d * n, n)
        jacobi(s2, k, pv)
        var old = sig.copy()
        ord = List[Int]()
        for c in range(k):
            ord.append(c)
        for i in range(k):
            for j in range(i + 1, k):
                if s2[ord[j] * k + ord[j]] > s2[ord[i] * k + ord[i]]:
                    var x = ord[i]
                    ord[i] = ord[j]
                    ord[j] = x
        var worst = 0.0
        for c in range(k):
            var e = s2[ord[c] * k + ord[c]]
            sig[c] = sqrt(e) if e > 0.0 else 0.0
            if c < r:
                worst = max(worst, abs(sig[c] - old[c]) / max(sig[c], 1e-300))
        it += 1
        if (it > 1 and worst < 1e-13) or it >= 500 or k == h:
            break

        def yc(c: Int) {imm dwp, imm zp, imm yp, imm n, imm h}:
            for i in range(h):
                yp[unsafe_offset=c * h + i] = dotp(dwp + i * n, zp + c * n, n)

        parallelize(yc, k, NW)
        q = y.copy()
        qp = fp(q)
        orth(q, k, h)
    var kept = 0.0
    var stem = String(a[5][byte=: a[5].byte_length() - 4]) if a[5].endswith(".abl") else a[5]
    var files = String("")
    for p in range(r):
        var c = ord[p]
        var sp = sig[p]
        var v = List[Float32](length=h, fill=0.0)
        var u = List[Float32](length=n, fill=0.0)
        if sp > 1e-10 * sig[0] and sp > 0.0:
            kept += sp * sp
            for i in range(h):
                var s = 0.0
                for d in range(k):
                    s += qp[unsafe_offset=d * h + i] * pv[d * k + c]
                v[i] = Float32(s * sp)
            for j in range(n):
                var s = 0.0
                for d in range(k):
                    s += zp[unsafe_offset=d * n + j] * pv[d * k + c]
                u[j] = Float32(s / sp)
        var words = List[UInt32]()
        words.append(0x324C4241)  # "ABL2"
        words.append(UInt32(l))
        for kk in range(l):
            for cc in range(2):
                var nmk = "blk." + String(kk) + (".attn_output.weight" if cc == 0 else ".ffn_down.weight")
                var t = m.tensor(nmk)
                var oo = m.tensors[t].dims[1] if t >= 0 else h
                var ii = m.tensors[t].dims[0] if t >= 0 else n
                var hit = kk == l - 1 and cc == 1
                words.append(UInt32(oo))
                words.append(UInt32(ii))
                var base = len(words)
                for _ in range(oo + ii):
                    words.append(0)
                if hit:
                    var pw = words.unsafe_ptr().unsafe_bitcast[Float32]()
                    for i in range(h):
                        pw[unsafe_offset=base + i] = v[i]
                    for j in range(n):
                        pw[unsafe_offset=base + h + j] = u[j]
        var fname = stem + ".r" + String(p + 1) + ".abl"
        with open(fname, "w") as f:
            f.write_bytes(Span[UInt8](unsafe_ptr=words.unsafe_ptr().unsafe_bitcast[UInt8](), length=len(words) * 4))
        files += "pair " + String(p + 1) + " sigma " + String(sp) + " " + fname + "\n"
    var t3 = perf_counter_ns()
    print(files, end="")
    print("PASS qfit", name, h, "x", n, "xb", nb, "xg", ng, "R", r, "resid", resid, "energy", kept / fro, "iters", it,
        "gram", Float64(t1 - t0) / 1e9, "s, solve", Float64(t2 - t1) / 1e9, "s, svd", Float64(t3 - t2) / 1e9, "s")
