"""numpy oracle for src/qfit.mojo (everything in float64).

  qfit-oracle.py gen DIR KIND        KIND random | ident: model.gguf (F32, 2 layers), XB.bin TB.bin XG.bin, fires.tsv, rec.bin
  qfit-oracle.py fit DIR R A M BETA [ident]
        dW from the closed form, rank-R truncation, against the R files DIR/out.r1.abl ... written by qfit (rel 1e-6);
        ident: the full dW must also map every X_b record onto BETA T_b (rel 1e-4)
  qfit-oracle.py bake DIR R          DIR/baked.gguf against W0 + sum of the R f32 pairs, max error in ulps
  qfit-oracle.py tb DIR              DIR/TB2.bin against -(gain * output row of the banned token), bit exact
  qfit-oracle.py slice DIR REC OFF LEN   DIR/sl.bin against the columns [OFF, OFF + LEN) of DIR/rec.bin
Exit 0 only on PASS; every failure prints FAIL <check>: ... and exits 1.
"""
import struct
import sys

import numpy as np

L, V = 2, 16


def fail(what, msg):
    print(f"FAIL {what}: {msg}")
    sys.exit(1)


def write_gguf(path, tensors):
    """tensors: list of (name, float32 array); dims are the reversed numpy shape (row major, row = last dim index)."""
    def s(x):
        b = x.encode()
        return struct.pack("<Q", len(b)) + b
    kv = s("general.architecture") + struct.pack("<I", 8) + s("qwen3") + s("qwen3.block_count") + struct.pack("<II", 4, L)
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), 2) + kv
    info, off, blobs = b"", 0, []
    for name, a in tensors:
        a = np.ascontiguousarray(a, dtype=np.float32)
        info += s(name) + struct.pack("<I", a.ndim) + b"".join(struct.pack("<Q", d) for d in a.shape[::-1])
        info += struct.pack("<IQ", 0, off)
        blobs.append(a.tobytes())
        off += (len(blobs[-1]) + 31) // 32 * 32
    pre = head + info
    pad = (-len(pre)) % 32
    with open(path, "wb") as f:
        f.write(pre + b"\0" * pad)
        for b in blobs:
            f.write(b + b"\0" * ((-len(b)) % 32))


def read_gguf(path):
    """Minimal reader of what write_gguf writes: {name: (float32 array, byte offset in file)}."""
    d = open(path, "rb").read()
    nt, nkv = struct.unpack_from("<QQ", d, 8)
    p = 24
    def rs(p):
        n = struct.unpack_from("<Q", d, p)[0]
        return d[p + 8:p + 8 + n].decode(), p + 8 + n
    for _ in range(nkv):
        _, p = rs(p)
        t = struct.unpack_from("<I", d, p)[0]; p += 4
        if t == 8:
            _, p = rs(p)
        else:
            p += 4
    out = []
    for _ in range(nt):
        name, p = rs(p)
        nd = struct.unpack_from("<I", d, p)[0]; p += 4
        dims = struct.unpack_from("<" + "Q" * nd, d, p); p += 8 * nd
        _, off = struct.unpack_from("<IQ", d, p); p += 12
        out.append((name, dims[::-1], off))
    base = (p + 31) // 32 * 32
    res = {}
    for name, shp, off in out:
        n = int(np.prod(shp))
        res[name] = (np.frombuffer(d, dtype=np.float32, count=n, offset=base + off).reshape(shp), base + off)
    return res


def readv2(path):
    d = open(path, "rb").read()
    if d[:4] != b"ABL2":
        fail("abl", path + " has no ABL2 magic")
    nl = struct.unpack_from("<I", d, 4)[0]
    p, comps = 8, []
    for _ in range(2 * nl):
        o, i = struct.unpack_from("<II", d, p); p += 8
        v = np.frombuffer(d, dtype=np.float32, count=o, offset=p).astype(np.float64); p += 4 * o
        u = np.frombuffer(d, dtype=np.float32, count=i, offset=p).astype(np.float64); p += 4 * i
        comps.append((v, u))
    if p != len(d):
        fail("abl", path + " has trailing bytes")
    return comps


def f32(path, n):
    return np.fromfile(path, dtype=np.float32).reshape(-1, n).astype(np.float64)


def gen(dir_, kind):
    r = np.random.default_rng(7 if kind == "random" else 11)
    h, n, nb, ng = (6, 20, 7, 30) if kind == "random" else (6, 8, 8, 0)
    ts = []
    for k in range(L):
        ts.append((f"blk.{k}.attn_output.weight", r.standard_normal((h, h)) * 0.3))
        ts.append((f"blk.{k}.ffn_down.weight", r.standard_normal((h, n)) * 0.3))
    ts.append(("token_embd.weight", r.standard_normal((V, h))))
    ts.append(("output_norm.weight", r.uniform(0.5, 1.5, h)))
    write_gguf(f"{dir_}/model.gguf", ts)
    xb = r.standard_normal((nb, n)) + (2.0 * np.eye(nb, n) if kind == "ident" else 0.0)
    xb.astype(np.float32).tofile(f"{dir_}/XB.bin")
    (r.standard_normal((nb, h)) * 2.0).astype(np.float32).tofile(f"{dir_}/TB.bin")
    (r.standard_normal((ng, n)) * 0.7).astype(np.float32).tofile(f"{dir_}/XG.bin")
    with open(f"{dir_}/fires.tsv", "w") as f:
        for i, t in enumerate([3, 15, 0, 7]):
            f.write(f"{i + 1}\t{10 + i}\t{t}\n")
    r.standard_normal((9, 40)).astype(np.float32).tofile(f"{dir_}/rec.bin")


def closed(dir_, a, m, beta):
    mod = read_gguf(f"{dir_}/model.gguf")
    h, n = mod[f"blk.{L - 1}.ffn_down.weight"][0].shape
    xb, tb, xg = f32(f"{dir_}/XB.bin", n).T, f32(f"{dir_}/TB.bin", h).T, f32(f"{dir_}/XG.bin", n).T
    nb, ng = xb.shape[1], xg.shape[1]
    g = (10.0 ** a) * (xg @ xg.T / ng if ng else 0.0) + xb @ xb.T / nb
    g = g + 10.0 ** m * np.trace(g) / n * np.eye(n)
    dw = beta / nb * np.linalg.solve(g, (tb @ xb.T).T).T
    return dw, xb, tb, mod


def pairs(dir_, r, mod):
    h, n = mod[f"blk.{L - 1}.ffn_down.weight"][0].shape
    out = []
    for p in range(1, r + 1):
        c = readv2(f"{dir_}/out.r{p}.abl")
        for j, (v, u) in enumerate(c):
            if j != 2 * (L - 1) + 1 and (np.any(v) or np.any(u)):
                fail("abl", f"pair {p}: component {j} is not zero")
        out.append(c[2 * (L - 1) + 1])
    return out


def fit(dir_, r, a, m, beta, ident):
    dw, xb, tb, mod = closed(dir_, a, m, beta)
    u_, s_, vt = np.linalg.svd(dw)
    want = (u_[:, :r] * s_[:r]) @ vt[:r]
    ps = pairs(dir_, r, mod)
    got = sum(np.outer(v, u) for v, u in ps)
    rel = np.linalg.norm(got - want) / np.linalg.norm(want)
    if rel > 1e-6:
        fail("fit", f"rank-{r} dW differs from numpy by {rel:.3e} (bar 1e-6)")
    for i, (v, u) in enumerate(ps):
        if abs(np.linalg.norm(v) - s_[i]) > 1e-6 * s_[0] or abs(np.linalg.norm(u) - 1.0) > 1e-6:
            fail("fit", f"pair {i + 1}: |v| {np.linalg.norm(v):.6g} |u| {np.linalg.norm(u):.6g}, sigma {s_[i]:.6g}")
    msg = f"rank-{r} rel {rel:.2e} sigma {np.round(s_[:r], 4).tolist()}"
    if ident:
        e = np.linalg.norm(got @ xb - beta * tb) / np.linalg.norm(beta * tb)
        if e > 1e-4:
            fail("identity", f"|dW X_b - BETA T_b| / |BETA T_b| = {e:.3e} (bar 1e-4)")
        msg += f", identity {e:.2e}"
    print("ok fit:", msg)


def bake(dir_, r):
    mod = read_gguf(f"{dir_}/model.gguf")
    new = read_gguf(f"{dir_}/baked.gguf")
    name = f"blk.{L - 1}.ffn_down.weight"
    w0 = mod[name][0].astype(np.float64)
    ps = pairs(dir_, r, mod)
    dense = w0 + sum(np.outer(v, u) for v, u in ps)
    got = new[name][0].astype(np.float64)
    ulp = lambda x: np.spacing(np.abs(x).astype(np.float32)).astype(np.float64)
    # the bake stores every edit: replay it (Float64 add, one F32 rounding per pair) and bound the sum of the roundings
    w, bound = w0.copy(), np.zeros_like(w0)
    for v, u in ps:
        w = (w + np.outer(v, u)).astype(np.float32).astype(np.float64)
        bound += 0.5 * ulp(w)
    e_seq = float(np.max(np.abs(got - w) / ulp(w)))
    e_dense = float(np.max(np.abs(got - dense) / bound))
    if e_seq > 0.5:
        fail("bake", f"baked file differs from the replayed stacked edits by {e_seq:.3f} ulp (bar 0.5)")
    if e_dense > 1.0 + 1e-9:
        fail("bake", f"baked file differs from the dense sum by {e_dense:.3f} x the summed half-ulp bound (bar 1)")
    for k, (a, _) in mod.items():
        if k != name and not np.array_equal(a, new[k][0]):
            fail("bake", f"{k} changed")
    print(f"ok bake: {r} sequential edits, vs replay {e_seq:.3f} ulp (bar 0.5), vs dense {e_dense:.3f} of the summed half-ulp bound (bar 1)")


def tb(dir_):
    mod = read_gguf(f"{dir_}/model.gguf")
    g, e = mod["output_norm.weight"][0].astype(np.float64), mod["token_embd.weight"][0].astype(np.float64)
    toks = [int(x.split("\t")[2]) for x in open(f"{dir_}/fires.tsv").read().splitlines()]
    want = np.stack([-(g * e[t]) for t in toks]).astype(np.float32)
    got = np.fromfile(f"{dir_}/TB2.bin", dtype=np.float32).reshape(want.shape)
    if not np.array_equal(got, want):
        fail("tb", f"max abs diff {np.max(np.abs(got - want)):.3e}")
    print("ok tb:", len(toks), "rows bit exact")


def slc(dir_, rec, off, ln):
    a = np.fromfile(f"{dir_}/rec.bin", dtype=np.float32).reshape(-1, rec)[:, off:off + ln]
    b = np.fromfile(f"{dir_}/sl.bin", dtype=np.float32).reshape(-1, ln)
    if a.shape != b.shape or not np.array_equal(a, b):
        fail("slice", f"shapes {a.shape} {b.shape} or values differ")
    print("ok slice:", a.shape[0], "records")


def main():
    c, a = sys.argv[1], sys.argv[2:]
    if c == "gen":
        gen(a[0], a[1])
    elif c == "fit":
        fit(a[0], int(a[1]), float(a[2]), float(a[3]), float(a[4]), len(a) > 5 and a[5] == "ident")
    elif c == "bake":
        bake(a[0], int(a[1]))
    elif c == "tb":
        tb(a[0])
    elif c == "slice":
        slc(a[0], int(a[1]), int(a[2]), int(a[3]))
    else:
        fail("args", c)


main()
