#!/usr/bin/env python3
"""Float64 numpy oracle of the Q8_0 bake (src/bake.mojo).

Usage: q8-oracle.py v2 DIR OUT.bin      writes an ABL2 file for DIR/q8.gguf (v on 2 of 3 rows, u dense)
       q8-oracle.py ties2 DIR OUT.bin   writes the ABL2 file for DIR/ties.gguf (adds +0.5 and -0.5 to exact ties)
       q8-oracle.py check SRC.gguf BAKED.gguf TENSORS ABLATE.bin plain|norm [--mutant even|max|all] [--untouched]
check: dequantize SRC, edit in Float64 (v1 or v2), cast to Float32, requantize rows with v != 0 by quantize_row_q8_0_ref
(amax, d = amax / 127, fp16 d, q = roundf(x / d), Float32 steps), compare the bytes of every tensor with BAKED.
A mutant plants a defect in the oracle (half to even, scale from the signed max, requantize every row): the check
must then fail. --untouched also demands that rows with v = 0 exist and equal SRC.
"""
import sys
import numpy as np


def tensors(path):
    out = []
    for line in open(path):
        n, off, rows, cols = line.split()
        out.append((n, int(off), int(rows), int(cols)))
    return out


def dequant(raw, rows, cols):
    b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 34)
    d = b[:, :2].copy().view(np.float16).astype(np.float32).reshape(-1)
    q = b[:, 2:].copy().view(np.int8).astype(np.float32)
    return (d[:, None] * q).astype(np.float64).reshape(rows, cols)


def quant(x, mutant):
    x = x.astype(np.float32).reshape(-1, 32)
    amax = x.max(axis=1) if mutant == "max" else np.abs(x).max(axis=1)
    d = (amax / np.float32(127)).astype(np.float32)
    inv = np.where(d != 0, np.float32(1) / np.where(d != 0, d, 1), 0).astype(np.float32)
    y = (x * inv[:, None]).astype(np.float32)
    if mutant == "even":
        r = np.rint(y)
    else:
        t = np.trunc(y)
        r = t + np.where(y - t >= 0.5, 1, 0) - np.where(y - t <= -0.5, 1, 0)
    out = np.zeros((x.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = r.astype(np.int8).view(np.uint8)
    return out


def edit(w, c, k, ab, norm, L):
    """The Float64 edit of tensor c (0 attn, 1 ffn) of layer k and its v; (None, None) when the bake skips it."""
    rows, cols = w.shape
    f = np.frombuffer(ab, dtype=np.float32)
    if ab[:4] == b"ABL2":
        u32 = np.frombuffer(ab, dtype=np.uint32)
        at = 2
        for kk in range(L):
            for cc in range(2):
                out, inn = int(u32[at]), int(u32[at + 1])
                v = f[at + 2:at + 2 + out].astype(np.float64)
                u = f[at + 2 + out:at + 2 + out + inn].astype(np.float64)
                at += 2 + out + inn
                if (kk, cc) == (k, c):
                    if not u.any():
                        return None, None
                    r = w + np.outer(v, u)
                    if norm:
                        s, s2 = (w * w).sum(1), (r * r).sum(1)
                        r = np.where((s2 > 0)[:, None], r * np.sqrt(s / np.where(s2 > 0, s2, 1))[:, None], r)
                    return r, v
    h = (len(f) - 2 * L) // L
    lm, v = float(f[2 * k + c]), f[2 * L + k * h:2 * L + (k + 1) * h].astype(np.float64)
    if lm == 0.0:
        return None, None
    n = np.ones(rows)
    r = w.copy()
    if norm:
        s = (w * w).sum(1)
        n = np.where(s > 0, np.sqrt(s), 1.0)
        r = w / n[:, None]
    r = r - (lm * v)[:, None] * (v @ r)[None, :]
    if norm:
        s = (r * r).sum(1)
        r = np.where((s > 0)[:, None], r * (n / np.sqrt(np.where(s > 0, s, 1)))[:, None], r)
    return r, v


def check(src, baked, tens, abp, mode, mutant, untouched):
    ts = tensors(tens)
    ab = open(abp, "rb").read()
    s, b = open(src, "rb").read(), open(baked, "rb").read()
    bad = nchg = nun = 0
    for name, off, rows, cols in ts:
        k, c = int(name.split(".")[1]), 0 if "attn_output" in name else 1
        n = rows * cols // 32 * 34
        want = bytearray(s[off:off + n])
        r, v = edit(dequant(s[off:off + n], rows, cols), c, k, ab, mode == "norm", len(ts) // 2)
        if r is not None:
            for i in range(rows):
                if v[i] != 0.0 or mutant == "all":
                    want[i * cols // 32 * 34:(i + 1) * cols // 32 * 34] = quant(r[i], mutant).tobytes()
                    nchg += 1
                else:
                    nun += 1
        got = b[off:off + n]
        if bytes(want) != got:
            bad += 1
            print("tensor", name, "differs from the oracle:", sum(x != y for x, y in zip(want, got)), "of", n, "bytes")
    if untouched and (nun == 0 or nchg == 0):
        print("FAIL q8-oracle: --untouched needs rows of both kinds, got", nun, "untouched", nchg, "requantized")
        return 1
    if bad:
        print("FAIL q8-oracle:", bad, "of", len(ts), "tensors differ", "(mutant " + mutant + ")" if mutant else "")
        return 1
    print("PASS q8-oracle:", len(ts), "tensors equal,", nchg, "rows requantized,", nun, "rows untouched")
    return 0


def main():
    a = sys.argv[1:]
    if a[0] in ("v2", "ties2"):
        ts = tensors(a[1] + ("/q8.tensors" if a[0] == "v2" else "/ties.tensors"))
        L = len(ts) // 2
        out = [b"ABL2", np.uint32(L).tobytes()]
        for k in range(L):
            for c in range(2):
                _, _, rows, cols = ts[2 * k + c]
                v = np.zeros(rows, dtype=np.float32)
                u = np.zeros(cols, dtype=np.float32)
                if a[0] == "v2":
                    for i in range(rows):
                        v[i] = 0.0 if i % 3 == 2 else 0.01 * (i + 1 + k + c)
                    u[:] = [((j * 7 + k * 3 + c) % 13 - 6) / 4.0 for j in range(cols)]
                elif c == 0 and k == 0:
                    v[0] = 0.5
                    u[1], u[2] = 1.0, -1.0
                out += [np.uint32(rows).tobytes(), np.uint32(cols).tobytes(), v.tobytes(), u.tobytes()]
        open(a[2], "wb").write(b"".join(out))
        return 0
    if a[0] == "check":
        mutant = a[a.index("--mutant") + 1] if "--mutant" in a else ""
        return check(a[1], a[2], a[3], a[4], a[5], mutant, "--untouched" in a)
    print("usage: see the module docstring", file=sys.stderr)
    return 2


sys.exit(main())
