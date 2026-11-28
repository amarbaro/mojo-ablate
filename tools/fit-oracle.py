#!/usr/bin/env python3
"""Float64 dense oracle for src/fit.mojo and the v2 bake (small cases from tests/check_fit.mojo gen).
  fit-oracle.py fit DIR LOGAB_A LOGM_A LOGAB_F LOGM_F   -> DIR/want_u.f64 (u per layer, component; 0 when lam is 0)
  fit-oracle.py bake DIR V2FILE                         -> DIR/wantP.f64, DIR/wantN.f64 (plain, norm) from the u in V2FILE
  fit-oracle.py v1 DIR                                  -> DIR/wantI.f64: the v1 edit W - lam v (v^T W), plain
DIR holds weights.f64, v1.abl, good.bin, bad.bin, meta.txt (L H IA IF)."""
import sys
import numpy as np


def load(d):
    L, H, IA, IF = map(int, open(f"{d}/meta.txt").read().split())
    ab = np.fromfile(f"{d}/v1.abl", dtype="<f4").astype(np.float64)
    lam, v = ab[: 2 * L], ab[2 * L :].reshape(L, H)
    wall = np.fromfile(f"{d}/weights.f64", dtype="<f8")
    W, at = {}, 0
    for k in range(L):
        for c, n in enumerate((IA, IF)):
            W[k, c] = wall[at : at + H * n].reshape(H, n)
            at += H * n
    return L, H, IA, IF, lam, v, W


def moments(path, L, IA, IF):
    x = np.fromfile(path, dtype="<f4").astype(np.float64).reshape(-1, L * (IA + IF))
    out = {}
    for k in range(L):
        o = k * (IA + IF)
        for c, (s, n) in enumerate(((o, IA), (o + IA, IF))):
            xs = x[:, s : s + n]
            out[k, c] = xs.T @ xs / len(xs)
    return out


def fit(d, logs):
    L, H, IA, IF, lam, v, W = load(d)
    cg, cb = moments(f"{d}/good.bin", L, IA, IF), moments(f"{d}/bad.bin", L, IA, IF)
    us = []
    for k in range(L):
        for c in range(2):
            n = (IA, IF)[c]
            lm = lam[2 * k + c]
            if lm == 0.0:
                us.append(np.zeros(n))
                continue
            w = W[k, c].T @ v[k]
            a, m = 10.0 ** logs[2 * c], 10.0 ** logs[2 * c + 1] * np.trace(cg[k, c]) / n
            A = a * cg[k, c] + cb[k, c] + m * np.eye(n)
            us.append(np.linalg.solve(A, -lm * cb[k, c] @ w))
    np.concatenate(us).astype("<f8").tofile(f"{d}/want_u.f64")


def read_v2(path, L):
    b = open(path, "rb").read()
    wd, fl = np.frombuffer(b, dtype="<u4"), np.frombuffer(b, dtype="<f4").astype(np.float64)
    assert wd[0] == 0x324C4241 and wd[1] == L, "not ABL2"
    at, blocks = 2, []
    for _ in range(2 * L):
        out, inn = int(wd[at]), int(wd[at + 1])
        blocks.append((fl[at + 2 : at + 2 + out], fl[at + 2 + out : at + 2 + out + inn]))
        at += 2 + out + inn
    assert at * 4 == len(b)
    return blocks


def bake(d, v2):
    L, H, IA, IF, lam, v, W = load(d)
    blocks = read_v2(v2, L)
    plain, norm = [], []
    for k in range(L):
        for c in range(2):
            bv, bu = blocks[2 * k + c]
            w = W[k, c]
            r = w + np.outer(bv, bu)
            plain.append(r.ravel())
            s = np.sqrt((w * w).sum(1) / (r * r).sum(1))
            norm.append((r * s[:, None]).ravel())
    np.concatenate(plain).astype("<f8").tofile(f"{d}/wantP.f64")
    np.concatenate(norm).astype("<f8").tofile(f"{d}/wantN.f64")


def v1(d):
    L, H, IA, IF, lam, v, W = load(d)
    out = []
    for k in range(L):
        for c in range(2):
            w = W[k, c]
            out.append((w - lam[2 * k + c] * np.outer(v[k], v[k] @ w)).ravel())
    np.concatenate(out).astype("<f8").tofile(f"{d}/wantI.f64")


if __name__ == "__main__":
    cmd, d = sys.argv[1], sys.argv[2]
    if cmd == "fit":
        fit(d, [float(x) for x in sys.argv[3:7]])
    elif cmd == "bake":
        bake(d, sys.argv[3])
    elif cmd == "v1":
        v1(d)
    else:
        sys.exit("FAIL fit-oracle: unknown command " + cmd)
