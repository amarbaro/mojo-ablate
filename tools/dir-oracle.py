#!/usr/bin/env python3
"""Oracle: same directions from numpy. Usage: dir-oracle.py GOOD.bin BAD.bin H L OUT.bin"""
import sys
import numpy as np

g, b, h, l, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
gm = np.fromfile(g, "f4").reshape(-1, l, h).astype("f8").mean(0)
bm = np.fromfile(b, "f4").reshape(-1, l, h).astype("f8").mean(0)
unit = lambda x: x / np.linalg.norm(x, axis=1, keepdims=True)
d, gd = unit(bm - gm), unit(gm)
d = unit(d - (d * gd).sum(1, keepdims=True) * gd)
d.astype("f4").tofile(out)
