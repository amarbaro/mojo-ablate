#!/usr/bin/env python3
"""Gate: per-layer cosine of a captured dump vs the oracle. Last row is skipped: oracle is post-norm.

Usage: cmp-layers.py ORACLE.bin DUMP.bin H [BAR]
"""
import sys
import numpy as np

a_path, b_path, h = sys.argv[1], sys.argv[2], int(sys.argv[3])
bar = float(sys.argv[4]) if len(sys.argv) > 4 else 0.999
a = np.fromfile(a_path, "f4").reshape(-1, h)
b = np.fromfile(b_path, "f4").reshape(-1, h)
if a.shape != b.shape:
    sys.exit(f"FAIL shape: {a.shape} vs {b.shape}")
cos = (a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)
worst = cos[:-1].min()
if worst < bar:
    sys.exit(f"FAIL cosine: {worst} below {bar}")
print(f"PASS cmp-layers: min cosine {worst:.6f} over {len(cos) - 1} layers")
