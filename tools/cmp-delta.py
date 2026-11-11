#!/usr/bin/env python3
"""Gate: the logit change of an edit, spark vs oracle. Usage: cmp-delta.py HF_BASE HF_EDIT SP_BASE SP_EDIT [BAR]"""
import sys
import numpy as np

a, b, c, e = [np.fromfile(p, "f4") for p in sys.argv[1:5]]
bar = float(sys.argv[5]) if len(sys.argv) > 5 else 0.95
x, y = b - a, e - c
cos = (x * y).sum() / np.linalg.norm(x) / np.linalg.norm(y)
print(f"delta cosine {cos:.5f}, norms hf {np.linalg.norm(x):.3f} spark {np.linalg.norm(y):.3f}")
if not cos >= bar:
    sys.exit(f"FAIL delta: below {bar}")
print("PASS cmp-delta")
