#!/usr/bin/env python3
"""Oracle: per-layer hidden state at the last prompt position, from transformers on CPU.

Usage: heretic-oracle.py MODEL_DIR IDS_FILE[,IDS_FILE...] OUT.bin
Writes f32 rows, one per layer output. The last transformers entry is post-norm.
"""
import sys
import numpy as np
import torch
from transformers import AutoModelForCausalLM

model_dir, ids_path, out = sys.argv[1:4]
model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32).eval()
all_rows = []
for path in ids_path.split(","):
    ids = torch.tensor([[int(t) for t in open(path).read().split()]])
    with torch.inference_mode():
        hs = model(ids, output_hidden_states=True).hidden_states[1:]
    all_rows.append(torch.stack([h[0, -1] for h in hs]).float().numpy())
rows = np.stack(all_rows)
rows.astype(np.float32).tofile(out)
print("PASS oracle", rows.shape)
