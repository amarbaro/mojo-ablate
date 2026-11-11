#!/usr/bin/env python3
"""Oracle: logits at the last prompt position after a dense edit W -= lam v v^T W.

Usage: ablate-oracle.py MODEL_DIR IDS DIRECTIONS.bin LAM_ATTN LAM_FFN OUT_BASE.bin OUT_EDIT.bin ABLATE.bin
Also writes the BARO_ABLATE file so both sides use the same parameters.
"""
import sys
import numpy as np
import torch
from transformers import AutoModelForCausalLM

d, ids_p, dirs, la, lf, ob, oe, ab = sys.argv[1:9]
la, lf = float(la), float(lf)
m = AutoModelForCausalLM.from_pretrained(d, dtype=torch.float32).eval()
ids = torch.tensor([[int(t) for t in open(ids_p).read().split()]])
L, H = m.config.num_hidden_layers, m.config.hidden_size
v = torch.from_numpy(np.fromfile(dirs, "f4").reshape(L, H))
with torch.inference_mode():
    m(ids).logits[0, -1].numpy().astype("f4").tofile(ob)
    for k, layer in enumerate(m.model.layers):
        for w, lam in ((layer.self_attn.o_proj.weight, la), (layer.mlp.down_proj.weight, lf)):
            w -= lam * torch.outer(v[k], v[k] @ w)
    m(ids).logits[0, -1].numpy().astype("f4").tofile(oe)
lam = np.tile([la, lf], L).astype("f4")
with open(ab, "wb") as f:
    f.write(lam.tobytes())
    f.write(v.numpy().tobytes())
