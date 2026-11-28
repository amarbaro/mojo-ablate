#!/usr/bin/env python3
"""Gates: per-layer cosine of a captured dump vs the oracle (layers), module inputs vs transformers (modin).

Usage: cmp-layers.py ORACLE.bin DUMP.bin H [BAR]
       cmp-layers.py modin GGUF PACKDIR MODIN.f32 PROMPT.ids FORCE.ids [BAR] [--selftest | --mutant]

layers: last row is skipped, the oracle is post-norm.
modin: BARO_DUMP_MODIN file (record j = input at the position that predicts forced token j, per layer
[attn_output in, ffn_down in]). W is the pack's own dequantized q8 weights (int8 * fp16 block scale, so spark's
real weights, not the HF ones); the reference is the attn_output / ffn_down output of transformers on CPU, loaded from
the same GGUF, on prompt + force[:-1]. PASS needs min cosine of W x vs the reference output >= BAR (default 0.9995)
over all layers, both modules and all records. The cosine of x against the transformers input is printed as info.
--selftest: the dump is replaced by the transformers inputs (checks the oracle alone, needs no spark run).
--mutant: --selftest with the layers rolled by one; the gate must FAIL.
"""
import sys
from pathlib import Path
import numpy as np


def layers(a_path, b_path, h, bar):
    a = np.fromfile(a_path, "f4").reshape(-1, h)
    b = np.fromfile(b_path, "f4").reshape(-1, h)
    if a.shape != b.shape:
        sys.exit(f"FAIL shape: {a.shape} vs {b.shape}")
    cos = (a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)
    worst = cos[:-1].min()
    if worst < bar:
        sys.exit(f"FAIL cosine: {worst} below {bar}")
    print(f"PASS cmp-layers: min cosine {worst:.6f} over {len(cos) - 1} layers")


def pack_w(pack, name, shape):
    """Dequantized weight [out, in] float64 of one q8 tensor of the pack."""
    for line in (Path(pack) / "index.txt").read_text().splitlines():
        n, dt, off, ne = line.split()
        if n == name:
            if dt != "q8":
                sys.exit(f"FAIL pack: {name} is {dt}, the gate reads q8 only (build the pack from a non-K-quant GGUF)")
            off, ne = int(off), int(ne)
            raw = np.fromfile(Path(pack) / "pack.bin", "u1", ne + ne // 16, offset=off)
            q = raw[:ne].view(np.int8).reshape(shape[0], -1, 32).astype(np.float64)
            d = raw[ne:].view(np.float16).reshape(shape[0], -1).astype(np.float64)
            return (q * d[:, :, None]).reshape(shape)
    sys.exit(f"FAIL pack: {name} not in index")


def cosrows(a, b):
    return (a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)


def modin(gguf, pack, dump, prompt, force, bar, mode, packw=False):
    import torch
    from transformers import AutoModelForCausalLM
    p, fo = Path(gguf), [int(t) for t in open(force).read().split()]
    ids = [int(t) for t in open(prompt).read().split()]
    seq, n = ids + fo[:-1], len(fo)
    model = AutoModelForCausalLM.from_pretrained(p.parent, gguf_file=p.name, dtype=torch.float32).eval()
    c = model.config
    L, h, ff = c.num_hidden_layers, c.hidden_size, c.intermediate_size
    qd = c.num_attention_heads * getattr(c, "head_dim", h // c.num_attention_heads)
    kd = c.num_key_value_heads * (qd // c.num_attention_heads)
    if packw:  # the reference forward runs the pack's own dequantized q8 matrices, so only kernel arithmetic differs
        with torch.no_grad():
            for i, ly in enumerate(model.model.layers):
                qkv = torch.from_numpy(pack_w(pack, f"blk.{i}.attn_qkv.weight", (qd + 2 * kd, h))).float()
                a, m = ly.self_attn, ly.mlp
                a.q_proj.weight.copy_(qkv[:qd]); a.k_proj.weight.copy_(qkv[qd:qd + kd]); a.v_proj.weight.copy_(qkv[qd + kd:])
                for mod, nm, shp in ((a.o_proj, "attn_output", (h, qd)), (m.gate_proj, "ffn_gate", (ff, h)),
                                     (m.up_proj, "ffn_up", (ff, h)), (m.down_proj, "ffn_down", (h, ff))):
                    mod.weight.copy_(torch.from_numpy(pack_w(pack, f"blk.{i}.{nm}.weight", shp)).float())
    cap = {}
    for i, layer in enumerate(model.model.layers):
        for tag, mod in (("a", layer.self_attn.o_proj), ("f", layer.mlp.down_proj)):
            mod.register_forward_hook(lambda m, inp, out, k=(i, tag): cap.__setitem__(k, (inp[0][0].double().numpy(), out[0].double().numpy())))
    with torch.inference_mode():
        model(torch.tensor([seq]))
    sl = slice(len(ids) - 1, len(ids) - 1 + n)
    rec = L * (qd + ff)
    if mode in ("selftest", "mutant"):
        x = np.concatenate([np.concatenate([cap[(i, "a")][0][sl], cap[(i, "f")][0][sl]], 1) for i in range(L)], 1)
    else:
        x = np.fromfile(dump, "f4").astype(np.float64)
        if x.size != n * rec:
            sys.exit(f"FAIL shape: dump has {x.size} floats, expected {n} records x {rec}")
        x = x.reshape(n, rec)
    if mode == "mutant":
        x = np.roll(x.reshape(n, L, qd + ff), 1, axis=1).reshape(n, rec)
    cs, cx = {"a": [], "f": []}, []
    for i in range(L):
        for tag, name, off, dim in (("a", "attn_output", 0, qd), ("f", "ffn_down", qd, ff)):
            xi = x[:, i * (qd + ff) + off:i * (qd + ff) + off + dim]
            y = xi @ pack_w(pack, f"blk.{i}.{name}.weight", (h, dim)).T
            cs[tag].append(cosrows(y, cap[(i, tag)][1][sl]))
            cx.append(cosrows(xi, cap[(i, tag)][0][sl]))
    for i in range(L):
        print(f"layer {i}: attn_output {np.min(cs['a'][i]):.6f} ffn_down {np.min(cs['f'][i]):.6f} "
              f"x_attn {np.min(cx[2 * i]):.6f} x_ffn {np.min(cx[2 * i + 1]):.6f}")
    ca, cf = np.min(cs["a"]), np.min(cs["f"])
    worst = min(ca, cf)
    print(f"modin ({mode}): W = pack dequantized q8 ({pack}), reference = transformers o_proj/down_proj output from {p.name}"
          + (", its matrices replaced by the pack's dequantized q8" if packw else ""))
    print(f"modin: records {n}, layers {L}; min cosine attn_output {ca:.6f}, ffn_down {cf:.6f} (1 - min {1 - worst:.2e}); input x vs transformers input min {np.min(cx):.6f} (info)")
    if worst < bar:
        sys.exit(f"FAIL cmp-layers modin: min cosine {worst:.6f} below {bar}")
    print(f"PASS cmp-layers modin ({mode}): min cosine {worst:.6f} over {L} layers x 2 modules x {n} records")


if sys.argv[1] == "modin":
    a = [x for x in sys.argv[2:] if not x.startswith("--")]
    flag = next((x[2:] for x in sys.argv if x in ("--selftest", "--mutant")), "dump")
    modin(*a[:5], float(a[5]) if len(a) > 5 else 0.9995, flag, "--packw" in sys.argv)
else:
    layers(sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]) if len(sys.argv) > 4 else 0.999)
