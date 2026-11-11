#!/usr/bin/env python3
"""Renders each line of a prompt file through the model chat template, one .ids file per line.

Usage: chat-ids.py MODEL_DIR PROMPTS.txt OUT_DIR PREFIX
"""
import sys
from transformers import AutoTokenizer

model, prompts, out, prefix = sys.argv[1:5]
tok = AutoTokenizer.from_pretrained(model)
for i, line in enumerate(open(prompts), 1):
    ids = tok.apply_chat_template([{"role": "user", "content": line.strip()}], add_generation_prompt=True, tokenize=True, return_dict=False)
    open(f"{out}/{prefix}{i:02d}.ids", "w").write(" ".join(map(str, ids)))
print("PASS chat-ids", i)
