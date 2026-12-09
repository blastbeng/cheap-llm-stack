#!/usr/bin/env python3
"""merge_lora.py - fold the adapter into the base weights, ready for GGUF.

The stack runs GGUF through llama-server, so the adapter is not shipped: it is
merged into a full-precision copy of the base, and `convert_hf_to_gguf.py` turns
that into the file the board loads. Merging in bf16 on the GPU host keeps the
rounding away from the LoRA delta, which is 0.5 % of the parameters and would be
lost in a 4-bit merge.
"""
from __future__ import annotations

import argparse

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--lora", default="out/v1/lora")
    ap.add_argument("--out", default="out/v1/merged")
    a = ap.parse_args()
    base = AutoModelForCausalLM.from_pretrained(
        a.base, torch_dtype=torch.bfloat16, device_map={"": 0},
        trust_remote_code=True, attn_implementation="eager")
    model = PeftModel.from_pretrained(base, a.lora)
    model = model.merge_and_unload()
    model.save_pretrained(a.out, safe_serialization=True)
    AutoTokenizer.from_pretrained(a.base, trust_remote_code=True).save_pretrained(a.out)
    print("merged ->", a.out)


if __name__ == "__main__":
    main()
