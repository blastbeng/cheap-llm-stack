#!/usr/bin/env python3
"""merge_lora.py - fold the adapter into the base weights, ready for GGUF.

The stack runs GGUF through llama-server, so the adapter is not shipped: it is
merged into a full-precision copy of the base, and `convert_hf_to_gguf.py` turns
that into the file the board loads. Merging in bf16 keeps the rounding away from
the LoRA delta, which is 0.5 % of the parameters and would be lost in a 4-bit
merge.

Why this is a tensor merge and not `PeftModel.merge_and_unload()`: that path loads
`AutoModelForCausalLM`, which is the *text* model, and saving it dropped 312
tensors of Qwen3.5-4B - the whole vision tower (`model.visual.*`) and the
multi-token-prediction head (`mtp.*`). Measured 10 Dec 2026: the exported model
then answered fine and died on `--spec-type draft-mtp` with
`GGML_ASSERT(layer.nextn.eh_proj && "MTP block missing nextn.eh_proj")`, so the
fine-tune decoded at 1.6 tok/s against the shipped model's 3.0. The adapter only
touches attention and MLP weights, so folding it by hand costs a matmul per
matrix and leaves every other tensor exactly as the checkpoint shipped it.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil

import torch
from safetensors.torch import load_file, save_file


def shard_files(path):
    return sorted(glob.glob(os.path.join(path, "*.safetensors")))


def load_adapter(path):
    """LoRA tensors and their scaling, keyed by the module they belong to."""
    cfg = json.load(open(os.path.join(path, "adapter_config.json")))
    alpha = float(cfg.get("lora_alpha") or 0) or float(cfg.get("r") or 1)
    scale = alpha / float(cfg.get("r") or 1)
    tensors = {}
    for shard in shard_files(path):
        tensors.update(load_file(shard))
    pairs = {}
    for key, value in tensors.items():
        for suffix, side in ((".lora_A.weight", "A"), (".lora_B.weight", "B")):
            if key.endswith(suffix):
                module = key[: -len(suffix)]
                pairs.setdefault(module, {})[side] = value
                break
    # Two renames stand between the adapter's module names and the checkpoint's:
    # PEFT prefixes `base_model.model.`, and Qwen3.5 keeps the decoder under
    # `model.language_model.` (the same wrapper that holds the vision tower).
    # Both are added as aliases rather than rewritten, because a checkpoint that
    # already uses the short form must keep working.
    normalised = {}
    for module, pair in pairs.items():
        for prefix in ("base_model.model.", "base_model."):
            if module.startswith(prefix):
                module = module[len(prefix):]
                break
        normalised[module] = pair
    aliased = {}
    for module, pair in normalised.items():
        aliased[module] = pair
        if module.startswith("model."):
            aliased.setdefault("model.language_model." + module[len("model."):], pair)
        if module.startswith("language_model."):
            aliased.setdefault("model." + module, pair)
    pairs = aliased
    complete = {m: p for m, p in pairs.items() if "A" in p and "B" in p}
    if not complete:
        raise SystemExit("merge_lora: no adapter module matched a checkpoint name "
                         "(sample: %s)" % sorted(pairs)[:2])
    missing = sorted(set(pairs) - set(complete))
    if missing:
        raise SystemExit("merge_lora: adapter has half-pairs: %s" % missing[:3])
    return complete, scale


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--lora", default="out/v1/lora")
    ap.add_argument("--out", default="out/v1/merged")
    a = ap.parse_args()

    base = a.base
    if not os.path.isdir(base):
        from huggingface_hub import snapshot_download
        base = snapshot_download(a.base)
    adapter, scale = load_adapter(a.lora)
    print("adapter: %d modules, scale %.3f" % (len(adapter), scale))

    os.makedirs(a.out, exist_ok=True)
    for name in os.listdir(base):
        if not name.endswith((".safetensors", ".json", ".txt", ".model")):
            continue
        shutil.copy2(os.path.join(base, name), os.path.join(a.out, name))

    index_path = os.path.join(base, "model.safetensors.index.json")
    if os.path.exists(index_path):
        weight_map = json.load(open(index_path))["weight_map"]
        shards = sorted({os.path.basename(s) for s in weight_map.values()})
    else:
        shards = [os.path.basename(f) for f in shard_files(base)]

    touched = 0
    for shard in shards:
        state = load_file(os.path.join(base, shard))
        for tensor_name in list(state):
            if not tensor_name.endswith(".weight"):
                continue
            pair = adapter.get(tensor_name[: -len(".weight")])
            if not pair:
                continue
            delta = (pair["B"].to(torch.float32) @ pair["A"].to(torch.float32)) * scale
            state[tensor_name] = (state[tensor_name].to(torch.float32) + delta).to(
                state[tensor_name].dtype)
            touched += 1
        save_file(state, os.path.join(a.out, shard), metadata={"format": "pt"})
        print("  %s: %d tensors" % (shard, len(state)))

    if touched == 0:
        raise SystemExit("merge_lora: applied no module - the adapter names do not "
                         "match the checkpoint")

    cfg_path = os.path.join(a.out, "config.json")
    cfg = json.load(open(cfg_path))
    cfg.pop("quantization_config", None)
    json.dump(cfg, open(cfg_path, "w"), indent=1)
    print("merged %d modules -> %s" % (touched, a.out))


if __name__ == "__main__":
    main()
