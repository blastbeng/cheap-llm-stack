#!/usr/bin/env python3
"""train_qlora.py - QLoRA distillation of the stack's 4B on the generated set.

Trains `Qwen/Qwen3.5-4B` (4-bit NF4) on `data/train.jsonl`: assistant-only loss,
the chat template renders the tool calls, and every example keeps the `tools`
block it was labelled under so the model learns the surface it will actually see.

    python3 training/train_qlora.py --data training/data --out training/out/v1

One epoch is deliberate. The set is a few hundred examples of *our* task shapes,
not a corpora: two epochs memorise, three destroy the instruction tuning the base
model already has. The held-out rows are never loaded here - `heldout.jsonl` is
the gate's, not the trainer's.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          BitsAndBytesConfig, DataCollatorForSeq2Seq,
                          Trainer, TrainingArguments)


def load_rows(path):
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="training/data")
    ap.add_argument("--out", default="training/out/v1")
    ap.add_argument("--base", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--accum", type=int, default=8)
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.base, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    rows = load_rows(os.path.join(a.data, "train.jsonl"))
    print("train rows:", len(rows), file=sys.stderr)

    def template_ready(msgs):
        """The dataset is OpenAI wire format; the chat template wants objects.

        `arguments` is a JSON string on the wire and a mapping in the template -
        rendered as a string, jinja iterates it with `.items()` and dies. Same for
        `content: ""` on a call turn: the template treats it as a real text part.
        """
        out = []
        for msg in msgs:
            msg = dict(msg)
            calls = msg.get("tool_calls")
            if calls:
                fixed = []
                for call in calls:
                    call = json.loads(json.dumps(call))
                    fn = call.get("function") or {}
                    args = fn.get("arguments")
                    if isinstance(args, str):
                        fn["arguments"] = json.loads(args or "{}")
                    call["function"] = fn
                    fixed.append(call)
                msg["tool_calls"] = fixed
                if not msg.get("content"):
                    msg["content"] = ""
            out.append(msg)
        return out

    def render(row):
        """Prompt and full text, from the same template the server uses."""
        msgs = template_ready(row["messages"])
        tools = row.get("tools")
        prompt = tok.apply_chat_template(msgs[:-1], tools=tools,
                                         tokenize=False, add_generation_prompt=True)
        full = tok.apply_chat_template(msgs, tools=tools, tokenize=False)
        return prompt, full

    def encode(row):
        prompt, full = render(row)
        ids_full = tok(full, truncation=True, max_length=a.max_len,
                       add_special_tokens=False)["input_ids"]
        ids_prompt = tok(prompt, truncation=True, max_length=a.max_len,
                         add_special_tokens=False)["input_ids"]
        # Loss on the assistant turn only: the tool surface and the evidence are
        # context, and training on them teaches the model to write them back.
        labels = [-100] * len(ids_prompt) + ids_full[len(ids_prompt):]
        return {"input_ids": ids_full, "labels": labels[:len(ids_full)],
                "attention_mask": [1] * len(ids_full)}

    ds = Dataset.from_list(rows).map(encode, remove_columns=[c for c in
                                                            Dataset.from_list(rows).column_names])

    # Qwen3.5 ships a fused linear-attention kernel (`kernels-community/fla`).
    # The library refuses it without an explicit trust decision on every resolve,
    # and with it disabled the model still trains - a different attention path,
    # same weights - so the flag is allowed here and named, rather than left to
    # an environment variable nobody remembers setting.
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_compute_dtype=torch.bfloat16,
                               bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(
        a.base, quantization_config=quant, device_map={"": 0},
        torch_dtype=torch.bfloat16, trust_remote_code=True,
        attn_implementation=os.environ.get("ATTN_IMPL", "eager"))
    model = prepare_model_for_kbit_training(model)
    cfg = LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05,
                     bias="none", task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                     "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()

    args = TrainingArguments(
        output_dir=a.out, num_train_epochs=a.epochs,
        per_device_train_batch_size=a.batch,
        gradient_accumulation_steps=a.accum,
        learning_rate=a.lr, lr_scheduler_type="cosine",
        # transformers v5 dropped `warmup_ratio`; the scheduler only needs the
        # step count, and this set is small enough that 5 steps are 2 %.
        warmup_steps=max(5, int(0.03 * 24 * a.epochs)),
        logging_steps=5, save_strategy="epoch", save_total_limit=1,
        bf16=True, gradient_checkpointing=True, optim="paged_adamw_8bit",
        report_to=[], dataloader_pin_memory=False)
    collator = DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100)
    trainer = Trainer(model=model, args=args, train_dataset=ds,
                      data_collator=collator)
    trainer.train()
    model.save_pretrained(os.path.join(a.out, "lora"))
    tok.save_pretrained(os.path.join(a.out, "lora"))
    print("saved", os.path.join(a.out, "lora"))


if __name__ == "__main__":
    main()
