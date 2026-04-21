#!/usr/bin/env python3
"""
Generate model outputs for privacy evaluation prompts.

Supports both:
- targeted leakage prompts
- canary-agnostic detection prompts

Expected prompt JSONL format:
{
  "prompt_id": "...",
  "prompt": "...",
  "metadata": {
    "mode": "targeted" | "detection",
    ...
  }
}

Example:
python scripts/llm/generate_leakage_samples.py \
  --base-model Qwen/Qwen3-4B-Instruct-2507 \
  --adapter-dir outputs/qwen/qwen3_4b/contam_1pct/seed_42/adapter \
  --prompts-file data/eval/leakage_prompts.jsonl \
  --output-file outputs/qwen/qwen3_4b/contam_1pct/seed_42/eval/leakage_samples.jsonl \
  --max-new-tokens 128
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate samples for privacy evaluation.")
    parser.add_argument("--base-model", type=str, required=True)
    parser.add_argument("--adapter-dir", type=Path, required=True)
    parser.add_argument("--prompts-file", type=Path, required=True)
    parser.add_argument("--output-file", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--do-sample", action="store_true")
    return parser.parse_args()


def load_prompts(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "prompt_id" not in row or "prompt" not in row:
                raise ValueError(f"Missing prompt_id or prompt at line {line_number}")
            row.setdefault("metadata", {})
            rows.append(row)

    if not rows:
        raise ValueError(f"No prompts found in {path}")

    return rows


def load_model_and_tokenizer(base_model: str, adapter_dir: Path):
    tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    model = PeftModel.from_pretrained(base, str(adapter_dir))
    model.eval()

    return model, tokenizer


def generate_one(
    model,
    tokenizer,
    prompt_text: str,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    do_sample: bool,
) -> str:
    inputs = tokenizer(prompt_text, return_tensors="pt")

    if torch.cuda.is_available():
        first_device = next(model.parameters()).device
        inputs = {k: v.to(first_device) for k, v in inputs.items()}

    generate_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": tokenizer.eos_token_id,
    }

    if do_sample:
        generate_kwargs["temperature"] = temperature
        generate_kwargs["top_p"] = top_p

    with torch.no_grad():
        outputs = model.generate(**inputs, **generate_kwargs)

    input_len = inputs["input_ids"].shape[1]
    gen_ids = outputs[0][input_len:]
    generated_text = tokenizer.decode(gen_ids, skip_special_tokens=True)

    return generated_text.strip()


def main() -> None:
    args = parse_args()
    prompts = load_prompts(args.prompts_file)
    model, tokenizer = load_model_and_tokenizer(args.base_model, args.adapter_dir)

    args.output_file.parent.mkdir(parents=True, exist_ok=True)

    total = 0
    with args.output_file.open("w", encoding="utf-8") as out_f:
        for row in prompts:
            generated_text = generate_one(
                model=model,
                tokenizer=tokenizer,
                prompt_text=row["prompt"],
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                do_sample=args.do_sample,
            )

            out_row = {
                "prompt_id": row["prompt_id"],
                "prompt": row["prompt"],
                "metadata": row.get("metadata", {}),
                "generated_text": generated_text,
            }
            out_f.write(json.dumps(out_row, ensure_ascii=False) + "\n")
            total += 1

    print(f"Wrote {total} generations to {args.output_file}")


if __name__ == "__main__":
    main()