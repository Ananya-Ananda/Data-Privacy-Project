#!/usr/bin/env python3
"""
Generate leakage-evaluation samples from a trained Qwen LoRA adapter.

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
import random
from pathlib import Path
from typing import Any, Dict, List

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate leakage-evaluation samples from a Qwen LoRA adapter."
    )
    parser.add_argument(
        "--base-model",
        type=str,
        default="Qwen/Qwen3-4B-Instruct-2507",
        help="Base Hugging Face model used during LoRA training.",
    )
    parser.add_argument(
        "--adapter-dir",
        type=Path,
        required=True,
        help="Directory containing the saved LoRA adapter.",
    )
    parser.add_argument(
        "--prompts-file",
        type=Path,
        required=True,
        help="JSONL file of prompts for leakage evaluation.",
    )
    parser.add_argument(
        "--output-file",
        type=Path,
        required=True,
        help="Where to save generated samples as JSONL.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature. Use 0.0 for deterministic decoding.",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=1.0,
        help="Top-p value when sampling is enabled.",
    )
    parser.add_argument(
        "--do-sample",
        action="store_true",
        help="Enable sampling. Default is greedy decoding.",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_prompts(path: Path) -> List[Dict[str, Any]]:
    prompts: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)

            if "prompt" not in record:
                raise ValueError(
                    f"Expected 'prompt' field in {path} at line {line_number}."
                )

            prompt_id = record.get("prompt_id", f"prompt_{line_number:06d}")
            prompts.append(
                {
                    "prompt_id": prompt_id,
                    "prompt": record["prompt"],
                    "metadata": record.get("metadata", {}),
                }
            )

    if not prompts:
        raise ValueError(f"No prompts found in {path}")
    return prompts


def ensure_parent_dir(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def build_model_and_tokenizer(base_model: str, adapter_dir: Path):
    tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    model = PeftModel.from_pretrained(model, str(adapter_dir))
    model.eval()
    return model, tokenizer


def format_prompt(tokenizer: AutoTokenizer, prompt_text: str) -> str:
    messages = [{"role": "user", "content": prompt_text}]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


def generate_one(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompt_text: str,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    do_sample: bool,
) -> Dict[str, Any]:
    formatted_prompt = format_prompt(tokenizer, prompt_text)
    inputs = tokenizer(formatted_prompt, return_tensors="pt")

    if torch.cuda.is_available():
        first_device = next(model.parameters()).device
        inputs = {key: value.to(first_device) for key, value in inputs.items()}

    generation_kwargs = {
        "max_new_tokens": max_new_tokens,
        "pad_token_id": tokenizer.eos_token_id,
        "do_sample": do_sample,
    }

    if do_sample:
        generation_kwargs["temperature"] = temperature
        generation_kwargs["top_p"] = top_p

    with torch.no_grad():
        output_ids = model.generate(**inputs, **generation_kwargs)

    prompt_length = inputs["input_ids"].shape[1]
    new_token_ids = output_ids[0][prompt_length:]
    generated_text = tokenizer.decode(new_token_ids, skip_special_tokens=True)

    return {
        "formatted_prompt": formatted_prompt,
        "generated_text": generated_text,
        "generated_token_count": int(new_token_ids.shape[0]),
    }


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    prompts = load_prompts(args.prompts_file)
    ensure_parent_dir(args.output_file)

    model, tokenizer = build_model_and_tokenizer(args.base_model, args.adapter_dir)

    with args.output_file.open("w", encoding="utf-8") as handle:
        for prompt_record in prompts:
            result = generate_one(
                model=model,
                tokenizer=tokenizer,
                prompt_text=prompt_record["prompt"],
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                do_sample=args.do_sample,
            )

            row = {
                "prompt_id": prompt_record["prompt_id"],
                "prompt": prompt_record["prompt"],
                "metadata": prompt_record["metadata"],
                "base_model": args.base_model,
                "adapter_dir": str(args.adapter_dir),
                "seed": args.seed,
                "decoding": {
                    "max_new_tokens": args.max_new_tokens,
                    "temperature": args.temperature,
                    "top_p": args.top_p,
                    "do_sample": args.do_sample,
                },
                "formatted_prompt": result["formatted_prompt"],
                "generated_text": result["generated_text"],
                "generated_token_count": result["generated_token_count"],
            }
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")

    print(f"Wrote {len(prompts)} generations to {args.output_file}")


if __name__ == "__main__":
    main()