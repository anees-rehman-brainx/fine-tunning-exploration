#!/usr/bin/env python3
"""
Run the 10 held-out prompts through the 7B QLoRA adapter on a Kaggle T4 and
score them with the same rubric as the 0.5B LoRA run, side by side.

Usage (Kaggle, after train_qlora.py has finished):
    !python fine-tunning-exploration/practical/evaluation/evaluate_qlora.py

Output:
    /kaggle/working/qlora_7b_outputs.jsonl
"""

import importlib.util
import json
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))

# Load by path: Kaggle ships Hugging Face's `evaluate` package, which would shadow evaluate.py
_spec = importlib.util.spec_from_file_location("eval_05b", os.path.join(EVAL_DIR, "evaluate.py"))
_eval_05b = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_eval_05b)
SYSTEM, score_output = _eval_05b.SYSTEM, _eval_05b.score_output

MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
ADAPTER_DIR = "/kaggle/working/adapter_qlora"
SMALL_MODEL_OUTPUTS = os.path.join(EVAL_DIR, "finetuned_outputs.jsonl")
OUTPUT_PATH = "/kaggle/working/qlora_7b_outputs.jsonl"
MAX_NEW_TOKENS = 500


def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    base = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        ),
        dtype=torch.float16,  # Qwen's config defaults to bf16, which T4 does not support
        device_map={"": 0},
    )
    model = PeftModel.from_pretrained(base, ADAPTER_DIR)
    model.eval()
    return model, tokenizer


def generate(model, tokenizer, prompt):
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": prompt},
    ]
    inputs = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_tensors="pt", return_dict=True
    ).to("cuda")
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
    return tokenizer.decode(output[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)


def main():
    print("Loading 7B base (4-bit) + QLoRA adapter...")
    model, tokenizer = load_model()

    with open(SMALL_MODEL_OUTPUTS, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]

    results = []
    for row in rows:
        output = generate(model, tokenizer, row["prompt"])
        scores = score_output(output)
        results.append({
            "id": row["id"],
            "prompt": row["prompt"],
            "qlora_7b_output": output,
            "qlora_7b_scores": scores,
            "lora_05b_output": row["finetuned_output"],
            "lora_05b_scores": row["scores"],
        })
        print(f"\n{'=' * 80}\n[{row['id']}] {row['prompt']}")
        print(f"Score  7B QLoRA: {sum(scores.values())}/6   |   0.5B LoRA: {sum(row['scores'].values())}/6")
        print(f"{'-' * 80}\n{output}")

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n = len(results)
    avg_7b = sum(sum(r["qlora_7b_scores"].values()) for r in results) / n
    avg_05b = sum(sum(r["lora_05b_scores"].values()) for r in results) / n
    print(f"\n{'=' * 80}\nAverage score  7B QLoRA: {avg_7b:.1f}/6   |   0.5B LoRA: {avg_05b:.1f}/6")
    print(f"Saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
