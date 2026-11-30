#!/usr/bin/env python3
"""
Score the CartNest test set (40 held-out tickets) three ways on one T4:
    base_short      base 7B, short prompt (no taxonomy)
    base_full       base 7B, full taxonomy and rules in the prompt (RAG-style baseline)
    finetuned       7B + QLoRA adapter, short prompt

Usage (Kaggle, after train_qlora.py):
    !python fine-tunning-exploration/practical/evaluation/evaluate_ecommerce.py

Output:
    $EVAL_OUTPUT (default /kaggle/working/ecommerce_eval.jsonl)
"""

import json
import os
import re
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

DATA_DIR = Path(__file__).resolve().parent.parent / "dataset_ecommerce"
sys.path.insert(0, str(DATA_DIR))
from cartnest_taxonomy import FULL_SYSTEM, SHORT_SYSTEM  # noqa: E402

MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
ADAPTER_DIR = os.environ.get("ADAPTER_DIR", "/kaggle/working/adapter_qlora")
OUTPUT_PATH = os.environ.get("EVAL_OUTPUT", "/kaggle/working/ecommerce_eval.jsonl")
MAX_NEW_TOKENS = 200
BATCH_SIZE = 8

RUNS = [
    ("base_short", SHORT_SYSTEM, False),
    ("base_full", FULL_SYSTEM, False),
    ("finetuned", SHORT_SYSTEM, True),
]
FIELDS = ["intent_code", "department", "priority"]


def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.padding_side = "left"  # decoder-only batched generation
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


def generate(model, tokenizer, system, tickets):
    texts = [
        tokenizer.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": t}],
            tokenize=False, add_generation_prompt=True,
        )
        for t in tickets
    ]
    enc = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                             pad_token_id=tokenizer.pad_token_id)
    return tokenizer.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)


def parse(text):
    """Return (strict_json_ok, parsed_dict_or_None). Lenient parse pulls the first {...} block."""
    try:
        obj = json.loads(text.strip())
        if isinstance(obj, dict):
            return True, obj
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            obj = json.loads(match.group(0))
            if isinstance(obj, dict):
                return False, obj
        except json.JSONDecodeError:
            pass
    return False, None


def score(expected, text):
    strict, obj = parse(text)
    obj = obj or {}
    s = {"strict_json": strict}
    for field in FIELDS:
        s[field] = obj.get(field) == expected[field]
    s["all_three"] = all(s[f] for f in FIELDS)
    return s


def main():
    with open(DATA_DIR / "test.jsonl", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    tickets = [r["prompt"][1]["content"] for r in rows]
    expected = [json.loads(r["completion"][0]["content"]) for r in rows]

    print(f"Loading {MODEL_NAME} (4-bit) + adapter from {ADAPTER_DIR}...")
    model, tokenizer = load_model()

    outputs = {}
    for name, system, use_adapter in RUNS:
        print(f"\nRunning {name} on {len(tickets)} tickets...")
        texts = []
        for i in range(0, len(tickets), BATCH_SIZE):
            batch = tickets[i:i + BATCH_SIZE]
            if use_adapter:
                texts += generate(model, tokenizer, system, batch)
            else:
                with model.disable_adapter():
                    texts += generate(model, tokenizer, system, batch)
        outputs[name] = texts

    results = []
    for i, row in enumerate(rows):
        entry = {"ticket": tickets[i], "expected": expected[i]}
        for name, _, _ in RUNS:
            entry[name] = {"output": outputs[name][i], "score": score(expected[i], outputs[name][i])}
        results.append(entry)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n = len(results)
    metrics = ["strict_json"] + FIELDS + ["all_three"]
    print(f"\n{'=' * 72}\nAccuracy on {n} held-out tickets\n{'=' * 72}")
    print(f"{'metric':<14}" + "".join(f"{name:>16}" for name, _, _ in RUNS))
    for m in metrics:
        cells = "".join(
            f"{sum(r[name]['score'][m] for r in results) / n:>16.0%}" for name, _, _ in RUNS
        )
        print(f"{m:<14}{cells}")

    misses = [r for r in results if not r["finetuned"]["score"]["all_three"]]
    print(f"\nFine-tuned misses: {len(misses)}")
    for r in misses:
        exp = {k: r["expected"][k] for k in FIELDS}
        print(f"\n- {r['ticket'][:100]!r}\n  expected: {exp}\n  got:      {r['finetuned']['output'][:200]}")
    print(f"\nSaved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
