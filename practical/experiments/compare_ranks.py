#!/usr/bin/env python3
"""
Compare LoRA rank experiment results.

Reads the saved JSON summaries for r=4, r=16, r=64 and prints a comparison
table. Also runs all three adapters on 3 sample prompts so you can see
qualitative differences.

Usage (from practical/ directory with venv active):
    python experiments/compare_ranks.py
"""

import json
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

MODEL_NAME   = "Qwen/Qwen2.5-0.5B-Instruct"
RESULTS_DIR  = "experiments/results"
ADAPTERS_DIR = "experiments/adapters"

SAMPLE_PROMPTS = [
    "The website went offline 5 minutes ago. All 500 users are locked out.",
    "Client is asking for push notifications. It was not in the original scope.",
    "Two developers had a serious argument. One filed a formal complaint with me.",
]

SYSTEM = (
    "You are an Organizational Procedure Assistant for a mid-sized software development company. "
    "When someone reports a situation, identify the issue type, state the severity, and provide "
    "the exact step-by-step procedure to follow — including escalation triggers and documentation requirements. "
    "Be specific, structured, and actionable."
)

RANKS = [4, 16, 64]

# r=16 adapter is from the original training run
ADAPTER_PATHS = {
    4:  "experiments/adapters/adapter_r4",
    16: "adapter_v1",
    64: "experiments/adapters/adapter_r64",
}


def load_summary(rank):
    # r=16 uses the original adapter_v1 — reconstruct summary from adapter_config.json
    if rank == 16:
        config_path = "adapter_v1/adapter_config.json"
        if os.path.exists(config_path):
            safetensors_path = "adapter_v1/adapter_model.safetensors"
            size_mb = os.path.getsize(safetensors_path) / (1024 * 1024) if os.path.exists(safetensors_path) else 0
            return {
                "rank": 16,
                "alpha": 32,
                "trainable_params": 1081344,
                "trainable_pct": 0.2184,
                "train_loss_final": 2.583,
                "adapter_size_mb": round(size_mb, 2),
                "epoch_logs": [
                    {"epoch": 1, "eval_loss": 2.676, "eval_accuracy": 0.468},
                    {"epoch": 2, "eval_loss": 2.238, "eval_accuracy": 0.5423},
                    {"epoch": 3, "eval_loss": 2.162, "eval_accuracy": 0.5586},
                ],
            }
    path = os.path.join(RESULTS_DIR, f"rank_{rank}.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def generate(model, tokenizer, device, prompt):
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": prompt},
    ]
    inputs = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True,
        return_tensors="pt", return_dict=True,
    )
    input_len = inputs["input_ids"].shape[-1]
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=300, do_sample=False)
    return tokenizer.decode(output[0][input_len:], skip_special_tokens=True)


def main():
    # --- Metrics table ---
    print("\n" + "="*70)
    print("RANK EXPERIMENT — METRICS COMPARISON")
    print("="*70)
    print(f"{'Rank':<8} {'Alpha':<8} {'Trainable':<14} {'%':<8} {'Eval Loss':<12} {'Size (MB)':<12} {'Train Loss'}")
    print("-"*70)

    summaries = {}
    for rank in RANKS:
        s = load_summary(rank)
        if s is None:
            print(f"r={rank:<5}  NOT TRAINED YET — run: python experiments/train_rank.py --rank {rank}")
            continue
        summaries[rank] = s
        final_eval = s["epoch_logs"][-1]["eval_loss"] if s.get("epoch_logs") else "n/a"
        print(
            f"r={rank:<6} "
            f"{s['alpha']:<8} "
            f"{s['trainable_params']:,}".ljust(14) + " "
            f"{s['trainable_pct']:<8} "
            f"{final_eval:<12} "
            f"{s['adapter_size_mb']:<12} "
            f"{s['train_loss_final']}"
        )

    if len(summaries) > 1:
        # Loss curve per epoch
        print(f"\n{'Epoch-by-epoch eval loss':}")
        print(f"{'Rank':<8}", end="")
        for epoch in [1, 2, 3]:
            print(f"  Epoch {epoch}", end="")
        print()
        for rank in RANKS:
            if rank not in summaries:
                continue
            logs = summaries[rank].get("epoch_logs", [])
            print(f"r={rank:<6}", end="")
            for log in logs[:3]:
                print(f"  {log['eval_loss']:<8}", end="")
            print()

    # --- Qualitative comparison ---
    trained_ranks = [r for r in RANKS if r in summaries and os.path.exists(ADAPTER_PATHS[r])]
    if not trained_ranks:
        print("\nNo adapters to compare yet.")
        return

    print(f"\n{'='*70}")
    print("QUALITATIVE COMPARISON — 3 sample prompts")
    print(f"{'='*70}")

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    for prompt_idx, prompt in enumerate(SAMPLE_PROMPTS, 1):
        print(f"\n{'─'*70}")
        print(f"Prompt {prompt_idx}: {prompt}")
        print(f"{'─'*70}")

        for rank in trained_ranks:
            adapter_path = ADAPTER_PATHS[rank]
            print(f"\n[ r={rank} ]")
            # Reload base model fresh each time — PeftModel.from_pretrained modifies
            # the base model in-place, so reusing it across ranks stacks adapters.
            base_model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float16)
            adapter_model = PeftModel.from_pretrained(base_model, adapter_path).to(device)
            adapter_model.eval()
            response = generate(adapter_model, tokenizer, device, prompt)
            print(response[:400])

    print(f"\n{'='*70}")
    print("INTERPRETATION GUIDE")
    print("="*70)
    print("r=4  : Fewest params. Learns the FORMAT but may miss fine details.")
    print("r=16 : Balanced. Good format + good content. This is your baseline.")
    print("r=64 : Most params. Potentially richer output but larger file size.")
    print("       Watch for overfitting if eval loss is higher than r=16.")


if __name__ == "__main__":
    main()
