#!/usr/bin/env python3
"""
Rank Experiment — Train a LoRA adapter at a given rank.

Usage (from practical/ directory with venv active):
    python experiments/train_rank.py --rank 4
    python experiments/train_rank.py --rank 64

Outputs:
    experiments/adapters/adapter_r{rank}/   — trained adapter
    experiments/results/rank_{rank}.json    — summary: params, loss curve, file size

After running r=4 and r=64:
    python experiments/compare_ranks.py
"""

import argparse
import json
import os

import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

MODEL_NAME  = "Qwen/Qwen2.5-0.5B-Instruct"
TRAIN_DATA  = "dataset/train.jsonl"
VAL_DATA    = "dataset/validation.jsonl"
EPOCHS      = 3
BATCH_SIZE  = 2
GRAD_ACCUM  = 4
LR          = 2e-4
MAX_SEQ_LEN = 1024


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def format_examples(batch, tokenizer):
    texts = []
    for msgs in batch["messages"]:
        text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        texts.append(text)
    return {"text": texts}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rank", type=int, required=True, help="LoRA rank (e.g. 4, 16, 64)")
    args = parser.parse_args()

    rank  = args.rank
    alpha = rank * 2   # convention: alpha = 2 × rank

    output_dir  = f"experiments/adapters/adapter_r{rank}"
    results_dir = "experiments/results"
    os.makedirs(results_dir, exist_ok=True)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\n{'='*60}")
    print(f"RANK EXPERIMENT: r={rank}, alpha={alpha}")
    print(f"Device: {device}")
    print(f"Output: {output_dir}")
    print(f"{'='*60}\n")

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # Base model
    print("Loading base model...")
    dtype = torch.float16 if device != "cpu" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=dtype)
    model.config.use_cache = False

    # LoRA at requested rank
    lora_config = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_config)
    trainable, total = model.get_nb_trainable_parameters()
    model.print_trainable_parameters()

    # Dataset
    print("\nLoading dataset...")
    train_ds = Dataset.from_list(load_jsonl(TRAIN_DATA))
    val_ds   = Dataset.from_list(load_jsonl(VAL_DATA))
    train_ds = train_ds.map(lambda b: format_examples(b, tokenizer), batched=True, remove_columns=["messages"])
    val_ds   = val_ds.map(lambda b: format_examples(b, tokenizer),   batched=True, remove_columns=["messages"])
    print(f"Train: {len(train_ds)} | Val: {len(val_ds)}\n")

    # Training
    training_args = SFTConfig(
        output_dir=output_dir,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=LR,
        lr_scheduler_type="cosine",
        warmup_steps=2,
        fp16=False, bf16=False,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_steps=10,
        save_total_limit=1,
        report_to="none",
        dataloader_pin_memory=False,
        dataset_text_field="text",
        max_length=MAX_SEQ_LEN,
    )

    # Collect loss per epoch via callback
    epoch_logs = []

    from transformers import TrainerCallback

    class LossLogger(TrainerCallback):
        def on_evaluate(self, args, state, control, metrics=None, **kwargs):
            epoch_logs.append({
                "epoch": round(state.epoch),
                "eval_loss": round(metrics.get("eval_loss", 0), 4),
                "eval_accuracy": round(metrics.get("eval_mean_token_accuracy", 0), 4),
            })

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        callbacks=[LossLogger()],
    )

    print("Training...\n")
    train_result = trainer.train()

    # Save
    trainer.model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    # Measure adapter file size
    safetensors_path = os.path.join(output_dir, "adapter_model.safetensors")
    adapter_size_mb  = os.path.getsize(safetensors_path) / (1024 * 1024) if os.path.exists(safetensors_path) else 0

    # Save summary
    summary = {
        "rank": rank,
        "alpha": alpha,
        "trainable_params": trainable,
        "total_params": total,
        "trainable_pct": round(trainable / total * 100, 4),
        "train_loss_final": round(train_result.training_loss, 4),
        "adapter_size_mb": round(adapter_size_mb, 2),
        "epoch_logs": epoch_logs,
        "adapter_dir": output_dir,
    }

    results_path = os.path.join(results_dir, f"rank_{rank}.json")
    with open(results_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'='*60}")
    print(f"DONE — r={rank}")
    print(f"  Trainable params : {trainable:,}  ({summary['trainable_pct']}%)")
    print(f"  Final train loss : {summary['train_loss_final']}")
    print(f"  Final eval loss  : {epoch_logs[-1]['eval_loss'] if epoch_logs else 'n/a'}")
    print(f"  Adapter size     : {adapter_size_mb:.2f} MB")
    print(f"  Results saved    : {results_path}")
    print(f"{'='*60}\n")
    print(f"Then: python experiments/compare_ranks.py")


if __name__ == "__main__":
    main()
