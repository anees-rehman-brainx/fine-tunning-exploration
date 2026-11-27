#!/usr/bin/env python3
"""
QLoRA Training Script — runs on Kaggle or Google Colab (CUDA GPU required)

This is the QLoRA version of train.py. The only differences are:
  1. BitsAndBytesConfig — loads base model in 4-bit NF4
  2. prepare_model_for_kbit_training — required before attaching LoRA
  3. bf16=True — Kaggle/Colab T4 supports BF16, unlike Mac MPS

Everything else (dataset format, LoRA config, SFTTrainer) is identical to train.py.

Usage (run inside the Kaggle or Colab notebook):
    python train_qlora.py

Output:
    /content/adapter_qlora/   — saved to local VM storage (download after training)
"""

import json
import os

import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MODEL_NAME  = "Qwen/Qwen2.5-7B-Instruct"
TRAIN_DATA  = "dataset/train.jsonl"
VAL_DATA    = "dataset/validation.jsonl"
OUTPUT_DIR  = "/content/adapter_qlora"
MAX_SEQ_LEN = 1024

LORA_R       = 16
LORA_ALPHA   = 32
LORA_DROPOUT = 0.05
LORA_TARGETS = ["q_proj", "v_proj"]

LR         = 2e-4
EPOCHS     = 3
BATCH_SIZE = 2
GRAD_ACCUM = 4

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def format_examples(batch, tokenizer):
    texts = []
    for msgs in batch["messages"]:
        text = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=False
        )
        texts.append(text)
    return {"text": texts}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available. This script must run on a GPU (Colab T4 or better).")

    print(f"\nDevice : cuda ({torch.cuda.get_device_name(0)})")
    print(f"Model  : {MODEL_NAME}")
    print(f"Output : {OUTPUT_DIR}\n")

    # ------------------------------------------------------------------
    # 1. Tokenizer
    # ------------------------------------------------------------------
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # ------------------------------------------------------------------
    # 2. QLoRA: load base model in 4-bit NF4
    # ------------------------------------------------------------------
    print("Loading base model in 4-bit NF4 (QLoRA)...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb_config,
        device_map="auto",
    )
    model.config.use_cache = False

    # ------------------------------------------------------------------
    # 3. QLoRA: prepare model for k-bit training (required step)
    # ------------------------------------------------------------------
    print("Preparing model for QLoRA training...")
    model = prepare_model_for_kbit_training(model)

    # ------------------------------------------------------------------
    # 4. LoRA adapters (identical to train.py)
    # ------------------------------------------------------------------
    print("Applying LoRA adapters...")
    lora_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        target_modules=LORA_TARGETS,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # ------------------------------------------------------------------
    # 5. Dataset (identical to train.py)
    # ------------------------------------------------------------------
    print("\nLoading and formatting dataset...")
    train_ds = Dataset.from_list(load_jsonl(TRAIN_DATA))
    val_ds   = Dataset.from_list(load_jsonl(VAL_DATA))

    train_ds = train_ds.map(
        lambda b: format_examples(b, tokenizer),
        batched=True, remove_columns=["messages"], desc="Formatting train"
    )
    val_ds = val_ds.map(
        lambda b: format_examples(b, tokenizer),
        batched=True, remove_columns=["messages"], desc="Formatting val"
    )

    print(f"Train: {len(train_ds)} | Val: {len(val_ds)}")

    # ------------------------------------------------------------------
    # 6. Training config
    # ------------------------------------------------------------------
    training_args = SFTConfig(
        output_dir=OUTPUT_DIR,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=LR,
        lr_scheduler_type="cosine",
        warmup_steps=2,
        fp16=False,
        bf16=True,              # BF16 enabled on Colab GPU (not available on Mac MPS)
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_steps=10,
        save_total_limit=1,
        report_to="none",
        dataset_text_field="text",
        max_length=MAX_SEQ_LEN,
    )

    # ------------------------------------------------------------------
    # 7. SFTTrainer (identical to train.py)
    # ------------------------------------------------------------------
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
    )

    # ------------------------------------------------------------------
    # 8. Train
    # ------------------------------------------------------------------
    print("\nStarting training...")
    print("Watch: train/loss going DOWN + eval/loss going DOWN = healthy\n")
    trainer.train()

    # ------------------------------------------------------------------
    # 9. Save adapter
    # ------------------------------------------------------------------
    print(f"\nSaving adapter to {OUTPUT_DIR} ...")
    trainer.model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print("Done. Adapter saved.")
    print("\nDownload the adapter_qlora/ folder from the Output panel.")


if __name__ == "__main__":
    main()
