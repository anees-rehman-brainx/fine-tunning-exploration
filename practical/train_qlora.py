#!/usr/bin/env python3
"""
QLoRA fine-tuning of Qwen2.5-7B-Instruct on the CartNest support-ticket dataset (single T4, CUDA required).

Usage (Kaggle):
    !python fine-tunning-exploration/practical/train_qlora.py

Output:
    $ADAPTER_DIR (default /kaggle/working/adapter_qlora)
"""

import json
import os
from pathlib import Path

# Must be set before torch is imported: SFTTrainer rejects nn.DataParallel on multi-GPU sessions
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

DATA_DIR = Path(__file__).resolve().parent / "dataset_ecommerce"
OUTPUT_DIR = os.environ.get("ADAPTER_DIR", "/kaggle/working/adapter_qlora")

MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
MAX_SEQ_LEN = 512  # longest example is ~250 tokens

LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

LR = 2e-4
EPOCHS = 3
BATCH_SIZE = 2
GRAD_ACCUM = 4


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available. This script requires a GPU.")

    print(f"Device : {torch.cuda.get_device_name(0)}")
    print(f"Model  : {MODEL_NAME}")
    print(f"Data   : {DATA_DIR}")
    print(f"Output : {OUTPUT_DIR}\n")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    print("Loading base model in 4-bit NF4...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,  # T4 (compute capability 7.5) has no bf16
            bnb_4bit_use_double_quant=True,
        ),
        device_map={"": 0},
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        target_modules=LORA_TARGETS,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    ))
    model.print_trainable_parameters()

    # prompt/completion format: TRL applies the chat template and computes loss on the completion only
    train_ds = Dataset.from_list(load_jsonl(DATA_DIR / "train.jsonl"))
    val_ds = Dataset.from_list(load_jsonl(DATA_DIR / "validation.jsonl"))
    print(f"Train: {len(train_ds)} | Val: {len(val_ds)}")

    training_args = SFTConfig(
        output_dir=OUTPUT_DIR,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=LR,
        lr_scheduler_type="cosine",
        warmup_steps=5,
        fp16=True,
        bf16=False,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_total_limit=1,
        logging_steps=5,
        report_to="none",
        max_length=MAX_SEQ_LEN,
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
    )

    # TRL casts LoRA weights to bf16 for quantized models; T4 has no bf16 and fp16 AMP needs fp32 weights
    for param in trainer.model.parameters():
        if param.requires_grad:
            param.data = param.data.float()
    print("Trainable param dtypes:", {str(p.dtype) for p in trainer.model.parameters() if p.requires_grad})

    print("\nStarting training...")
    trainer.train()

    print(f"\nSaving best adapter to {OUTPUT_DIR}...")
    trainer.model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print("Done.")


if __name__ == "__main__":
    main()
