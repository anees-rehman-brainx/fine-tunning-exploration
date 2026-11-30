#!/usr/bin/env python3
"""
QLoRA Training Script — runs on Kaggle T4 GPU (CUDA required)

Usage (from inside the Kaggle notebook):
    !python fine-tunning-exploration/practical/train_qlora.py

Output:
    /kaggle/working/adapter_qlora/
"""

import json
import os

# Must be set before torch is imported — restricts to single GPU
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MODEL_NAME  = "Qwen/Qwen2.5-7B-Instruct"
TRAIN_DATA  = "fine-tunning-exploration/practical/dataset_ecommerce/train.jsonl"
VAL_DATA    = "fine-tunning-exploration/practical/dataset_ecommerce/validation.jsonl"
OUTPUT_DIR  = "/kaggle/working/adapter_qlora"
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
    return {"text": [
        tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        for msgs in batch["messages"]
    ]}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available. This script requires a GPU.")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print(f"Device : {torch.cuda.get_device_name(0)}")
    print(f"Model  : {MODEL_NAME}")
    print(f"Output : {OUTPUT_DIR}\n")

    # 1. Tokenizer
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # 2. Load base model in 4-bit NF4
    print("Loading base model in 4-bit NF4...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb_config,
        device_map={"": 0},
    )
    model.config.use_cache = False
    torch.cuda.empty_cache()

    # 3. Prepare for k-bit training
    print("Preparing model for QLoRA...")
    model = prepare_model_for_kbit_training(model)

    # 4. Attach LoRA adapters
    print("Attaching LoRA adapters...")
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

    # 5. Dataset
    print("\nLoading dataset...")
    train_ds = Dataset.from_list(load_jsonl(TRAIN_DATA))
    val_ds   = Dataset.from_list(load_jsonl(VAL_DATA))
    train_ds = train_ds.map(lambda b: format_examples(b, tokenizer), batched=True, remove_columns=["messages"])
    val_ds   = val_ds.map(lambda b: format_examples(b, tokenizer),   batched=True, remove_columns=["messages"])
    print(f"Train: {len(train_ds)} | Val: {len(val_ds)}")

    # 6. Training config
    training_args = SFTConfig(
        output_dir=OUTPUT_DIR,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=LR,
        lr_scheduler_type="cosine",
        warmup_steps=2,
        fp16=True,
        bf16=False,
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

    # 7. Train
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

    # 8. Save adapter
    print(f"\nSaving adapter to {OUTPUT_DIR}...")
    trainer.model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print("Done. Download adapter_qlora/ from the Output panel on the right.")


if __name__ == "__main__":
    main()
