# LLM Fine-Tuning Exploration

A hands-on exploration of fine-tuning large language models with LoRA and QLoRA: from first principles to a fine-tuned 7B model trained on a free GPU, with honest baselines and every result documented.

> **Start here: [FINE-TUNING-HANDBOOK.md](FINE-TUNING-HANDBOOK.md)**
> The complete guide and project report: fine-tuning, LoRA and QLoRA explained from zero, hardware requirements per approach and model size, the end-to-end workflow, all experiment results, repository guidelines, runbooks and troubleshooting.

---

## Results at a Glance

| Experiment | Model | Method | Hardware | Result |
|---|---|---|---|---|
| 1. Procedure assistant | Qwen2.5-0.5B-Instruct | LoRA r=16 | Mac M1 16 GB | 5.0/6.0 rubric score (PASS) on 10 held-out prompts |
| 2. Rank comparison | Qwen2.5-0.5B-Instruct | LoRA r=4 / 16 / 64 | Mac M1 16 GB | Eval loss 2.85 / 2.16 / 1.30; r=16 chosen as the efficiency default |
| 3. CartNest support-ticket classifier | Qwen2.5-7B-Instruct | QLoRA 4-bit NF4, r=16 | Kaggle T4 16 GB (free) | **33/40 (82%)** fully correct, see below |

**Experiment 3 in one table** (40 held-out tickets, exact match on intent, department and priority):

| Setup | System prompt | All three correct | Replies that re-ask for a given order number |
|---|---|---|---|
| Base 7B, short prompt | 72 tokens | 0/40 (0%) | 1 |
| Base 7B, full rulebook in the prompt | 663 tokens | 33/40 (82%) | 7 |
| **Fine-tuned 7B, short prompt** | **72 tokens** | **33/40 (82%)** | **0** |

Fine-tuning taught a private taxonomy and its rules into the model: the same short prompt went from 0% to 82%. It matched a prompt 9x longer on accuracy, and wrote better replies. Base vs fine-tuned, ticket by ticket: [practical/results/ECOMMERCE_RESULTS.md](practical/results/ECOMMERCE_RESULTS.md).

---

## Key Findings

- **Fine-tuning teaches behavior, not facts.** Use it for consistent formats, private taxonomies and business rules. Use RAG for knowledge that changes, such as product catalogs. ([Handbook 5](FINE-TUNING-HANDBOOK.md#5-ways-to-customize-an-llm))
- **A long prompt can match fine-tuning on accuracy, but not on cost or consistency.** ([Handbook 14.6](FINE-TUNING-HANDBOOK.md#146-results))
- **QLoRA makes a 7B model trainable on a free 16 GB GPU**; full fine-tuning would need over 100 GB. ([Handbook 9](FINE-TUNING-HANDBOOK.md#9-hardware-requirements-guide))
- **The Mac suits LoRA on small models and running quantized models**; the 7B QLoRA work runs on Kaggle. ([Handbook 9.5](FINE-TUNING-HANDBOOK.md#95-why-we-did-not-use-the-mac-for-qlora))
- **Most of the effort went into environment issues and dataset quality.** Every issue with its root cause and fix: [Handbook 16](FINE-TUNING-HANDBOOK.md#16-troubleshooting-and-lessons-learned).

---

## Quick Start

**Train and evaluate the 7B model on Kaggle (free T4 GPU, about 1 hour):**

1. Import [practical/kaggle_qlora.ipynb](practical/kaggle_qlora.ipynb) into a Kaggle notebook.
2. Settings: **Accelerator → GPU T4 x1** and **Internet → On**.
3. Run all cells top to bottom; each step explains what to check. Download `adapter_qlora.zip` and `ecommerce_eval.jsonl` from Step 7 before the session ends.
4. Locally, put `ecommerce_eval.jsonl` in `practical/results/` and run `python practical/evaluation/report_ecommerce.py` to regenerate the readable report.

Full runbook: [Handbook 15.3](FINE-TUNING-HANDBOOK.md#153-runbook-train-and-evaluate-the-7b-model-on-kaggle).

**Run the 0.5B model locally (Mac or any machine with Python 3.10+):**

```bash
git clone https://github.com/anees-rehman-brainx/fine-tunning-exploration.git
cd fine-tunning-exploration/practical
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python inference.py --adapter adapter_v1      # chat with the trained adapter; type quit to exit
```

Retraining and evaluation commands: [Handbook 15.4](FINE-TUNING-HANDBOOK.md#154-runbook-train-and-run-the-05b-model-on-a-mac).

---

## Repository Map

```
├── FINE-TUNING-HANDBOOK.md       The complete guide and project report (start here)
├── README.md                     This file
├── docs/                         Deeper study notes: fundamentals, LoRA, QLoRA, workflow, advanced curriculum
└── practical/
    ├── train_qlora.py                Exp. 3: 7B QLoRA training (Kaggle)
    ├── kaggle_qlora.ipynb            Exp. 3: notebook that runs everything on Kaggle
    ├── dataset_ecommerce/            Exp. 3: CartNest taxonomy, dataset generator, train/validation/test data
    ├── evaluation/
    │   ├── evaluate_ecommerce.py     Exp. 3: three-way evaluation (runs on Kaggle)
    │   ├── report_ecommerce.py       Exp. 3: builds ECOMMERCE_RESULTS.md from the evaluation output
    │   └── ...                       Exp. 1: baseline capture, rubric scoring, test prompts
    ├── results/
    │   ├── ECOMMERCE_RESULTS.md      Exp. 3: base vs fine-tuned, ticket by ticket
    │   ├── ecommerce_eval.jsonl      Exp. 3: raw evaluation output
    │   └── RESULTS.md                Exp. 1: before/after comparison
    ├── requirements-kaggle.txt       Exp. 3: pinned, verified library versions
    ├── train.py, inference.py        Exp. 1: 0.5B LoRA training and interactive chat (Mac)
    ├── dataset/, adapter_v1/         Exp. 1: procedure dataset and trained adapter
    ├── experiments/                  Exp. 2: rank comparison
    └── colab_qlora.ipynb             Legacy reference only
```

Every file, and which are current or legacy: [Handbook 15.1](FINE-TUNING-HANDBOOK.md#151-repository-map).

---

## Guidelines for Contributors

- All logic lives in scripts; notebooks only launch them. Fix on your machine, push, then `git pull` on Kaggle.
- Diagnose errors from the installed library's source before changing code.
- Keep library versions pinned once verified.
- Generate datasets with scripts; never train on or tune against the test set.
- **This repository is public: never commit client data, credentials or personal data.**
- Update this README and the handbook when an experiment completes.

Full guidelines: [Handbook 15.2](FINE-TUNING-HANDBOOK.md#152-repository-guidelines).
