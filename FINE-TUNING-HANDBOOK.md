# LLM Fine-Tuning Handbook

**From first principles to a fine-tuned 7B model: concepts, hardware, workflow, results and runbooks**

| | |
|---|---|
| **Repository** | [github.com/anees-rehman-brainx/fine-tunning-exploration](https://github.com/anees-rehman-brainx/fine-tunning-exploration) |
| **Document version** | 1.0 (draft) |
| **Last updated** | 2026-11-30 |
| **Owner** | Anees, BrainX Technologies |
| **Audience** | Engineers new to fine-tuning, technical leads, and anyone who will run or extend this repository |

```bash
git clone https://github.com/anees-rehman-brainx/fine-tunning-exploration.git
```

---

## How to Read This Document

This handbook is written so that someone who has never fine-tuned a model can read it top to bottom and finish able to run, explain and extend everything in this repository. Each chapter builds on the previous one.

| You are | Read | Time |
|---|---|---|
| **Manager or lead** wanting the outcome | [1. Executive Summary](#1-executive-summary), [5. Ways to Customize an LLM](#5-ways-to-customize-an-llm), [14. Experiment 3](#14-experiment-3-7b-qlora-cartnest-ticket-classifier-kaggle), [18. Recommendations](#18-recommendations-and-next-steps) | ~15 min |
| **Engineer new to fine-tuning** | Everything, in order | ~2-3 hours |
| **Operator** who needs to run or change the pipeline | [9. Hardware Requirements](#9-hardware-requirements-guide), [15. Repository Guide, Guidelines and Runbooks](#15-repository-guide-guidelines-and-runbooks), [16. Troubleshooting](#16-troubleshooting-and-lessons-learned) | ~45 min |

Conventions used throughout:

- **In this repo** boxes point to the exact files that implement what the chapter describes.
- Numbers are either **measured** (we ran it and recorded the output) or **estimated** (derived from a formula). Each one is labeled.
- Dates use YYYY-MM-DD.

---

## TL;DR

| | Experiment 1 | Experiment 2 | Experiment 3 |
|---|---|---|---|
| **What** | Procedure assistant | LoRA rank comparison | Support ticket classifier |
| **Model** | Qwen2.5-0.5B-Instruct | Qwen2.5-0.5B-Instruct | Qwen2.5-7B-Instruct |
| **Method** | LoRA (r=16) | LoRA (r=4, 16, 64) | QLoRA (4-bit NF4, r=16) |
| **Hardware** | Mac M1, 16 GB | Mac M1, 16 GB | Kaggle T4, 16 GB (free) |
| **Training time** | ~16 min (measured) | ~16 min per rank | *to be added from training logs* |
| **Result** | 5.0/6.0 rubric score, PASS | r=64 lowest eval loss (1.30); r=16 best efficiency | **33/40 (82%)** fully correct with a 72-token prompt, up from 0/40; ties the base model given the full 663-token rulebook (33/40) |

**Key conclusions:** fine-tuning reliably teaches a model *behavior* (output format, classification rules, tone). In Experiment 3 it taught a private taxonomy into a 7B model's weights: the same short prompt went from 0% to 82% fully correct, matching a prompt 9x longer, with far better reply drafts. It is the wrong tool for teaching *facts* that change, such as product catalogs, which belong in retrieval (RAG). QLoRA makes a 7B model trainable on a free 16 GB GPU.

---

## Table of Contents

**Part I: Foundations**
1. [Executive Summary](#1-executive-summary)
2. [What a Large Language Model Is](#2-what-a-large-language-model-is)
3. [How a Model Learns](#3-how-a-model-learns)
4. [The Life Stages of a Model](#4-the-life-stages-of-a-model)

**Part II: Ways to Customize an LLM**

5. [Ways to Customize an LLM](#5-ways-to-customize-an-llm)
6. [Fine-Tuning Approaches](#6-fine-tuning-approaches)

**Part III: The Techniques in Depth**

7. [LoRA](#7-lora)
8. [QLoRA](#8-qlora)
9. [Hardware Requirements Guide](#9-hardware-requirements-guide)

**Part IV: The End-to-End Workflow**

10. [The Fine-Tuning Workflow](#10-the-fine-tuning-workflow)

**Part V: What We Built**

11. [Project Objectives, Timeline and Environments](#11-project-objectives-timeline-and-environments)
12. [Experiment 1: 0.5B LoRA Procedure Assistant (Mac)](#12-experiment-1-05b-lora-procedure-assistant-mac)
13. [Experiment 2: LoRA Rank Comparison](#13-experiment-2-lora-rank-comparison)
14. [Experiment 3: 7B QLoRA CartNest Ticket Classifier (Kaggle)](#14-experiment-3-7b-qlora-cartnest-ticket-classifier-kaggle)

**Part VI: Running and Maintaining It**

15. [Repository Guide, Guidelines and Runbooks](#15-repository-guide-guidelines-and-runbooks)
16. [Troubleshooting and Lessons Learned](#16-troubleshooting-and-lessons-learned)
17. [Limitations, Risks and Compliance](#17-limitations-risks-and-compliance)
18. [Recommendations and Next Steps](#18-recommendations-and-next-steps)

**Appendices**

- [A. Glossary](#appendix-a-glossary)
- [B. Hyperparameter Cheat Sheet](#appendix-b-hyperparameter-cheat-sheet)
- [C. Data Formats](#appendix-c-data-formats)
- [D. CartNest Taxonomy](#appendix-d-cartnest-taxonomy)
- [E. Library Versions](#appendix-e-library-versions)
- [F. Project Commit History](#appendix-f-project-commit-history)
- [G. Further Reading](#appendix-g-further-reading)

---

# Part I: Foundations

## 1. Executive Summary

**Goal.** Build practical, in-house knowledge of fine-tuning large language models (LLMs): understand when it is the right tool, what hardware it needs, how to do it reliably, and how to measure whether it worked.

**What we did.** Three experiments, each building on the last:

1. **Experiment 1** fine-tuned a small model (Qwen2.5-0.5B, half a billion parameters) on a Mac to turn workplace situations into structured company procedures. It proved the full pipeline end to end: dataset, training, saving, evaluation and inference.
2. **Experiment 2** retrained the same model at three LoRA ranks (4, 16, 64) to measure how adapter size trades off against quality.
3. **Experiment 3** scaled up to a 7-billion-parameter model using QLoRA on a free Kaggle GPU, on a support-ticket classification task designed so the benefit of fine-tuning can be measured with exact-match scores against two baselines. With a short prompt, the base model got 0 of 40 test tickets right; the fine-tuned model got 33 of 40. The base model given the entire rulebook in its prompt (9x longer) also got 33 of 40, but its replies often asked customers for information they had already given, while the fine-tuned replies never did.

**What we learned.**

- **Fine-tuning teaches behavior, not facts.** It is the right choice for consistent output formats, private classification schemes and domain-specific judgment. It is the wrong choice for knowledge that changes, such as product catalogs or price lists. Those belong in retrieval (RAG). Often the best system uses both.
- **Hardware is the main constraint, and QLoRA removes most of it.** Full fine-tuning of a 7B model needs over 100 GB of GPU memory. QLoRA trains the same model in under 16 GB on a free GPU.
- **Library versions move fast and break things.** Most of the time spent on Experiment 3 went into environment issues (GPU precision support, multi-GPU quirks, library behavior changes). Every issue and its root cause is recorded in [Chapter 16](#16-troubleshooting-and-lessons-learned) so the next team does not repeat them.
- **A long, detailed prompt can match fine-tuning on accuracy, but not on cost or consistency.** In Experiment 3 the rulebook prompt tied the fine-tuned model on classification, while costing about 9x more input tokens per request and producing noticeably worse replies. Fine-tuning's advantage was behavior, exactly as the decision rule predicts.
- **Evaluation design matters as much as training.** A test set that leaks into training, or labels that contradict each other, produce scores that look good and mean nothing. [Chapter 10](#10-the-fine-tuning-workflow) covers how to avoid this.

**Recommendation.** Use fine-tuning when the requirement is a *behavior* that prompting cannot make reliable at scale. Pair it with RAG for facts. Start with QLoRA on a free or low-cost GPU; move to paid hardware only once data and evaluation are proven. See [Chapter 18](#18-recommendations-and-next-steps).

---

## 2. What a Large Language Model Is

An LLM does exactly one thing: **given some text, predict the next token.** Everything else (answering questions, writing code, following instructions) emerges from doing that one thing extremely well, one token at a time.

### 2.1 Tokens

Models do not read characters or words. They read **tokens**: chunks of text from a fixed vocabulary, usually 30,000 to 150,000 entries. Common words are one token; rare words are split into pieces.

```
"Fine-tuning is useful"  ->  ["Fine", "-t", "uning", " is", " useful"]  ->  [63716, 2385, 37202, 374, 5390]
```

The numbers are token IDs (real output of the Qwen2.5 tokenizer). Qwen2.5 models use a vocabulary of about 152,000 tokens. Token counts matter because **memory and time scale with sequence length**: our longest CartNest training example is 246 tokens (measured).

### 2.2 Embeddings

Each token ID is looked up in an **embedding table** and turned into a vector of numbers (3,584 numbers per token for Qwen2.5-7B). Similar meanings end up as similar vectors. This is where text becomes math.

### 2.3 The Transformer

The vectors pass through a stack of identical **transformer layers** (28 layers in Qwen2.5-7B, 24 in Qwen2.5-0.5B). Each layer has two parts:

```
                 ┌────────────────────────────────────────────┐
 token vectors → │ Self-attention: each token looks at the     │
                 │ earlier tokens and pulls in relevant context│
                 │   uses projections q_proj, k_proj, v_proj,  │
                 │   o_proj                                    │
                 ├────────────────────────────────────────────┤
                 │ Feed-forward network (MLP): transforms each │
                 │ token's vector independently                │
                 │   uses projections gate_proj, up_proj,      │
                 │   down_proj                                 │
                 └────────────────────────────────────────────┘ → next layer
```

- **Self-attention** lets the word "it" in "the parcel was late so it was refunded" connect to "parcel".
- **Causal masking** means a token can only look backwards, never at future tokens. That is what makes the model a next-token predictor.
- The named projections (`q_proj`, `v_proj` and so on) are large weight matrices. **They are exactly the layers LoRA attaches to** (Chapter 7), so remember these names.

### 2.4 Prediction

After the last layer, the final vector is converted into a score for every token in the vocabulary. The highest-probability token is chosen (or one is sampled), appended to the text, and the whole process repeats. This loop is called **generation** or **inference**.

### 2.5 Weights and Parameters

All of the model's knowledge and behavior lives in its **weights** (also called **parameters**): the numbers inside the embedding table and the projection matrices. "7B" means about 7 billion of them (Qwen2.5-7B has about 7.6 billion). Each weight takes 2 bytes in 16-bit precision, so a 7B model is about 15 GB just to hold in memory. This single fact drives most hardware decisions in [Chapter 9](#9-hardware-requirements-guide).

> **In this repo:** the deeper version of this chapter, with worked examples, is in [docs/01-fundamentals.md](docs/01-fundamentals.md), sections 1.1 to 1.7.

---

## 3. How a Model Learns

Training adjusts the weights so the model's predictions get closer to the examples we show it. One **training step** has four parts:

| Step | What happens | Plain meaning |
|---|---|---|
| 1. Forward pass | Run an example through the model and get predictions for each next token | "Take the test" |
| 2. Loss | Compare predictions with the real next tokens using **cross-entropy** | "Grade the test" (a single number; lower is better) |
| 3. Backpropagation | Work out, for every weight, which direction would have reduced the loss (the **gradient**) | "Find out what caused each mistake" |
| 4. Optimizer step | Nudge every trainable weight a small amount in that direction | "Study the mistakes" |

Key terms:

- **Learning rate (LR):** how big each nudge is. Too high and training becomes unstable; too low and nothing is learned. LoRA commonly uses about 2e-4 (0.0002); we use that in every experiment.
- **Optimizer (AdamW):** the algorithm that applies the nudges. It keeps two extra running averages per trainable weight, which costs memory (Chapter 9).
- **Batch:** how many examples are processed before one weight update. **Gradient accumulation** fakes a bigger batch on small GPUs by adding up gradients over several small batches before updating. We use batch 2 x accumulation 4 = **effective batch 8**.
- **Epoch:** one full pass over the training data. We train for 3 epochs.
- **Train loss vs validation loss:** train loss is measured on the examples being learned; validation (eval) loss is measured on held-out examples the model never trains on.

### Reading loss curves

| Train loss | Validation loss | Meaning | Action |
|---|---|---|---|
| Going down | Going down | Healthy learning | Keep going |
| Going down | Flat or rising | **Overfitting**: memorizing the training examples instead of learning the pattern | Stop earlier, add data, or reduce epochs |
| Flat and high | Flat and high | Underfitting: not learning | Raise LR, check data format, increase capacity (rank) |
| Spiking or NaN | Any | Unstable | Lower LR, check precision settings |

Our training scripts keep the checkpoint with the lowest validation loss (`load_best_model_at_end=True`), which protects against overfitting in later epochs.

> **In this repo:** loss explanations with numbers are in [docs/01-fundamentals.md](docs/01-fundamentals.md) sections 1.6 and 1.11. Real loss curves from our runs are in [Chapter 12](#12-experiment-1-05b-lora-procedure-assistant-mac) and [Chapter 13](#13-experiment-2-lora-rank-comparison).

---

## 4. The Life Stages of a Model

| Stage | What it is | Data | Who does it | Cost |
|---|---|---|---|---|
| **Pretraining** | Learns language and world knowledge by predicting the next token on trillions of tokens of text | Raw internet text, books, code | Model labs (Alibaba for Qwen, Meta for Llama) | Millions of USD, thousands of GPUs |
| **Instruction tuning** | Learns to follow instructions and chat | Curated question-and-answer pairs | Model labs | Large |
| **Preference tuning** | Learns which answers people prefer (helpful, safe) | Pairs of good vs bad answers | Model labs | Large |
| **Fine-tuning (our work)** | Adapts an already-capable model to a specific task, format or domain | Hundreds to thousands of task examples | Companies like us | Free to a few hundred USD |

**Base vs Instruct models.** Model labs usually publish two versions: a **Base** model (pretraining only, continues text but does not follow instructions well) and an **Instruct** model (also instruction-tuned, follows a chat format). We start from **Instruct** models because they already understand "system / user / assistant" conversations, so a few hundred examples are enough to teach a new task.

**Chat templates.** Instruct models expect conversations in a specific token format. Qwen2.5 uses:

```
<|im_start|>system
You are the CartNest support ticket classifier...<|im_end|>
<|im_start|>user
Subject: Order CN-12345 is late ...<|im_end|>
<|im_start|>assistant
{"intent_code": "SHIP-DELAY", ...}<|im_end|>
```

Training data and inference must use the **same** template, or the model sees a format at inference that it never trained on. The tokenizer's `apply_chat_template` function produces this format automatically; our scripts always use it.

---

# Part II: Ways to Customize an LLM

## 5. Ways to Customize an LLM

Fine-tuning is one of five tools. Choosing the wrong one is the most expensive mistake in this field, so this chapter comes before any technique.

### 5.1 The Five Options

| Option | How it works | Changes the model? | Good for | Cost to update |
|---|---|---|---|---|
| **Prompting** | Write clear instructions in the system prompt | No | Simple behavior, prototypes | Edit text, instant |
| **Few-shot prompting** | Include a few worked examples in the prompt | No | Showing a format the model can copy | Edit text, instant; longer prompts cost more per request |
| **RAG** (retrieval-augmented generation) | Search a document store and paste the relevant passages into the prompt | No | Facts, documents, catalogs, anything that changes | Add or edit documents, instant |
| **Tool calling** | The model calls APIs or databases for live data | No | Live data: order status, stock levels, prices | Change the API |
| **Fine-tuning** | Train the model's weights on examples | **Yes** | Consistent behavior, format, private taxonomies, domain judgment, shorter prompts | Retrain (minutes to hours) |

### 5.2 The Decision Rule

> **Facts belong in RAG or tools. Behavior belongs in fine-tuning.**

- A **fact** is something the model must *know* that can change: a product list, a policy document, today's exchange rate. If you fine-tune facts into a model, every change needs retraining, and the model will confidently produce outdated or invented facts (hallucinations) for anything it did not see.
- A **behavior** is something the model must *do* consistently: always reply in a strict JSON schema, always apply your priority rules, always write in your brand voice, always classify into your internal codes. Prompting can describe a behavior, but fine-tuning makes it reliable across thousands of requests, with a much shorter prompt.

Ask these questions in order:

1. Can a clear prompt do it reliably? **Use prompting.**
2. Does the model need information it does not have, or that changes? **Use RAG or tools.**
3. Does the model need to behave in a specific, consistent way that prompting cannot guarantee, at volume? **Fine-tune.**
4. Both 2 and 3? **Fine-tune for behavior and use RAG for facts.** This is the most common production pattern.

### 5.3 Where Fine-Tuning Wins: Industry Patterns

| Pattern | Why prompting or RAG is not enough |
|---|---|
| **Support ticket routing to internal codes** (help-desk platforms) | Private taxonomies and priority rules must be applied identically on every ticket; a long rulebook prompt costs latency and still drifts |
| **Medical coding** (clinical notes to billing codes) | Requires learned judgment about which code applies, not just looking codes up |
| **Structured extraction** (contracts, invoices, forms to strict JSON) | Output must be machine-parseable every time |
| **Brand or regulatory voice** | Style is learned from examples; it cannot be retrieved |
| **Smaller, cheaper models** | A fine-tuned 7B model can match a much larger general model on one narrow task, at a fraction of the serving cost |

### 5.4 Worked Example: Why We Did Not Fine-Tune a Product Catalog

During project planning we considered fine-tuning a model to map messy building-material orders ("50 bags OPC, 2 ton sariya 12mm") to internal SKU codes. We rejected it:

- One product can have dozens of names (for example "crusher run", "sub-base", "type 1", "MOT"). Across thousands of products there are effectively unlimited aliases.
- A fine-tuned model memorizes the aliases it saw. For an unseen alias it **guesses the nearest-sounding SKU**, which is a silent, costly error.
- Every new product or supplier name would require retraining.

The right design is a **hybrid**: an embedding search (RAG) over all known product names finds the candidate SKUs, and the model (optionally fine-tuned for parsing quantities, units and when to ask a clarifying question) formats the order. Facts in retrieval, behavior in the model.

This reasoning is why Experiment 3 uses a ticket-classification task instead: the taxonomy is small and fixed, and the value is in consistently applying rules, which is behavior.

> **In this repo:** a shorter comparison is in [docs/01-fundamentals.md](docs/01-fundamentals.md) section 1.9.

---

## 6. Fine-Tuning Approaches

"Fine-tuning" covers several techniques. They differ in **what gets trained**, **what objective is used**, and **what hardware is needed**.

### 6.1 By What Gets Trained

#### Full Fine-Tuning

Every weight in the model is trained.

- **How:** standard training; all ~7.6 billion weights of a 7B model receive gradients and optimizer state.
- **Hardware:** about **16 bytes per parameter** before activations (weights, gradients, and two AdamW states, in mixed precision). A 7B model needs roughly **112 GB or more**: several A100 80 GB or H100 GPUs.
- **Pros:** highest capacity to change the model.
- **Cons:** expensive; produces a full 15 GB copy of the model per task; higher risk of **catastrophic forgetting** (losing general skills).
- **Use when:** you have a large dataset, a big budget, and need deep changes (for example a new language).

#### PEFT: Parameter-Efficient Fine-Tuning

Freeze the original model and train a small number of new parameters. The output is a small **adapter** file that sits on top of the unchanged base model.

| Method | What is trained | Typical trainable share | Hardware (7B) | Notes |
|---|---|---|---|---|
| **LoRA** | Small low-rank matrices added beside existing weight matrices | 0.1% to 1% | ~16-20 GB (A10G, L4, RTX 4090) | The industry default. Chapter 7 |
| **QLoRA** | LoRA, with the frozen base stored in 4-bit | Same as LoRA | **~6-10 GB (T4 works)** | What we use for 7B. Chapter 8 |
| **DoRA** | LoRA variant that splits weights into magnitude and direction | Slightly more than LoRA | Similar to LoRA | Often slightly better quality; supported in PEFT |
| **Adapters (bottleneck)** | Small extra layers inserted inside each transformer layer | ~1-5% | Similar to LoRA | Older approach; adds inference latency |
| **Prefix tuning / prompt tuning** | Learnable "virtual tokens" prepended to the input | <0.1% | Lowest | Very cheap; weaker on complex tasks |
| **IA3** | Learned scaling vectors on activations | <0.05% | Lowest | Tiny adapters; less expressive |

All estimates assume short sequences (under 1,000 tokens) and small batches; the formulas are in [Chapter 9](#9-hardware-requirements-guide).

**Why LoRA and QLoRA are the default.** They train less than 1% of the weights, rarely lose quality compared with full fine-tuning on narrow tasks, add no inference latency once merged, and produce adapters of a few megabytes to a few hundred megabytes. One base model can serve many tasks by swapping adapters.

### 6.2 By Training Objective

| Objective | Data you need | What it teaches | Where it fits |
|---|---|---|---|
| **SFT** (supervised fine-tuning) | Input and ideal output pairs | "Given this, produce that" | **What we use.** The first step for almost every project |
| **RLHF** (reinforcement learning from human feedback) | Human preference rankings plus a reward model | Preferred style, safety | Complex and expensive; mostly used by model labs |
| **DPO** (direct preference optimization) | Pairs of a better and a worse answer to the same prompt | Prefer one style of answer over another | A simpler RLHF alternative; a natural next step after SFT |
| **ORPO** | Preference pairs | SFT and preference learning in one stage | Newer; fewer training runs |
| **Continued pretraining** | Large raw domain text | Domain vocabulary and knowledge | Large data and compute; rarely needed for business tasks |
| **Distillation** | Outputs of a large "teacher" model | Copy a big model's behavior into a small one | Useful for cutting serving cost |

Any objective can be combined with any training method: for example DPO with QLoRA.

### 6.3 Summary: Choosing an Approach

| Situation | Approach |
|---|---|
| Learning, prototypes, small models (under 3B) on a laptop | LoRA |
| 7B to 70B models on limited GPU memory | **QLoRA** |
| Maximum quality, large dataset, big budget | Full fine-tuning |
| You have good and bad examples and want to steer preferences | SFT first, then DPO |
| Many tasks on one base model | One LoRA adapter per task, swapped at serving time |

---

# Part III: The Techniques in Depth

## 7. LoRA

**LoRA (Low-Rank Adaptation)** was introduced by Hu et al. in 2021 ([Appendix G](#appendix-g-further-reading)). It is the technique behind every experiment in this repository.

### 7.1 The Core Idea

When a model is fine-tuned, each weight matrix `W` changes by some amount `ΔW`. Research showed that for adapting a model to a task, **`ΔW` has low "rank"**: it can be closely approximated by multiplying two much thinner matrices. So instead of learning `ΔW` directly, LoRA learns those two thin matrices and keeps `W` frozen.

```
Original layer:      y = W·x                     W is d_out x d_in, frozen
LoRA layer:          y = W·x + (α/r)·B·A·x        A is r x d_in, B is d_out x r, trainable

                ┌───────────────┐
           x ──►│  W (frozen)   │──────────────┐
           │    └───────────────┘              ▼
           │    ┌─────┐   ┌─────┐   × α/r     (+) ──► y
           └───►│  A  │──►│  B  │───────────────┘
                └─────┘   └─────┘
              r x d_in   d_out x r   (trainable, tiny)
```

- **`r` (rank)** is the width of the bottleneck, typically 4 to 64.
- **`B` starts at zero**, so at step one `B·A = 0` and the model behaves exactly like the original. Training then grows the adaptation from nothing, which keeps early training stable.

### 7.2 Worked Parameter Count

Take one attention matrix in Qwen2.5-7B: `q_proj` is 3,584 x 3,584.

| | Count |
|---|---|
| Full matrix `W` | 3,584 x 3,584 = **12,845,056** weights |
| LoRA at r=16: `A` (16 x 3,584) + `B` (3,584 x 16) | 16 x (3,584 + 3,584) = **114,688** weights |
| Share | **0.89%** of the matrix |

Across a whole model the general formula per adapted matrix is `r x (d_in + d_out)`. Our real configurations (calculated from the official model configs, and the 0.5B figure matches the training logs exactly):

| Configuration | Trainable parameters | Share of model |
|---|---|---|
| Qwen2.5-0.5B, r=16, `q_proj` + `v_proj` (Experiment 1) | 1,081,344 (measured) | 0.22% |
| Qwen2.5-7B, r=16, all 7 linear projections (Experiment 3) | 40,370,176 (calculated) | ~0.53% |

### 7.3 The Settings

| Setting | What it controls | Typical values | Our choice and why |
|---|---|---|---|
| **Rank `r`** | Capacity of the adapter: how complex a change it can learn | 4-64 | 16: the efficiency sweet spot found in Experiment 2 |
| **Alpha `α`** | Strength of the adapter. The update is scaled by `α / r` | `α = 2r` is a common convention | 32 (scale 2.0) |
| **Target modules** | Which weight matrices get adapters | Attention only (`q_proj`, `v_proj`) or all linear layers | 0.5B: `q_proj`, `v_proj` (light format change). 7B: all seven (`q/k/v/o_proj`, `gate/up/down_proj`), recommended by the QLoRA paper for best quality |
| **Dropout** | Randomly zeroes part of the adapter input during training to reduce overfitting | 0-0.1 | 0.05 |
| **Learning rate** | Step size; LoRA tolerates higher LRs than full fine-tuning | 1e-4 to 3e-4 | 2e-4 |

**Why `α / r` and not just `α`:** dividing by `r` keeps the update strength roughly constant when you change rank, so you can compare ranks fairly. That is why Experiment 2 kept `α = 2r` at every rank.

### 7.4 Saving, Loading and Merging

- **Saving** writes only the adapter (`adapter_model.safetensors` plus `adapter_config.json`). Our 0.5B adapter is about 4 MB; the 7B all-layer adapter is about 160 MB in fp32 (calculated: 40.4M parameters x 4 bytes). The base model is never copied.
- **Loading** at inference: load the base model, then `PeftModel.from_pretrained(base, adapter_dir)`.
- **Merging** (`merge_and_unload()`) adds `B·A` into `W` permanently, producing a normal model with no extra inference cost. You lose the ability to swap adapters, and you need enough memory to hold the full-precision model while merging.
- **Swapping:** one base model can serve many tasks by loading different adapters. PEFT can also turn an adapter off temporarily (`with model.disable_adapter():`), which our evaluation uses to compare base and fine-tuned outputs with one model in memory.

### 7.5 LoRA Hardware

LoRA keeps the full base model in 16-bit (2 bytes per parameter) and adds a small trainable part:

```
LoRA memory ≈ (2 bytes x model parameters)            frozen base in fp16/bf16
            + (16 bytes x trainable parameters)        adapter weights, gradients, AdamW states
            + activations                              grows with batch size x sequence length
            + ~0.5-1 GB framework overhead
```

For a 7B model: about 15 GB of frozen weights alone, so **about 16-20 GB in practice**: a 24 GB GPU (A10G, L4, RTX 3090/4090). For a 0.5B model: about 1 GB of weights; we measured about 3 GB in use on the Mac. Full tables are in [Chapter 9](#9-hardware-requirements-guide).

> **In this repo:** [docs/02-lora.md](docs/02-lora.md) has the full derivation. LoRA is configured in [practical/train.py](practical/train.py) (0.5B) and [practical/train_qlora.py](practical/train_qlora.py) (7B). Rank evidence is in [Chapter 13](#13-experiment-2-lora-rank-comparison).

---

## 8. QLoRA

**QLoRA (Quantized LoRA)** was introduced by Dettmers et al. in 2023 ([Appendix G](#appendix-g-further-reading)). It is LoRA with one change: **the frozen base model is stored in 4 bits instead of 16.** That cuts the largest memory cost by about 4x, which is what lets a 7B model train on a 16 GB GPU.

### 8.1 Number Formats

| Format | Bytes per weight | Range and precision | Where it is used |
|---|---|---|---|
| **FP32** | 4 | Huge range, high precision | Optimizer states, LoRA weights during training |
| **FP16** | 2 | Smaller range (overflow risk), good precision | Compute on older GPUs such as the T4 |
| **BF16** | 2 | FP32's range, lower precision; more stable for training | Compute on newer GPUs (NVIDIA Ampere and later). **Not supported by the T4** |
| **INT8** | 1 | 256 levels | 8-bit inference and training |
| **INT4 / NF4** | 0.5 | 16 levels | The frozen base model in QLoRA |

### 8.2 How Quantization Works

Quantization maps each weight to one of a small number of levels. With 4 bits there are only 16 levels, so the choice of levels matters:

- **Uniform INT4** spaces the 16 levels evenly. But model weights are not spread evenly: most are close to zero (a bell-shaped, roughly normal distribution). Even spacing wastes levels on rare large values and loses precision where most weights sit.
- **NF4 (NormalFloat4)** places the 16 levels according to the normal distribution: dense near zero, sparse at the edges. Each level is used about equally often, which preserves much more information in the same 4 bits.
- **Block-wise scaling:** weights are quantized in small blocks (typically 64), each with its own scale constant, so one outlier does not distort the whole matrix.
- **Double quantization:** the per-block scale constants are themselves quantized, saving about 0.37 bits per parameter (about 3 GB on a 65B model, according to the QLoRA paper).

### 8.3 The Dequantize-Compute Cycle

The 4-bit weights are **storage only**. During each forward and backward pass:

```
4-bit NF4 weight ──dequantize──► 16-bit weight (temporary) ──► matrix multiply in fp16/bf16 ──► discard
                                                      ▲
                                 LoRA adapter (fp32, trainable) adds its update here
```

Gradients flow through the dequantized base weights into the LoRA matrices. The base is never updated, so its quantization error never accumulates. This is why "4-bit model" does **not** mean "4-bit training": the trainable adapter and all compute are in 16 or 32 bits.

**Paged optimizers** (a QLoRA paper feature) move optimizer state to CPU memory during memory spikes. They need CUDA, and we do not use them; our runs fit without them.

### 8.4 What Lives Where: Our 7B on a Kaggle T4 (estimated)

| Component | Precision | Approximate size | Calculation |
|---|---|---|---|
| Transformer linear layers (frozen) | NF4 4-bit | ~3.4 GB | ~6.5B params x ~0.52 bytes (4 bits + scale constants) |
| Embeddings and output head (frozen) | FP16 | ~2.2 GB | 2 x 152,064 vocab x 3,584 x 2 bytes; bitsandbytes leaves these unquantized |
| LoRA adapter weights | FP32 | ~0.16 GB | 40.4M x 4 bytes |
| LoRA gradients | FP32 | ~0.16 GB | 40.4M x 4 bytes |
| AdamW states (2 per parameter) | FP32 | ~0.32 GB | 40.4M x 8 bytes |
| Activations (gradient checkpointing on, batch 2, ≤512 tokens) | FP16 | ~1-2 GB | Includes vocabulary-sized logits for the loss |
| CUDA context and allocator overhead | | ~0.5-1 GB | |
| **Total** | | **~8-9 GB of 16 GB** | Measured: the 2026-11-30 run fit on the 16 GB T4; exact peak not recorded yet |

Gradient checkpointing (enabled automatically by `prepare_model_for_kbit_training`) saves memory by recomputing activations during the backward pass instead of storing them, at the cost of about 20-30% more compute time.

### 8.5 GPU Precision Compatibility

The QLoRA paper and most tutorials use **BF16**. BF16 needs NVIDIA compute capability 8.0 or higher (A100, A10G, L4, RTX 30/40 series, H100). The **T4 is compute capability 7.5**, so on Kaggle we must use:

- `bnb_4bit_compute_dtype=torch.float16` (compute in FP16, not BF16)
- `fp16=True, bf16=False` in the trainer (FP16 mixed precision with loss scaling)
- **LoRA weights in FP32**: FP16 mixed precision refuses to unscale FP16 or BF16 gradients. Our script casts the trainable weights back to FP32 after the trainer is created, because TRL 1.19 casts them to BF16 for quantized models ([Chapter 16](#16-troubleshooting-and-lessons-learned), issue 9).

Skipping any of these produces the errors listed in Chapter 16. On an Ampere or newer GPU you can switch all three to BF16.

### 8.6 LoRA vs QLoRA

| | LoRA | QLoRA |
|---|---|---|
| Frozen base precision | FP16/BF16 (2 bytes) | NF4 (0.5 bytes) |
| Memory for 7B | ~16-20 GB | ~6-10 GB |
| Training speed | Faster | ~20-40% slower (dequantization on every pass) |
| Quality | Reference | Very close to LoRA on most tasks (QLoRA paper) |
| Hardware support | Any PyTorch backend: CUDA, Apple MPS, CPU | Best on NVIDIA CUDA; see the Mac notes in 9.5 |
| Use when | The model fits in 16-bit | The model does not fit in 16-bit |

**Rule of thumb:** use LoRA if the 16-bit model fits comfortably in GPU memory; otherwise use QLoRA. For us: 0.5B used LoRA on the Mac; 7B used QLoRA on a T4.

### 8.7 The Code Difference

QLoRA is three additions to a LoRA script. Everything else (`LoraConfig`, `get_peft_model`, `SFTTrainer`) is identical:

```python
from transformers import BitsAndBytesConfig
from peft import prepare_model_for_kbit_training

bnb_config = BitsAndBytesConfig(                    # 1. describe the 4-bit storage
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,           #    bfloat16 on Ampere or newer
    bnb_4bit_use_double_quant=True,
)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME, quantization_config=bnb_config,     # 2. load the base model in 4-bit
    device_map={"": 0},
)
model = prepare_model_for_kbit_training(model)      # 3. enable gradient checkpointing, fp32 norms
```

> **In this repo:** [docs/03-qlora.md](docs/03-qlora.md) explains each step in more depth. The working implementation is [practical/train_qlora.py](practical/train_qlora.py).

---

## 9. Hardware Requirements Guide

### 9.1 The Memory Formulas

Training memory is the sum of four things. Bytes per parameter for each approach:

| Component | Full fine-tuning | LoRA | QLoRA |
|---|---|---|---|
| Model weights | 2 (fp16) + 4 (fp32 master copy) | 2 (fp16, frozen) | ~0.55 (NF4, frozen) |
| Gradients | 2-4 per parameter | 4 per **trainable** parameter only | 4 per trainable parameter only |
| Optimizer (AdamW) | 8 per parameter | 8 per **trainable** parameter only | 8 per trainable parameter only |
| Activations | Grows with batch x sequence length | Same | Same (reduced by gradient checkpointing) |
| **Rule of thumb** | **~16 bytes x parameters** + activations | **~2 bytes x parameters** + ~1-4 GB | **~0.6 bytes x parameters** + ~2-4 GB |

Inference only needs the weights plus the **KV cache** (memory that grows with conversation length): about 2 bytes per parameter in fp16, or about 0.6 bytes in 4-bit.

### 9.2 Model Size by Approach

Estimated GPU memory for training with sequences of 512 tokens or fewer, batch size 1-2, LoRA rank 16, and gradient checkpointing on. Estimates come from the formulas above; the measured cells are marked.

| Model size | Full fine-tuning | LoRA | QLoRA | Inference FP16 | Inference 4-bit |
|---|---|---|---|---|---|
| **0.5B** | ~8-10 GB | ~2-4 GB (**~3 GB measured on M1**) | ~1-2 GB | ~1 GB | ~0.5 GB |
| **1.5B** | ~24-28 GB | ~4-6 GB | ~2-3 GB | ~3 GB | ~1 GB |
| **3B** | ~48-55 GB | ~8-10 GB | ~3-5 GB | ~6 GB | ~2 GB |
| **7B** | ~112-130 GB | ~16-20 GB | ~6-10 GB (**fit on a 16 GB T4, measured**) | ~15 GB | ~5 GB |
| **13B** | ~210-240 GB | ~28-32 GB | ~10-14 GB | ~26 GB | ~8 GB |
| **70B** | ~1,100+ GB | ~145-160 GB | ~40-48 GB | ~140 GB | ~40 GB |

Cheapest hardware that fits each cell:

| Model size | Full fine-tuning | LoRA | QLoRA | Inference 4-bit |
|---|---|---|---|---|
| 0.5B | T4 16 GB | **Mac M1 16 GB** (what we used), T4 | T4 | Any laptop |
| 1.5B | A100 40 GB | T4; Mac (tight) | T4 | Any laptop |
| 3B | A100 80 GB | T4 | T4 | Laptop with 8 GB or more |
| 7B | 2+ A100 80 GB with sharding (DeepSpeed/FSDP) | 24 GB GPU (A10G, L4, RTX 4090) | **T4 16 GB** (what we used) | Mac with 16 GB (GGUF via Ollama) |
| 13B | 4+ A100 80 GB | A100 40 GB | T4 (tight); 24 GB GPU (comfortable) | 16 GB GPU or Mac with 32 GB |
| 70B | Multi-node cluster | 2+ A100 80 GB | A100 80 GB or 48 GB GPU | 48 GB+ GPU or Mac with 64 GB+ |

Longer sequences or bigger batches raise the activation term; if training runs out of memory, reduce batch size first (and raise gradient accumulation to keep the effective batch the same).

### 9.3 Hardware Catalogue

| Hardware | Memory | Compute capability | BF16 | Access | Can run |
|---|---|---|---|---|---|
| **NVIDIA T4** | 16 GB | 7.5 (Turing) | **No** (FP16 only) | **Free** on Kaggle and Google Colab (weekly quotas apply) | QLoRA up to ~13B, LoRA up to ~3B |
| NVIDIA L4 | 24 GB | 8.9 (Ada) | Yes | Colab paid tiers, Google Cloud | LoRA 7B, QLoRA up to ~20B |
| NVIDIA A10G | 24 GB | 8.6 (Ampere) | Yes | AWS (g5 instances), Hugging Face | LoRA 7B, QLoRA up to ~20B |
| RTX 3090 / 4090 | 24 GB | 8.6 / 8.9 | Yes | Workstations | LoRA 7B, QLoRA up to ~20B |
| NVIDIA A100 | 40 or 80 GB | 8.0 (Ampere) | Yes | Cloud providers, Colab paid | QLoRA 70B (80 GB), full FT of small models |
| NVIDIA H100 | 80 GB | 9.0 (Hopper) | Yes, plus FP8 | Cloud providers | Everything above, fastest |
| **Apple M1, 16 GB** (our Mac) | 16 GB shared with the OS (~12 GB usable) | n/a (Metal / MPS) | Not used | Local | LoRA on small models; 4-bit inference of 7B. See 9.5 |

Cloud prices change frequently and differ by provider and region, so they are not listed here; check the provider's current pricing before planning paid runs. Our three experiments cost **USD 0** (a personal Mac and Kaggle's free tier).

### 9.4 Our Measurements

| Run | Hardware | Memory used | Time |
|---|---|---|---|
| Experiment 1: 0.5B LoRA r=16, 167 examples, 3 epochs | Mac M1 16 GB (MPS) | ~3 GB (measured) | ~16 min (measured) |
| Experiment 2: 0.5B LoRA at r=4 and r=64 | Mac M1 16 GB | Similar to Experiment 1 | ~16 min per rank |
| Experiment 3: 7B QLoRA r=16 all-linear, 200 examples, 3 epochs | Kaggle T4 16 GB | Fit within 16 GB (exact peak not recorded; estimate 8-9 GB) | Not recorded (estimate 30-45 min) |

### 9.5 Why We Did Not Use the Mac for QLoRA

This question comes up often, so here is the full answer, checked on 2026-11-30.

**What is true today.** bitsandbytes, the library that provides QLoRA's 4-bit layers, **does include an Apple Silicon (MPS) backend** in version 0.50.2. We confirmed this by inspecting the official macOS wheel: it registers 4-bit quantize, dequantize and matrix-multiply operations for the `mps` device. So "QLoRA cannot run on a Mac" is no longer strictly true. However:

1. **On our macOS version it runs the slow path.** The bitsandbytes source states that its optimized Metal kernels load only on **macOS 26 or newer**. On older macOS, it falls back to pure-PyTorch implementations. Our Mac runs **macOS 15.7.3**, so 4-bit operations would use the fallback, which is much slower.
2. **Memory headroom is thin.** The M1 has 16 GB of *unified* memory shared with macOS and every open app, leaving about 12 GB for training. A 7B QLoRA run needs an estimated 8-9 GB, which leaves little margin for activation spikes.
3. **Raw speed.** The T4 has dedicated FP16 tensor cores built for this workload. An M1 GPU is far slower for training; even our 0.5B LoRA run took 16 minutes on the Mac.
4. **The CUDA path is the reference path.** QLoRA was designed and validated on NVIDIA GPUs, and nearly all documentation, examples and issue reports assume CUDA. MPS mixed-precision training is less mature.
5. **Team reproducibility.** Every team member can open the same Kaggle notebook and get identical hardware for free, instead of results depending on whose laptop ran the job.

We have **not** tested bitsandbytes QLoRA training on the Mac. Treat it as possible but unverified.

**The Mac-native alternative.** Apple's **MLX** framework (the `mlx-lm` package) supports LoRA, including on 4-bit quantized models (QLoRA-style), natively on M-series chips. It is a different toolchain from the Hugging Face stack used in this repo, so scripts and adapters are not directly interchangeable. It is a reasonable option for local experiments; we have not tested it.

**What the Mac is good for:**

| Task | Works on the Mac? |
|---|---|
| LoRA on models up to ~1.5B | Yes (Experiment 1 and 2) |
| QLoRA on 7B with the Hugging Face stack | Possible with bitsandbytes 0.50+, slow on macOS older than 26, untested by us |
| LoRA or QLoRA via MLX | Supported by MLX, untested by us |
| Running a fine-tuned 7B model | Yes, after merging the adapter and converting to a 4-bit GGUF file for Ollama or llama.cpp (about 5 GB). See [15.6](#156-runbook-use-the-trained-adapter) |

These library capabilities change quickly. Re-check the bitsandbytes and MLX documentation before relying on this section.

---

# Part IV: The End-to-End Workflow

## 10. The Fine-Tuning Workflow

This is the general, reusable process. Every experiment in Part V follows it.

```mermaid
flowchart LR
    A[1. Define task<br/>and success metric] --> B[2. Design and<br/>build dataset]
    B --> C[3. Choose model<br/>and hardware]
    C --> D[4. Capture<br/>baseline]
    D --> E[5. Configure<br/>and train]
    E --> F[6. Evaluate on<br/>held-out test set]
    F -->|not good enough| B
    F -->|good| G[7. Deploy<br/>and monitor]
```

### Step 1: Define the Task and the Success Metric

Write down, before any code:

- **Input and output:** exactly what goes in and what must come out. Example: "support email in, JSON with intent code, priority, department and reply draft out."
- **Why fine-tuning:** apply the decision rule in [Chapter 5](#5-ways-to-customize-an-llm). If the honest answer is "the model needs facts", stop and use RAG.
- **The metric:** how success will be measured, decided now, not after seeing results. Prefer **exact, automatic metrics** (exact match on a label, valid JSON) over subjective rubrics. Experiment 1 used a keyword rubric and learned its limits; Experiment 3 uses exact match.

### Step 2: Design and Build the Dataset

The dataset is the most important part. A good dataset with default settings beats a bad dataset with perfect settings.

**Format.** Training data is JSONL (one JSON object per line). Two common shapes, both supported by TRL's `SFTTrainer`:

| Format | Structure | Loss is computed on | We use it in |
|---|---|---|---|
| Conversational "messages" | `{"messages": [system, user, assistant]}` | The whole conversation by default | Experiment 1 |
| **Prompt-completion** | `{"prompt": [system, user], "completion": [assistant]}` | **Only the completion** (TRL default for this format) | Experiment 3 |

Training only on the completion is usually better: the model spends its capacity learning the answers instead of memorizing the system prompt and the questions. Full examples are in [Appendix C](#appendix-c-data-formats).

**Size.** For teaching a narrow behavior with LoRA, a few hundred high-quality examples is often enough (we used 167 and 200). More varied examples beat more repetitive ones.

**Quality checklist** (every item below caused a real bug in this project; see [Chapter 16](#16-troubleshooting-and-lessons-learned)):

- [ ] **Labels never contradict each other.** Two near-identical inputs must not have different correct answers. Write the labeling rules down and generate labels from them.
- [ ] **Outputs contain only information the input supports.** If the ticket has no customer name, the reply must not invent one, or the model learns to hallucinate names.
- [ ] **Every class is represented**, including rare ones and edge cases.
- [ ] **No duplicates**, especially across splits.
- [ ] **Consistent style** in every output (the model copies inconsistency too).

**Splits.**

| Split | Purpose | Our sizes (Exp. 3) |
|---|---|---|
| **Train** | What the model learns from | 200 |
| **Validation** | Measured during training to detect overfitting and pick the best epoch | 25 |
| **Test** | Used **once**, after training, for the final score. Never trained on, never tuned against | 40 |

**Avoid leakage.** If test examples are copies or close paraphrases of training examples, the test measures memorization, not learning. Our Experiment 3 test set is hand-written with wording, products, customer names and promo codes that never appear in training, and the generator **checks this automatically** before writing any file.

**Synthetic vs real data.** We generated data from templates (synthetic) because no real data could be used in a public repo. Synthetic data is fast and safe but less varied than reality. For production, use real (anonymized, approved) data, and keep a real-data test set even if training data is synthetic.

### Step 3: Choose the Model and Hardware

- **Start from an Instruct model** in the right size class. Smaller trains faster and is cheaper to serve; larger handles harder reasoning.
- Pick the approach and hardware from [Chapter 9](#9-hardware-requirements-guide): estimate memory first, then choose the cheapest hardware that fits.
- Check the **license** of the base model for commercial use. Qwen2.5-0.5B and Qwen2.5-7B are released under the Apache 2.0 license (check the model card for each size, as some Qwen sizes use a different license).

### Step 4: Capture a Baseline

Run the **untrained** model on the test set first and save the outputs. Without a baseline, there is no way to show that fine-tuning helped. Experiment 3 goes further with two baselines: the base model with a short prompt, and the base model with the entire rulebook in the prompt (the strongest prompting-only alternative).

### Step 5: Configure and Train

Start with standard settings ([Appendix B](#appendix-b-hyperparameter-cheat-sheet)): LoRA r=16, alpha=32, learning rate 2e-4, 3 epochs, effective batch 8. While training, watch for:

- The **trainable parameter count** printed at start matches your expectation (Chapter 7.2).
- **Train loss** falls; **validation loss** falls or flattens. Rising validation loss means overfitting (Chapter 3).
- No precision errors (Chapter 8.5).

Change one setting at a time between runs and record each run's settings and results (this is what Experiment 2 does for rank).

### Step 6: Evaluate

- Run the **same test set** through the baseline(s) and the fine-tuned model.
- Use the metric chosen in Step 1. Report every number, including where the fine-tuned model is worse.
- **Read the failures.** The list of wrong answers usually shows what data to add next.
- If results are not good enough, go back to Step 2: data fixes almost always beat hyperparameter tuning.

### Step 7: Deploy and Monitor

| Option | How | When |
|---|---|---|
| Base model + adapter | Load base, attach adapter at runtime | Development; several adapters on one base |
| Merged model | `merge_and_unload()`, save as a normal model | Production with a single task |
| GGUF + Ollama / llama.cpp | Merge, convert, quantize to 4-bit | Laptops, Macs, CPU servers |
| vLLM or TGI server | Serve the merged model (vLLM can also serve LoRA adapters directly) | High-throughput production APIs |

After deployment, sample real inputs and outputs regularly, add the failures to the dataset, and retrain. Version every adapter with the dataset version and settings that produced it.

### The Toolchain

| Library | Role in our pipeline |
|---|---|
| **PyTorch** | The deep learning engine: tensors, GPU execution, automatic gradients |
| **Transformers** (Hugging Face) | Downloads and runs pretrained models and tokenizers (`AutoModelForCausalLM`, `AutoTokenizer`) |
| **PEFT** | Adds LoRA adapters (`LoraConfig`, `get_peft_model`, `PeftModel`, `prepare_model_for_kbit_training`) |
| **TRL** | The supervised fine-tuning trainer (`SFTTrainer`, `SFTConfig`): applies chat templates, masks the loss, runs the training loop |
| **Datasets** | Loads JSONL into efficient dataset objects |
| **Accelerate** | Device placement and mixed precision under the hood of the trainer |
| **bitsandbytes** | 4-bit NF4 quantization for QLoRA (`BitsAndBytesConfig`) |

Exact versions are in [Appendix E](#appendix-e-library-versions).

> **In this repo:** [docs/04-training-workflow.md](docs/04-training-workflow.md) is a command-level version of this chapter written during Experiment 1.

---

# Part V: What We Built

## 11. Project Objectives, Timeline and Environments

### 11.1 Objectives

1. Understand fine-tuning from first principles, documenting each concept only after it was explained and verified.
2. Build a working end-to-end pipeline on available hardware.
3. Measure the effect of key settings with controlled experiments.
4. Scale to a production-sized (7B) model on free hardware.
5. Leave a reproducible, documented repository that any team member can run and extend.

### 11.2 Timeline

| Date | Phase | Outcome | Commits |
|---|---|---|---|
| 2026-11-10 | Setup and foundations | Repository, working rules, learning notes on LLM fundamentals and LoRA | `2309edf` to `88bac99` |
| 2026-11-23 | Documentation structure | Learning notes split into per-phase files under `docs/` | `f6593c3`, `de53549` |
| 2026-11-24 | **Experiment 1** | 0.5B LoRA procedure assistant trained on the Mac, evaluated at 5.0/6.0 | `6df6489`, `52a11ca` |
| 2026-11-25 | **Experiment 2** | LoRA rank comparison at r=4, 16, 64 | `ea96cd7` |
| 2026-11-26 | QLoRA study | QLoRA notes rewritten, advanced curriculum planned | `956acb0` |
| 2026-11-27 | QLoRA tooling | First Kaggle and Colab QLoRA scripts | `d9ee5e0` |
| 2026-11-30 | Kaggle stabilization | Root-caused and fixed GPU, precision and library issues; training runs on the T4 | `d957ff6` to `39ec909` |
| 2026-11-30 | **Experiment 3** | CartNest dataset, completion-only training, 3-way evaluation, documented notebook | `3f50d2c`, `00e6624`, `d18ce80` |
| 2026-11-30 | Experiment 3 results | Kaggle run evaluated: fine-tuned 33/40 vs rulebook prompt 33/40 vs short-prompt base 0/40; results report and this handbook | this commit |

The complete list is in [Appendix F](#appendix-f-project-commit-history).

### 11.3 Environments

| Environment | Used for | Why |
|---|---|---|
| **MacBook, Apple M1, 16 GB, macOS 15** | Experiments 1 and 2 (0.5B LoRA), documentation, dataset generation, CPU smoke tests | Local and fast for small models; see 9.5 for why not 7B |
| **Kaggle notebook, NVIDIA T4 16 GB** | Experiment 3 (7B QLoRA) | Free, CUDA, enough memory for 7B QLoRA, identical for every team member |
| Google Colab | Considered; a reference notebook exists (`practical/colab_qlora.ipynb`) | Also free T4, but sessions are shorter and less predictable; Kaggle was chosen |

---

## 12. Experiment 1: 0.5B LoRA Procedure Assistant (Mac)

**Date:** 2026-11-24. **Status:** complete.

### 12.1 Task

An **Organizational Procedure Assistant** for a software company: given a plain-text workplace situation, return a structured procedure with issue type, severity, numbered steps, escalation triggers and documentation requirements.

```
Input:  "The website went offline 5 minutes ago. All 500 users are locked out."
Output: ISSUE TYPE: Production Outage (P1)
        SEVERITY: Critical
        1. ...numbered procedure...
        ESCALATION: ...
        DOCUMENTATION REQUIRED: ...
```

### 12.2 Setup

| Item | Value |
|---|---|
| Base model | Qwen2.5-0.5B-Instruct (494M parameters) |
| Method | LoRA, r=16, alpha=32, dropout 0.05, targets `q_proj`, `v_proj` |
| Trainable parameters | 1,081,344 (0.22%) |
| Dataset | 167 train / 30 validation, chat "messages" format, 12 issue types (production outage, post-deploy bug, security incident, client escalation, scope change, deadline at risk, key developer leaving, overdue invoice, client onboarding, performance issue, QA failure, HR conflict), plus mixed multi-issue cases |
| Training | 3 epochs, LR 2e-4, batch 2 x accumulation 4, max length 1,024 |
| Hardware | Mac M1 16 GB, MPS backend, ~16 minutes |
| Evaluation | 10 held-out prompts, scored by 6 keyword checks |

### 12.3 Results (measured)

Training:

| Epoch | Train loss | Eval loss | Token accuracy |
|---|---|---|---|
| 1 | 3.285 → 2.921 | 2.676 | 46.8% |
| 2 | 2.619 → 2.360 | 2.238 | 54.2% |
| 3 | 2.254 → 2.202 | 2.162 | 55.9% |

Both losses fell every epoch: no overfitting.

Evaluation, **5.0 / 6.0 average, 10/10 prompts scored 5 or more (PASS)**:

| Check | Score |
|---|---|
| Has "ISSUE TYPE:" | 10/10 |
| Has "SEVERITY:" | 10/10 |
| Mentions escalation | 10/10 |
| Mentions documentation | 10/10 |
| Has numbered steps | 10/10 |
| Uses role abbreviations (AM, CTO, PM) | 0/10 |

Qualitative change: the base model wrote generic markdown and rated **every** situation "High" severity; the fine-tuned model used the company's structure, differentiated Critical / High / Medium, and always included escalation and documentation sections.

### 12.4 Limitations and Lessons

- **The rubric checked keywords, not correctness.** A response can contain "SEVERITY:" with the wrong severity and still score. The 0/10 role score was a scorer limitation (the model wrote full role names like "HR department" instead of abbreviations). This is why Experiment 3 uses exact-match scoring.
- **Only 10 test prompts:** directionally useful, not statistically strong.
- **A 7B base model already writes decent procedures**, so this task would not clearly show fine-tuning's value at larger scale. This motivated a different task for Experiment 3.

> **In this repo:** full side-by-side outputs for all 10 prompts are in [practical/results/RESULTS.md](practical/results/RESULTS.md). Code: [practical/train.py](practical/train.py), [practical/evaluation/](practical/evaluation/), adapter in [practical/adapter_v1/](practical/adapter_v1/).

---

## 13. Experiment 2: LoRA Rank Comparison

**Date:** 2026-11-25. **Status:** complete.

**Question:** how does LoRA rank affect quality and adapter size? Everything was held constant (Experiment 1 dataset, 3 epochs, LR 2e-4, `α = 2r` so the effective scale stayed 2.0) except rank.

### Results (measured)

| Rank | Alpha | Trainable params | Share | Adapter size | Final eval loss | Eval token accuracy |
|---|---|---|---|---|---|---|
| 4 | 8 | 270,336 | 0.055% | 1.04 MB | 2.848 | 44.7% |
| 16 | 32 | 1,081,344 | 0.218% | 4.14 MB | 2.162 | 55.9% |
| 64 | 128 | 4,325,376 | 0.868% | 16.51 MB | **1.297** | **71.6%** |

### Findings

- **Loss falls consistently with rank.** Higher rank gives the adapter more capacity, and on this dataset r=64 did not overfit (eval loss still falling at epoch 3).
- **Adapter size scales linearly:** every 4x increase in rank gives exactly 4x the parameters and file size.
- **r=16 is the efficiency sweet spot for a first run:** a solid improvement over r=4 at a quarter of r=64's size. We kept r=16 for Experiment 3.
- **Caveat:** eval loss here is measured over the whole sequence (prompt included) on the validation set; lower loss means better token prediction, which does not always mean proportionally better task output. Rank should be judged on task metrics too, which this experiment did not do.

> **In this repo:** [practical/experiments/train_rank.py](practical/experiments/train_rank.py) (`--rank` flag), [practical/experiments/compare_ranks.py](practical/experiments/compare_ranks.py), results in [practical/experiments/results/](practical/experiments/results/).

---

## 14. Experiment 3: 7B QLoRA CartNest Ticket Classifier (Kaggle)

**Date:** 2026-11-27 to 2026-11-30. **Status:** complete. Evaluation results recorded below; training logs (loss per epoch, time, peak memory) still to be added.

### 14.1 How the Task Was Chosen

| Candidate | Decision | Reason |
|---|---|---|
| Reuse the procedure assistant at 7B | Rejected | A base 7B model already does it reasonably; the difference would be subjective |
| Building-materials order to SKU parser | Rejected | The core problem is facts (unlimited product aliases), which belongs in RAG ([5.4](#54-worked-example-why-we-did-not-fine-tune-a-product-catalog)) |
| Brand voice, SQL explainer, bug-report formatter, Roman Urdu translation, banking codes | Considered | Behavior tasks, but harder to score objectively or less relevant |
| **Customer support ticket router** | **Chosen** | Private taxonomy plus business rules (pure behavior), objectively scorable by exact match, directly relevant to e-commerce client work |

### 14.2 The Task

**CartNest** is a **fictional** online electronics store invented for this project. For each support email, the model must output exactly one JSON object:

```json
{
  "intent_code": "SHIP-DELAY",
  "priority": "P2",
  "department": "LOGISTICS-TEAM",
  "urgency_reason": "past the expected delivery date",
  "response_draft": "Hi Olivia, sorry CN-82206 is late. We've contacted the courier and will update you within 4 hours."
}
```

- **17 intent codes** in 5 departments (orders, logistics, billing, account, product).
- **Priority rules:** P1 if the customer mentions a gift, event, birthday or deadline (for any intent), and for every lost parcel or double charge; otherwise a fixed P2 or P3 per intent.
- The full taxonomy is in [Appendix D](#appendix-d-cartnest-taxonomy).

**Why this shows fine-tuning's value:** the codes (`SHIP-LOST`, `PAY-DOUBLE-CHARGE`), the departments and the priority rules exist only in our taxonomy. A base model cannot know them from a short prompt; it must either be given the whole rulebook in every prompt (slow and costly) or learn it into its weights (fine-tuning).

### 14.3 Dataset Design

Generated by [practical/dataset_ecommerce/generate_dataset.py](practical/dataset_ecommerce/generate_dataset.py) from the taxonomy in [cartnest_taxonomy.py](practical/dataset_ecommerce/cartnest_taxonomy.py).

| Split | Size | How it is built |
|---|---|---|
| Train | 200 | Templates per intent, randomized order numbers, products, amounts, greetings, sign-offs, and a 20% chance of a time-sensitive event sentence |
| Validation | 25 | Same generator, different samples |
| Test | 40 | **Hand-written**, covering all 17 intents, with typos, all-caps anger, one-line tickets and event-driven P1 cases |

**Design rules enforced by the generator:**

- **Labels come from rules, not by hand**: `priority = P1 if event else BASE_PRIORITY[intent]`, so labels cannot contradict each other.
- **Clear boundaries between similar intents:** an order-status question (delivery date not passed), a shipping delay (date passed, tracking still moving) and a lost parcel (no tracking movement for 10+ days) are written to be distinguishable.
- **Names only when present:** replies greet the customer by name only if the ticket is signed; otherwise "Hi there". This prevents teaching the model to invent names.
- **Automatic validation before writing files:** every department matches its intent; P3 tickets have no urgency reason; no test ticket appears in training; test-only products, names and promo codes never appear in training; every intent is covered in the test set; no em dashes.

**The first version of this dataset had three serious bugs**, found in review before training: invented customer names, contradictory labels between status, delay and lost-parcel tickets, and 30 of the 40 test tickets generated from the same templates as training (leakage). All three are fixed and now checked automatically. Details are in [Chapter 16](#16-troubleshooting-and-lessons-learned).

**Prompt design.** Training uses a **short system prompt** (about two sentences plus the JSON format) with no taxonomy, so the model must learn the codes and rules into its weights. Measured with the Qwen tokenizer: the longest training example is 246 tokens, the mean is 199.

### 14.4 Training Configuration

| Setting | Value | Why |
|---|---|---|
| Base model | Qwen2.5-7B-Instruct | Strong open model, Apache 2.0, good at structured output |
| Quantization | NF4, double quantization, FP16 compute | Fits a T4; FP16 because the T4 has no BF16 |
| LoRA | r=16, alpha=32, dropout 0.05 | Sweet spot from Experiment 2 |
| Target modules | All 7 linear projections | Learning a new taxonomy needs more capacity than a format change; recommended by the QLoRA paper |
| Trainable parameters | ~40.4M (~0.53%) | Calculated from the model config |
| Data format | Prompt-completion | Loss on the JSON answer only (verified: prompt tokens are masked) |
| Epochs / LR / scheduler | 3 / 2e-4 / cosine, 5 warmup steps | Standard LoRA settings |
| Batch | 2 x accumulation 4 = effective 8 | 25 optimizer steps per epoch, 75 total |
| Max length | 512 tokens | Longest example is 246 tokens |
| Precision | `fp16=True`, LoRA weights in FP32 | T4 requirement ([8.5](#85-gpu-precision-compatibility)) |
| Checkpointing | Evaluate and save every epoch, keep the best by eval loss | Guards against overfitting |
| Single GPU | `CUDA_VISIBLE_DEVICES=0` set before PyTorch loads | The trainer rejects the two-GPU mode Kaggle may expose |

### 14.5 Evaluation Design

[practical/evaluation/evaluate_ecommerce.py](practical/evaluation/evaluate_ecommerce.py) loads the 7B model **once** and runs the 40 test tickets through three setups, switching the adapter off for the baselines:

| Setup | Model | System prompt | What it represents |
|---|---|---|---|
| `base_short` | Base 7B | Short prompt (same as training) | The model with no knowledge of CartNest |
| `base_full` | Base 7B | Full taxonomy, intent definitions and priority rules | The best you can do with prompting alone (RAG-style) |
| `finetuned` | 7B + adapter | Short prompt | Fine-tuning |

Metrics (exact match, greedy decoding):

| Metric | Meaning |
|---|---|
| `strict_json` | The whole reply is valid JSON, nothing else |
| `intent_code`, `department`, `priority` | The field exactly matches the expected value |
| `all_three` | All three are correct: **the headline number** |

**What we expect, stated before seeing results:** `base_short` should score near zero on codes (it cannot know them). `base_full` may score well on intent and department because the rules are in the prompt; the fine-tuned model's advantages should be a much shorter prompt, more consistent JSON, and better application of the priority rules. If `base_full` matches the fine-tuned model, that is a valid finding: it means prompting is enough for this task at this size.

### 14.6 Results

**Evaluation on 40 held-out tickets (measured, Kaggle T4, 2026-11-30):**

| Metric | Base, short prompt | Base, full rulebook prompt | **Fine-tuned, short prompt** |
|---|---|---|---|
| Valid JSON only | 40/40 (100%) | 40/40 (100%) | 40/40 (100%) |
| Intent code correct | 0/40 (0%) | 38/40 (95%) | 35/40 (88%) |
| Department correct | 0/40 (0%) | 37/40 (92%) | 38/40 (95%) |
| Priority correct | 29/40 (72%) | 36/40 (90%) | 38/40 (95%) |
| **All three correct** | **0/40 (0%)** | **33/40 (82%)** | **33/40 (82%)** |
| System prompt length | 72 tokens | 663 tokens | 72 tokens |

Head to head, fine-tuned vs rulebook prompt: both fully right on 27 tickets, only the rulebook prompt on 6, only the fine-tuned model on 6, both wrong on 1.

**Reply drafts** (not scored; counted with text patterns and checked by hand):

| Reply behavior | Base, short | Base, rulebook | Fine-tuned |
|---|---|---|---|
| Asks for the order number although the ticket contains it | 1 | 7 | **0** |
| Replies by asking for more information instead of giving a next step | 14 | 24 | **0** |
| States an order outcome it cannot know ("has been shipped") | 5 | 2 | **0** |

An example (ticket #21, "when do i get my refund for the headset i returned, CN-77650"):

- **Rulebook prompt:** "Hi there, CN-77650. I can see you've requested a refund for the headset you returned. Could you please provide the order number so I can check the status for you?"
- **Fine-tuned:** "Hi there, we've located your return for order CN-77650. Your refund will be processed within 3-5 business days."

**What this means, against the expectations stated in 14.5 before the run:**

1. **As expected, the base model cannot do the task without the taxonomy.** With the short prompt it invented its own labels for every ticket (`SHIPPING_STATUS`, `Order Fulfillment` and so on): 0% fully correct.
2. **Fine-tuning taught the taxonomy and rules into the weights.** The same 72-token prompt went from 0% to 82%.
3. **On classification accuracy, fine-tuning tied the 663-token rulebook prompt.** This was one of the outcomes we said in advance would be a valid finding: for a 17-code taxonomy, a 7B model can follow a long rulebook well. With 40 tickets, each worth 2.5 points, the per-field differences (intent 35 vs 38, department 38 vs 37, priority 38 vs 36) are within noise.
4. **Fine-tuning's clear wins were cost and behavior:** a 9.2x shorter system prompt on every request, more consistent priority rules, and replies that follow the house playbook, never re-ask for given details, and never claim an order state the model cannot know.

Ticket-by-ticket comparison of the base and fine-tuned outputs for the same input: [practical/results/ECOMMERCE_RESULTS.md](practical/results/ECOMMERCE_RESULTS.md). The rulebook-prompt figures above come from the same evaluation file ([ecommerce_eval.jsonl](practical/results/ecommerce_eval.jsonl), field `base_full`).

**Training (from notebook Step 4):** to be added. Record the loss per epoch, total training time and peak GPU memory from the next run's output here and in [9.2](#92-model-size-by-approach) and [9.4](#94-our-measurements).

### 14.7 Error Analysis

**Fine-tuned model (7 misses):**

| Cause | Tickets | What happened |
|---|---|---|
| **Invented intent codes** | 4 | Produced plausible codes that are not in the taxonomy: `ORD-DUPLICATE` (a duplicate-order cancellation), `SHIP-STATUS-INQUIRY` (a late delivery phrased as a question), `ORD-ADDRESS-CHANGE` (redirect a parcel), `ACC-LOCKED` (locked account). These phrasings were not covered by the training templates, and the short prompt does not list the valid codes |
| Over-escalated priority | 2 | An expired promo code and an annoyed data-deletion request were marked P2 instead of P3, likely reacting to the customer's frustrated tone |
| Damaged vs defective | 1 | A smashed screen in a dented box labeled `PROD-DEFECTIVE` instead of `SHIP-DAMAGED` (the rulebook prompt made the same mistake) |

**Rulebook prompt (7 misses):** 4 over-escalated priorities (it does not apply the P2/P3 rules consistently even though they are in the prompt), 2 intent or department confusions, and the same damaged-vs-defective case.

**Fixes these suggest, in priority order:**

1. **Validate the intent code in the application.** Any code not in the taxonomy goes to a fallback (for example a human triage queue, or a second pass with the code list in the prompt). This removes the invented-code failure entirely at almost no cost.
2. **Add training variety** for the phrasings that failed: duplicate orders as cancellations, "locked out" as a login issue, "redirect" and "postcode" as address changes, past delivery estimates phrased as questions as delays. Add frustrated-tone examples whose priority stays P3.
3. **Clarify the damaged vs defective definitions** ("arrived broken, packaging damaged" means `SHIP-DAMAGED`) and add training examples on that boundary.
4. **Re-run with a larger test set** (200+ tickets) before drawing finer conclusions; at 40 tickets, one ticket moves a score by 2.5 points.

### 14.8 Verification Done Before the Run

Because Kaggle sessions are slow to iterate on, the pipeline was verified locally first, using the **exact library versions** used on Kaggle (TRL 1.19.0, PEFT 0.21.2) and the small Qwen2.5-0.5B on CPU:

- TRL's real data pipeline masks the prompt: only the JSON answer and the end-of-turn token are trained (133 of 208 tokens masked on a sample).
- Training steps run end to end.
- The evaluation's batched generation, adapter switching and scoring work.
- The chat template renders every prompt as an exact prefix of prompt plus answer (no tokenization mismatch).

Not verifiable without a GPU: actual 7B memory use and speed on the T4, and final accuracy.

---

# Part VI: Running and Maintaining It

## 15. Repository Guide, Guidelines and Runbooks

### 15.1 Repository Map

```
fine-tunning-exploration/
├── README.md                     Front door: what this is, status, quick start
├── FINE-TUNING-HANDBOOK.md       This document
│
├── docs/                         Deeper study notes (optional reading)
│   ├── 00-glossary.md
│   ├── 01-fundamentals.md        LLM basics, training, prompting vs RAG vs fine-tuning
│   ├── 02-lora.md                LoRA derivation
│   ├── 03-qlora.md               Quantization and QLoRA step by step
│   ├── 04-training-workflow.md   Command-level workflow from Experiment 1
│   └── advanced-curriculum.md    Planned later phases (DPO, serving, evaluation, tracking)
│
└── practical/                    All code and artifacts
    ├── requirements.txt          Mac (0.5B) dependencies
    ├── requirements-kaggle.txt   Kaggle (7B) dependencies, pinned to verified versions
    │
    ├── train.py                  Exp. 1: 0.5B LoRA training (Mac)
    ├── inference.py              Exp. 1: interactive chat with the 0.5B adapter
    ├── adapter_v1/               Exp. 1: trained 0.5B adapter (r=16)
    ├── dataset/                  Exp. 1: procedure dataset (generate.py, train/validation JSONL)
    ├── evaluation/
    │   ├── capture_baseline.py   Exp. 1: record base model outputs
    │   ├── evaluate.py           Exp. 1: keyword-rubric scoring
    │   ├── test_prompts.txt      Exp. 1: 10 held-out prompts
    │   ├── *_outputs.jsonl       Exp. 1: saved outputs
    │   ├── evaluate_ecommerce.py Exp. 3: 3-way exact-match evaluation (Kaggle)
    │   └── report_ecommerce.py   Exp. 3: turns the evaluation JSONL into ECOMMERCE_RESULTS.md
    ├── results/
    │   ├── RESULTS.md            Exp. 1: full before/after comparison
    │   ├── ecommerce_eval.jsonl  Exp. 3: raw evaluation output downloaded from Kaggle
    │   └── ECOMMERCE_RESULTS.md  Exp. 3: base vs fine-tuned, ticket by ticket (generated)
    ├── experiments/              Exp. 2: rank comparison scripts, adapters, results
    │
    ├── train_qlora.py            Exp. 3: 7B QLoRA training (Kaggle)
    ├── kaggle_qlora.ipynb        Exp. 3: the notebook that runs everything on Kaggle
    ├── dataset_ecommerce/        Exp. 3: CartNest taxonomy, generator, train/validation/test JSONL
    └── colab_qlora.ipynb         Legacy: early Colab notebook for the old dataset (reference only)
```

| Status | Files |
|---|---|
| **Current (Exp. 3, 7B)** | `train_qlora.py`, `kaggle_qlora.ipynb`, `dataset_ecommerce/`, `evaluation/evaluate_ecommerce.py`, `evaluation/report_ecommerce.py`, `results/ecommerce_eval.jsonl`, `results/ECOMMERCE_RESULTS.md`, `requirements-kaggle.txt` |
| **Complete, kept as reference (Exp. 1 and 2, 0.5B)** | `train.py`, `inference.py`, `adapter_v1/`, `dataset/`, `evaluation/` (other files), `results/`, `experiments/` |
| **Legacy, do not use for new work** | `colab_qlora.ipynb` |

### 15.2 Repository Guidelines

**Working rules** (agreed at the start of the project):

1. A concept is documented only after it has been explained and verified.
2. An implementation step is marked complete only after the code actually ran and produced the expected output.
3. Status documents (README and this handbook) reflect the actual state, not the hoped-for state.
4. Failures and debugging are documented, not hidden ([Chapter 16](#16-troubleshooting-and-lessons-learned)).
5. Every phase ends with a checkpoint: understanding is verified before moving on.

**Engineering rules** (learned in Experiment 3):

| Rule | Why |
|---|---|
| **All logic lives in Python scripts in the repo.** Notebooks only check the GPU, clone or pull, install, and call scripts | Duplicated inline notebook code went stale and caused errors (issue 10 in Chapter 16) |
| **Fix on your machine, push, then `git pull` on Kaggle** | One source of truth; Kaggle notebooks never need re-importing for code changes |
| **Diagnose before fixing.** When an error comes from a library, read that exact version's source before changing anything | Six guess-fixes in a row each surfaced a new error; reading TRL's source found the real cause in minutes |
| **Pin library versions once verified** (`requirements-kaggle.txt`) | Unpinned installs change behavior between sessions; guessed pins fail to install |
| **Run GPU work as a subprocess** (`!python script.py`), never by importing training code into the notebook kernel | Environment variables such as `CUDA_VISIBLE_DEVICES` must be set before PyTorch first loads in a process |
| **Smoke-test locally with the same library versions** before spending a Kaggle session | Local CPU runs with a 0.5B model catch data and API bugs in minutes |
| **Generate datasets with scripts; never hand-edit JSONL** | Regenerating from rules keeps labels consistent and validation checks running |
| **Never train on or tune against the test set** | Otherwise the score measures memorization |
| **Never commit client data, credentials, API keys or personal data.** This repository is public | Confidentiality and ISO 27001 controls ([Chapter 17](#17-limitations-risks-and-compliance)) |
| **Keep adapters out of git unless small**; exclude `checkpoint-*` folders (already in `.gitignore`) | Repository size |
| **Update README and this handbook when a phase or experiment completes** | Docs that lag the code mislead the next person |

**Commit messages** follow the Conventional Commits style: `type(scope): summary`, where type is `feat`, `fix`, `docs`, `refactor` or `chore`. Example: `fix(train_qlora): restore fp32 LoRA weights after SFTTrainer init`. The body explains *why*.

**Code review.** Commits so far were reviewed with an automated review hook on the original author's machine (its records are kept in the git-ignored `.code-reviews/` folder). The hook is machine-local and not part of the repo; new contributors should get human review on pull requests, and any AI-generated code needs human review and testing before production use.

### 15.3 Runbook: Train and Evaluate the 7B Model on Kaggle

**Hardware:** Kaggle notebook with a T4 GPU (free account; phone verification is required to enable GPU and internet). **Time:** about 1 hour.

1. Download [practical/kaggle_qlora.ipynb](practical/kaggle_qlora.ipynb) from GitHub (or use Kaggle's **File → Import Notebook** with the file).
2. In the right panel, **Settings → Accelerator → GPU T4 x1**, and **Settings → Internet → On**.
3. Run the cells top to bottom. Each step has an explanation above it in the notebook. What to check at each step:

| Step | Cell does | Must see |
|---|---|---|
| 1 | GPU check | `Tesla T4`, about 15 GB |
| 2 | Clone or pull the repo, check the dataset | Latest commit; 200 / 25 / 40 tickets |
| 3 | Install pinned libraries, verify versions | Every line `OK` |
| 4 | Train | `Trainable param dtypes: {'torch.float32'}`, falling loss, `Done.` |
| 5 | Verify adapter files | `adapter_model.safetensors` (about 160 MB) |
| 6 | 3-way evaluation | Accuracy table and the list of fine-tuned misses |
| 7 | Zip and download | Links for `adapter_qlora.zip` and `ecommerce_eval.jsonl` |

4. **Download both files before the session ends.** Everything in `/kaggle/working` is deleted when the session stops. If a download link does not work, use the right panel → **Output** → the file's **⋮** menu → **Download**.

5. **Turn the results into a readable report** on your machine: copy the downloaded `ecommerce_eval.jsonl` into `practical/results/`, then run

   ```bash
   practical/.venv/bin/python practical/evaluation/report_ecommerce.py
   ```

   This writes [practical/results/ECOMMERCE_RESULTS.md](practical/results/ECOMMERCE_RESULTS.md): a summary and a ticket-by-ticket comparison of the base and fine-tuned outputs for the same input. Commit both files.

**To pick up a code change:** push the change from your machine, then re-run Step 2 (it pulls), and re-run from the step that changed.

**Kaggle limits to know:** GPU time has a weekly quota, sessions have a maximum length, and idle sessions stop. Check Kaggle's current limits on your account page.

### 15.4 Runbook: Train and Run the 0.5B Model on a Mac

**Hardware:** Apple Silicon Mac with 16 GB (or any machine with Python 3.10+; NVIDIA GPU or CPU also work). **Time:** about 20 minutes to train.

```bash
git clone https://github.com/anees-rehman-brainx/fine-tunning-exploration.git
cd fine-tunning-exploration/practical
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python evaluation/capture_baseline.py               # 1. record base model outputs (once)
python train.py                                      # 2. train, writes adapter_v1/ (~16 min on M1)
python evaluation/evaluate.py --adapter adapter_v1   # 3. score and compare with the baseline
python inference.py --adapter adapter_v1             # 4. chat with it; type quit to exit
```

The trained `adapter_v1/` is already committed, so step 4 works without training. For the rank experiment: `python experiments/train_rank.py --rank 4`, then `python experiments/compare_ranks.py`.

### 15.5 Runbook: Change the Dataset or Adapt to a New Task

**To change CartNest data** (add templates, intents or test cases):

1. Edit [practical/dataset_ecommerce/cartnest_taxonomy.py](practical/dataset_ecommerce/cartnest_taxonomy.py) (codes, departments, priority rules) and/or the templates and `TEST_CASES` in [generate_dataset.py](practical/dataset_ecommerce/generate_dataset.py).
2. Regenerate: `python3 practical/dataset_ecommerce/generate_dataset.py`. It validates before writing; an `AssertionError` means a rule was broken (for example, leakage).
3. Commit the generator **and** the regenerated JSONL files, push, then pull on Kaggle and retrain.

**To fine-tune for a completely new task:**

1. Apply the decision rule ([Chapter 5](#5-ways-to-customize-an-llm)). Confirm it is a behavior task.
2. Create a new folder `practical/dataset_<task>/` with a generator (or an import script for real data) producing `train.jsonl`, `validation.jsonl` and `test.jsonl` in the **prompt-completion** format ([Appendix C](#appendix-c-data-formats)). Copy the validation checks from the CartNest generator.
3. In [practical/train_qlora.py](practical/train_qlora.py), change `DATA_DIR`. Keep `MAX_SEQ_LEN` a little above your longest example (measure it with the tokenizer). Change `MODEL_NAME` only if needed, and re-check memory ([Chapter 9](#9-hardware-requirements-guide)).
4. Write an evaluation script for your metric, modeled on [evaluate_ecommerce.py](practical/evaluation/evaluate_ecommerce.py): load once, run baselines with the adapter disabled, score automatically.
5. Smoke-test on CPU with a 0.5B model and the Kaggle library versions, then run on Kaggle.

### 15.6 Runbook: Use the Trained Adapter

**On an NVIDIA GPU (T4 or better)**, load the base model in 4-bit and attach the adapter, exactly as the evaluation script does:

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

base = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-7B-Instruct",
    quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                           bnb_4bit_compute_dtype=torch.float16,
                                           bnb_4bit_use_double_quant=True),
    dtype=torch.float16, device_map={"": 0},
)
model = PeftModel.from_pretrained(base, "adapter_qlora")      # the unzipped download
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")
```

Use the same short system prompt as training (`SHORT_SYSTEM` in `cartnest_taxonomy.py`) and greedy decoding.

**On a Mac (planned, not yet tested in this project):**

1. On a GPU machine with enough memory (about 30 GB of RAM or more), load the base model in FP16 (not 4-bit), attach the adapter, call `merge_and_unload()`, and save the merged model.
2. Convert the merged model to GGUF and quantize to 4-bit (Q4_K_M) with llama.cpp's conversion tools.
3. Run it with Ollama or llama.cpp on the Mac (about 5 GB of memory).

**Disk space:** the 7B base model download is about 15 GB (cached by Hugging Face after the first run); the adapter is about 160 MB; a 4-bit GGUF is about 5 GB.

### 15.7 Hardware Needed per Runbook

| Runbook | Minimum hardware | Time |
|---|---|---|
| 15.3 Train and evaluate 7B on Kaggle | Kaggle T4 (free) | ~1 hour |
| 15.4 Train and run 0.5B | Mac with 16 GB, or any machine with ~8 GB RAM | ~20 min |
| 15.5 Regenerate the dataset | Any machine with Python 3 (no GPU) | Seconds |
| 15.5 CPU smoke test | Any machine with ~8 GB RAM | ~5 min |
| 15.6 Use the 7B adapter (GPU) | NVIDIA GPU with 8+ GB (T4 works) | Minutes |
| 15.6 Merge and convert for the Mac | ~30 GB RAM for the merge; Mac with 16 GB to run | ~30 min |

---

## 16. Troubleshooting and Lessons Learned

Every issue below happened in this project. Each entry gives the symptom you will see, the root cause, and the fix now in the code.

### 16.1 Environment and Training Issues

| # | Symptom | Root cause | Fix | Where |
|---|---|---|---|---|
| 1 | `pip install` retries with `NameResolutionError` for pypi.org | Kaggle notebook internet is off by default | Settings → Internet → On | Notebook header |
| 2 | `No matching distribution found for trl==1.3.1`, then conflicting pins | Version pins were guessed, not verified | Pin only versions that were installed and confirmed working | `requirements-kaggle.txt` |
| 3 | `Expected all tensors to be on the same device, cuda:0 and cuda:1` | `device_map="auto"` split the model across Kaggle's two T4s | `device_map={"": 0}` | `train_qlora.py` |
| 4 | `SFTConfig.__init__() got an unexpected keyword argument 'max_seq_length'` | TRL 1.x renamed it | Use `max_length` | `train_qlora.py` |
| 5 | CUDA out of memory while loading the model, with another process holding ~9.5 GB | An earlier notebook kernel still held the GPU | Restart the session; run training as a subprocess so memory is released when it ends | Notebook Step 4 |
| 6 | `ValueError` that SFTTrainer does not support `nn.DataParallel` | "GPU T4 x2" exposes two GPUs. `CUDA_VISIBLE_DEVICES` was set in the notebook after PyTorch had already loaded (in the GPU check cell), so it had no effect | Set `CUDA_VISIBLE_DEVICES=0` at the very top of the script, before `import torch`, and run the script with `!python` | `train_qlora.py` lines 16-18 |
| 7 | BF16 matrix-multiply error stating compute capability 8.0 or higher is required | The T4 is compute capability 7.5 and has no BF16 | FP16 compute (`bnb_4bit_compute_dtype=torch.float16`) and `fp16=True, bf16=False` | `train_qlora.py` |
| 8 | `fatal: destination path 'fine-tunning-exploration' already exists` | Re-running the clone cell | Clone if missing, otherwise `git pull --ff-only` | Notebook Step 2 |
| 9 | Error while unscaling gradients mentioning BFloat16, even after casting LoRA weights to FP16 | **TRL 1.19's `SFTTrainer.__init__` casts trainable parameters of quantized models to BF16** (`sft_trainer.py`, around lines 996-1005), overwriting any earlier cast. FP16 mixed precision needs FP32 trainable weights | Cast trainable parameters to FP32 **after** constructing the trainer and before `train()` (the optimizer is created inside `train()`) | `train_qlora.py`, after `SFTTrainer(...)` |
| 10 | `NameError: name 'BitsAndBytesConfig' is not defined` in an inference cell | An old notebook cell with inline model code and missing imports (it also used BF16) | Removed all inline model code; evaluation is a script. Re-import the current notebook | `kaggle_qlora.ipynb` |
| 11 | Local `evaluate.py` cannot be imported on Kaggle | Kaggle pre-installs Hugging Face's `evaluate` package, which shadows a local file with the same name | Load local modules by file path, or avoid the name | Evaluation scripts |
| 12 | Experiment 1: `TrainingArguments`, `tokenizer=` and `torch_dtype` errors; `apply_chat_template` output indexed wrongly | Breaking changes in TRL 1.x and Transformers 5.x | `SFTConfig`, `processing_class=`, `dtype=`; `apply_chat_template` returns a `BatchEncoding`, so use `return_dict=True` and `["input_ids"]` | `train.py`, `inference.py` |
| 13 | Experiment 2: rank comparison outputs looked mixed | `PeftModel.from_pretrained` modifies the base model in place, so adapters stacked across ranks | Reload the base model for each rank | `compare_ranks.py` |

### 16.2 Dataset Issues (Found in Review Before Training)

| # | Problem | Why it matters | Fix |
|---|---|---|---|
| D1 | Replies greeted customers by names that were not in the ticket | Teaches the model to invent facts | Name only when the ticket is signed; otherwise "Hi there" |
| D2 | Near-identical tickets labeled as order status in one place and lost parcel in another | Contradictory labels cap accuracy and confuse training | Labels generated from written rules; clear intent boundaries |
| D3 | 30 of 40 test tickets generated from the training templates | Test score would measure memorization | Hand-written test set; automatic leakage checks |
| D4 | Experiment 1's rubric checked keywords, not correctness | A wrong answer could score full marks | Exact-match metrics in Experiment 3 |

### 16.3 Process Lessons

1. **Find the root cause before changing code.** When a stack trace points into a library, read the code of the exact installed version (download it with `pip download --no-deps package==version` if needed). Issue 9 was solved by reading TRL's source after several guesses had failed.
2. **Check hardware capabilities first.** Knowing the T4's compute capability (7.5) up front would have avoided issue 7.
3. **One source of truth.** Logic in scripts, notebooks as thin launchers, changes flow through git.
4. **Verify locally with the same versions** before using scarce GPU time.
5. **Review the dataset as carefully as the code.** All three serious dataset bugs would have produced plausible-looking but meaningless results.
6. **Write down expected results before evaluating** ([14.5](#145-evaluation-design)), so results cannot be rationalized afterwards.

---

## 17. Limitations, Risks and Compliance

### 17.1 Limitations of Our Results

| Limitation | Effect | Mitigation |
|---|---|---|
| **Synthetic, templated training data** | Real customers write more varied tickets; real accuracy will likely be lower | Train or at least test on real, approved, anonymized data |
| **Small test sets** (10 and 40 examples) | Each Experiment 3 ticket is 2.5 percentage points; small differences between setups are not meaningful | Larger test sets (200+) for decisions |
| **Single training run per configuration** | Results include random variation we have not measured | Repeat with 3 seeds and report the spread |
| **Fictional taxonomy** | Shows the method, not a production-ready classifier | Rebuild with a real taxonomy and real data |
| **`response_draft` is not scored** | Reply quality is unmeasured | Human review sample or an LLM-as-judge rubric |
| **Greedy decoding only** | Production settings may differ | Evaluate with the production decoding settings |

### 17.2 Operational Risks

- **Confident errors.** A fine-tuned model returns well-formed JSON even when it is wrong. For production routing, add confidence checks, a fallback queue, and human review of samples.
- **Drift.** New products, policies or ticket types make the model stale. Monitor accuracy on recent tickets and retrain on failures.
- **Library churn.** TRL, Transformers, PEFT and bitsandbytes change behavior between minor versions (issues 4, 9 and 12). Keep versions pinned and re-verify before upgrading.

### 17.3 Compliance and Data Handling

- **This repository is public.** Never commit client data, credentials, API keys or personally identifiable information. CartNest is fictional for this reason.
- **Third-party platforms.** Kaggle and Colab are external services. Uploading client or personal data to them requires written approval and a check against ISO 27001 controls (least privilege, need to know, data minimization).
- **Healthcare (HIPAA).** Never train on, upload or log protected health information without approved, compliant infrastructure and agreements in place.
- **Payments (PCI-DSS).** Card data must never appear in training data, prompts or logs.
- **Model licenses.** Qwen2.5-0.5B and Qwen2.5-7B are Apache 2.0. Check the license of every base model and dataset before commercial use.
- **AI-generated code and content** require human review and testing before production use.

---

## 18. Recommendations and Next Steps

| # | Next step | Why | Hardware |
|---|---|---|---|
| 1 | Record Experiment 3 **training logs** (loss per epoch, time, peak memory) in 14.6, 9.2 and 9.4 | Completes the measured hardware data | Kaggle T4 |
| 2 | **Validate intent codes** against the taxonomy in any application using the model, with a fallback queue | Removes the invented-code failure found in [14.7](#147-error-analysis) | None |
| 3 | Add training phrasings for the failed cases (duplicate orders, locked accounts, redirects, past delivery dates, frustrated P3 tickets, damaged vs defective) and retrain | Data fixes give the biggest gains | Kaggle T4 |
| 4 | Add a **few-shot baseline** (base model with 5-10 examples in the prompt) | Completes the prompting-vs-fine-tuning comparison | Kaggle T4 |
| 5 | Run each configuration with **3 seeds** and a 200-ticket test set | Makes comparisons statistically meaningful | Kaggle T4 |
| 6 | Tune on the task metric: learning rate, epochs, rank | Experiment 2 measured loss only | Kaggle T4 |
| 7 | **Real data pilot** with an approved, anonymized dataset for a real use case | Synthetic results do not transfer automatically | Kaggle T4, or a paid GPU if the data cannot leave company infrastructure |
| 8 | **Serving:** merged model behind an API (vLLM or FastAPI), then a Node.js integration | Planned in [docs/advanced-curriculum.md](docs/advanced-curriculum.md); makes the model usable by applications | 24 GB GPU (L4, A10G) for vLLM; a Mac or CPU for GGUF |
| 9 | **DPO** on preferred vs rejected replies | Improves reply quality beyond SFT | Kaggle T4 (QLoRA + DPO) |
| 10 | Experiment tracking (Weights & Biases or MLflow) | Comparable, reproducible runs | None |
| 11 | Try **MLX** for local LoRA/QLoRA on the Mac | Faster local iteration without Kaggle | Mac M1 16 GB |
| 12 | Prototype the **RAG + fine-tuned model hybrid** for catalog-style problems such as SKU parsing | The pattern recommended in [5.4](#54-worked-example-why-we-did-not-fine-tune-a-product-catalog) | Mac or T4 |

---

# Appendices

## Appendix A: Glossary

| Term | Meaning |
|---|---|
| **Adapter** | The small set of trained LoRA weights saved separately from the base model |
| **AdamW** | The standard optimizer; keeps two running averages per trainable weight |
| **Alpha (α)** | LoRA scaling factor; the update is multiplied by α / r |
| **BF16** | 16-bit number format with FP32's range; needs NVIDIA compute capability 8.0+ |
| **bitsandbytes** | Library providing 4-bit and 8-bit quantization for PyTorch |
| **Chat template** | The exact token format an Instruct model expects for system, user and assistant turns |
| **Checkpoint** | A saved snapshot of training state, usually each epoch |
| **Completion-only loss** | Computing training loss only on the answer tokens, not the prompt |
| **Compute capability** | NVIDIA's version number for GPU features (T4 = 7.5, A100 = 8.0) |
| **Cross-entropy** | The loss function for next-token prediction |
| **CUDA** | NVIDIA's GPU programming platform |
| **Double quantization** | Quantizing QLoRA's per-block scale constants to save more memory |
| **DPO** | Direct Preference Optimization: training on better vs worse answer pairs |
| **Epoch** | One full pass over the training data |
| **Eval (validation) loss** | Loss on held-out data, used to detect overfitting |
| **FP16 / FP32** | 16-bit and 32-bit floating-point formats |
| **GGUF** | File format for running quantized models with llama.cpp and Ollama |
| **Gradient** | The direction and size of change for a weight that reduces the loss |
| **Gradient accumulation** | Summing gradients over several small batches before one update |
| **Gradient checkpointing** | Recomputing activations in the backward pass to save memory |
| **Hallucination** | A confident output that is false or unsupported by the input |
| **Inference** | Running a trained model to generate output |
| **Instruct model** | A model already tuned to follow instructions in a chat format |
| **KV cache** | Memory that stores attention state during generation; grows with length |
| **Leakage** | Test examples that appear, or nearly appear, in training data |
| **LoRA** | Low-Rank Adaptation: trains small matrices beside frozen weights |
| **Merge** | Adding the adapter into the base weights permanently |
| **Mixed precision** | Computing in 16-bit while keeping sensitive values in 32-bit |
| **MLX** | Apple's machine learning framework for Apple Silicon |
| **MPS** | Metal Performance Shaders: PyTorch's Apple GPU backend |
| **NF4** | NormalFloat4: a 4-bit format with levels spaced for normally distributed weights |
| **Overfitting** | Memorizing training examples instead of learning the pattern |
| **PEFT** | Parameter-Efficient Fine-Tuning; also the Hugging Face library of that name |
| **QLoRA** | LoRA on a base model stored in 4-bit |
| **Quantization** | Storing weights in fewer bits |
| **RAG** | Retrieval-Augmented Generation: retrieving documents and adding them to the prompt |
| **Rank (r)** | Width of the LoRA bottleneck; controls adapter capacity |
| **SFT** | Supervised Fine-Tuning on input-output examples |
| **Target modules** | The weight matrices that receive LoRA adapters |
| **Token** | A chunk of text from the model's vocabulary |
| **TRL** | Hugging Face library providing `SFTTrainer` and preference trainers |
| **VRAM** | GPU memory |

## Appendix B: Hyperparameter Cheat Sheet

| Setting | Our default | Raise it when | Lower it when |
|---|---|---|---|
| LoRA rank `r` | 16 | Underfitting; complex new behavior | Overfitting; need smaller adapters |
| LoRA alpha | 2 x r | Updates too weak | Training unstable |
| Target modules | All linear (7B), `q_proj`+`v_proj` (0.5B) | Need more capacity | Need less memory or a lighter change |
| Dropout | 0.05 | Overfitting | Small data underfits |
| Learning rate | 2e-4 | Loss falls too slowly | Loss spikes or becomes NaN |
| Epochs | 3 | Validation loss still falling at the end | Validation loss rises |
| Batch x accumulation | 2 x 4 = 8 | Noisy loss; spare memory | Out of memory (lower batch, raise accumulation) |
| Max length | 512 (Exp. 3) | Examples are being truncated | Out of memory and examples are short |
| Warmup steps | 5 | Early instability | Very short runs |

## Appendix C: Data Formats

**Prompt-completion (Experiment 3, recommended).** One JSON object per line (shown expanded here):

```json
{
  "prompt": [
    {"role": "system", "content": "You are the CartNest support ticket classifier. Reply with a single JSON object only, in this format: ..."},
    {"role": "user", "content": "Subject: Shipped yet?\n\nHas order CN-71842 shipped? Bought a gaming headset on Monday.\n\nCheers, Hannah"}
  ],
  "completion": [
    {"role": "assistant", "content": "{\"intent_code\": \"ORD-STATUS-INQUIRY\", \"priority\": \"P3\", \"department\": \"ORDERS-TEAM\", \"urgency_reason\": null, \"response_draft\": \"Hi Hannah, ...\"}"}
  ]
}
```

**Conversational messages (Experiment 1):**

```json
{"messages": [
  {"role": "system", "content": "You are an Organizational Procedure Assistant..."},
  {"role": "user", "content": "The website went offline 5 minutes ago..."},
  {"role": "assistant", "content": "ISSUE TYPE: Production Outage (P1)\nSEVERITY: Critical\n..."}
]}
```

**Evaluation output** (`ecommerce_eval.jsonl`, one record per test ticket):

```json
{
  "ticket": "Subject: ...",
  "expected": {"intent_code": "...", "priority": "...", "department": "...", "urgency_reason": "...", "response_draft": "..."},
  "base_short": {"output": "<raw model text>", "score": {"strict_json": true, "intent_code": false, "department": false, "priority": true, "all_three": false}},
  "base_full":  {"output": "...", "score": {...}},
  "finetuned":  {"output": "...", "score": {...}}
}
```

## Appendix D: CartNest Taxonomy

CartNest is fictional. Source of truth: [practical/dataset_ecommerce/cartnest_taxonomy.py](practical/dataset_ecommerce/cartnest_taxonomy.py).

| Intent code | Department | Base priority | Definition |
|---|---|---|---|
| ORD-STATUS-INQUIRY | ORDERS-TEAM | P3 | Asks if an order has shipped or when it will arrive; delivery date not passed |
| ORD-CANCEL-REQUEST | ORDERS-TEAM | P2 | Wants to cancel before dispatch |
| ORD-MISSING-ITEM | ORDERS-TEAM | P2 | Parcel arrived with part of the order missing |
| ORD-WRONG-ITEM | ORDERS-TEAM | P2 | Parcel arrived with a different product |
| SHIP-DELAY | LOGISTICS-TEAM | P2 | Delivery date passed, tracking still moving |
| SHIP-LOST | LOGISTICS-TEAM | P1 | No tracking movement for 10+ days, or missing in transit |
| SHIP-DAMAGED | LOGISTICS-TEAM | P2 | Item or packaging damaged in transit |
| SHIP-ADDRESS-CHANGE | LOGISTICS-TEAM | P2 | Change delivery address before dispatch |
| PAY-REFUND-REQUEST | BILLING-TEAM | P2 | Waiting for money back after a return |
| PAY-DOUBLE-CHARGE | BILLING-TEAM | P1 | Charged twice for one order |
| PAY-DECLINE | BILLING-TEAM | P3 | Payment rejected at checkout |
| PAY-PROMO-ISSUE | BILLING-TEAM | P3 | Promo or discount code does not apply |
| ACC-LOGIN-ISSUE | ACCOUNT-TEAM | P2 | Cannot sign in |
| ACC-PASSWORD-RESET | ACCOUNT-TEAM | P3 | Reset email or link not working |
| ACC-DATA-DELETE | ACCOUNT-TEAM | P3 | Delete account and personal data |
| PROD-DEFECTIVE | PRODUCT-TEAM | P2 | Item arrived intact but does not work |
| PROD-INQUIRY | PRODUCT-TEAM | P3 | Pre-purchase product question |

**Priority rules:** P1 if the customer mentions a gift, event, birthday, deadline or other time-sensitive date (overrides the base priority for any intent); otherwise the base priority above. `urgency_reason` is null for P3.

## Appendix E: Library Versions

| Library | Kaggle (Experiment 3, pinned) | Mac venv (as of 2026-11-30) |
|---|---|---|
| Python | 3.13 | 3.14.6 |
| PyTorch | Kaggle pre-installed | 2.15.0 |
| transformers | **5.20.2** | 5.24.0 |
| peft | **0.21.2** | 0.22.0 |
| trl | **1.19.0** | 1.18.2 |
| bitsandbytes | **0.50.2** | not installed |
| datasets | unpinned | 5.2.0 |
| accelerate | unpinned | 1.16.0 |

The Mac versions differ from Kaggle; local smoke tests of the Kaggle pipeline install TRL 1.19.0 and PEFT 0.21.2 into a separate folder so the exact Kaggle code path is tested. Experiment 1 originally ran on the versions installed on 2026-11-24, which were not recorded; record versions with every future run.

## Appendix F: Project Commit History

Automated code-review bookkeeping commits are omitted.

| Date | Commit | Summary |
|---|---|---|
| 2026-11-10 | `2309edf` | Initial project setup |
| 2026-11-10 | `eb2c754` | Simplify docs/ structure |
| 2026-11-10 | `6c79e86` | Add training rules before Phase 0 |
| 2026-11-10 | `745c286` | Phase 0 complete: foundations |
| 2026-11-10 | `14af8fa` | Phase 0: fix three inaccuracies caught by review |
| 2026-11-10 | `88bac99` | Phase 1: add full fine-tuning and LoRA sections |
| 2026-11-23 | `f6593c3` | Reorganize into four primary learning documents |
| 2026-11-23 | `5571377` | Track code-review history, keep graph database ignored |
| 2026-11-23 | `de53549` | Split learning notes into per-phase files under docs/ |
| 2026-11-24 | `6df6489` | Complete end-to-end LoRA fine-tuning pipeline (Experiment 1) |
| 2026-11-24 | `52a11ca` | Full side-by-side comparison for all 10 prompts |
| 2026-11-25 | `ea96cd7` | Rank comparison experiment r=4, 16, 64 (Experiment 2) |
| 2026-11-26 | `956acb0` | Rewrite QLoRA notes, add advanced curriculum plan |
| 2026-11-27 | `d9ee5e0` | QLoRA training scripts for Kaggle and Colab |
| 2026-11-30 | `d957ff6` | Kaggle fixes in one place |
| 2026-11-30 | `802c288` | FP16 instead of BF16 for the T4 (compute capability 7.5) |
| 2026-11-30 | `9ce3b65` | Minimal notebook, all logic in train_qlora.py |
| 2026-11-30 | `679023e` | Cast LoRA params to FP16 after get_peft_model (superseded by 39ec909) |
| 2026-11-30 | `39ec909` | Restore FP32 LoRA weights after SFTTrainer init (root-cause fix, issue 9) |
| 2026-11-30 | `3965f13` | Notebook cell to zip the adapter and create a download link |
| 2026-11-30 | `8a2b5d5` | 7B evaluation script for Kaggle (later replaced) |
| 2026-11-30 | `3f50d2c` | CartNest e-commerce support ticket dataset, first version |
| 2026-11-30 | `00e6624` | Production-ready CartNest pipeline with 3-way evaluation |
| 2026-11-30 | `d18ce80` | Notebook step-by-step explanations and verification cells |

## Appendix G: Further Reading

**Papers**

- Hu et al., 2021. *LoRA: Low-Rank Adaptation of Large Language Models.* [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
- Dettmers et al., 2023. *QLoRA: Efficient Finetuning of Quantized LLMs.* [arXiv:2305.14314](https://arxiv.org/abs/2305.14314)
- Liu et al., 2024. *DoRA: Weight-Decomposed Low-Rank Adaptation.* [arXiv:2402.09353](https://arxiv.org/abs/2402.09353)
- Rafailov et al., 2023. *Direct Preference Optimization: Your Language Model is Secretly a Reward Model.* [arXiv:2305.18290](https://arxiv.org/abs/2305.18290)

**Documentation**

- Hugging Face PEFT: [huggingface.co/docs/peft](https://huggingface.co/docs/peft)
- Hugging Face TRL (SFTTrainer): [huggingface.co/docs/trl](https://huggingface.co/docs/trl)
- bitsandbytes: [huggingface.co/docs/bitsandbytes](https://huggingface.co/docs/bitsandbytes)
- Qwen2.5-7B-Instruct model card: [huggingface.co/Qwen/Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)
- MLX LM (Apple Silicon): [github.com/ml-explore/mlx-lm](https://github.com/ml-explore/mlx-lm)

**In this repository**

- [docs/01-fundamentals.md](docs/01-fundamentals.md), [docs/02-lora.md](docs/02-lora.md), [docs/03-qlora.md](docs/03-qlora.md), [docs/04-training-workflow.md](docs/04-training-workflow.md), [docs/advanced-curriculum.md](docs/advanced-curriculum.md)
- [practical/results/RESULTS.md](practical/results/RESULTS.md)



