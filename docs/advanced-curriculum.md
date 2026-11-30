# Advanced Curriculum — From Fine-Tuning to Production

This document plans the phases after the core curriculum summarized in FINE-TUNING-HANDBOOK.md. It covers everything from Phase 6 onwards, structured the same way the earlier phases were — learn the concept first, understand it deeply, then build it practically. No phase moves forward until the checkpoint is answered.

---

## Where We Are

| What | Status |
|------|--------|
| Fine-tuning fundamentals | UNDERSTOOD |
| LoRA theory and implementation | UNDERSTOOD |
| QLoRA theory | IN PROGRESS |
| SFT pipeline on 0.5B model | PRACTICALLY COMPLETED |
| Rank comparison experiment | PRACTICALLY COMPLETED |
| DPO, serving, evaluation, tracking | NOT STARTED |

We have done SFT with LoRA on a small model. The gap between here and industry proficiency is: larger models, preference training, production serving, and automated evaluation. This curriculum closes that gap step by step.

---

## Phase 6 — QLoRA: Fine-Tuning at Real Scale

### What this phase is about

Everything so far used a 0.5B model, small enough to load in full 16-bit precision on a Mac. Industry uses 7B to 70B models, which do not fit in memory that way. QLoRA is the technique that makes fine-tuning large models possible on a single GPU by loading the base model in 4-bit precision while keeping the LoRA adapters in 16-bit.

This phase has two parts: understand the concepts, then run a 7B fine-tune on Google Colab (free GPU).

---

### Part A — Learn

**What is quantization?**

A model weight is normally stored as a 32-bit or 16-bit floating point number. Quantization means representing it in fewer bits — 8-bit or 4-bit. This shrinks the model's memory footprint significantly.

| Precision | Bits per weight | Memory for 7B model |
|-----------|----------------|---------------------|
| FP32 | 32 | 28 GB |
| FP16 | 16 | 14 GB |
| INT8 | 8 | 7 GB |
| NF4 (QLoRA) | 4 | ~4 GB |

**Why not just use 4-bit for everything?**

4-bit integers lose too much precision for computation. You cannot do matrix multiplication accurately in 4-bit. QLoRA solves this by loading weights in 4-bit (for memory efficiency) but dequantizing them to 16-bit at compute time, doing the calculation in 16-bit, then throwing the result away. The weights stay stored in 4-bit permanently — only the intermediate computation runs at higher precision.

**What is NF4?**

NF4 (NormalFloat4) is a custom 4-bit data type designed specifically for model weights. Regular 4-bit integers (INT4) distribute their 16 possible values evenly across a range. But model weights are not evenly distributed — they cluster around zero in a bell curve. NF4 places its 16 values to match that distribution, so it loses less precision where it matters most.

**What BitsAndBytesConfig actually does**

```python
from transformers import BitsAndBytesConfig

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,           # Load base model weights in 4-bit
    bnb_4bit_quant_type="nf4",   # Use NF4 data type
    bnb_4bit_compute_dtype=torch.bfloat16,  # Compute in BF16
    bnb_4bit_use_double_quant=True,  # Quantize the quantization constants too
)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, quantization_config=bnb_config)
```

The LoRA adapters (A and B matrices) are still trained in full 16-bit. Only the frozen base model weights are 4-bit. This is why QLoRA works — the parts that update are still precise.

**Why Colab and not Mac?**

`bitsandbytes` (the library that handles 4-bit quantization) does not support Apple MPS. It needs CUDA (Nvidia GPU). Colab's free T4 GPU (16GB VRAM) is enough to run QLoRA on a 7B model.

---

### Part A — Checkpoint

Be able to explain:

- [ ] Why a 7B model needs 14GB in FP16 and only ~4GB with QLoRA
- [ ] What the dequantize-compute cycle is and why it allows accurate gradients despite 4-bit storage
- [ ] Why NF4 is better than INT4 for model weights specifically
- [ ] What double quantization is and why it saves extra memory
- [ ] What is still in 16-bit during QLoRA training (LoRA adapters and optimizer states) and what is in 4-bit (base model weights)
- [ ] Why bitsandbytes needs CUDA and not MPS

---

### Part B — Practical

**Environment:** Google Colab (free tier, T4 GPU). Same dataset as Phase 4 — Organizational Procedure Assistant.

**Target model:** Qwen2.5-7B-Instruct (same family as your 0.5B, 14x larger)

**What to build:**
- `practical/train_qlora.py` — QLoRA version of train.py, runs on Colab
- `practical/colab_notebook.ipynb` — Colab notebook: install deps, mount Drive, run training, save adapter
- `practical/experiments/results/qlora_7b.json` — summary: params, loss, adapter size, training time

**Key differences from your existing train.py:**
- Add `BitsAndBytesConfig` and pass it to `from_pretrained`
- Add `prepare_model_for_kbit_training(model)` before LoRA config
- Change model name to `Qwen/Qwen2.5-7B-Instruct`
- Everything else (LoraConfig, SFTTrainer, dataset) stays the same

**What to verify:**
- Adapter trains without OOM errors on the T4
- Eval loss curve is comparable to the 0.5B run
- Adapter file is downloaded and loads correctly on Mac for inference

---

## Phase 7 — DPO: Teaching the Model What is Good

### What this phase is about

SFT teaches the model to produce a correct answer. It does not teach it to prefer a better answer over a worse one. DPO (Direct Preference Optimization) does exactly that. You give it pairs — a chosen response and a rejected response for the same prompt — and it adjusts the model to generate more like the chosen one and less like the rejected one.

This matters because SFT alone produces models that can follow a format but do not reliably produce the best possible output. DPO is the step that separates a model that is "functional" from one that is "good."

---

### Part A — Learn

**What RLHF was (old way)**

RLHF requires three separate components:
1. An SFT model (trained first)
2. A reward model (trained on human preference labels)
3. The main model updated via PPO reinforcement learning using the reward model's scores

This is complex, expensive, and unstable. It was how ChatGPT was originally aligned.

**What DPO does differently**

DPO skips the reward model entirely. It mathematically derives the optimal policy update directly from preference pairs, using the SFT model itself as a reference. The result is a single training pass that achieves similar alignment. TRL supports it out of the box with `DPOTrainer`.

**What the data looks like**

SFT data — one correct answer per prompt:
```json
{"messages": [
  {"role": "user", "content": "Developer missed a deadline"},
  {"role": "assistant", "content": "ISSUE TYPE: Deadline Breach\nSEVERITY: Medium\n..."}
]}
```

DPO data — a chosen and a rejected answer per prompt:
```json
{
  "prompt": "Developer missed a deadline",
  "chosen": "ISSUE TYPE: Deadline Breach\nSEVERITY: Medium\nIMMEDIATE STEPS:\n1. ...",
  "rejected": "Talk to the developer and find out why they missed it."
}
```

The rejected response does not have to be wrong — it just has to be worse. This is where your judgment about quality goes into the training data.

**KTO and ORPO — DPO variants**

KTO (Kahneman-Tversky Optimization) works with single labels — just "good" or "bad" on individual responses, no pairing needed. Easier to collect data for.

ORPO (Odds Ratio Preference Optimization) combines SFT and DPO into a single training pass. Used when you want to do both in one shot.

For learning purposes, standard DPO is the right starting point.

---

### Part A — Checkpoint

Be able to explain:

- [ ] Why SFT alone is not enough to produce high-quality aligned outputs
- [ ] What a preference pair is and how you would create one for your dataset
- [ ] Why DPO does not need a separate reward model
- [ ] What the SFT model is used for during DPO training (it is used as a reference to prevent the model drifting too far)
- [ ] When you would use KTO instead of DPO

---

### Part B — Practical

**What to build:**
- `practical/dataset/dpo_pairs.jsonl` — 60+ preference pairs (chosen vs rejected) for the 12 issue types. Write 5 pairs per issue type. Chosen = structured procedure with all required fields. Rejected = vague or incomplete response.
- `practical/train_dpo.py` — DPO training script using `DPOTrainer` from TRL, starting from the Phase 4 SFT adapter
- Evaluation comparing: base model → SFT adapter → SFT+DPO adapter on the 10 held-out prompts

**What to verify:**
- DPO training runs without errors
- SFT+DPO outputs are qualitatively better than SFT alone on at least 7 of 10 prompts
- Eval loss decreases across epochs

---

## Phase 8 — Serving: Making Models Callable

### What this phase is about

A trained adapter in a folder is not useful to anyone. It needs to be served as an API — something other code can call with a prompt and get a response back. This is what production AI features do. This phase builds the bridge from "I trained a model" to "I have a working API."

---

### Part A — Learn

**What an inference server does**

An inference server loads your model once into memory and handles requests continuously. Without it, every call would reload the model from disk (slow and memory-wasteful). It also handles batching — processing multiple requests together efficiently.

**Ollama vs vLLM**

| | Ollama | vLLM |
|--|--------|------|
| Complexity | Very simple | More involved |
| Use case | Local dev, single user | Production, concurrent users |
| API format | OpenAI-compatible | OpenAI-compatible |
| LoRA adapter support | Yes (via Modelfile) | Yes (--enable-lora flag) |
| When to use | Prototype and test locally | Deploy to serve real traffic |

Both expose the same API format (`/v1/chat/completions`), so the client code is identical. You prototype with Ollama and migrate to vLLM for production without changing your Node.js or Python client.

**What OpenAI-compatible means**

Both servers accept requests in the same JSON format that OpenAI's API uses. This means you can point any existing OpenAI SDK or API client at your local server and it just works — no code change needed on the client side.

**What VRAM vs RAM means at inference**

At inference time (not training), you only need the model weights plus the KV cache (key-value cache for the attention mechanism, which grows with context length). This is significantly less than training memory. A 7B model that needed 24GB to QLoRA-train can often inference in 8–10GB.

---

### Part A — Checkpoint

Be able to explain:

- [ ] Why loading the model for every request is not viable
- [ ] What batching does and why it improves throughput
- [ ] What OpenAI-compatible means and why it matters for existing tooling
- [ ] The difference between VRAM needed for training vs inference on the same model
- [ ] When you would choose Ollama vs vLLM for a given use case

---

### Part B — Practical: Ollama (Local)

**What to build:**
- `practical/serving/Modelfile` — points Ollama to your base model and adapter
- `practical/serving/test_client.py` — Python script calling the local Ollama API
- `practical/serving/test_client.js` — Node.js script doing the same thing

**What to verify:**
- `ollama serve` starts with your adapter loaded
- Python and Node.js clients get valid structured procedure responses
- Latency is measured (time from request to response)

### Part B — Practical: vLLM (Production)

**What to build:**
- `practical/serving/vllm_serve.sh` — shell command to launch vLLM with the adapter
- Latency comparison between Ollama and vLLM on the same 10 prompts

**What to verify:**
- vLLM starts and accepts requests
- Same prompts return consistent outputs
- Latency difference is documented

---

## Phase 9 — Evaluation: Measuring Quality at Scale

### What this phase is about

The manual scoring rubric from Phase 4 (5.0/6.0) works for 10 prompts. It does not scale to hundreds or thousands. LLM-as-judge is how production teams measure model quality automatically — you give a judge model (Claude or GPT-4) the prompt, the response, and a detailed rubric, and it returns a structured score. This phase replaces the manual rubric with automated evaluation.

---

### Part A — Learn

**Why manual scoring does not scale**

Manually reviewing 10 prompts took time and introduced subjective variation. If you have 500 test prompts, or run evaluations nightly, you cannot read every output. You need a reproducible, automated system.

**What LLM-as-judge is**

You send this to a capable model (Claude or GPT-4):

```
You are evaluating an AI assistant's response to a workplace procedure request.

Prompt: [the original user input]
Response: [the model's output]

Score the response from 1-6 on each criterion:
1. Issue type correctly identified (0 or 1)
2. Severity level appropriate (0 or 1)
3. Steps are numbered and actionable (0 or 1)
4. Escalation triggers are present (0 or 1)
5. Documentation requirements listed (0 or 1)
6. Response is specific to the situation (0 or 1)

Return JSON: {"score": <total>, "breakdown": {...}, "reasoning": "..."}
```

The judge model returns a structured score. You collect scores across all test prompts and get aggregate statistics automatically.

**What to watch out for**

LLM judges have biases — they tend to prefer longer responses, responses that match their own output style, and responses that are more confident. You need to validate that your judge's scores correlate with human judgment before trusting them fully.

---

### Part A — Checkpoint

Be able to explain:

- [ ] Why automated evaluation is necessary beyond a certain scale
- [ ] What information the judge model needs to score fairly
- [ ] What biases LLM judges have and how to partially mitigate them
- [ ] How you would validate that your judge scores agree with human judgment

---

### Part B — Practical

**What to build:**
- `practical/evaluation/llm_judge.py` — sends each output (base, SFT, DPO) to Claude via API with the scoring rubric, collects JSON scores
- Updated comparison table: manual scores vs LLM judge scores, all three model versions
- `practical/evaluation/judge_results.jsonl` — saved judge outputs for all prompts and all model versions

**What to verify:**
- Judge scores are consistent (same prompt scored twice returns similar results)
- Judge scores correlate with the manual scores from Phase 4 (they should be close)
- Automated run completes for all 10 prompts in under 2 minutes

---

## Phase 10 — Experiment Tracking with W&B

### What this phase is about

This is the shortest phase but one of the most professionally visible. Weights & Biases (W&B) is experiment tracking software. Every training run logs automatically — loss curves, hyperparameters, hardware usage — and results are viewable in a web dashboard that you can share with a link. It is a one-line change to the training script and is expected at every professional ML team.

---

### Learn and Practical (combined — this is a quick add)

**What W&B tracks automatically when you add it:**
- Loss curve per step
- Eval loss per epoch
- Learning rate schedule
- GPU memory usage
- Hyperparameters (rank, alpha, batch size, epochs, etc.)

**What to do:**

1. Create a free W&B account at wandb.ai
2. Run `wandb login` once
3. In every SFTConfig, change `report_to="none"` to `report_to="wandb"`
4. Add at the top of each training script:
```python
import wandb
wandb.init(project="fine-tuning-exploration", name=f"r{rank}-{date}")
```

That is it. All past experiments should be re-logged manually as a W&B summary table so the rank comparison lives there too.

**What to build:**
- Updated `train.py`, `train_qlora.py`, `train_dpo.py`, `train_rank.py` — all with W&B logging
- One W&B project with all runs: r=4, r=16, r=64, QLoRA-7B, DPO

**What to verify:**
- Dashboard at wandb.ai shows all runs with loss curves
- Hyperparameter table compares all runs side by side
- Link is shareable

---

## Recommended order and timeline

| Phase | Topic | Environment | Approx time |
|-------|-------|-------------|-------------|
| 6 | QLoRA on 7B | Google Colab | 1–2 days learning + 1 Colab run |
| 7 | DPO | Mac (0.5B) or Colab (7B) | 1–2 days learning + dataset creation |
| 8 | Serving with Ollama + vLLM | Mac (Ollama), any server (vLLM) | 1 day |
| 9 | LLM-as-judge evaluation | Mac (API calls) | Half day |
| 10 | W&B tracking | Mac (config change) | 1 hour, can be done during Phase 6 |

Add W&B during Phase 6 — that way every run from that point forward is tracked automatically.

---

## What proficiency looks like at the end

After completing these phases, you can:

- Explain and implement SFT, QLoRA, and DPO — the three techniques that cover 95% of production fine-tuning
- Train any model from 0.5B to 70B using the right technique for the hardware
- Serve a fine-tuned model locally (Ollama) or in production (vLLM) with an API that any client can call
- Evaluate model quality automatically without reading every output
- Track and compare experiments in a shareable dashboard

This is the full production fine-tuning skill set listed in job postings for ML engineer and AI engineer roles.
