# Phase 3 — QLoRA

**Status:** IN PROGRESS  
**Goal:** Understand quantization and QLoRA deeply enough to explain every component, run it on a real model, and know when to use it over plain LoRA.

---

## The problem QLoRA solves

Before understanding QLoRA, you need to understand the problem it was designed to fix.

You already know LoRA. It is brilliant — instead of updating all 7 billion weights of a large model, you freeze the base and only train tiny A and B matrices. Memory usage drops dramatically because you do not need optimizer states for 7 billion weights.

But there is still one problem LoRA does not solve: **you still have to load the base model into GPU memory**.

The base model is frozen, yes. But it still has to sit in VRAM so the forward pass can run through it. For a 7B model in FP16, that is 14 GB — just to hold the weights. Add the LoRA adapters, optimizer states, and activations, and you are at 18+ GB. A free Colab T4 GPU has 15 GB total. A consumer RTX 3090 has 24 GB.

LoRA made training affordable in terms of *what updates*. QLoRA makes it affordable in terms of *what loads*.

---

## Step 1: How numbers are stored in a computer

Everything in a computer is stored as bits — 0s and 1s. A single bit can be 0 or 1. Two bits can represent four values (00, 01, 10, 11). Eight bits can represent 256 values. Sixteen bits can represent 65,536 values.

A model weight is just a number — something like `0.38291847` or `-0.00419213`. To store a number like that in a computer, you use a **floating point format**, which splits the bits into three parts:

- **Sign bit** — is the number positive or negative
- **Exponent** — how big or small (the power of 2)
- **Mantissa (fraction)** — the actual digits of precision

**FP32 — 32 bits:**
```
1 sign bit + 8 exponent bits + 23 mantissa bits = 32 bits = 4 bytes
```
Very precise. Can represent numbers from roughly 10^-38 to 10^38 with about 7 decimal digits of precision.

**FP16 — 16 bits:**
```
1 sign bit + 5 exponent bits + 10 mantissa bits = 16 bits = 2 bytes
```
Half the size. Less precision — only about 3 decimal digits. The range is also smaller (10^-8 to 65504). Good enough for neural networks in most cases.

**BF16 (Brain Float 16) — 16 bits:**
```
1 sign bit + 8 exponent bits + 7 mantissa bits = 16 bits = 2 bytes
```
Same size as FP16 but different trade-off: keeps the full exponent range of FP32 (so it can represent very large and very small numbers), but sacrifices even more mantissa precision. Used in training because the range matters more than the decimal digits for gradient stability.

---

## Step 2: Why model memory = weights × bytes per weight

A neural network is just a collection of weight matrices. During a forward pass, inputs flow through these matrices via matrix multiplication. Each weight is one number.

**7B model** means 7,000,000,000 weights.

Each weight stored in FP16 takes 2 bytes.

```
7,000,000,000 weights × 2 bytes = 14,000,000,000 bytes
```

Now convert to gigabytes. 1 GB = 1,073,741,824 bytes (that's 2^30). In practice people use 1 GB = 1,000,000,000 bytes for rough estimates:

```
14,000,000,000 ÷ 1,000,000,000 = 14 GB
```

That is where "14 GB for a 7B model in FP16" comes from. It is just multiplication.

For other precisions:

| Precision | Bytes per weight | 7B model memory |
|-----------|-----------------|----------------|
| FP32 | 4 bytes | 7B × 4 = 28 GB |
| FP16 | 2 bytes | 7B × 2 = 14 GB |
| INT8 | 1 byte | 7B × 1 = 7 GB |
| NF4 | 0.5 bytes | 7B × 0.5 = 3.5 GB |

4-bit means half a byte per weight (since 1 byte = 8 bits, and 4 bits = half a byte). Two weights fit in one byte. That is why 4-bit cuts memory by 4x compared to FP16.

---

## Step 3: What quantization actually is

Quantization means: take a high-precision number and represent it using fewer bits by snapping it to the nearest available value.

Think of it like rounding. If you have the number `3.7281` and you are only allowed to use whole numbers, you round to `4`. You lost some precision, but the number is representable in your limited format.

Quantization does the same thing with model weights. You take a weight like `0.38291847` (FP16) and map it to the nearest value in a 4-bit format that only has 16 possible values.

**The challenge:** which 16 values do you pick?

---

## Step 4: INT4 — the naive approach and its problem

The simplest approach to 4-bit quantization: divide the range of weights evenly into 16 slots.

If the weights in a layer range from -1.0 to +1.0, the 16 uniformly spaced values would be:

```
Slot:   0      1      2      3      4      5      6      7
Value: -1.00  -0.875 -0.75  -0.625 -0.50  -0.375 -0.25  -0.125

Slot:   8      9      10     11     12     13     14     15
Value:  0.00   0.125  0.25   0.375  0.50   0.625  0.75   0.875
```

Your weight `0.38291847` would snap to slot 11 (value `0.375`). The error is `0.38291847 - 0.375 = 0.00791847`. Small.

This is called **uniform quantization** or **INT4**. It seems reasonable.

**The problem:** model weights are not uniformly distributed.

Look at what the distribution of weights in a trained neural network actually looks like:

```
Frequency
   │
   │          ████
   │        ████████
   │      ████████████
   │    ████████████████
   │  ████████████████████
   │████████████████████████
   └─────────────────────────
  -1.0   -0.5    0.0   0.5   1.0
```

The vast majority of weights are clustered near zero. Very few weights are near -1.0 or +1.0.

With uniform INT4, you have 8 slots covering -1.0 to 0.0 and 8 slots covering 0.0 to 1.0. But almost all your weights are in the tiny region around 0.0 — say, -0.3 to +0.3 — and you only have 4 or 5 slots covering that entire region. Everything gets crowded and imprecise right where it matters most.

You are spending slots on the -0.9 to -0.6 region where maybe 0.1% of your weights live.

---

## Step 5: NF4 — the right approach

NF4 (NormalFloat4) is a custom 4-bit data type designed specifically for the distribution that neural network weights actually follow.

The insight: instead of placing the 16 values evenly across the range, place them so that **each slot covers an equal portion of the probability distribution**.

For a normal distribution (bell curve), this means more slots near 0 and fewer slots at the extremes — because that is where the data actually is.

**INT4 (uniform) values:**
```
-1.0, -0.875, -0.75, -0.625, -0.50, -0.375, -0.25, -0.125,
 0.0,  0.125,  0.25,  0.375,  0.50,  0.625,  0.75,  0.875
```

**NF4 values (approximate):**
```
-1.0, -0.694, -0.519, -0.376, -0.247, -0.126, 0.0, 0.0,
 0.126, 0.247, 0.376, 0.519, 0.694, 0.874, 1.0
```

The NF4 slots are denser near 0 (smaller gaps between values) and sparser near the extremes. So when you snap `0.38291847` to its nearest NF4 value, the nearest slot is closer to it than the nearest INT4 slot would be — the rounding error is smaller.

**"Information-theoretically optimal"** means: mathematically, given a normal distribution and exactly 4 bits (16 slots), NF4 is the arrangement that minimizes the average quantization error across all weights. You cannot do better with 4 bits if the data is normally distributed.

---

## Step 6: The dequantize-compute cycle

Here is the critical question: if weights are stored in 4-bit, how does the matrix multiplication actually run? CPUs and GPUs do not have native 4-bit matrix multiplication kernels. They work in 16-bit or 32-bit.

The answer: **dequantize before computing, then throw the result away**.

Here is what happens for each layer during a forward pass:

```
In GPU memory (permanent, stays here the whole time):
  W_nf4 = [7, 2, 11, 0, 14, 5, ...]   ← 4-bit indices into the NF4 table

Step 1 — Dequantize:
  Look up each index in the NF4 value table
  W_bf16 = [0.247, -0.519, 0.519, -1.0, 0.874, -0.247, ...]  ← BF16 values
  This is a temporary tensor, created on the fly

Step 2 — Compute:
  output = input_bf16 × W_bf16        ← standard matrix multiply in BF16
  This runs with full BF16 precision

Step 3 — Discard:
  W_bf16 is freed from memory          ← it was temporary
  W_nf4 stays in memory unchanged      ← always 4-bit

Step 4 — Backpropagation:
  Gradient of the loss flows backward through the BF16 computation
  The gradient reaches W_bf16 (which existed during the forward pass)
  BUT: W_nf4 is frozen (LoRA rule — base model is never updated)
  So the gradient is NOT used to update W_nf4
  The gradient flows to the LoRA A and B matrices instead (they are BF16)
  A and B are updated normally
```

The key reason this works: **LoRA freezes the base model anyway**. You were never going to update those base model weights during training. You only need them for the forward pass. As long as the forward pass is accurate enough (BF16 is accurate enough), the whole thing works.

---

## Step 7: Double quantization

When you quantize a block of weights, you need a **scale factor** (also called a quantization constant) to map the raw 4-bit indices back to real values. Each small block of weights (typically 64 weights) has its own scale factor.

For a 7B model with blocks of 64 weights:
```
7,000,000,000 weights ÷ 64 weights per block = 109,375,000 blocks
109,375,000 scale factors × 4 bytes each (FP32) = 437,500,000 bytes ≈ 437 MB
```

That's nearly half a gigabyte just for the quantization metadata. It partially undermines the memory savings.

**Double quantization** quantizes the scale factors themselves — from FP32 (4 bytes each) down to FP8 (1 byte each):

```
437 MB × (1/4) = ~109 MB
```

A saving of ~328 MB on a 7B model. Not massive, but adds up. The scale factors for the scale factors are stored in FP32 (there are very few of them, so the memory cost is negligible).

---

## Step 8: What lives where in memory during QLoRA training

```
GPU Memory during QLoRA training (7B model):
┌─────────────────────────────────────────────────────────┐
│ Base model weights (7B params)    NF4 4-bit    ~3.5 GB  │  ← frozen, never changes
│ Scale factors (quantization)      FP8          ~100 MB  │  ← double quantization
│                                                         │
│ LoRA A matrices                   BF16         ~100 MB  │  ← trainable
│ LoRA B matrices                   BF16         ~100 MB  │  ← trainable
│ Optimizer states (A and B only)   FP32         ~400 MB  │  ← only for LoRA params
│                                                         │
│ Activations (forward pass)        BF16         ~1-2 GB  │  ← temporary
│ Dequantized layer (one at a time) BF16         ~200 MB  │  ← temporary, reused
└─────────────────────────────────────────────────────────┘
Total:  ~6-7 GB   →   fits on a 15GB T4 (Colab free tier)
```

Compare with plain LoRA on the same 7B model:

```
GPU Memory during LoRA training (7B model, no quantization):
┌─────────────────────────────────────────────────────────┐
│ Base model weights (7B params)    FP16         ~14 GB   │  ← frozen but full precision
│ LoRA A matrices                   FP16         ~100 MB  │
│ LoRA B matrices                   FP16         ~100 MB  │
│ Optimizer states (A and B only)   FP32         ~400 MB  │
│ Activations                       FP16         ~2 GB    │
└─────────────────────────────────────────────────────────┘
Total:  ~17-18 GB   →   does NOT fit on a 15GB T4
```

The difference is entirely the base model: 14 GB in FP16 vs 3.5 GB in NF4.

---

## Step 9: LoRA vs QLoRA — when to use each

This is the practical decision you will make on every project.

| Question | LoRA | QLoRA |
|----------|------|-------|
| Does the base model fit in VRAM at FP16? | Use LoRA | — |
| Does it NOT fit at FP16 but fits at 4-bit? | — | Use QLoRA |
| Is CUDA available? | Either works | Required (bitsandbytes needs CUDA) |
| Is Apple MPS the only GPU? | Only option | Not possible |
| Do you need maximum quality? | Slightly better | Slight quality loss from quantization |
| Is training speed a concern? | Slightly faster | ~10-30% slower due to dequantize overhead |

**The rule of thumb:**
- Model ≤ 1-2B on 16 GB RAM → LoRA (what you have been doing)
- Model 7B-13B on 16-24 GB VRAM → QLoRA
- Model 70B → QLoRA on multiple GPUs, or a managed cloud service

**Your situation specifically:** Your Mac has 16 GB unified memory. The 0.5B model fits easily with LoRA — no need for QLoRA. If you want to train a 7B model, you need a Colab T4 (15 GB VRAM) with QLoRA. That is the next practical step.

---

## Step 10: The code difference between LoRA and QLoRA

Your existing `train.py` does this:

```python
# LoRA — load base model in FP16
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float16)
```

QLoRA adds three things:

```python
from transformers import BitsAndBytesConfig

# 1. Define quantization config
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",           # use NF4, not uniform INT4
    bnb_4bit_compute_dtype=torch.bfloat16,  # dequantize to BF16 for compute
    bnb_4bit_use_double_quant=True,       # quantize the scale factors too
)

# 2. Load model with quantization config instead of dtype
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=bnb_config,       # replaces dtype=torch.float16
)

# 3. Prepare model for k-bit training (required step — sets up gradient checkpointing)
from peft import prepare_model_for_kbit_training
model = prepare_model_for_kbit_training(model)

# Everything after this — LoraConfig, get_peft_model, SFTTrainer — is identical
```

That is the entire difference in code. Everything else in your pipeline stays the same.

---

## Summary: Why QLoRA exists and what it solves

| Problem | LoRA's answer | QLoRA's additional answer |
|---------|--------------|--------------------------|
| Training all 7B weights uses too much memory | Freeze base, only train A and B | Same |
| Optimizer states for 7B params are huge | Only optimizer states for A and B | Same |
| Base model itself takes 14 GB in FP16 | Nothing — still loads at FP16 | Load base in NF4 (4-bit) → 3.5 GB |
| 4-bit math is inaccurate | — | Dequantize to BF16 for compute, store in NF4 |
| Uniform 4-bit wastes slots | — | NF4 places slots where weights actually are |
| Quantization metadata is large | — | Double quantization compresses it further |

**One sentence:** QLoRA takes LoRA — which solved the update cost — and adds NF4 quantization to also solve the load cost, making it possible to fine-tune 7B+ models on a single consumer GPU.

---

## Checkpoint — be able to explain

- [ ] A 7B model has 7 billion weights. Each weight in FP16 takes 2 bytes. Walk through the exact multiplication to get 14 GB.
- [ ] Why does the distribution of model weights matter for quantization? What goes wrong with uniform INT4?
- [ ] What NF4 does differently from INT4, and why that is better for model weights specifically.
- [ ] Walk through the dequantize-compute cycle step by step — what is in 4-bit, what is in BF16, and when each exists in memory.
- [ ] What double quantization is and what problem it solves.
- [ ] In the memory layout table, explain why the optimizer states only cover the LoRA params and not the base model.
- [ ] Given a 13B model: calculate its FP16 memory, its NF4 memory, and decide which GPU it would fit on with QLoRA.
- [ ] Why can you not run QLoRA on a Mac but you can run LoRA?
- [ ] What three lines of code differ between your existing LoRA train.py and a QLoRA version?
