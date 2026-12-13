# Mixed-Precision MoE with Ternary Experts: Design & Architecture Guide

A step-by-step plan for designing, building and testing a Mixture-of-Experts model with two expert groups: a **small precise group** (high-bit) and a **large capacity group** (ternary 1.58-bit).

> Status: prototype design. All sizes are starting values to tune, not proven optima. Quantization here is *simulated* (fake-quant), so it measures model quality, not speed.

---

## 0. The idea in one paragraph

Most MoE parameters live in the expert FFNs. Making them ternary cuts memory roughly 5x to 10x per expert versus INT8/FP16, so the same memory can hold many more experts. But some work (exact arithmetic, code syntax, factual recall) is sensitive to weight error. So keep a few experts at higher precision and let a router send tokens to whichever group suits them. Everything shared by all tokens (embedding, attention) stays at INT8, and the router, aggregation and LM head stay at FP16.

**Hypothesis to test:** at equal total memory and equal active compute, a mixed model (few INT8 experts + many ternary experts) beats both an all-ternary model and an all-4-bit model on exact tasks, without hurting general loss.

---

## 1. Architecture overview

```
Tokens
  |
  v
Input + Embedding ............ INT8
  |
  v   (repeated for each of L blocks)
+---------------------------------------------+
| RMSNorm -> Shared Attention ......... INT8  |
|   + residual                                |
| RMSNorm -> Router ................... FP16  |
|            |                                |
|     top-k selection per token               |
|        |                      |             |
|        v                      v             |
|  PRECISE GROUP          CAPACITY GROUP      |
|  few experts            many experts        |
|  INT8                   Ternary 1.58-bit    |
|  (A1, A2)               (B1 ... B8)         |
|        \                      /             |
|         v                    v              |
|     Expert Aggregation ........... FP16     |
|   + residual                                |
+---------------------------------------------+
  |
  v
Final RMSNorm -> Output + LM Head ... FP16
  |
  v
Logits
```

### Precision map

| Component              | Precision        | Why                                                        |
|------------------------|------------------|------------------------------------------------------------|
| Input + embedding      | INT8             | Small share of params; touches every token                 |
| Shared attention       | INT8             | Every token uses it; sensitive to error; small share       |
| Router                 | FP16             | Tiny, and routing errors misroute tokens                   |
| Precise experts        | INT8             | Few experts for error-sensitive work                       |
| Capacity experts       | Ternary 1.58-bit | Bulk of parameters, where the memory savings come from     |
| Expert aggregation     | FP16             | Weighted sum of mixed-precision outputs                    |
| Output + LM head       | FP16             | Directly produces logits                                   |

---

## Step 1: Fix the budget and the question

Decide these before writing code:

1. **Memory budget** for expert weights (for example 8 MB per layer, or a total in MB).
2. **Active compute**: top-k and expert width held constant across all variants.
3. **Success criteria** (see Step 10): which metrics, how many seeds.
4. **Compute available**: a free Colab/Kaggle GPU is enough for a 10 to 50M-parameter prototype.

---

## Step 2: Choose a starter configuration

| Hyperparameter        | Starter value | Notes                                      |
|-----------------------|---------------|--------------------------------------------|
| `n_layers`            | 4             | Scale up only after the idea shows signal  |
| `d_model`             | 256           |                                            |
| `n_heads`             | 4             |                                            |
| `d_ff` (expert hidden)| 512           | SwiGLU experts (3 matrices each)           |
| Precise experts       | 2             | INT8                                       |
| Ternary experts       | 8             | 1.58-bit                                   |
| `top_k`               | 2             | Same in every variant                      |
| Vocab                 | 8k to 32k     | Smaller vocab keeps the LM head cheap      |
| Context length        | 256           |                                            |

This gives roughly 20M parameters.

---

## Step 3: Build the quantizers

Two straight-through-estimator (STE) quantizers. The forward pass uses quantized values; the backward pass passes gradients to the latent full-precision weights.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

def ternary_ste(w, eps=1e-5):
    """BitNet b1.58 style: absmean scale, weights -> {-1, 0, +1} * scale."""
    scale = w.abs().mean().clamp(min=eps)
    w_q = (w / scale).round().clamp(-1, 1) * scale
    return w + (w_q - w).detach()

def int8_weight_ste(w):
    """Per-output-channel symmetric INT8."""
    scale = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127
    w_q = (w / scale).round().clamp(-127, 127) * scale
    return w + (w_q - w).detach()

def act_quant_int8(x):
    """Per-token symmetric INT8 activations."""
    scale = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127
    x_q = (x / scale).round().clamp(-128, 127) * scale
    return x + (x_q - x).detach()
```

---

## Step 4: Build the layers

```python
class BitLinear(nn.Linear):
    """Ternary weights, INT8 per-token activations."""
    def __init__(self, in_f, out_f):
        super().__init__(in_f, out_f, bias=False)
    def forward(self, x):
        return F.linear(act_quant_int8(x), ternary_ste(self.weight))

class Int8Linear(nn.Linear):
    """INT8 weights and activations."""
    def __init__(self, in_f, out_f):
        super().__init__(in_f, out_f, bias=False)
    def forward(self, x):
        return F.linear(act_quant_int8(x), int8_weight_ste(self.weight))

class ExpertFFN(nn.Module):
    """SwiGLU expert. Pass BitLinear or Int8Linear."""
    def __init__(self, d_model, d_ff, Linear):
        super().__init__()
        self.w_gate = Linear(d_model, d_ff)
        self.w_up   = Linear(d_model, d_ff)
        self.w_down = Linear(d_ff, d_model)
    def forward(self, x):
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))
```

Notes:

- Apply RMSNorm *before* each quantized layer so activations have a stable range.
- Attention projections (Q, K, V, O) use `Int8Linear`. Keep softmax and attention scores in FP16/FP32.
- Embedding: fake-quantize the embedding table to INT8 (per row) at lookup.
- **Do not tie** the embedding and the LM head: the embedding is INT8 and the head is FP16.

---

## Step 5: Design the router

Start simple: **one router over all experts** (precise and ternary together), top-k softmax gating.

- Router is a single `nn.Linear(d_model, n_experts, bias=False)` kept in FP16/FP32.
- Normalize the top-k weights so they sum to 1.
- Add a **load-balancing loss** so no expert collapses:

```python
# probs: (N, E) router softmax; topi: (N, k) selected expert ids
frac = F.one_hot(topi, E).float().sum(1).mean(0) / top_k   # share of assignments per expert
prob = probs.mean(0)                                        # mean router probability
aux_loss = E * (frac * prob).sum()
```

- Use a small coefficient (for example 0.01) and tune.

**Open design question:** a single router will not automatically prefer the precise group for exact tasks. Variants to try later:

1. Two-stage routing: choose a group first, then an expert inside it.
2. A learned bias that nudges selected token types toward the precise group.
3. A separate balance loss per group, so the small precise group is not starved or overloaded.

---

## Step 6: Build the MoE layer

Reference implementation (loops over experts; fine for a prototype):

```python
class MixedMoE(nn.Module):
    def __init__(self, d_model, d_ff, n_precise, n_ternary, top_k):
        super().__init__()
        self.experts = nn.ModuleList(
            [ExpertFFN(d_model, d_ff, Int8Linear) for _ in range(n_precise)] +
            [ExpertFFN(d_model, d_ff, BitLinear)  for _ in range(n_ternary)]
        )
        self.n_precise = n_precise
        self.top_k = top_k
        self.router = nn.Linear(d_model, len(self.experts), bias=False)

    def forward(self, x):
        B, T, D = x.shape
        flat = x.reshape(-1, D)
        E = len(self.experts)

        probs = self.router(flat.float()).softmax(-1)
        topv, topi = probs.topk(self.top_k, dim=-1)
        topv = topv / topv.sum(-1, keepdim=True)

        out = torch.zeros_like(flat)
        for e, expert in enumerate(self.experts):
            tok_idx, slot = (topi == e).nonzero(as_tuple=True)
            if tok_idx.numel() == 0:
                continue
            y = expert(flat[tok_idx])
            w = topv[tok_idx, slot].unsqueeze(-1).to(y.dtype)
            out.index_add_(0, tok_idx, (y * w).to(out.dtype))

        frac = F.one_hot(topi, E).float().sum(1).mean(0) / self.top_k
        aux_loss = E * (frac * probs.mean(0)).sum()
        precise_share = frac[: self.n_precise].sum()   # log this
        return out.reshape(B, T, D), aux_loss, precise_share
```

---

## Step 7: Assemble the model

For each block:

1. `x = x + Attention(RMSNorm(x))` using INT8 projections
2. `moe_out, aux, share = MixedMoE(RMSNorm(x))`
3. `x = x + moe_out`

After the last block: final RMSNorm, then a separate FP16 `nn.Linear` LM head.

Total loss = cross-entropy + `aux_coef * sum(aux over layers)`.

---

## Step 8: Build equal-memory baselines

Compare at **equal expert memory** and **equal top-k/expert width**. Memory per expert is proportional to bits per weight.

Worked example for one layer of the starter config:

- Mixed: 2 x 8 bits + 8 x 1.58 bits = 28.6 expert-bit-units
- **All-ternary:** 28.6 / 1.58 = about 18 experts
- **All-4-bit:** 28.6 / 4 = about 7 experts

Notes:

- Real GPU kernels often store ternary weights as INT2 (2 bits), which changes the arithmetic. Decide whether you count 1.58 or 2 bits, and use the same rule for every variant.
- Keep attention, embedding, router and head identical across variants so only the experts differ.

| Variant | Experts |
|---------|---------|
| A: all-ternary | about 18 ternary |
| B: all-4-bit   | about 7 at 4-bit |
| C: mixed (yours) | 2 INT8 + 8 ternary |

---

## Step 9: Training recipe

- **Optimizer:** AdamW, FP32 master (latent) weights; bf16/fp16 autocast for the FP16 parts.
- **Schedule:** warmup then cosine decay. Ternary training often needs a higher learning rate than FP training, so sweep it per variant.
- **Aux loss coefficient:** start at 0.01.
- **Data:** TinyStories or WikiText-103 for general loss, plus a small synthetic exact-task set mixed in (arithmetic, simple code) so the precise group has something to specialize on.
- **Fairness:** same data, same token count, same seeds across variants. Run at least 3 seeds.
- **Logging:** loss, per-expert token share, share routed to the precise group, router entropy.

---

## Step 10: Evaluation

1. **General quality:** validation loss / perplexity on held-out text.
2. **Exact tasks:** exact-match accuracy on (a) multi-digit addition, (b) short code completion.
3. **Routing analysis:** what fraction of digit/code tokens go to the precise group versus ordinary words? This directly tests the "accurate vs. creative" intuition.
4. **Memory:** report actual (simulated) bytes per variant.

**Decision rule (example):** the idea works if variant C beats A and B on exact-task accuracy while its general loss is within seed noise of the best baseline.

---

## Step 11: Ablations

- Precise-group precision: INT8 vs FP16 vs 4-bit
- Precise memory share: 10%, 25%, 50%
- Number of ternary experts at fixed memory: 8, 16, 32, 64 (find where gains flatten)
- Attention precision: INT8 vs ternary
- Routing: single router vs two-stage vs per-group balance loss

---

## Step 12: Sanity checks and common pitfalls

- [ ] Quantized ternary weights contain only {-1, 0, +1} after dividing by the scale
- [ ] Gradients reach the router and the latent weights (no `None` grads)
- [ ] No expert (or group) collapses: watch per-expert token share
- [ ] Loss decreases smoothly; ternary training can be unstable if the learning rate is wrong
- [ ] Baselines really match in memory and active compute
- [ ] Eval data is not in the training set
- [ ] Results hold across multiple seeds, not one lucky run

Known risks: router collapse, load imbalance between a tiny precise group and a big ternary group, and small-scale results not transferring to large scale.

---

## Step 13: Beyond the prototype

- **Real speed:** needs custom kernels (packed ternary matmul, mixed-precision grouped GEMM). Fake-quant does not make anything faster.
- **Efficient dispatch:** replace the per-expert loop with batched/grouped expert execution.
- **Scale up:** more layers and width, then re-run the equal-memory comparison.
- **Alternative initialization:** up-cycle from a pretrained dense model instead of training from scratch (the approach MoTE takes).

---

## Open decisions (yours)

1. Precise-group precision: INT8, FP16 or 4-bit?
2. Single router or two-stage group routing?
3. Count ternary as 1.58 or 2 bits for memory matching?
4. Train from scratch or up-cycle a dense checkpoint?

---

## Related work

| Paper | Relevance |
|-------|-----------|
| MoTE, arXiv 2506.14435 | Ternary routed experts plus a full-precision shared expert; more low-precision experts beat fewer high-precision ones at equal memory |
| MxMoE, arXiv 2505.05799 | Mixed-precision quantization for MoE with mixed-precision grouped-GEMM kernels |
| DynaExq, arXiv 2511.15015 | Runtime allocation of high-precision experts under a memory budget |
| DPA-MoE, EMNLP Findings 2026 | Post-routing precision allocation per selected expert |
| ButterflyMoE, arXiv 2601.13563 | Shared ternary prototype with learned rotations; sub-linear memory in expert count |
| BitNet b1.58 2B4T, arXiv 2504.12285 | Native ternary LLM at 2B scale |
| BitDistill, arXiv 2510.13998 | Converting full-precision LLMs to ternary |

No paper found so far builds this exact structure (two *routed* expert groups, one precise and one ternary, trained jointly). Verify claims against the original papers before citing.
