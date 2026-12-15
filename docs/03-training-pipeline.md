# 03 — Training Pipeline

From a directory of raw text to a trained MoMQGE checkpoint: corpus preparation, sequence
construction, the causal language-modeling objective, AdamW, learning-rate scheduling, and the
quantization-aware training loop that ties it all together.

**Prerequisites:** [Document 01](01-architecture-overview.md), [Document 02](02-tokenization-and-embeddings.md).
**Related:** [04 Mixed Precision & Quantization](04-mixed-precision-and-quantization.md) for the
fake-quant/STE mechanics referenced throughout; [05 MoE](05-mixture-of-experts.md) for the auxiliary
load-balancing loss that joins the objective in §5.4.

---

## Table of contents

1. [Pipeline overview](#1-pipeline-overview)
2. [Corpus selection and preparation](#2-corpus-selection-and-preparation)
3. [From text to token sequences: packing and truncation](#3-from-text-to-token-sequences-packing-and-truncation)
4. [Batch construction](#4-batch-construction)
5. [The objective: causal language modeling](#5-the-objective-causal-language-modeling)
6. [Optimization: AdamW](#6-optimization-adamw)
7. [Learning-rate scheduling: warmup and cosine decay](#7-learning-rate-scheduling-warmup-and-cosine-decay)
8. [Gradient clipping and stability](#8-gradient-clipping-and-stability)
9. [The quantization-aware training loop](#9-the-quantization-aware-training-loop)
10. [Initialization strategies: scratch vs up-cycling](#10-initialization-strategies-scratch-vs-up-cycling)
11. [Logging, checkpointing, and reproducibility](#11-logging-checkpointing-and-reproducibility)
12. [Hyperparameter budget for the starter scale](#12-hyperparameter-budget-for-the-starter-scale)
13. [Failure modes](#13-failure-modes)
14. [v2: Four-stage training schedule (proposed)](#14-v2-four-stage-training-schedule-proposed)
15. [Checklist](#15-checklist)

---

## 1. Pipeline overview

```
raw text files / dataset shards
        |
        |  [A] dedup, filter, license check
        v
clean corpus (UTF-8 text)
        |
        |  [B] tokenizer training (once, on a sample)     -> tokenizer artifact (Document 02)
        v
        |
        |  [C] tokenize entire corpus                    -> token id streams
        v
token id arrays (uint16 if V <= 65535)
        |
        |  [D] concatenate + chunk into fixed-length sequences, insert <eos> between docs
        v
training sequences [num_sequences, 256]
        |
        |  [E] shuffle + batch                           -> [B, 256] per step
        v
   +----------- training step -----------------------------+
   |                                                       |
   |  forward:  fake-quant QAT path (Document 04)          |
   |  loss:     causal cross-entropy + MoE balance loss    |
   |  backward: STE through quantizers                     |
   |  clip:     global-norm gradient clipping              |
   |  step:     AdamW on FP32 master weights               |
   |  schedule: warmup then cosine decay                   |
   |  log:      losses, routing stats, scales, grad norms  |
   |                                                       |
   +-------------------------------------------------------+
        |
        v
checkpoint (latent FP32 master weights + optimizer state + config + run metadata)
```

Stages A–E run **once** and produce an immutable dataset artifact. The training step repeats. This
separation is essential for reproducibility: if tokenization happened inside the training loop,
different runs could see different data orderings or sharding for reasons unrelated to the seed.

---

## 2. Corpus selection and preparation

### 2.1 The spec's starting point

Manuscript §7.2 names two candidates plus a synthetic mixture:

| Source | Scale | Character | Fit for the starter prototype |
|---|---|---|---|
| **TinyStories** | ~2M stories, hundreds of millions of tokens | Simple synthetic children's English, grammatical, low vocabulary diversity | Excellent for a 20–25M-parameter model: the achievable quality ceiling matches the model's capacity, so general-loss differences between variants are measurable rather than saturated |
| **WikiText-103** | ~103M tokens | Encyclopedic English, higher vocabulary diversity, long-range structure | Harder; a 4-layer 256-wide model will plateau well above the entropy of the data, compressing the dynamic range in which variants can differ |
| **Synthetic exact-task mixture** | Generated | Multi-digit addition, simple code | Required to make RQ1 measurable at all |

### 2.2 Why corpus choice is an experimental-design decision

The success criterion (§8.3 of the manuscript) requires variant C's general validation loss to stay
"within the observed seed-level variability of the best baseline." That criterion is only informative
if the task is in the model's **sensitive band**:

```
too easy      -> all variants reach near-zero loss; no separation; criterion trivially satisfied
too hard      -> all variants plateau at high loss; differences are noise; criterion uninformative
right size    -> variants separate measurably; criterion has teeth
```

For a 4-layer, `d = 256`, ~25M-parameter model, **TinyStories is in the sensitive band** and
WikiText-103 is likely too hard. This is a reasoned recommendation, not an established fact — it
should be confirmed with a short pilot run (a few thousand steps, one seed) before committing.

### 2.3 Data hygiene

| Step | Why |
|---|---|
| Exact-duplicate removal (hash whole documents) | Duplicates inflate apparent data, bias the loss toward memorization, and can leak eval content |
| Near-duplicate removal (MinHash / simhash) | Optional at prototype scale; exact dedup is the minimum |
| Language filter | Mixed-language corpora waste capacity at `V = 8k`; keep the corpus monolingual for a controlled experiment |
| Toxicity / PII filter | Less critical for TinyStories; mandatory if web-crawled data is used |
| License and provenance record | Required for reproducibility documentation |
| **Eval-set exclusion** | The validation split and all exact-task evaluation instances MUST be removed from training data *before* tokenization, and MUST NOT appear in the tokenizer training corpus ([Document 02 §6.4](02-tokenization-and-embeddings.md)) |

### 2.4 Splitting

Split **by document, not by token**. A token-level split puts adjacent chunks of the same document in
train and validation, leaking content and inflating validation performance.

```
recommended for TinyStories:
    shuffle document list with a fixed seed
    train      : 98%
    validation : 1%
    test       : 1%   (held out until final reporting)
```

Record the split seed and the document-id ranges so the split is exactly reconstructible.

### 2.5 The synthetic exact-task mixture

The manuscript calls it "a small synthetic exact-task mixture" containing multi-digit addition and
simple code. Design properties that matter:

**Arithmetic.** Generate problems with a *template* and a controlled difficulty distribution:

```
template:      "<a> + <b> = <c>"
digit range:   2 to 6 digits per operand (start narrow, widen only if the model succeeds)
carry rate:    control the fraction of problems requiring carries; carry-free addition is far easier
split:         disjoint operand ranges or disjoint templates between train and eval
```

The last point is the leakage control the manuscript demands: *"Training and evaluation examples must
be separated so that exact-match results are measured on held-out instances."* Two ways to make the
separation meaningful:

1. **Held-out operand ranges** — train on operands in `[1000, 5000)`, evaluate on `[5000, 9999)`.
   Tests genuine generalization rather than memorization.
2. **Held-out templates** — train on `a + b = c`, evaluate on `sum(a, b) = c` or on 3-operand sums.
   Tests compositional generalization.

Using only random-instance splits (same distribution, different draws) is the weakest form of
separation and can overstate capability — the manuscript's §11 explicitly lists "benchmark leakage
and narrow tasks" as a threat for this reason.

**Code.** Simple, self-contained snippets. If scored by execution rather than string match, a sandbox
is required; see [Document 08 §4](08-evaluation.md).

**Mixture ratio.** This is a free parameter with a large effect and it is not specified:

| Exact-task share | Effect |
|---|---|
| 1–5% | Realistic; the exact tasks may be too rare for the router to discover a useful specialization |
| 10–20% | Likely the practical range for a prototype: enough signal to learn, not enough to dominate general loss |
| > 30% | General language modeling degrades; the "within seed variability of the best baseline" criterion becomes hard to satisfy for reasons unrelated to precision |

Recommendation: **start at ~15%** and treat the ratio as a documented experimental constant held
identical across variants A, B, and C. If H1 fails, the ratio is one of the first things to revisit —
but revisiting it after the fact and reporting only the successful setting is exactly the kind of
undisclosed tuning that invalidates a pre-registered criterion.

---

## 3. From text to token sequences: packing and truncation

### 3.1 The two strategies

Given tokenized documents of wildly varying length and a fixed context `T = 256`:

**Truncation / padding**

```
doc length < 256  -> pad with <pad> to 256
doc length > 256  -> truncate (lose content) or split (create a partial document)
```

Wasteful: padding tokens consume compute and produce no learning signal, and truncation discards
content. Also requires a padding mask in addition to the causal mask
([Document 01 §6.4](01-architecture-overview.md#64-padding-vs-causal-masking)).

**Concatenate-and-chunk (packing) — recommended**

```
1. Concatenate all token ids into one long stream, inserting <eos> between documents
2. Chunk the stream into consecutive non-overlapping windows of length T + 1
3. Each window provides inputs = window[:-1], targets = window[1:]
```

Zero waste, no padding, no padding mask. This is the standard approach for LM pretraining.

```
stream:    [d1_tokens] <eos> [d2_tokens] <eos> [d3_tokens] <eos> ...
                              |
                              v  chunk into windows of 257
window 0:  s[0   : 257]   -> inputs s[0:256],   targets s[1:257]
window 1:  s[257 : 514]   -> inputs s[257:513], targets s[258:514]
...
```

### 3.2 Why `T + 1` tokens per window

The causal LM objective shifts by one position (§5.1). A window of `T + 1` tokens yields exactly `T`
input/target pairs, filling the context completely. Taking only `T` tokens per window would yield
`T - 1` pairs and waste one position, or require re-reading the first token of the next window.

### 3.3 Packing and the exact-task examples

Packing concatenates unrelated documents into one window. An arithmetic example may therefore share
a window with prose from TinyStories. Two consequences:

1. With **full attention across the pack**, the model can attend from the arithmetic example into the
   preceding prose. Harmless in expectation but adds noise.
2. With **block-diagonal attention**, each document is isolated. Cleaner, slightly more complex.

More important: an example that straddles a window boundary is **split**, and the model sees only
part of it. For prose this is fine. For an arithmetic problem it is fatal — a truncated `1234 + 56`
with no `=` and no answer teaches nothing and pollutes the loss.

Mitigation: **do not pack exact-task examples into the general stream.** Build them as their own
fixed-length padded sequences, or pack only same-type examples together, and mask the loss on padding
positions (§5.3). Keep the general corpus packed and the exact-task corpus windowed separately, then
interleave at the batch level.

### 3.4 Dataset artifact format

Store the tokenized dataset as memory-mappable arrays so the dataloader does not re-tokenize:

```
train_tokens.uint16.bin      flat token id stream
val_tokens.uint16.bin        flat token id stream
exact_train.bin              fixed-shape [num_examples, T+1]
exact_val.bin                fixed-shape [num_examples, T+1]
meta.json                    tokenizer hash, corpus provenance, split seeds, counts, exact-task ratio
```

`uint16` suffices for `V ≤ 65535` and halves dataset size versus `int32`. The `meta.json` file is
what makes the artifact self-describing and auditable.

---

## 4. Batch construction

### 4.1 Shapes

```
inputs   [B, T]      int64 token ids
targets  [B, T]      int64 token ids, shifted by one
```

where `B` is the batch size in sequences and `T = 256`. Inside the model these are flattened to
`N = B * T` tokens for the router and expert dispatch
([Document 05 §8](05-mixture-of-experts.md)), then reshaped back for the residual stream.

### 4.2 Batch size: three different notions

This is a persistent source of confusion and of irreproducible comparisons.

| Term | Definition | MoMQGE relevance |
|---|---|---|
| **Micro-batch** | Sequences per forward pass on one device | Limited by activation memory |
| **Global batch** | Sequences per optimizer step across all devices and gradient-accumulation steps | Determines gradient noise, which determines the required learning rate |
| **Token batch** | `global_batch * T` tokens per optimizer step | The unit that actually matters for LMs, since every token produces a loss |

**Only the global token batch is comparable across runs.** A run with micro-batch 8 on one device and
a run with micro-batch 2 on four devices have the same global batch and should behave identically;
a run with micro-batch 8 and accumulation 1 versus accumulation 4 does not.

### 4.3 Gradient accumulation

When the desired global batch does not fit in memory:

```
for micro_step in range(accumulation_steps):
    loss = model(batch[micro_step]) / accumulation_steps    # scale BEFORE backward
    loss.backward()                                          # gradients ACCUMULATE
optimizer.step()
optimizer.zero_grad()
```

Two correctness details that are frequently wrong:

- **Divide the loss by `accumulation_steps`** (or divide the gradients afterward). Otherwise the
  effective learning rate is `accumulation_steps` times larger than intended.
- **The MoE balance loss must be computed over the accumulated statistics**, not per micro-batch.
  Per-micro-batch `frac_e` estimates are noisy with only `N = B*T` tokens, and the balancing signal
  becomes erratic. Either accumulate assignment counts across micro-steps before computing the loss,
  or accept the noise knowingly and document it.

### 4.4 Shuffling and determinism

| Requirement | Implementation |
|---|---|
| Different order each epoch | Seed the sampler RNG from `(run_seed, epoch)` |
| Identical across variants A/B/C | Use the **same** run seed and the same sampler construction |
| Resumable after interruption | Checkpoint the sampler state (epoch + step offset), not just the model |
| Reproducible on different hardware | Not fully achievable — reduction order varies. Record hardware; do not claim bit-exact cross-hardware reproduction |

### 4.5 Choosing the batch size at starter scale

The spec does not fix `B`. Considerations:

- With `T = 256` and `d = 256`, `L = 4`, activations are small; `B = 32`–`64` should fit comfortably
  on a single mid-range GPU even with fake quantization (which stores FP32 master weights).
- **MoE needs large token counts for stable routing statistics.** With `E = 10` experts and `k = 2`,
  each expert receives on average `N * k / E = B * T * 0.2` assignments per step. At `B = 8`, that is
  `8 * 256 * 0.2 = 410` assignments per expert — adequate. At `B = 1`, only 51, and `frac_e` estimates
  are dominated by noise, making the balancing loss unreliable.
- Recommendation: **`B ≥ 16`**, giving ≥ 819 assignments per expert per step. Document the reasoning,
  since the batch size directly affects whether H2 (routing specialization) is even observable.

---

## 5. The objective: causal language modeling

### 5.1 The shifted target

Every position predicts its successor:

```
inputs  :  x_0   x_1   x_2  ...  x_{T-1}
targets :  x_1   x_2   x_3  ...  x_T

logits[t] is produced from inputs[0..t] and must predict targets[t] = inputs[t+1]
```

The causal mask guarantees `logits[t]` depends only on `inputs[0..t]`, so the shift is valid.

### 5.2 Cross-entropy

For one position with logits `z ∈ R^V` and target class `y`:

```
log_softmax(z)_y = z_y - logsumexp(z)
CE(z, y)         = logsumexp(z) - z_y

logsumexp(z) = m + log( sum_i exp(z_i - m) ),     m = max_i z_i
```

The `logsumexp` form is **numerically mandatory**, not an optimization. Computing
`log(softmax(z))_y` separately overflows or underflows in FP16 for logit ranges that occur routinely.

Accumulate the sum over `V` in **FP32** even when logits are FP16
([Document 01 §11.2](01-architecture-overview.md#112-cross-entropy)). With `V = 8000`–`16000`,
FP16 accumulation of the exponential sum loses enough precision to move the loss in the third
decimal place — small, but large enough to matter when comparing variants whose differences may be
of the same order.

### 5.3 Loss reduction and masking

```
per-token loss  [B, T]
      |
      |  apply mask (1 for real tokens, 0 for padding / non-scored positions)
      |  sum, then divide by the NUMBER OF UNMASKED TOKENS (not by B*T)
      v
scalar loss
```

Dividing by `B*T` when some positions are masked systematically **under-weights** batches with more
padding, making the effective learning rate depend on batch composition. Divide by the true token
count. This matters for the exact-task corpus if it is padded (§3.3).

### 5.4 The total MoMQGE objective

Combining the language-modeling loss with the MoE auxiliary term from manuscript §6.1:

```
L_total = L_CE  +  lambda_balance * sum over layers l of  L_balance^(l)

L_balance^(l) = E * sum over experts e of  frac_e * prob_e

    frac_e = (assignments to expert e) / (total assignments in the batch)
    prob_e = mean router probability for expert e across all tokens in the batch
    E      = 10

lambda_balance = 0.01      (starting value, explicitly "a starting value to tune, not a validated optimum")
```

Full derivation, behaviour, and the starvation analysis in
[Document 05 §6](05-mixture-of-experts.md). Training-loop responsibilities:

- Both terms must be computed **per layer** and summed; there are 4 layers, so 4 balance terms.
- `L_CE` and `L_balance` must be **logged separately**. If only the total is logged, a rising balance
  loss masking a falling CE loss is invisible.
- `lambda_balance` is a hyperparameter that must be identical across variants A, B, and C. Note that
  variant A (all-ternary, ~16–18 experts) has a different `E`, so `L_balance = E * sum(...)` has a
  different natural scale. **This is a subtle confound**: the same `lambda_balance` exerts different
  pressure when `E = 10` versus `E = 16`. Either tune `lambda_balance` per variant (and disclose it),
  or use an `E`-normalized form and justify the deviation from the spec.

### 5.5 Label smoothing — should MoMQGE use it?

Label smoothing replaces the one-hot target with `(1 - alpha) * onehot + alpha / V`:

```
L_smooth = (1 - alpha) * CE(z, y) + alpha * mean_i(-log_softmax(z)_i)
```

| Effect | Relevance to MoMQGE |
|---|---|
| Reduces overconfidence, improves calibration | Neutral for exact-match accuracy |
| Raises the reported cross-entropy (loss is no longer comparable to unsmoothed runs) | **Harmful for the experiment** — perplexity comparisons across variants become ambiguous unless smoothing is identical everywhere |
| Can slightly hurt exact-match tasks by penalizing confident correct predictions | Possibly harmful for RQ1 |

Recommendation: **no label smoothing in the baseline.** It confounds the primary metric for no clear
benefit at prototype scale. Available as an ablation.

### 5.6 The expected loss floor

At initialization with a uniform output distribution, `CE = log(V)`:

```
V = 8,000   -> log(8000)   = 8.987
V = 16,000  -> log(16000)  = 9.680
V = 32,000  -> log(32000)  = 10.373
```

The **first logged training loss should be very close to this value.** If it is substantially higher,
the head is mis-scaled or the loss is mis-reduced. If it is substantially lower, something is leaking
the target. This is a one-line sanity check that catches a surprising number of implementation bugs,
and it is vocabulary-dependent — another reason `V` must be identical across variants.

---

## 6. Optimization: AdamW

### 6.1 Why not plain SGD

Transformer LMs are trained almost universally with Adam-family optimizers. The loss landscape has
sharp curvature in some directions and flat curvature in others; per-parameter adaptive scaling
handles this in a way that a single global learning rate cannot.

### 6.2 Adam

For parameter `theta` with gradient `g_t` at step `t`:

```
m_t = beta1 * m_{t-1} + (1 - beta1) * g_t                    # first moment  (momentum)
v_t = beta2 * v_{t-1} + (1 - beta2) * g_t^2                  # second moment (uncentered variance)

m_hat = m_t / (1 - beta1^t)                                  # bias correction
v_hat = v_t / (1 - beta2^t)

theta_t = theta_{t-1} - lr * m_hat / (sqrt(v_hat) + eps)
```

Default hyperparameters: `beta1 = 0.9`, `beta2 = 0.95`–`0.999`, `eps = 1e-8`.

**Why `beta2 = 0.95` is common in LLMs rather than 0.999:** the second-moment estimate adapts faster,
which helps when gradient magnitudes shift abruptly — as they do at warmup end and, in MoMQGE's case,
potentially when the router's expert preferences reorganize.

Bias correction matters most in the first few hundred steps. Without it, `m_hat` and `v_hat` start at
zero and the effective step size is far too small early on, wasting the warmup budget.

### 6.3 AdamW: decoupled weight decay

Original Adam with L2 regularization adds `lambda * theta` to the gradient **before** the adaptive
scaling:

```
g_t <- g_t + lambda * theta_{t-1}
```

The decay is then divided by `sqrt(v_hat)`, so parameters with large gradients get *less* decay — the
opposite of the intent. AdamW decouples it:

```
theta_t = theta_{t-1} - lr * ( m_hat / (sqrt(v_hat) + eps)  +  lambda * theta_{t-1} )
```

Now decay is uniform and independent of gradient scale. **MoMQGE specifies AdamW** (§7.1).

Typical `lambda` for LMs: `0.1` (or `0.01`–`0.1`). Parameter groups:

| Group | Weight decay | Reason |
|---|---|---|
| All 2D weight matrices (attention, expert, router, head) | `0.1` | Standard |
| All norm gains (`gamma`) | **0.0** | Decaying a norm gain fights the normalization itself |
| Biases | **0.0** | Few parameters; decay serves no purpose (MoMQGE has none anyway) |
| **Embedding table** | **0.0** | Sparse updates mean rare rows are decayed every step without ever receiving gradient — they shrink toward zero ([Document 02 §8.2](02-tokenization-and-embeddings.md)) |
| Router weight | `0.1` (or 0.0 as an ablation) | Decay on the router shrinks logits toward uniform, which interacts with the balance loss; worth an ablation |

### 6.4 AdamW and quantization-aware training — the critical interaction

This is the part that is easy to get wrong and that the manuscript's §7.1 addresses with the phrase
"**FP32 latent master weights**."

```
                    +-------------------------------------+
   gradient  -----> |  FP32 master weight  W              |
                    |  FP32 momentum       m              |
                    |  FP32 variance       v              |
                    +------------------+------------------+
                                       |
                                       |  quantize (fake)
                                       v
                              W_hat = Q(W)   -- used in the FORWARD pass only
```

Rules:

1. **The optimizer updates the FP32 latent weight, never the quantized value.** Quantized values are
   derived, not stored as optimization targets.
2. **Optimizer states are FP32**, per spec (`master_weight_dtype: fp32`). Storing `m` and `v` in FP16
   would destroy the small-gradient information the STE relies on.
3. **The gradient reaching `W` is the STE gradient** — the gradient as if `Q` were the identity
   ([Document 04 §5](04-mixed-precision-and-quantization.md)).
4. **`W` can drift far from the quantization grid.** Since the forward pass uses `Q(W)`, small changes
   in `W` that do not cross a rounding boundary produce *zero* change in the forward output. Adam
   still accumulates momentum through these plateaus, and when a boundary is finally crossed the
   quantized output jumps discontinuously. This is normal ternary/INT8 QAT behaviour and it is why
   ternary training often needs a **different learning rate** than FP training — the point the
   manuscript makes when it says the LR "should be swept per precision variant rather than assumed
   identical without validation."

Memory cost of QAT: FP32 weights (4 bytes) + FP32 `m` (4) + FP32 `v` (4) = **12 bytes per latent
parameter**, versus 2 bytes for a pure FP16 forward-only model. At ~25M parameters that is ~300 MB of
optimizer state — trivial at this scale, but it scales linearly and matters at
[Document 07](07-scaling-and-parallelism.md) sizes.

### 6.5 Ternary-specific optimization concerns

Ternary quantization (`{-1, 0, +1}` × abs-mean scale) has a much coarser grid than INT8. Practical
consequences documented in the BitNet line of work and relevant to MoMQGE's ternary pool:

| Concern | Mechanism | Common mitigation |
|---|---|---|
| Latent weight growth | The abs-mean scale `alpha` grows with `\|W\|`, so the *relative* step size shrinks even as raw weights grow | Weight decay, or latent-weight clipping / normalization |
| Dead weights at zero | A weight whose latent value rounds to 0 contributes nothing to the forward pass but still receives gradient | Usually benign; monitor the fraction of zeros per tensor |
| Slow escape from plateaus | The rounding boundary is far relative to the step size | Higher LR than FP training, or longer warmup |
| Scale instability early in training | `alpha = mean(\|W\|)` is small at init, so quantized outputs are tiny and gradients are small | The spec's `alpha = max(mean(\|W\|), eps)` floor handles the degenerate case |

The manuscript does not prescribe a specific ternary optimizer regime. It prescribes **sweeping the
learning rate per variant**, which is the right response to an unknown. Budget for it: 3 variants ×
3 seeds × 3–5 LR values is 27–45 runs before the main comparison. That is a real cost and should be
planned, not discovered.

---

## 7. Learning-rate scheduling: warmup and cosine decay

### 7.1 Why warmup

At initialization, gradient directions are noisy and Adam's second-moment estimate `v` is
unreliable (few samples, heavily bias-corrected). A large early step can push parameters into a
region from which recovery is slow or impossible — particularly dangerous in QAT, where a large step
can move many latent weights across rounding boundaries simultaneously, producing a discontinuous
jump in the forward function.

Warmup ramps the learning rate from ~0 to its peak over the first few percent of training, giving
`v` time to become a meaningful estimate.

### 7.2 The schedule the spec names

`schedule: warmup_then_cosine`:

```
                 peak_lr
                    /\
                   /  \
                  /    \
                 /      \__
                /           \____
               /                  \____
              /                        \____ -> min_lr
             /
      ______/
     0    warmup_steps        total_steps
```

Piecewise definition for step `t`:

```
warmup phase  (t <= W):
      lr(t) = max_lr * t / W                       linear ramp from 0

cosine phase  (W < t <= T_total):
      progress = (t - W) / (T_total - W)
      lr(t) = min_lr + 0.5 * (max_lr - min_lr) * (1 + cos(pi * progress))
```

with `min_lr` conventionally `0.1 * max_lr` (some implementations decay to exactly 0).

### 7.3 Choosing the parameters

| Parameter | Typical value | Notes for MoMQGE |
|---|---|---|
| `warmup_steps` | 1–5% of total steps, or 500–2000 steps | At prototype scale with few total steps, use a *step count* (e.g. 200–500), not a percentage — 2% of 5,000 steps is 100, which may be too short for ternary |
| `max_lr` | 3e-4 to 1e-3 for small models | **Must be swept per precision variant** (§6.5). Ternary variants may prefer a different value than INT8 variants |
| `min_lr` | `0.1 * max_lr` | Decaying fully to 0 can freeze the router late in training |
| `total_steps` | Determined by the token budget | Must be **identical across variants** (§11) |

### 7.4 Per-group learning rates

A common refinement: the router and the expert weights have very different roles and may want
different rates.

| Group | Consideration |
|---|---|
| Router | Small parameter count (`256 * 10`), but its decisions control all expert gradients. Too high an LR causes routing oscillation; too low prevents specialization |
| Ternary experts | Coarse quantization grid; may need a higher LR to cross rounding boundaries |
| INT8 experts | Finer grid; behaves more like conventional FP training |
| Embedding / head | Large tables with sparse (embedding) or dense (head) updates |

The manuscript does not specify per-group rates. Introducing them is a deviation that must be
disclosed and applied identically to all variants. Recommendation for the baseline: **one global
`max_lr`, swept per variant.** Per-group rates belong in an ablation, because they multiply the
tuning cost and the risk of undisclosed variant-specific tuning.

### 7.5 Schedule and the pre-registered comparison

The success criterion compares general validation loss across variants. Learning-rate schedules
interact with final loss in a first-order way. Therefore:

- **Total steps, warmup steps, and the schedule shape MUST be identical across A, B, and C.**
- **`max_lr` MAY differ** — but only as the outcome of a disclosed, symmetric sweep performed on every
  variant with the same protocol. Reporting each variant's best LR is legitimate; reporting the best
  LR for C and a default LR for A and B is not.
- Record the sweep grid, the selection metric, and the selected value for every variant in the run
  metadata.

---

## 8. Gradient clipping and stability

### 8.1 Global-norm clipping

```
g_norm = sqrt( sum over ALL parameters p of  ||g_p||^2 )        # one global scalar

if g_norm > max_norm:
      g_p <- g_p * (max_norm / g_norm)      for all p
```

Typical `max_norm = 1.0`. Clipping the *global* norm preserves gradient direction; clipping each
tensor independently does not, and can bias updates.

### 8.2 Why clipping matters more in QAT

Rounding-boundary crossings produce discontinuities in the forward function. When many weights cross
simultaneously — which happens when the optimizer takes a large step in a consistent direction — the
loss can jump and the gradient can spike. Clipping bounds the damage from a single bad step.

Without clipping, a ternary QAT run can show a loss curve with sharp upward spikes followed by slow
recovery. With clipping, the same run shows a noisier but monotone decrease. **Log `g_norm` every
step**; it is the primary early-warning signal for instability, and the manuscript requires logging
"gradient presence for router and latent expert weights."

### 8.3 Clipping with gradient accumulation

Clip **once after all micro-steps**, immediately before `optimizer.step()`. Clipping inside the
accumulation loop clips partial gradients and changes the effective bound.

### 8.4 Other stability measures

| Measure | Purpose | MoMQGE relevance |
|---|---|---|
| `eps` in RMSNorm inside the sqrt | Prevent division by zero | Specified |
| FP32 accumulation for norms and CE | Range and precision | Specified / recommended |
| FP16 loss scaling | Prevent small gradients flushing to zero | See [Document 04 §4](04-mixed-precision-and-quantization.md); with FP32 master weights and an FP32 optimizer, dynamic loss scaling may be unnecessary — verify rather than assume |
| Gradient NaN/Inf detection | Skip the step rather than corrupt weights | Recommended; log skip counts |
| Router logit clamping | Prevent softmax saturation | Optional ablation; clamping changes the routing distribution and must be disclosed |

---

## 9. The quantization-aware training loop

### 9.1 The full step, annotated

```
for step in range(total_steps):
    inputs, targets = next(dataloader)                    # [B, T] each

    # ---- forward: every quantized linear applies its fake quantizer ----
    logits, aux = model(inputs)                           # logits [B,T,V] FP16
                                                          # aux: per-layer routing statistics

    # ---- loss ----
    L_ce       = cross_entropy_fp32(logits, targets, mask)
    L_balance  = sum over 4 layers of  E * sum_e frac_e * prob_e
    L_total    = L_ce + lambda_balance * L_balance

    # ---- backward: STE routes gradients to latent FP32 weights ----
    L_total.backward()

    # ---- clip over the accumulated global norm ----
    g_norm = clip_grad_norm_(all_params, max_norm=1.0)
    if not isfinite(g_norm): skip step; log; continue

    # ---- optimizer on FP32 master weights ----
    lr = schedule(step)
    optimizer.step(lr)                                    # AdamW, decoupled decay
    optimizer.zero_grad(set_to_none=True)

    # ---- invariants and telemetry ----
    assert_ternary_invariant()                            # weights in {-1,0,+1} after /scale
    log(L_ce, L_balance, lr, g_norm, per-expert frac, precise-group share,
        router entropy, quantizer scales, grad-presence flags)
```

### 9.2 What "fake quantization" costs

The spec is explicit that fake quantization provides **no memory compression and no speedup**
(§5, §10). Concretely, per quantized linear layer per forward pass:

```
1. read latent FP32 weight                 (4 bytes/param)
2. compute scale (max or abs-mean reduction)
3. quantize:   divide, round, clip
4. dequantize: multiply by scale
5. matmul in FP16/BF16
```

Steps 2–4 are elementwise work over the entire weight tensor **every forward pass**, and the latent
FP32 weight remains resident. So a fake-quant MoMQGE run uses *more* memory and *more* compute than
an equivalent FP16 model, not less. This is expected and must be stated whenever any result is
reported. It is a **quality measurement apparatus**, not a deployment.

### 9.3 Verifying the STE

Two tests that catch the most common STE implementation errors:

```
T1  gradient presence:  after backward(), every latent weight has a non-None, non-all-zero gradient
T2  gradient equality:  for a single quantized linear layer in isolation, the gradient w.r.t. the
                        latent weight equals the gradient w.r.t. the dequantized weight
                        (within the clip region where the quantizer is locally the identity)
```

T2 fails if the STE was implemented by detaching in the wrong place, or if `round()` was left in the
graph (it has zero gradient almost everywhere, killing learning entirely).

### 9.4 Quantizer scale updates

Per-token activation scales are recomputed **every forward pass** from the current activations — they
are not learned parameters and require no optimizer state. Per-output-channel weight scales are
likewise derived from the current latent weight. Consequences:

- No scale needs to be checkpointed; they are recomputed on load.
- Scales drift as weights train. **Log scale statistics** (mean, min, max per tensor) so drift is
  visible; a scale collapsing toward zero signals a dying tensor.
- There is no "calibration set" and no post-training quantization step. This is QAT, not PTQ.

---

## 10. Initialization strategies: scratch vs up-cycling

Manuscript §7.3 permits either but requires the choice to be **fixed across all precision variants**
and warns that dense up-cycling "is a separate experimental factor and must not be mixed into only
one baseline."

### 10.1 Training from scratch

| Aspect | Detail |
|---|---|
| Weight init | Truncated normal. Attention/expert weights `std ≈ 0.02` or `1/sqrt(fan_in)`; output projections of residual branches scaled down by `1/sqrt(2L)` to control stream growth |
| Embedding init | Truncated normal `std = 0.02` ([Document 02 §8.3](02-tokenization-and-embeddings.md)) |
| Router init | **Small or zero.** A large-magnitude router init creates strong initial preferences, and the balance loss then spends early training undoing them. Zero-init gives a uniform initial routing distribution |
| Latent weights for quantized layers | Initialized in FP32 as usual; the quantizer derives values from them at the first forward pass. No special init is required, but the *scale* of the init determines how many distinct quantization levels are initially used |
| Advantage | Fully controlled; isolates quantization and routing mechanics |
| Disadvantage | At ~25M parameters and prototype data volumes, converges to modest quality; differences between variants may be small in absolute terms |

An important QAT-specific initialization point: if latent weights are initialized too small relative
to the ternary rounding threshold, **all weights quantize to zero initially** and no gradient signal
differentiates them. The abs-mean scale makes this self-correcting (`alpha` scales with the weights),
but it is worth verifying at step 0 that the ternary tensors contain a healthy mix of `-1`, `0`, `+1`
rather than being all-zero. Add this to the step-0 assertions.

### 10.2 Up-cycling from a dense checkpoint

Take a pretrained dense Transformer and convert its FFN into multiple experts, typically by
replicating the FFN weights and adding a router.

| Aspect | Detail |
|---|---|
| Starting quality | Much higher than scratch; the model already knows language |
| Expert differentiation | Replicated experts are **identical at init**, so the router has no basis to prefer any. Symmetry breaking comes from the router init and from stochastic gradient noise. This can take many steps, and experts can remain near-duplicates |
| Precision conversion | Converting FP16 teacher weights to ternary is a severe quantization. BitNet Distillation (manuscript reference [7]) addresses exactly this with a staged fine-tuning pipeline |
| Confound risk | Up-cycling introduces teacher quality as a second experimental factor. If variant C up-cycles and A/B do not, the comparison measures nothing about precision |
| MoMQGE-specific | The INT8 and ternary experts would need different conversion procedures from the same teacher, which is itself an asymmetry |

Recommendation, consistent with the manuscript: **scratch for the primary experiment; up-cycling as
a separate later study.** Scratch training is the cleaner test of whether mixed precision helps, and
it avoids needing a dense teacher of exactly the starter shape.

### 10.3 What must be identical across variants

| Factor | Identical? | Note |
|---|---|---|
| Initialization strategy (scratch/up-cycle) | MUST | Spec §7.3 |
| Random seed and init RNG stream | MUST | For matched comparisons; 3 seeds per variant |
| Init `std` and scheme | MUST | Otherwise variants start from different points |
| Tokenizer, corpus, split, exact-task ratio | MUST | [Document 02](02-tokenization-and-embeddings.md) |
| `T`, `B`, total steps, warmup, schedule shape | MUST | §7.5 |
| `d_model`, `d_ff`, `L`, `n_heads`, `top_k` | MUST | Spec §8.1 |
| Expert count `E` | **Differs by design** | A: 16–18, B: 7–8, C: 10 — this is the memory matching |
| Expert weight precision | **Differs by design** | The independent variable |
| `max_lr` | MAY differ | Only via a disclosed symmetric sweep (§7.5) |
| `lambda_balance` | SHOULD be identical | But note the `E`-scaling confound (§5.4) |

---

## 11. Logging, checkpointing, and reproducibility

### 11.1 Required telemetry

From manuscript §7.4 and §6.1, consolidated:

**Loss and optimization**

| Signal | Frequency | Why |
|---|---|---|
| `L_ce` (train, per step) | every step | Primary objective |
| `L_balance` (train, per step, per layer) | every step | Detects routing pathology |
| `L_total` | every step | Sanity |
| Validation `L_ce` and perplexity | every eval interval | The general-quality metric for the success criterion |
| Learning rate | every step | Verifies the schedule |
| Global gradient norm | every step | Early instability warning |
| Skipped-step count | every step | NaN/Inf frequency |

**Routing** ([Document 05 §9](05-mixture-of-experts.md) defines each)

| Signal | Why |
|---|---|
| `frac_e` per expert (10 values per layer) | Detects collapse |
| `prob_e` per expert | Detects soft collapse (probability mass without assignments) |
| Combined INT8-group assignment share | **The H2 signal.** Must be monitored explicitly — global balancing does not guarantee the 2-expert precise group gets traffic |
| Router entropy | Distinguishes confident routing from uniform routing |
| Co-selection histogram (which expert pairs occur together) | Reveals whether precise experts pair with ternary experts or with each other |

**Quantization**

| Signal | Why |
|---|---|
| Ternary zero-fraction per tensor | Detects dead tensors |
| INT8 scale statistics (min/mean/max) per tensor | Detects scale collapse |
| Latent weight norm per tensor | Detects unbounded growth (§6.5) |
| Quantization error `||W_hat - W|| / ||W||` per tensor | The direct measure of what quantization is costing |

**Gradient presence**

| Signal | Why |
|---|---|
| Boolean: router received gradient | Appendix B check |
| Boolean: each latent expert weight received gradient | Appendix B check — a never-selected expert still gets gradient through the STE only if it was selected at least once; unselected experts get **zero** gradient, which is expected and must not be confused with a bug |

That last point deserves emphasis. In top-k MoE, an expert not selected for any token in a batch
receives **no gradient**. This is correct behaviour, not a broken graph. The gradient-presence check
must therefore be "did experts selected in this batch receive gradient," not "did all experts receive
gradient."

### 11.2 Checkpoint contents

```
model/
   latent master weights (FP32)          # NOT the quantized values
   quantizer configuration               # so scales can be recomputed identically
optimizer/
   AdamW m, v (FP32), step count
schedule/
   total_steps, warmup_steps, max_lr, min_lr
data/
   dataset artifact hash, tokenizer artifact hash, sampler state
run/
   full resolved config (every field, not just overrides)
   git commit hash, library versions, hardware description
   random seeds for every RNG (python, numpy, framework, cuda)
metrics/
   everything in §11.1 up to this step
```

Saving latent FP32 weights rather than quantized values is essential: a checkpoint of quantized
values cannot be resumed, because the optimizer state refers to the latent weights.

### 11.3 Reproducibility limits to state honestly

| Claim | Achievable? |
|---|---|
| Same seed, same hardware, same libraries → bit-identical run | Usually yes, if non-deterministic kernels are disabled |
| Same seed, different GPU → bit-identical | **No.** Reduction ordering differs; FP arithmetic is not associative |
| Same seed, different library version → bit-identical | **No** |
| Same config → statistically equivalent results across seeds | Yes, and this is what the 3-seed protocol is for |

The manuscript requires "at least three random seeds for every principal variant" precisely because
single-seed reproducibility is the wrong target. **Report mean and spread across seeds**, and define
the success criterion in terms of the spread (§8.3: "within the observed seed-level variability").

### 11.4 The run manifest

Every run writes one machine-readable manifest. Without it, the "identical across variants" claims
in §10.3 cannot be audited.

```
run_id, variant (A/B/C), seed
git_commit, library_versions, hardware
tokenizer_hash, dataset_hash, split_seeds
resolved_config (all fields)
lr_sweep: {grid, selection_metric, selected_value}
total_steps, tokens_seen, wall_clock
final_metrics
```

---

## 12. Hyperparameter budget for the starter scale

Concrete numbers so the plan can be costed. **These are estimates for planning, not validated values.**

### 12.1 Token budget

A rough scaling heuristic: models train usefully on ~20 tokens per parameter. At ~25M parameters
(mostly embedding and head, which train differently from expert weights), and given the small
`d_model`:

```
conservative pilot   :    200M tokens
reasonable prototype :  1,000M tokens
generous             :  3,000M tokens
```

TinyStories is on the order of 500M–1B tokens depending on the version and dedup, so a single pass
over it plus the exact-task mixture lands in the "reasonable prototype" range. Multiple epochs are
acceptable at this model size but increase memorization risk for the exact tasks — which is why the
held-out-template split in §2.5 matters.

### 12.2 Step count

```
tokens per step = B * T = 32 * 256 = 8,192
1,000M tokens   -> 122,070 steps
warmup          -> 500-2,000 steps (0.4%-1.6%)
```

### 12.3 Run matrix

```
LR sweep      : 3 variants x 5 LRs x 1 seed       =  15 runs   (short, e.g. 20% of budget)
Main runs     : 3 variants x 3 seeds              =   9 runs   (full budget)
Ablations     : 6 ablation families (manuscript §9) =  18-30 runs
---------------------------------------------------------------
                                        total      ~ 42-54 runs
```

At prototype scale a single run may take hours on one GPU, so the full matrix is feasible — but the
**LR sweep is a real cost and must be budgeted, not skipped**. Skipping it and using one LR for all
variants risks the exact failure the manuscript warns about: the ternary variant underperforming
because its LR was never tuned, which would confound the precision comparison.

---

## 13. Failure modes

| Failure | Symptom | Cause | Fix |
|---|---|---|---|
| Loss starts far above `log(V)` | First logged loss ≈ 12+ | Head mis-scaled, or loss mis-reduced | Check init scale; verify `logsumexp` path |
| Loss does not decrease at all | Flat at `log(V)` | STE broken; `round()` in the graph | Test T2 in §9.3 |
| Loss decreases then spikes | Sharp upward jumps | Rounding-boundary avalanches | Gradient clipping (§8); lower `max_lr` |
| Loss NaN | — | FP16 overflow in a reduction, or a zero quantizer scale | FP32 accumulation; `eps` floors; NaN-skip |
| `L_balance` near `E` and flat | Value ≈ 10 constantly | Routing perfectly uniform, no specialization, or `frac`/`prob` miscomputed | Verify the formula; check router init |
| `L_balance` near 0 | — | One expert takes everything → collapse | Raise `lambda_balance`; check router LR |
| One expert receives 100% of tokens | `frac_e` spike | Collapse | §11.1 telemetry catches it early |
| INT8 group share ≈ 0 | Precise experts never selected | Starvation — H2 untestable | [Document 05 §7](05-mixture-of-experts.md) |
| Ternary tensors all zero at step 0 | No `-1`/`+1` symbols | Init too small relative to rounding threshold | Assert symbol distribution at step 0 (§10.1) |
| Rare-token embeddings shrink to zero | Norm decay on unused rows | Weight decay applied to embeddings | Exclude from decay (§6.3) |
| Optimizer memory blowup | OOM despite a small model | Dense gradients through the embedding | Preserve sparsity (§9.4 of Document 02) |
| Validation loss lower than train loss | Suspicious | Leakage, or dropout/BN-style train-test mismatch (MoMQGE has neither) | Audit the split; check eval uses the same packing |
| Variants differ in LR only | C wins by a large margin | Undisclosed asymmetric tuning | Symmetric sweep protocol (§7.5), recorded in the manifest |

---

## 14. v2: Four-stage training schedule (proposed)

**Status: PROPOSED.** Not implemented. §1–§13 describe the v1 pipeline, which remains the reference
implementation and the **Baseline**. Source: [`010-update_arch.md`](010-update_arch.md).

v2 does not train every component at full freedom from step 0. It introduces a **phase structure**
on top of the v1 schedule, a **four-term objective**, and **three optimizer parameter groups**. Each
of the three is a departure from v1 that must be disclosed.

### 14.1 The four stages

| Stage | Name | Proposed steps | Precision mode | What is trained | Goal |
|---|---|---|---|---|---|
| **1** | Expert warmup | 1,000 | Soft / fixed initialization | Experts (all precision levels, QAT) | Prevent experts from starting with weak representations because no gradient reached them |
| **2** | Router learning | 2,000 | Soft | MLP router, top-2 | Teach the router which experts help prediction |
| **3** | Precision learning | 5,000 | Soft + budget | Precision logits + master weights | Learn a per-expert precision distribution |
| **4** | Hardening | 2,000 | **Hard** | Master weights (fine-tune) | Move from fake quantization to a deployable low-precision representation |
| | **Total** | **10,000** | | | |

The proposal is explicit that these are "a proposed experimental budget, not proven numbers."

### 14.2 Stage rules, and what each stage must not do

**Stage 1 — Expert warmup.** QAT is applied at **all four** precision levels, the precision
distribution is held near-uniform, and — critically — training must **not rely on the top-K router
alone**. §11.1 already establishes the v1 rule: an expert not selected for any token in a batch
receives **zero gradient**, which is correct behaviour, not a bug. With `k = 2` and `E = 10`, each
expert sees ~20% of tokens, so a cold start with a random router can leave several experts untrained
before the router has any signal.

**Blocking decision (D7).** The proposal says "do not rely on the Top-K Router alone" but does not say
what replaces it. At least four mechanisms are consistent with the text, and they are not equivalent:

| Option | Mechanism | Cost | Risk |
|---|---|---|---|
| (a) | Noisy top-k (§3.2 of [Document 05](05-mixture-of-experts.md)) | One extra `d x E` matrix | Adds a parameter the Baseline does not have |
| (b) | Dense routing (all `E` experts) annealed to top-2 | ~5x MoE compute in Stage 1 | Largest cost; changes the compute profile |
| (c) | Random routing with annealed probability | None | Stochastic; harder to reproduce |
| (d) | High `k` (e.g. `k = E`) annealed down to 2 | Scales with `k` | Annealing `k` changes the active-parameter count mid-run |

Stage 2's instruction to "gradually reduce reliance on random routing" points at (c), but the choice
MUST be made, recorded in the run config, and applied identically to every run in the matrix.

**Stage 2 — Router learning.** The MLP router and top-2 are enabled; expert utilization is monitored;
random routing is annealed out. **The precision controller should remain frozen or near-uniform here**,
so that Stage 2 isolates the router change. If precision learning begins in Stage 2, E1 and E2 are no
longer separable.

**Stage 3 — Precision learning.** Precision logits are unfrozen, temperature is annealed downward, and
`L_budget` enters with a small weight. Master weights keep updating. This is the only stage in which
`alpha_e` is meaningfully learning, and it is 50% of the proposed budget.

**Stage 4 — Hardening.** `b*(e) = argmax_b P(b|e)` per expert, the soft mixture is removed, the model
is re-evaluated with the actual quantization path, and a fine-tune follows if needed. **Stage 4 is not
optional.** The proposal is unambiguous: "we do not consider the experiment successful until we
re-evaluate the model after Hard Selection using actual quantization." A Stage-3 checkpoint is a
research artifact, not a result.

**Blocking decision (D8).** The v1 LR schedule (§7.2) is `warmup_then_cosine` over `total_steps`. The
four stages are a *phase* structure, not an LR schedule, and the proposal does not say how they
compose. Three options exist, and they are not equivalent:

- One cosine spanning all 10,000 steps, with stages as a curriculum overlay (simplest).
- A cosine per stage, restarting at each stage boundary (gives each stage a full LR range).
- A single cosine, but with a per-group LR multiplier changed at stage boundaries.

Restarting the schedule at stage boundaries means the Stage-4 fine-tune starts at a high LR, which is
usually wrong for a short fine-tune. **The composition MUST be chosen and disclosed**, and whatever is
chosen MUST be applied to the Baseline as well, or the Baseline-vs-v2 comparison is confounded by the
schedule.

### 14.3 The token-budget problem

This is the single most important caveat in the v2 plan, and it is not stated in the proposal.

```
tokens per step            = B * T = 32 * 256          =      8,192
v2 schedule:  10,000 steps x 8,192                     = 81,920,000  ~  81.9M tokens
v1 plan (§12.2): 1,000M tokens                         = 1,000M
                                                          122,070 steps

ratio = 81.92M / 1,000M = 8.2%
```

**A 10,000-step v2 run is 8.2% of the v1 token budget.** §7.5 requires that total steps be identical
across variants, and §12.2 fixes the prototype budget at 122,070 steps. A Baseline trained for
122,070 steps and a v2 run trained for 10,000 steps are **not comparable**, and no amount of
statistical care fixes that. The 8.2% figure is the size of the confound.

Three ways out, and one of them must be chosen before any run:

1. **Match the budget.** Run the Baseline and every v2 run at the same step count. If v2 is 10,000
   steps, the Baseline is also 10,000 steps — and the result is a statement about *that* budget only.
2. **Scale v2 up.** Extend the four stages proportionally to 122,070 steps. This is the honest way to
   compare against the v1 prototype, but it multiplies the cost of the 4x soft-mixture overhead in
   Stage 3 (§14.4).
3. **Report both.** Run the matched-budget comparison as primary, and the v1-budget Baseline as a
   separately labelled reference point.

The proposal's suggestion to use "200K Stories and Variant C and Seed 0 to compare with the current
Baseline" does not resolve this, and additionally conflicts with §11.3, which requires **at least three
seeds per principal variant**. A single "Seed 0" run cannot support the pre-registered protocol in
[Document 08 §6](08-evaluation.md).

### 14.4 The composite objective

```
L_total = L_LM  +  lambda_bal * L_bal  +  lambda_z * L_z  +  lambda_budget * L_budget
```

| Term | v1? | Definition | Reference |
|---|---|---|---|
| `L_LM` | Yes (`L_CE`) | `CE(logits, targets)`, masked, divided by unmasked token count | §5.2–§5.3 |
| `L_bal` | Yes (`L_balance`) | `E * sum_e frac_e * prob_e`, per layer, summed over 4 layers | §5.4, [Document 05 §6.2](05-mixture-of-experts.md) |
| `L_z` | **No** | `mean( (logsumexp(z))^2 )` over router logits | [Document 05 §13.6](05-mixture-of-experts.md) |
| `L_budget` | **No** | `( sum_e u_e B_e - B_target )^2` | §14.5 |

`L_LM` and `L_bal` are unchanged in form and MUST keep v1's settings: `lambda_balance = 0.01`, per
layer, summed over 4 layers, with the `E`-scaling confound of §5.4 still acknowledged. All four terms
MUST be logged **separately**, never only as a sum — the v1 rule in §5.4 extends to all four.

**`lambda_z` and `lambda_budget` are not given in the proposal.** They are blocking decisions. Two
scale references to set them against:

```
L_bal     at perfect balance, per layer :  1.0      (4 layers -> 4.0)
L_z       at zero logits                :  ln(10)^2 = 5.302
L_budget  at uniform init               :  0.803 (per-slot reading) or 48.48 (pool reading)
```

`lambda_z` MUST be set well below `lambda_balance = 0.01` (see [Document 05 §13.6](05-mixture-of-experts.md)),
and `lambda_budget` MUST be small at first — the proposal says so directly: "we do not want to use the
Budget Loss strongly at the beginning; it may push the system to choose lower precision even if that
hurts prediction quality."

**The 4x soft-mixture cost is a training-budget item, not a footnote.** During Stages 1–3 the soft
mixture evaluates all four quantized branches per expert, so quantization work per expert is ~4x.
This is pure overhead with no memory benefit, and it MUST appear in the training-time and peak-VRAM
accounting, not only in the inference accounting.

### 14.5 The precision budget loss, and the `u_e` ambiguity

```
PRECISION_COSTS = [ 1.585, 2, 4, 8 ]        # ternary, int2, int4, int8   (theoretical)
B_e      = sum_b P(b|e) * c_b              # expected cost for expert e
L_budget = ( sum_e u_e * B_e  -  B_target )^2
```

The proposal describes `u_e` only as "the expert utilization weight." That phrase admits two readings
that differ by ~60x in loss magnitude at initialization. This is **blocking decision D5**.

**Reading 1 — per-slot (traffic-weighted).** `u_e = frac_e`, the fraction of top-K assignments that
went to expert `e`, and `B_target` is a target *average cost per expert slot*. At uniform
initialization (`alpha_e = 0`, so `P(b|e) = 1/4` for every `b`):

```
B_e = (1.585 + 2 + 4 + 8) / 4 = 15.585 / 4 = 3.896 bits per expert
uniform routing: frac_e = 0.1 for all e
sum_e u_e B_e = 10 * 0.1 * 3.896 = 3.896
with B_target = 3:   L_budget = (3.896 - 3)^2 = 0.803
```

**Reading 2 — pool inventory.** `u_e = 1` for all `e`, and `B_target` is a target *total pool budget*.
Same initialization:

```
sum_e u_e B_e = 10 * 3.896 = 38.96
with B_target = 32 (the v1 physical pool budget):
                  L_budget = (38.96 - 32)^2 = 48.48
```

```
48.48 / 0.803 = 60.4
```

So the same nominal loss, with the same `lambda_budget`, exerts **60x different pressure** depending on
which reading is implemented. A run configured under one reading cannot be compared with a run
configured under the other, and a reported `lambda_budget` is meaningless without stating the reading.

Three further properties that MUST be understood before implementing:

1. **The two readings are not just rescalings — they couple differently to routing.** Under Reading 1,
   `u_e = frac_e` means the budget is *traffic-weighted*: an expert that receives no traffic
   contributes nothing, so the loss can be reduced by starving expensive experts rather than by
   lowering their precision. That is a route to **expert collapse driven by the budget loss**, which is
   a failure mode the proposal does not list. Under Reading 2, `u_e = 1` is constant, so the loss is a
   pure function of the precision distribution and cannot induce collapse.
2. **Gradient flows only through `P(b|e)`.** `frac_e` comes from a discrete count of argmax selections
   and has no gradient — exactly the property §6.3 of [Document 05](05-mixture-of-experts.md) uses to
   explain why `sum frac_e^2` alone fails. So under Reading 1, `u_e` is a *modulator*, not a
   differentiability path, and the budget loss cannot teach the router anything.
3. **The anchor to v1 is Reading 2.** The v1 pool budget is `28.68` theoretical / `32` physical
   ([Document 04 §9.3](04-mixed-precision-and-quantization.md)), which is a **pool** quantity, not a
   per-slot one. For reference, the v1 per-slot physical average is `32 / 10 = 3.200` bits. A
   `B_target` of `3` bits per slot under Reading 1 is close to but **not equal to** the v1 baseline
   (`3.200`), so "target 3 bits" is not "match v1" — it is 6.3% below v1.

**Recommendation:** implement Reading 2 (`u_e = 1`, `B_target` in pool units) as the primary, because
it is anchored to the existing bit-budget convention, cannot induce routing collapse, and makes
`B_target = 32` mean "match the v1 physical pool budget" exactly. Run Reading 1 as a disclosed
ablation. Whichever is chosen MUST be recorded in the run manifest.

### 14.6 Optimizer parameter groups

v2 replaces §7.4's "one global `max_lr`" recommendation with three groups:

```
optimizer = AdamW([
    { "params": expert_parameters,    "lr": 2e-4, "weight_decay": 0.1  },
    { "params": router_parameters,    "lr": 1e-4, "weight_decay": 0.01 },
    { "params": precision_parameters, "lr": 5e-3, "weight_decay": 0.0  },
], betas=(0.9, 0.95))
```

The proposal labels these "an experimental starting point, not final values." Four consequences:

**1. This conflicts with §7.4, and the conflict must be resolved explicitly.** §7.4 recommends one
global `max_lr` for the baseline and places per-group rates in an ablation, because "they multiply the
tuning cost and the risk of undisclosed variant-specific tuning." v2 mandates per-group rates. If the
Baseline keeps one global LR and v2 uses three groups, the Baseline-vs-E1 comparison is confounded by
the optimizer configuration. **Recommended resolution:** apply the same three-group structure to the
Baseline, with the precision group present but frozen (so the parameter-group *shape* matches while the
precision behaviour does not). Any other resolution MUST be disclosed.

**2. `2e-4` is below v1's stated sweep range.** §7.3 gives `3e-4` to `1e-3` for small models. So v2's
expert LR is *outside* the range v1 considers typical. It MAY be right — a 4x soft-mixture objective is
not the v1 objective — but it is untuned, and §7.5's symmetric sweep protocol applies to it in full:
the same grid, the same selection metric, on every run in the matrix.

**3. The precision LR can saturate the softmax within Stage 3.** Adam's update magnitude is
approximately `lr` regardless of gradient scale, so each of the 40 precision logits can move by up to
`5e-3` per step. Over Stage 3's 5,000 steps:

```
5,000 steps x 5e-3 = 25.0 maximum logit drift
effective softmax argument = drift / tau = 25.0 / 2.0 = 12.5
probability ratio between two choices = e^12.5 ~ 268,000
```

So the precision distribution can go from uniform to **fully saturated** well inside Stage 3, before
the temperature anneal has had a chance to shape it. With `weight_decay = 0.0` on this group there is
no restoring force. **The precision LR and the temperature schedule are a coupled pair and MUST be
tuned together**, not independently — and the precision entropy ([Document 05 §13.9](05-mixture-of-experts.md))
MUST be logged from the first step of Stage 3, because a collapse here is silent.

**4. `weight_decay = 0.0` on the precision group is correct and should be kept.** Decaying `alpha_e`
toward zero would pull every expert back toward a uniform precision distribution, which is the
opposite of the objective. This is the same reasoning as §6.3's exclusion of norm gains from decay.

**Betas changed.** v1 does not state `betas`; v2 specifies `(0.9, 0.95)`. If the v1 Baseline uses
`(0.9, 0.999)`, this is another optimizer difference that must be disclosed or equalized.

### 14.7 Temperature schedule

```
P(b|e) = softmax( alpha_e / tau )
```

The proposal gives `temperature = 2.0` at construction and says to "lower the temperature gradually" in
Stage 3, with the warning: "do not let the temperature drop quickly before every expert has had enough
training."

What the proposal does **not** give: the starting value for Stage 3, the final value, the annealing
shape, or whether `tau` anneals during Stages 1–2. These are blocking decisions, and they interact
with the precision LR (§14.6, point 3) — a lower `tau` amplifies the effective logit drift, so
annealing `tau` down while `lr = 5e-3` is still active compounds the saturation risk.

`tau` MUST be logged every step, and the checkpoint MUST store it (§14.9).

### 14.8 The run matrix

| Run | Router | Precision | Isolates |
|---|---|---|---|
| **Baseline** | Original (linear) | Fixed (v1: 2 INT8 + 8 ternary) | — the reference |
| **E1** | MLP | Fixed | The router change alone |
| **E2** | MLP | Learnable (soft) | Router + learnable precision, no budget |
| **E3** | MLP | Learnable + budget | The effect of the budget constraint |
| **E4** | MLP | Hard-selected | The soft-to-hard gap |

Every run MUST share: dataset split, tokenizer, data mixture, total steps, and — as far as possible —
initialization seed. Two observations about this matrix:

**E1 is the load-bearing row.** It is the only run that isolates the router change from the precision
change. If E1 is skipped or confounded, nothing else in the matrix is interpretable, because every
v2 result would combine two changes. This is also why decision D4 (the 8-bit range,
[Document 04 §14.2](04-mixed-precision-and-quantization.md)) and the `lambda_z` question
([Document 05 §13.6](05-mixture-of-experts.md)) matter: if E1 also changes the INT8 operator or adds
the z-loss, E1 vs Baseline measures three things at once.

**E3 vs E2 is not a clean ablation of the budget loss** unless `lambda_budget` is the *only*
difference. In particular, if E3 also anneals temperature and E2 does not, the comparison is
confounded. Every difference between adjacent rows MUST be enumerated in the run manifest.

**"Baseline" here means v1 variant C.** The v1 variants A (all-ternary) and B (all-4-bit) are a
*different* axis — they are matched-budget precision baselines, not router baselines. The v2 matrix
does not replace them; it adds a second axis.

### 14.9 Checkpoint contents (v2 additions)

§11.2's structure is unchanged. v2 adds:

```
model/
   precision_logits alpha_e  [E, 4]  FP32       # NOT derived; must be restorable
   temperature tau           scalar             # so P(b|e) is reproducible
   stage                     integer 1..4
   hard_selection b*(e)      [E]                # Stage 4 only; absent before
optimizer/
   AdamW m, v for the precision group as well   # 40 x 4 FP32 states
run/
   budget_reading            per-slot | pool    # decision D5
   budget_target B_target
   lambda_z, lambda_budget
   2-bit scale convention    A | B | C          # decision D3
   router width              256, 128            # §13.1 of Document 05
   stage-1 exploration mode  a | b | c | d       # decision D7
   schedule composition      single | per-stage | group-multiplier   # decision D8
```

A Stage-3 checkpoint without `alpha_e` and `tau` is **not resumable into Stage 4**, because
`b*(e) = argmax_b P(b|e)` cannot be recomputed. This is the one v2 checkpoint requirement that has no
v1 analogue and it is easy to get wrong.

### 14.10 Failure modes specific to the v2 schedule

| Failure | Symptom | Cause | Fix |
|---|---|---|---|
| Precision saturates in Stage 3 | `precision_entropy` collapses to ~0 within a few hundred steps | `lr = 5e-3` x 5,000 steps is enough to saturate the softmax (§14.6) | Lower the precision LR; slow the temperature anneal; log entropy from step 0 of Stage 3 |
| Budget loss induces collapse | `frac_e` concentrates on cheap experts while `L_bal` rises | Reading 1 (`u_e = frac_e`) rewards starving expensive experts | Switch to Reading 2 (`u_e = 1`) |
| Budget loss dominates | Validation loss rises while `L_budget` falls | `lambda_budget` too large, or the wrong `B_target` reading | Reduce `lambda_budget`; verify the reading |
| Router flattens | Router entropy pinned at `ln 10`; `L_balance` stuck at `1.0` | `lambda_z` too large | Set `lambda_z` below `lambda_balance` |
| Experts untrained after Stage 1 | Several experts have near-zero gradient norm history | Top-K routing used from step 0 with no exploration | Resolve decision D7; verify per-expert gradient norms |
| Soft-to-hard gap | `L_val(hard) >> L_val(soft)` | The soft mixture was carrying the quality | Stage-4 fine-tune; report `gap` and `recovery` |
| Baseline not comparable | v2 beats Baseline "at 10K steps" | Token-budget mismatch of 8.2% (§14.3) | Match budgets, or label the comparison explicitly |
| Single-seed result | Reported as a finding | "Seed 0" suggestion conflicts with §11.3 | ≥ 3 seeds per principal variant |

---

## 15. Checklist

Items marked **[v2]** apply to the proposed MoMQGE-LP pipeline only. The v1 Baseline MUST satisfy the
unmarked items and MUST NOT be modified to satisfy the **[v2]** ones.

**Data**

- [ ] Corpus chosen, deduplicated, filtered; provenance and license recorded.
- [ ] Split **by document**, with split seeds recorded; train/val/test disjoint.
- [ ] Evaluation instances and held-out templates excluded from training data **and** from the
      tokenizer training corpus.
- [ ] Exact-task generator specified: operand ranges, carry distribution, train/eval separation
      strategy (held-out ranges or templates, not just random draws).
- [ ] Exact-task mixture ratio chosen, documented, and identical across variants.
- [ ] Dataset stored as an immutable, memory-mappable artifact with a `meta.json` manifest and hash.

**Sequences and batches**

- [ ] General corpus packed by concatenate-and-chunk with `<eos>` between documents; windows of `T+1`.
- [ ] Exact-task examples **not** split across window boundaries.
- [ ] `inputs` / `targets` shifted by one; shapes `[B, T]`.
- [ ] Global batch size ≥ 16 sequences (adequate routing statistics) and identical across variants.
- [ ] Gradient accumulation divides the loss correctly and clips once before the optimizer step.
- [ ] Sampler seeded from `(run_seed, epoch)`; resumable.

**Objective**

- [ ] Cross-entropy computed via `logsumexp`, with FP32 accumulation over `V`.
- [ ] Masked positions excluded, and the loss divided by the **unmasked token count**.
- [ ] `L_balance` computed per layer over all 4 layers and summed.
- [ ] `L_ce` and `L_balance` logged **separately**.
- [ ] `lambda_balance = 0.01`, identical across variants; the `E`-scaling confound acknowledged.
- [ ] No label smoothing in the baseline.
- [ ] First logged loss ≈ `log(V)` (sanity check).

**Optimization**

- [ ] AdamW with **FP32 latent master weights** and FP32 optimizer states.
- [ ] Decoupled weight decay; decay **excluded** for norm gains and the embedding table.
- [ ] Warmup then cosine decay; `warmup_steps`, `max_lr`, `min_lr`, `total_steps` recorded.
- [ ] `max_lr` swept **per precision variant** with a disclosed symmetric protocol.
- [ ] Global-norm gradient clipping (`max_norm = 1.0`); `g_norm` logged every step.
- [ ] Non-finite gradient steps skipped and counted.

**QAT**

- [ ] Fake quantization applied in the forward pass; STE in the backward pass.
- [ ] Gradient-presence and gradient-equality tests (§9.3) pass.
- [ ] Ternary invariant asserted after every quantizer update.
- [ ] Ternary symbol distribution healthy at step 0 (not all zeros).
- [ ] Quantizer scales derived, not learned; scale statistics logged.
- [ ] It is documented that fake quantization gives no memory or speed benefit.

**Reproducibility**

- [ ] ≥ 3 seeds per principal variant.
- [ ] Full resolved config, git commit, library versions, hardware, and all RNG seeds in the manifest.
- [ ] Checkpoints store latent FP32 weights plus optimizer state, not quantized values.
- [ ] All telemetry in §11.1 logged.
- [ ] Results reported as mean ± spread across seeds, never as a single seed.

**v2 schedule and objective [v2]**

- [ ] **[v2]** Stage boundaries recorded as explicit step counts in the run config, not inferred.
- [ ] **[v2]** Decision **D7** (Stage-1 routing exploration mode) resolved, recorded, and identical
      across runs.
- [ ] **[v2]** Decision **D8** (LR-schedule composition across stages) resolved, recorded, and
      applied to the Baseline as well.
- [ ] **[v2]** Precision controller frozen during Stage 2, so E1 and E2 remain separable.
- [ ] **[v2]** Stage 4 executed and the model re-evaluated with the **actual** quantization path. A
      Stage-3 checkpoint is not a result.
- [ ] **[v2]** All four loss terms (`L_LM`, `L_bal`, `L_z`, `L_budget`) logged **separately**.
- [ ] **[v2]** `lambda_z` and `lambda_budget` chosen and recorded; `lambda_z < lambda_balance`.
- [ ] **[v2]** Decision **D5** (budget reading: per-slot vs pool) resolved and recorded in the
      manifest; `B_target` stated in the same units.
- [ ] **[v2]** Precision entropy logged from the **first step of Stage 3**, not only at the end.
- [ ] **[v2]** Temperature `tau` logged every step and stored in every checkpoint.
- [ ] **[v2]** Three optimizer groups present; the Baseline uses the same group *shape* with the
      precision group frozen, or the difference is disclosed.
- [ ] **[v2]** `betas` identical between Baseline and every v2 run, or the difference is disclosed.
- [ ] **[v2]** Expert LR swept under §7.5's symmetric protocol — `2e-4` is outside v1's stated
      `3e-4`–`1e-3` range and is untuned.
- [ ] **[v2]** Precision LR and temperature schedule tuned **together**, not independently.
- [ ] **[v2]** The 4x soft-mixture quantization cost appears in the training-time and peak-VRAM
      accounting.
- [ ] **[v2]** Checkpoints store `alpha_e`, `tau`, `stage`, and (Stage 4) `b*(e)`; a Stage-3
      checkpoint without `alpha_e` and `tau` is not resumable into Stage 4.
- [ ] **[v2]** Run matrix executed as Baseline / E1 / E2 / E3 / E4 with every adjacent-row difference
      enumerated in the manifest.
- [ ] **[v2]** Total steps identical across Baseline and every v2 run, or the 8.2% token-budget
      mismatch is stated explicitly alongside the result.
- [ ] **[v2]** ≥ 3 seeds per principal variant. A single "Seed 0" run does not satisfy §11.3.
