# 04 — Mixed Precision & Quantization

The numerical core of MoMQGE. Floating-point formats and their trade-offs, dynamic loss scaling,
autocast policy, the fundamentals of quantization, fake quantization with a straight-through
estimator, the exact ternary and INT8 operators the spec defines, and the bit-accounting discipline
that the whole experimental comparison rests on.

**Prerequisites:** [Document 01 §11](01-architecture-overview.md#11-numerical-stability-notes).
**Related:** [03 §9](03-training-pipeline.md#9-the-quantization-aware-training-loop) for the training
loop; [08 §7](08-evaluation.md) for the memory-reporting protocol.

---

## Table of contents

1. [Two different ideas that get conflated](#1-two-different-ideas-that-get-conflated)
2. [Floating-point formats](#2-floating-point-formats)
3. [Mixed-precision training mechanics](#3-mixed-precision-training-mechanics)
4. [Loss scaling](#4-loss-scaling)
5. [Autocast policy](#5-autocast-policy)
6. [Quantization fundamentals](#6-quantization-fundamentals)
7. [Fake quantization and the straight-through estimator](#7-fake-quantization-and-the-straight-through-estimator)
8. [The MoMQGE quantizers](#8-the-momqge-quantizers)
9. [Bit accounting: the discipline](#9-bit-accounting-the-discipline)
10. [Precision allocation rationale](#10-precision-allocation-rationale)
11. [Quantization error analysis](#11-quantization-error-analysis)
12. [From fake quantization to real deployment](#12-from-fake-quantization-to-real-deployment)
13. [Failure modes](#13-failure-modes)
14. [v2: The unified quantization engine (proposed)](#14-v2-the-unified-quantization-engine-proposed)
15. [Checklist](#15-checklist)

---

## 1. Two different ideas that get conflated

"Mixed precision" means two unrelated things, and MoMQGE uses **both**. Keeping them distinct is
essential to reading the spec.

### 1.1 Mixed-precision *training* (numerical hygiene)

Using a narrow floating-point format (FP16/BF16) for most arithmetic while keeping an FP32 copy of
weights and optimizer states. The goal is **speed and memory during training**, with numerical
quality preserved by careful placement of the narrow format.

```
motivation: FP16 matmul is ~2-8x faster than FP32 matmul on modern accelerators
mechanism:  autocast + loss scaling + FP32 master weights
result:     same model, faster training
```

This is what §7.1 of the manuscript refers to with "FP16 or BF16 autocast is used for the
higher-precision portions of the model."

### 1.2 Mixed-precision *representation* (the MoMQGE contribution)

Assigning **different weight precisions to different components permanently**, as an architectural
property. The goal is a better quality-per-byte allocation.

```
motivation: not every component tolerates the same quantization error
mechanism:  per-component precision assignment + quantization-aware training
result:     a different model, with a different memory profile
```

This is the precision map from [Document 00 §3](README.md): INT8 embedding and attention, FP16
router/aggregation/head, INT8 + ternary experts.

### 1.3 How they interact in MoMQGE

```
                      latent FP32 master weights  <-- optimizer lives here
                                |
                     +----------+-----------+
                     |                      |
              fake quantizer          autocast (fp16/bf16)
                     |                      |
                     v                      v
        INT8 / ternary dequantized    FP16 for router, aggregation,
        weight for the forward pass   head, attention scores, softmax
                     |                      |
                     +----------+-----------+
                                |
                          FP16 forward pass
                                |
                     STE backward to FP32 master weights
```

Both mechanisms operate on the same forward pass. The fake quantizers define *which values* are used;
autocast defines *in what floating-point format* the surrounding arithmetic runs. A tensor can be
both fake-quantized to INT8 **and** represented in FP16 after dequantization — that is exactly what
happens in MoMQGE's INT8 experts.

---

## 2. Floating-point formats

### 2.1 IEEE 754 anatomy

A floating-point number is `(-1)^sign * 2^(exponent - bias) * (1 + mantissa)`.

- **Exponent bits** set the **dynamic range** — how large and how small a representable number can be.
- **Mantissa bits** set the **precision** — how many distinct values exist between consecutive powers
  of two.

These two properties trade off against a fixed bit budget, and the trade-off choice defines each
format.

### 2.2 The formats side by side

| Format | Total bits | Sign | Exponent | Mantissa | Max finite | Min normal | Decimal digits |
|---|---|---|---|---|---|---|---|
| FP64 | 64 | 1 | 11 | 52 | 1.8e308 | 2.2e-308 | ~15.9 |
| FP32 | 32 | 1 | 8 | 23 | 3.4e38 | 1.2e-38 | ~7.2 |
| TF32 | 19* | 1 | 8 | 10 | 3.4e38 | 1.2e-38 | ~3.3 |
| FP16 | 16 | 1 | 5 | 10 | **65504** | 6.1e-5 | ~3.3 |
| BF16 | 16 | 1 | **8** | 7 | 3.4e38 | 1.2e-38 | ~2.4 |
| FP8 E4M3 | 8 | 1 | 4 | 3 | 448 | 2^-6 | ~1.3 |
| FP8 E5M2 | 8 | 1 | 5 | 2 | 57344 | 2^-14 | ~0.9 |

\* TF32 is a compute format only: values live in FP32 memory but the tensor-core matmul truncates
the mantissa to 10 bits. It is never stored.

### 2.3 The FP16 vs BF16 decision

Same 16 bits, opposite priorities:

```
FP16:  S EEEEE MMMMMMMMMM       range ±65504,  ~3.3 decimal digits
BF16:  S EEEEEEEE MMMMMMM        range ±3.4e38, ~2.4 decimal digits
```

| Criterion | FP16 | BF16 |
|---|---|---|
| Dynamic range | Narrow — overflows at 65504 | Wide — same exponent as FP32 |
| Precision | Higher mantissa → better resolution | Lower mantissa → coarser resolution |
| Loss scaling required? | **Yes**, mandatory | Generally no |
| FP32 → format cast | Lossy and can overflow | Truncation only, never overflows |
| Hardware support | Universal | Ampere+ (2020+), most modern accelerators |
| Typical use | Inference, older training stacks | Modern LLM training |

**MoMQGE specifies FP16** for the router, aggregation, and LM head. Consequences:

1. **Loss scaling is required** for FP16 training (§4). The manuscript does not mention it explicitly,
   but it is implied by choosing FP16 autocast with FP32 master weights.
2. **Overflow is a live risk.** Any tensor that can exceed 65504 must be checked: attention scores
   before scaling, unnormalized residual-stream values in deep pre-norm stacks, router logits.
   At `L = 4` the residual stream stays small, so this is manageable — but it will not stay
   manageable at `L = 32`.
3. BF16 would be the safer choice for the residual stream at scale. Switching is an architectural
   deviation that must be applied to all variants identically.

A note on FP16's *higher* precision being an advantage for MoMQGE specifically: the router produces a
softmax over 10 experts and the gate weights are renormalized. These are small-magnitude,
precision-sensitive quantities where FP16's extra 3 mantissa bits are genuinely useful and BF16's
wider range is not needed. **FP16 is a defensible choice for the routing path.**

### 2.4 FP8

Two variants, both 8 bits, differing in the range/precision split:

- **E4M3** — more mantissa, less range. Used for weights and activations.
- **E5M2** — more range, less mantissa. Used for gradients, which span orders of magnitude.

FP8 training requires **per-tensor scaling factors** updated dynamically, because the 8-bit range is
too narrow to hold raw activations. It is roughly a 2x memory saving over FP16 with meaningful
quality risk, and it is emerging but not yet standard for from-scratch training.

**MoMQGE does not use FP8.** It is worth naming because:
(a) reviewers may ask why not;
(b) the ternary and INT8 choices occupy a similar memory tier by different means;
(c) FP8 could be an ablation for the precise group (the manuscript's ablation table lists
"Precise-group precision: INT8 vs FP16 vs 4-bit" — FP8 is a natural addition).

### 2.5 Integer formats

| Format | Values | Notes |
|---|---|---|
| INT8 (signed) | −128 … 127 | MoMQGE weights use the symmetric range **−127 … 127** (255 levels); activations use −128 … 127 (256 levels) |
| INT4 | −8 … 7 | The all-4-bit baseline (variant B) |
| INT2 | −2 … 1 | Physical packing container for ternary symbols |
| Ternary | {−1, 0, +1} | 3 levels; not a standard integer format — requires packing |

The asymmetry in MoMQGE's INT8 choice is deliberate and worth stating: weights use `[-127, 127]` so
that the quantization is **symmetric about zero** with an equal number of positive and negative
levels. Using `[-128, 127]` for weights would give one extra negative level and break symmetry,
which complicates the per-channel scale arithmetic. Activations use `[-128, 127]` because the spec
writes it that way; the practical difference is one level out of 256.

> **v2 note (proposed).** The `INT2 | −2 … 1` row above is, in v1, only a *packing container* for
> ternary symbols — there is no v1 2-bit weight quantizer. In **MoMQGE-LP (v2)**, `int2` becomes a
> real weight quantizer in its own right, alongside `int4` and `int8`. Note that its range `−2 … 1`
> is exactly the *corrected* 2-bit range derived in [§14.3](#143-the-2-bit-correction), and that it
> is **not** symmetric about zero. See [§14](#14-v2-the-unified-quantization-engine-proposed).

---

## 3. Mixed-precision training mechanics

### 3.1 The canonical recipe

```
STATE (persistent):
   W_fp32        latent master weights
   m, v_fp32     AdamW states

STEP:
   1. W_fp16 = cast(W_fp32)                        # forward copy
   2. forward pass in FP16 -> loss_fp16
   3. loss_scaled = loss_fp16 * S                  # S = loss scale
   4. backward in FP16 -> g_fp16
   5. g_fp32 = cast(g_fp16) / S                    # unscale
   6. if any non-finite value in g_fp32:
          skip step; S <- S / 2; continue          # back off
      else:
          AdamW update W_fp32 using g_fp32
          occasionally: S <- S * 2                 # grow cautiously
```

Why keep FP32 master weights at all? Because AdamW's update is `lr * m_hat / (sqrt(v_hat) + eps)`.
For small `lr` this quantity is often **below the FP16 resolution threshold** relative to the weight
magnitude. Adding it to an FP16 weight rounds to the same value — the update is silently discarded.
This is called *swamping*, and it is the single strongest reason for FP32 master weights.

```
example:  W = 1.0 (fp16),  update = 1e-5
          fp16 spacing near 1.0 is 2^-10 ≈ 9.8e-4
          1.0 + 1e-5  rounds back to  1.0        <-- update lost
          fp32 spacing near 1.0 is 2^-23 ≈ 1.2e-7
          1.0 + 1e-5  =  1.00001                  <-- update preserved
```

### 3.2 Memory accounting for mixed-precision training

Per parameter, in bytes:

| Item | FP32 training | Mixed precision | MoMQGE QAT |
|---|---|---|---|
| Master weight | 4 | 4 | 4 |
| Forward copy | — | 2 | — (fake-quant derived) |
| Gradient | 4 | 2 | 2 |
| Adam `m` | 4 | 4 | 4 |
| Adam `v` | 4 | 4 | 4 |
| **Subtotal** | **16** | **16** | **14** |
| Activations | varies | ~half of FP32 | ~half of FP32 |

Mixed precision does **not** reduce state memory versus FP32 training — the FP32 master weights and
optimizer states dominate. What it reduces is **activation memory** and **matmul time**. This is a
frequently misunderstood point and matters when reasoning about MoMQGE's memory claims:

> **The QAT reference implementation saves no memory relative to FP16 training.** The latent FP32
> weights are resident, and quantized values are recomputed each forward pass. Memory savings exist
> only in a deployment implementation with packed weights and no master copies.

---

## 4. Loss scaling

### 4.1 The problem

Gradients in a deep network span many orders of magnitude. In FP16, anything below ~6e-8 flushes to
zero and anything below ~6e-5 becomes subnormal (representable but with reduced precision). Typical
Transformer gradients cluster in exactly this range:

```
distribution of gradient magnitudes in a typical LM training step (illustrative):

1e-1  |*
1e-2  |**
1e-3  |****
1e-4  |*******
1e-5  |**********       <- FP16 subnormal region begins
1e-6  |************
1e-7  |**********       <- mostly lost in FP16
1e-8  |****             <- entirely lost
```

A large fraction of the gradient information is destroyed. Multiplying the loss by a constant `S`
multiplies every gradient by `S` (gradients are linear in the loss), shifting the whole distribution
up into the well-represented FP16 range. Dividing by `S` after casting back to FP32 restores the
true values.

```
forward:  loss_scaled = loss * S
backward: g_fp16 = S * g_true          (computed in FP16, no underflow)
unscale:  g_fp32 = g_fp16 / S          (computed in FP32, full precision restored)
```

### 4.2 Dynamic loss scaling

A fixed `S` cannot track a changing gradient distribution. The standard adaptive scheme:

```
initialize S = 2^16 = 65536

every step:
    if gradients contain inf or nan:
        skip the optimizer step
        S <- S / 2                       (halve; the scale was too aggressive)
        reset the skip counter
    else:
        perform the optimizer step
        increment the skip counter
        if skip counter == growth_interval (typically 2000):
            S <- S * 2                   (double; try to use more range)
            reset the skip counter
```

Behaviour: `S` finds the largest value that does not cause overflow, oscillating within a small band.
Skipped steps are **wasted compute**, so a well-tuned scale should skip rarely (a handful of times
early in training, then almost never).

### 4.3 Loss scaling and MoMQGE's fake quantization

A subtle interaction worth flagging. The fake-quant forward path computes scales from the *current*
weights and activations:

```
s_j = max|W_j| / 127
```

If the loss scale multiplied activations before they reached a quantizer, `max|x|` would be inflated
by `S` and the derived scale would be wrong. **Loss scaling MUST be applied only to the loss scalar,
never to intermediate activations.** Standard autocast implementations do this correctly (the scale is
applied inside the loss function's backward), but a hand-rolled loop can get it wrong. Verify by
checking that quantizer scale statistics are unchanged when the loss scale changes.

### 4.4 Is loss scaling needed if master weights are FP32?

Yes, and the reasoning is often missed. FP32 master weights fix *swamping* (small updates lost when
added to weights). They do not fix *underflow* (small gradients becoming zero during the FP16
backward pass). The gradient is computed in FP16, so it can underflow before it ever reaches the
FP32 optimizer.

With **BF16** autocast, loss scaling is generally unnecessary because BF16's exponent range matches
FP32. This is one of BF16's practical advantages — but MoMQGE specifies FP16, so loss scaling is
part of the reference implementation.

---

## 5. Autocast policy

### 5.1 What autocast does

Automatic mixed precision casts inputs of each operation to a preferred dtype based on an
op-category table, without changing the stored parameter dtypes.

```
FP16-preferred ops (compute-bound, benefit from tensor cores):
    matmul, linear, conv, batched matmul

FP32-required ops (numerically sensitive, cheap anyway):
    softmax, log_softmax, layer/rms norm, loss functions, exp, log, pow,
    reciprocal, sum/mean reductions over large axes

FP32-storage ops:
    master weights, optimizer states
```

### 5.2 MoMQGE's explicit precision map

The manuscript is more prescriptive than a generic autocast policy, and its choices are all defensible.
Consolidated:

| Operation | Precision | Category | Rationale |
|---|---|---|---|
| Embedding storage | INT8 fake-quant, per-row scale | Quantized | Large table; gather-only, no arithmetic |
| Embedding lookup output | FP16 | Residual stream | Feeds the residual stream |
| RMSNorm reductions | FP32 | Reduction | Mean-of-squares and `rsqrt` need range |
| RMSNorm output | FP16 | Activation | Feeds quantized projections |
| Q/K/V/O weights | INT8 fake-quant, per-output-channel | Quantized | `4 * d * d` per layer, the bulk of attention memory |
| Q/K/V/O input activations | INT8 fake-quant, per-token | Quantized | Stabilized by the preceding RMSNorm |
| QK^T scores | **FP16/FP32** | Sensitive | Small errors flip the attention argmax |
| softmax (attention) | **FP16/FP32** | Sensitive | Exponentials and normalization |
| Attention output | FP16 | Residual stream | — |
| Router weight | **FP16** | Sensitive | Only `256 * 10 = 2560` params — no memory motive to quantize, and routing decisions are high-leverage |
| Router logits + softmax | **FP16** | Sensitive | Selection is a discrete argmax; perturbations change which experts run |
| Gate renormalization | **FP16** | Sensitive | Division by a sum of two probabilities; can amplify error |
| INT8 expert weights | INT8 fake-quant, per-output-channel | Quantized | The precise group |
| Ternary expert weights | ternary fake-quant, abs-mean scale | Quantized | The capacity group |
| Expert input activations | INT8 fake-quant, per-token | Quantized | Same quantizer for both groups — required for a controlled comparison |
| SwiGLU SiLU + elementwise product | FP16 | Nonlinear | Bounded, smooth |
| Expert output aggregation | FP16 (FP32 as ablation) | Accumulation | Weighted sum of two expert outputs |
| Residual adds | FP16 | Residual stream | — |
| Final RMSNorm | FP32 reduction, FP16 out | Reduction | — |
| LM head weight | **FP16** | Sensitive | 16k-way softmax over the logits; quantization error directly changes the argmax |
| Logits | FP16 | Output | — |
| Cross-entropy | **FP32** accumulation | Reduction | Sum over `V` exponentials |
| Master weights, Adam states | **FP32** | Optimizer | Prevents swamping |

### 5.3 The governing principle

Reading down that table, one rule explains every entry:

> **Quantize the large weight matrices. Keep every nonlinearity, softmax, normalization reduction,
> gate computation, and loss reduction in higher precision.**

The large matrices are where the bytes are: `4*d*d` attention weights and `3*d*d_ff` per expert
dominate. The sensitive operations are all cheap — a router is 2,560 parameters, a softmax is
elementwise — so quantizing them buys nothing and risks everything.

This principle is the real content of "mixed precision" in MoMQGE. It is not merely "use INT8 for
some experts"; it is a **component-role-based allocation** where memory motive and numerical
sensitivity are weighed jointly.

---

## 6. Quantization fundamentals

### 6.1 The general affine quantizer

Map a real value `x` to an integer `q` and back:

```
quantize:     q = clip( round( x / s ) + z,  qmin, qmax )
dequantize:   x_hat = s * (q - z)
```

- `s` — the **scale**, a positive real number. Sets the size of one quantization step.
- `z` — the **zero point**, an integer. Makes the representation *asymmetric* so that a non-zero real
  value maps to integer 0.

### 6.2 Symmetric vs asymmetric

| | Symmetric (`z = 0`) | Asymmetric (`z ≠ 0`) |
|---|---|---|
| Range | `[-s*qmax, s*qmax]` | `[s*(qmin-z), s*(qmax-z)]` |
| Cost | One scale per group | Scale + zero point per group |
| Arithmetic | Simpler: no `z` correction term in the matmul expansion | Requires an extra bias term |
| Best for | **Weights** — approximately zero-mean and symmetric | **Activations** — often shifted, e.g. post-ReLU which is one-sided |
| MoMQGE choice | **Symmetric everywhere** | — |

MoMQGE uses symmetric quantization for both weights and activations. For activations this is a
simplification: post-SiLU values are not symmetric about zero (SiLU has a small negative lobe and a
large positive tail). A symmetric per-token quantizer wastes roughly half its levels on the negative
side. This is an accepted trade for uniformity and simpler kernels — and since the **same** activation
quantizer is used for both expert groups, it does not confound the comparison.

### 6.3 Granularity: per-tensor, per-channel, per-token, per-group

The scale can be computed over different subsets of a tensor. Finer granularity means less error but
more scale storage and more complex kernels.

```
weight tensor W [out_features, in_features]

per-tensor:        one scale for all of W                       1 scalar
per-output-channel: one scale per row of W                       out_features scalars   <-- MoMQGE weights
per-input-channel:  one scale per column                         in_features scalars
per-group:          one scale per contiguous block of g elements  numel/g scalars
```

```
activation tensor X [N, features]      (N = tokens in the batch)

per-tensor:   one scale for all of X                           1 scalar
per-token:    one scale per row (per token)                    N scalars    <-- MoMQGE activations
per-group:    one scale per block of g features per token      N*features/g
```

**Why per-output-channel for weights.** Different output neurons of a learned weight matrix have
systematically different magnitudes — some rows are large, some small. A single per-tensor scale set
by the largest row wastes resolution on all the others. Per-output-channel scaling gives each row the
full INT8 range. Overhead: `out_features` FP32 scalars, e.g. 512 per `W_gate` — about 0.4% of the
weight bytes. Cheap insurance.

**Why per-token for activations.** Token activation magnitudes vary by orders of magnitude: a
punctuation token and a content token have very different norms, and this varies across layers and
across training steps. A static calibration set (as used in post-training quantization) cannot capture
this. Computing the scale dynamically per token, per forward pass, does — at the cost of one reduction
per token, which is negligible compared to the matmul.

This is also why MoMQGE is **QAT rather than PTQ**: there is no calibration set and no static
activation scale. Every scale is derived on the fly.

### 6.4 Rounding

`round()` in quantization is almost always **round-half-to-even** (banker's rounding), because it is
unbiased: rounding half up introduces a systematic positive bias that accumulates over millions of
values. Frameworks differ in default behaviour, so **record which rounding mode is used** and keep it
identical across variants.

### 6.5 Clipping vs min-max scaling

Two ways to choose `s`:

| Method | Scale | Error profile |
|---|---|---|
| **Min-max** | `s = max\|x\| / qmax` | Zero clipping error; large quantization error if outliers stretch the range |
| **MSE-optimal / percentile** | Search for the `s` minimizing squared error | Clips outliers; lower total error for heavy-tailed distributions |

MoMQGE uses min-max everywhere (`s_j = max|W_j| / 127`, `s_x = max|x| / 127`). Simple, deterministic,
no search. The risk is **outlier sensitivity**: one extreme value in a channel inflates that channel's
scale and degrades resolution for all 255 other levels.

This is a real concern for LLM activations, which are known to have systematic outlier channels.
Mitigations exist (SmoothQuant-style scaling migration, outlier channel isolation) but are **not** in
the MoMQGE baseline. Worth naming as a limitation and as a candidate ablation, especially since
RMSNorm before the projections already suppresses much of the per-token magnitude variation.

---

## 7. Fake quantization and the straight-through estimator

### 7.1 Fake quantization defined

Also called *simulated* or *pseudo* quantization. The forward pass computes:

```
W_hat = dequantize( quantize( W ) )
```

so the network sees exactly the values a real quantized kernel would produce — including the rounding
error — but `W_hat` is stored in a floating-point tensor and the matmul runs on the accelerator's
floating-point units.

| Property | Fake quantization | Real quantized inference |
|---|---|---|
| Rounding error present in forward | **Yes** | Yes |
| Memory reduction | **No** — latent FP32 weights stay resident | Yes |
| Matmul speedup | **No** — runs on FP units | Yes, if INT8/ternary kernels exist |
| Gradient correctness | Via STE | N/A (inference only) |
| Purpose | **Measure quality under quantization; train the model to tolerate it** | Deploy |

The manuscript is emphatic about this (§5, §10) and so is every document in this set:
**fake-quantization results are quality results, never speed or memory results.**

### 7.2 The gradient problem

`round()` is piecewise constant. Its derivative is zero everywhere it is defined, and undefined at the
integers. Naively backpropagating through a quantizer therefore produces **exactly zero gradient** for
every weight. Training is impossible.

```
q = round(W / s)
dq/dW = 0        almost everywhere
```

### 7.3 The straight-through estimator

The STE replaces the quantizer's gradient with the identity:

```
forward:   W_hat = Q(W)
backward:  dL/dW  :=  dL/dW_hat          (pretend Q were the identity)
```

The standard implementation trick:

```
W_ste = W + stop_gradient( Q(W) - W )
```

Why this works:

- **Forward value:** `W + (Q(W) - W) = Q(W)`. Correct.
- **Backward gradient:** `stop_gradient(...)` contributes nothing, so `dW_ste/dW = 1`. The gradient
  passes straight through.

This one-line form is exactly what the manuscript writes in §5.1:
`W_STE = W + stop_gradient(Q_T(W) - W)`.

### 7.4 What the STE actually does — and its limits

The STE is a **biased gradient estimator**. It is correct inside a rounding cell (where `Q` is locally
constant, so the true gradient of the *quantized* function really is zero and the STE's non-zero
gradient is a deliberate fiction that points toward improvement), and wrong at the boundaries.

```
      Q(W)                              true gradient of Q(W):  0 everywhere
  +1 ─────┐    ┌────────┐    ┌─────      STE gradient:          1 everywhere
          │    │        │    │
   0 ─────┘    │        └────┘
               │
  -1           └─────────────────────
        ─────┴────┴────┴────┴────┴──
             -1.5 -0.5  0.5  1.5   W
```

Practical consequences:

1. **The latent weight can drift outside the useful range.** Since the forward pass only ever sees
   `Q(W)`, moving `W` from 0.6 to 0.9 changes nothing. The optimizer has no signal to stop. Weight
   decay and clipping are the usual controls.
2. **Gradient magnitude mismatch.** The STE gradient does not reflect how much the forward output will
   actually change (which is zero or a full step, never in between). Effective step sizes are therefore
   miscalibrated — one reason ternary training wants a **different learning rate**.
3. **Clipping-aware variants exist.** A common refinement zeroes the STE gradient outside a range:

   ```
   dL/dW = dL/dW_hat  *  1[ |W| <= threshold ]
   ```

   This prevents useless updates to weights that are clipped anyway. MoMQGE's spec does **not** use it
   (the STE expression given is the plain form). Adding it is a deviation; it may help ternary
   training and is a reasonable ablation.

### 7.5 Verifying the STE

Two tests, from [Document 03 §9.3](03-training-pipeline.md#93-verifying-the-ste):

```
T1  every latent weight has a non-None, not-all-zero gradient after backward()
T2  for an isolated quantized linear layer, grad(latent W) == grad(W_hat) within the clip region
```

A third test worth adding for MoMQGE specifically:

```
T3  forward-output equality: the fake-quant layer's output equals the output of a layer whose
    weights were manually quantized-dequantized offline, to within FP16 rounding
```

T3 catches the case where the quantizer is applied but its result is accidentally bypassed — the
network trains in FP16 and the reported "quantized" quality is actually unquantized quality. This bug
produces suspiciously good results and is easy to miss.

---

## 8. The MoMQGE quantizers

Exact operators, as specified in manuscript §5.1 and §5.2.

### 8.1 Ternary weight quantizer

```
INPUT   latent weight tensor W (any shape), FP32
        epsilon (guard, e.g. 1e-8)

SCALE   alpha = max( mean(|W|), epsilon )
        # ONE scalar for the whole tensor -- per-tensor granularity
        # "abs-mean" scale: the mean absolute value, not the max

QUANTIZE  q = clip( round( W / alpha ), -1, +1 )
          # q takes values in {-1, 0, +1} exactly

DEQUANTIZE  W_hat = alpha * q

STE       W_ste = W + stop_gradient( W_hat - W )
```

Rounding behaviour: with `clip(round(W/alpha), -1, 1)`, the decision boundaries are at
`|W| = 0.5 * alpha`:

```
W / alpha  <  -0.5      ->  -1
-0.5  <=  W / alpha  <  0.5   ->   0
W / alpha  >=  0.5      ->  +1
```

Since `alpha = mean(|W|)`, roughly the weights with magnitude above half the mean become ±1 and the
rest become 0. For a zero-mean Gaussian, `mean(|W|) = sigma * sqrt(2/pi) ≈ 0.798 sigma`, so the
threshold is `≈ 0.399 sigma`, and `P(|W| > 0.399 sigma) ≈ 0.69`. **About 69% of weights become ±1 and
31% become 0** at initialization — a healthy, non-degenerate distribution.

This is a useful invariant to assert at step 0: if the zero fraction is near 100%, the initialization
scale is wrong relative to `alpha`; if it is near 0%, `alpha` is too small.

**Why abs-mean rather than abs-max?** An abs-max scale would set `alpha = max|W|`, so
`round(W/alpha)` would be 0 for every weight except the single largest — a catastrophic ~100% zero
tensor. The abs-mean scale is what makes ternary quantization viable at all. This is the single most
important detail in the ternary operator and the most likely thing to get wrong.

### 8.2 INT8 weight quantizer

```
INPUT   latent weight tensor W [out_features, in_features], FP32

SCALE   for each output channel j:
            s_j = max( max_i |W[j, i]| , epsilon ) / 127
        # per-output-channel, symmetric -> one scale per ROW

QUANTIZE    q[j, i] = clip( round( W[j,i] / s_j ), -127, +127 )
DEQUANTIZE  W_hat[j, i] = s_j * q[j, i]
STE         W_ste = W + stop_gradient( W_hat - W )
```

255 distinct levels, symmetric about zero. Storage: `out_features` FP32 scales plus the INT8 values.

### 8.3 INT8 activation quantizer

```
INPUT   activation tensor X [N, features], FP16/FP32
        N = number of tokens (batch * sequence, flattened)

SCALE   for each token n:
            s_n = max( max_f |X[n, f]| , epsilon ) / 127
        # per-token, symmetric -> one scale per ROW of the activation

QUANTIZE    q[n, f] = clip( round( X[n,f] / s_n ), -128, +127 )
DEQUANTIZE  X_hat[n, f] = s_n * q[n, f]
STE         X_ste = X + stop_gradient( X_hat - X )
```

Note the asymmetry with the weight quantizer: activations use `[-128, 127]` (256 levels) while weights
use `[-127, 127]` (255 levels), per the spec. Both are symmetric about zero in the sense that `z = 0`.

**This is a dynamic quantizer.** `s_n` depends on the actual activation values in this forward pass,
so it changes every step and every batch. There is no calibration set and nothing to store.

**The same activation quantizer is used for both INT8 and ternary expert layers.** This is stated
explicitly in §5.2 and is essential for the controlled comparison: if the ternary experts had FP16
activations, "precision" would no longer be the only difference between the groups.

### 8.4 Where each quantizer is applied

```
Embedding      : per-row INT8 weight quantizer, applied at lookup (gather first, then quantize)
Q, K, V, O     : per-output-channel INT8 weight quantizer
                 + per-token INT8 activation quantizer on the input
INT8 experts   : per-output-channel INT8 weight quantizer on W_gate, W_up, W_down
                 + per-token INT8 activation quantizer on each linear's input
Ternary experts: abs-mean ternary weight quantizer on W_gate, W_up, W_down   (3 scales per expert)
                 + per-token INT8 activation quantizer on each linear's input  (SAME quantizer)
Router         : NO quantization (FP16)
Aggregation    : NO quantization (FP16)
LM head        : NO quantization (FP16)
```

Counting the ternary scales: 3 per expert × 8 experts × 4 layers = **96 FP32 scalars** total. Utterly
negligible in bytes (384 B), but they must still appear in the serialized-byte report
([Document 08 §7](08-evaluation.md)).

Counting the INT8 scales for the ternary experts' *activations*: those are per-token and derived, so
they are not stored at all.

### 8.5 Invariants to assert

From manuscript Appendix B and §5.1:

```
A1  after the ternary quantizer, W_hat / alpha  is in {-1, 0, +1} EXACTLY
    -> test: unique( round(W_hat / alpha) ) subset of {-1, 0, 1}
    -> test: max | W_hat/alpha - round(W_hat/alpha) | == 0
A2  after the INT8 weight quantizer, W_hat / s_j is an integer in [-127, 127]
A3  after the INT8 activation quantizer, X_hat / s_n is an integer in [-128, 127]
A4  every scale is finite and > 0
A5  max |W_hat[j,:]| == 127 * s_j   (the channel uses the full range)
A6  STE gradients reach every latent weight (Document 03 T1/T2)
```

A1 is the one the manuscript singles out: *"The implementation must test this invariant directly after
every quantizer update."* A floating-point drift bug — e.g. computing `W_hat` as
`alpha * q` then dividing by a slightly different `alpha` — silently breaks the ternary contract and
turns the "ternary" experts into 3-level-plus-noise experts. The test must run in the training loop,
not once at construction.

---

## 9. Bit accounting: the discipline

This section exists because the manuscript devotes real space to it (§3, §5.3, §11) and because
getting it wrong invalidates the central comparison.

### 9.1 Three different numbers that all get called "bits per weight"

| Convention | Ternary value | Meaning | Legitimate use |
|---|---|---|---|
| **Information-theoretic** | `log2(3) = 1.58496` bits | The entropy of a uniformly-distributed 3-symbol source. A lower bound on any encoding | Comparing *representational capacity* across schemes |
| **Physical packed** | **2 bits** | A fixed-width INT2 container. The simplest real storage | Comparing *actual serialized bytes* |
| **Arithmetic-native** | 8 bits (or 32) | What the hardware loads into a register to do math, if the packed form is unpacked at runtime | Comparing *runtime resident memory* |

The first is a property of the *symbol set*. The second is a property of the *container*. The third is
a property of the *kernel*. **They are different quantities and must never be substituted for one
another.**

The classic error: claiming a "1.58-bit model uses 5x less memory than FP8." Under INT2 packing the
real ratio is 8/2 = **4x**, and if the kernel unpacks to INT8 at load time the *resident* ratio is 1x
with only a smaller *file*.

### 9.2 Entropy coding caveat

`log2(3)` is achievable only with an entropy coder (arithmetic / range coding) over a stream whose
symbol distribution is known. Three reasons the 1.585 figure is aspirational:

1. Ternary weight distributions are **not uniform** — the zero fraction is often ~31% at init and
   drifts during training (§8.1). The true entropy is `H(p) = -sum p_i log2 p_i`, which for
   `p = (0.345, 0.31, 0.345)` is ≈ 1.584, very close to uniform, but it must be **measured**, not
   assumed.
2. Entropy coding is sequential and **not random-access**. You cannot fetch expert 7's weight at
   offset 12,345 without decoding everything before it. For MoE inference, where experts are fetched
   selectively, this is a serious practical obstacle.
3. Decoding cost is real CPU/GPU work that may exceed the memory-bandwidth saving.

The manuscript handles this correctly by treating 1.585 as an "information-rate description" that
"must not be presented as the measured byte cost."

### 9.3 Computing the three budgets for MoMQGE

Per-layer expert inventory, normalized per weight element.

**Theoretical (1.585 for ternary):**

```
2 INT8 experts   : 2 * 8     = 16.00 bit-units
8 ternary experts: 8 * 1.585 = 12.68 bit-units
                                 ---------
                                   28.68 bit-units per weight element position
```

**Physical (INT2 packing for ternary):**

```
2 INT8 experts   : 2 * 8 = 16 units
8 ternary experts: 8 * 2 = 16 units
                            -----
                              32 units
```

**Baseline matching points:**

| Baseline | Theoretical count (`28.68 / bits_per_expert`) | Physical count (`32 / packed_bits`) |
|---|---|---|
| A: all-ternary | `28.68 / 1.585 ≈ 18.09` → **≈18 experts** | `32 / 2 = 16` → **16 experts** |
| B: all-4-bit | `28.68 / 4 = 7.17` → **≈7 experts** | `32 / 4 = 8` → **8 experts** |
| C: MoMQGE | 2 INT8 + 8 ternary | 2 INT8 + 8 ternary |

The manuscript is careful to call these "rounded comparison points, not exact equality," and to say
that where integer expert counts prevent exact matching, **the residual budget difference must be
reported rather than described as identical.**

For variant A at 18 experts, the actual budget is `18 * 1.585 = 28.53` versus C's `28.68` — a 0.5%
difference in C's favour. For variant B at 7 experts, `7 * 4 = 28` versus `28.68` — a 2.4% difference.
These are small but they are **not zero**, and the direction matters: C has slightly *more* expert
memory than both baselines under theoretical accounting. Under physical accounting with 16 ternary and
8 four-bit experts, all three are at exactly 32 units.

**Recommendation:** run the primary comparison under **physical INT2 accounting** (16 ternary /
8 four-bit / MoMQGE), where the budgets match exactly, and report theoretical accounting as a
secondary sensitivity check. This removes a legitimate reviewer objection.

### 9.4 What else occupies bytes

The complete serialized-memory report must include:

| Item | MoMQGE size (starter, `V = 16k`, INT2 packing) |
|---|---|
| Embedding INT8 values | `16000 * 256 * 1 = 4.096 MB` |
| Embedding per-row scales (FP32) | `16000 * 4 = 64 KB` |
| Attention INT8 weights (4 layers × 4 × 256 × 256) | `4 * 4 * 65536 * 1 = 1.049 MB` |
| Attention per-output-channel scales | `4 * 4 * 4 * 256 * 4 = 65.5 KB` |
| Router weights FP16 (4 × 256 × 10) | `4 * 2560 * 2 = 20.5 KB` |
| INT8 expert values (4 layers × 2 experts × 393,216) | `3.146 MB` |
| INT8 expert scales (4 × 2 × 1280 × 4 B) | `41 KB` |
| Ternary expert packed values (4 × 8 × 393,216 / 4) | `3.146 MB` |
| Ternary expert scales (4 × 8 × 3 × 4 B) | `384 B` |
| Norm gains (FP16/FP32) | `4 * 2 * 256 * 4 = 8 KB` |
| LM head FP16 (`16000 * 256 * 2`) | `8.192 MB` |
| **Total serialized** | **≈ 19.9 MB** |

Note the punchline: **the FP16 LM head alone (8.19 MB) is larger than the entire ternary expert pool
(3.15 MB)**, and the embedding (4.16 MB) is also larger. The expert pool that the whole experiment is
matched on is roughly 32% of the serialized model.

This is not a flaw in the design — it is a consequence of the small scale and the untied head, and it
is exactly the kind of thing the manuscript demands be disclosed rather than glossed. Report:

1. Expert-pool bytes (the matched quantity).
2. Non-expert bytes.
3. Total serialized bytes.
4. Peak runtime resident bytes (which, in fake-quant training, includes FP32 master weights and is
   therefore *larger* than the serialized size).
5. The accounting convention used for every number above.

---

## 10. Precision allocation rationale

Why each component got the precision it did. This is the argumentative core of the design and the part
a reviewer will probe hardest.

### 10.1 The experts: the actual research question

The mixed INT8/ternary split is not justified by an argument — it is justified by an **experiment**.
The manuscript is explicit that H1 is a hypothesis. What can be said a priori:

- Ternary experts give ~5x more experts per byte than INT8, so the capacity pool can be large.
- INT8 experts preserve numerical detail that ternary cannot represent at all: a ternary weight has
  three states, so an INT8 expert can express 255/3 = 85x more distinct weight values per element.
- Whether that expressive difference matters for *any* task the router can identify is unknown.

The design bets that a **small** reserve (2 of 10 experts, 28% of the theoretical expert bit budget)
is enough. The alternative bets are the baselines: all-ternary (maximum capacity, minimum fidelity)
and all-4-bit (balanced).

### 10.2 The router: FP16, and why not quantized

The router is `256 * 10 = 2,560` parameters. Quantizing it to INT8 would save **2.5 KB per layer**, or
10 KB total — 0.05% of the model. Meanwhile its output controls:

- which experts run (a discrete argmax — a small logit perturbation can flip the selection),
- the gate weights (a renormalized softmax — division by a small sum amplifies error),
- and therefore the gradient signal reaching every expert.

**There is no memory motive and an enormous sensitivity motive.** Keeping it FP16 is not a
compromise; it is the obviously correct allocation, and it is a clean illustration of the §5.3
principle.

### 10.3 Attention: INT8

Attention weights are `4 * d * d` per layer = 262,144 parameters, ~1 MB per layer in FP16. That is a
real memory motive. Sensitivity is moderate: the Q/K projections feed a softmax, which is
sensitive in principle, but the `1/sqrt(d_h)` scaling and the softmax's own normalization absorb a
good deal of perturbation.

The **scores and softmax stay in FP16/FP32**, which is where the real sensitivity lives. Quantizing
only the weights and activations, while keeping the nonlinear path in higher precision, is the same
principle applied at sub-layer granularity.

The ablation "attention precision: INT8 vs ternary" (manuscript §9) tests how far this can be pushed.
Ternary attention is a genuinely aggressive step and may well fail — which would itself be an
informative result about where the precision floor sits.

### 10.4 Embedding: INT8 per-row

The embedding is `V * d`, one of the two largest tensors in the model. It is also **gather-only**: no
arithmetic uses the embedding weights directly, they are merely read. Quantization error appears as a
perturbation of the input representation, which then passes through RMSNorm — which renormalizes it.
The norm partially absorbs the error. Low sensitivity, high memory motive.

Per-row scaling is required because vocabulary entries have genuinely different magnitude
distributions; a single global scale would waste resolution on the quiet rows.

### 10.5 LM head: FP16

The head produces logits over `V` classes. The predicted token is `argmax(logits)`. A quantization
error that changes the *ordering* of the top two logits changes the output. Unlike attention, there is
no softmax normalization to absorb it before the discrete decision — well, there is a softmax, but the
argmax is taken on the logits themselves during greedy decoding.

The head is also `V * d` = 4.1M parameters, so there *is* a memory motive (8.19 MB in FP16). The
design chooses fidelity over savings here. That is a defensible choice, but it is worth noting the
tension: **the largest single tensor in the model is left unquantized**, which weakens the overall
memory story. An INT8 head ablation is a natural addition to the ablation table and should be
considered, since it would save ~4 MB — more than the entire ternary pool.

### 10.6 Aggregation: FP16

Gate weights are two FP16 probabilities renormalized by their sum. The weighted sum of two `[N, 256]`
expert outputs is a small accumulation. FP16 is adequate; FP32 accumulation is reserved as a numerical
ablation. If the ablation shows a difference, that difference is a **finding about numerical stability,
not about precision allocation**, and must be reported as such.

---

## 11. Quantization error analysis

How much error each quantizer introduces, so the design choices can be reasoned about quantitatively.

### 11.1 Uniform quantizer error

For a symmetric uniform quantizer with `L` levels over range `[-R, R]`, the step size is
`Delta = 2R / (L - 1)`. Assuming the input is uniformly distributed within a step (a good
approximation when `Delta` is small relative to the signal's variation), the quantization error is
uniform on `[-Delta/2, Delta/2]`, so:

```
variance of error = Delta^2 / 12
RMS error         = Delta / sqrt(12)
```

### 11.2 INT8 per-output-channel

With `R = max|W_j|` and `L = 255`:

```
Delta     = 2R / 254 = R / 127
RMS error = R / (127 * sqrt(12)) = R / 439.9
```

Relative to the channel's max magnitude, that is **0.23% RMS error**. For a channel whose weights are
Gaussian with `max ≈ 3.5 sigma`, `R = 3.5 sigma`, so the RMS error is `3.5 sigma / 440 ≈ 0.008 sigma`
— about **0.8% of the weight standard deviation**. Very small.

### 11.3 Ternary abs-mean

This is not a uniform quantizer; it has three levels at `{-alpha, 0, +alpha}` with
`alpha = mean(|W|)`. The error is the difference between `W` and its nearest level.

For zero-mean Gaussian `W` with std `sigma`:

```
alpha = sigma * sqrt(2/pi) = 0.7979 sigma
threshold = 0.5 * alpha = 0.3989 sigma

E[q] decomposition:
   P(W >  threshold) = P(Z > 0.3989) = 0.3450   -> q = +1, W_hat = +alpha
   P(W < -threshold) = 0.3450                    -> q = -1, W_hat = -alpha
   P(|W| <= threshold) = 0.3100                 -> q =  0, W_hat =  0
```

Expected squared error, integrating over each region:

```
E[(W - W_hat)^2]
  = 0.3100 * E[W^2 | |W| < 0.399 sigma]                     (quantized to 0)
  + 0.6900 * E[(|W| - 0.798 sigma)^2 | |W| > 0.399 sigma]   (quantized to +-alpha)
```

Numerically, for `sigma = 1`:

```
region |W| < 0.399 :  E[W^2] in this region ≈ 0.0489,  weight 0.3100  -> 0.01516
region |W| > 0.399 :  E[(|W| - 0.798)^2]    ≈ 0.4036,  weight 0.6900  -> 0.27848
                                                                              -----
total variance of error                                                            0.2936
RMS error = sqrt(0.2936) = 0.542 sigma
```

**Ternary quantization introduces an RMS error of about 54% of the weight standard deviation.**

Compare INT8 at **0.8%**. The ratio is roughly **68x**.

### 11.4 What this means

| Quantizer | RMS error / weight std | Levels |
|---|---|---|
| FP16 | ~0.05% (relative to magnitude) | 65536+ |
| INT8 per-channel | ~0.8% | 255 |
| INT4 | ~5% | 15 |
| **Ternary abs-mean** | **~54%** | 3 |

Ternary is not a slightly-worse INT8. It is a **qualitatively different representation** whose
per-weight error is comparable to the weight magnitude itself. That ternary networks train at all is
a non-obvious empirical fact — established by the BitNet line of work at scale, and the reason
MoMQGE cites it.

Two implications for the experiment:

1. **Ternary experts must compensate collectively.** Individual weights are nearly meaningless; the
   function is carried by the sign pattern across many weights plus the per-tensor scale. This is why
   ternary models typically need more parameters or more training to reach a given quality.
2. **A single INT8 expert is worth many ternary experts in raw fidelity.** Whether 2 of them, out of
   10, is enough to matter for exact tasks is precisely H1 — and the error analysis above makes clear
   that the gap being bridged is large, not marginal. That makes H1 a *stronger* claim than it might
   first appear, and its falsification an equally informative result.

### 11.5 Error in activations

Per-token symmetric INT8 with `L = 256`:

```
Delta = 2 * max|x_n| / 255
RMS error = Delta / sqrt(12) = max|x_n| / (127.5 * 3.464) = max|x_n| / 441.7
```

Relative to the token's max activation, **0.23%** — the same figure as INT8 weights. But activations
are heavy-tailed (a few large values, many small ones), so relative to the *typical* activation the
error is larger. This is the outlier-sensitivity concern from §6.5, and it applies to both expert
groups identically — so it does not confound the comparison.

---

## 12. From fake quantization to real deployment

The gap between what the reference implementation measures and what a deployed model would do.

### 12.1 What must be built

| Component | Fake-quant reference | Real deployment |
|---|---|---|
| Weight storage | FP32 latent + on-the-fly quantization | Packed INT8 / INT2 tensors, scales alongside |
| Weight loading | Full FP32 tensor read | Packed read + unpack (or native narrow matmul) |
| Matmul | FP16 on FP units | INT8 tensor cores, or unpack-to-INT8, or custom ternary kernel |
| Accumulation | FP16/FP32 | **INT32 mandatory** for INT8 (see below) |
| Activation quantization | Per-token, computed in the forward pass | Per-token dynamic quantization — same, but it is now real overhead on the critical path |
| Memory saving | **None** | Real, if packed tensors are what is resident |
| Speed | **Slower than FP16** (extra quantize/dequantize work) | Possibly faster, hardware-dependent |

### 12.2 Why INT8 matmul needs INT32 accumulation

A dot product over `d = 256` INT8 pairs:

```
max magnitude = 256 * 127 * 127 = 4,129,024
INT32 max     = 2,147,483,647           -> fits, with ~500x headroom
FP16 max      = 65,504                  -> OVERFLOWS by 63x
```

So a real INT8 kernel MUST accumulate in INT32 and rescale afterward. The fake-quant path does not
encounter this because it dequantizes to FP16 *before* the matmul, so products are small. **This is a
concrete numerical difference between the fake-quant reference and a real kernel** — a real
deployment could overflow or saturate where the fake-quant path does not, and vice versa. It is one of
the specific gaps the manuscript's "fake-quantization gap" risk (§11) refers to.

For ternary, the situation is better: a dot product of `{-1,0,1}` values needs only enough range for
`±256`, which fits in INT16. This is part of why ternary kernels can be built with bit-packing and
population-count tricks rather than multipliers — the appeal of the BitNet approach.

### 12.3 Does ternary storage actually save memory at runtime?

Only if the packed tensors are **resident in packed form**. Three scenarios:

| Scenario | File size | Resident memory | Arithmetic speed |
|---|---|---|---|
| Packed INT2 resident, native ternary kernel | Small | **Small** | Potentially fast (popcount-based) |
| Packed INT2 resident, unpacked to INT8 on load | Small | Large | Normal INT8 speed |
| Fake quantization (reference) | n/a (FP32 latent) | **Larger than FP16** | Slower than FP16 |

The middle scenario is the trap: the *file* is small, the *memory* is not. The manuscript's RQ4 asks
exactly this:

> Do theoretical ternary storage savings translate into lower deployed memory and improved latency
> once packing, dispatch, and kernel overhead are included?

And the answer cannot be known without building the third column. **H3 states that fake-quantization
experiments will establish quality trends but will not, by themselves, demonstrate inference
speedups.** That is the correct expectation and should be stated in any report.

### 12.4 MoE-specific deployment complications

Mixed-precision MoE adds dispatch cost that a dense quantized model does not have:

- **Heterogeneous kernels.** INT8 experts and ternary experts need different kernels. A batch of
  tokens routed to a mix of both cannot use a single grouped GEMM; it needs two grouped GEMMs, or a
  unified kernel that handles both. This is precisely what MxMoE (manuscript reference [2]) addresses
  with mixed-precision GroupGEMM.
- **Small per-expert batches.** With `k = 2` and `E = 10`, each expert sees on average 20% of tokens.
  Small GEMMs are inefficient — launch overhead dominates. Eight ternary experts each with a tiny
  batch may be slower than two large ones.
- **Packing granularity.** A ternary expert's `W_gate` is `[256, 512]` = 131,072 symbols = 32,768 bytes
  packed. Small enough that per-tensor packing overhead (headers, alignment) is a measurable fraction.

These are implementation concerns, not design flaws, but they are why RQ4 is a separate research
question from RQ1.

---

## 13. Failure modes

| Failure | Symptom | Cause | Fix |
|---|---|---|---|
| All ternary weights zero at init | Ternary experts output zero; no learning | `alpha` far larger than the weight scale, so everything rounds to 0 | Check init std vs `mean\|W\|`; assert symbol distribution at step 0 |
| Ternary scale uses abs-max | ~100% zeros | Wrong scale formula | Must be `mean(\|W\|)`, not `max(\|W\|)` (§8.1) |
| Ternary invariant drifts | `W_hat/alpha` not exactly in `{-1,0,+1}` | FP rounding in the dequantize/requantize round trip | Assert A1 every step, as the spec requires |
| Zero gradient everywhere | Loss flat at `log(V)` | `round()` left in the autograd graph; no STE | Test T1/T2 (§7.5) |
| Quantizer bypassed | Suspiciously good "quantized" results | STE expression written so the FP path is used | Test T3 (§7.5) |
| NaN in FP16 | Loss becomes NaN | Overflow above 65504 in scores or the residual stream | Loss scaling; check for unnormalized accumulation; consider BF16 |
| Gradient underflow | Gradients exactly zero in FP16 | No loss scaling, or scale too small | Dynamic loss scaling (§4.2); log skipped steps |
| Loss scale applied to activations | Quantizer scales wrong by a factor of `S` | Hand-rolled scaling in the wrong place | Apply the scale only to the loss scalar (§4.3) |
| INT8 real-kernel overflow | Wrong outputs only in the deployed kernel | FP16 accumulation of INT8 products | INT32 accumulation (§12.2) |
| Outlier channel destroys resolution | One channel's INT8 values use only a few levels | Min-max scaling with an extreme outlier | Log per-channel scale spread; consider MSE-optimal clipping as an ablation (§6.5) |
| Weight decay shrinks embeddings | Rare-token rows decay to zero | Decay applied to a sparsely-updated table | Exclude embeddings from decay ([Document 03 §6.3](03-training-pipeline.md)) |
| Bit-accounting conflation | "1.58-bit model" claimed to use 5x less memory | Mixing conventions | §9.1; report all three numbers separately |
| Memory report omits the head | Expert pool looks like the whole model | Only expert bytes reported | Full breakdown table (§9.4) |

---

## 14. v2: The unified quantization engine (proposed)

**Status: PROPOSED.** Not implemented. §1–§13 describe the v1 quantizers, which remain the reference
implementation and the **Baseline**. Source: [`010-update_arch.md`](010-update_arch.md).

v2 needs one engine that can produce **four** weight representations from the same FP32 master
tensor, selected per expert by a learnable controller:

```
PRECISION_CHOICES = [ "ternary", "int2", "int4", "int8" ]
```

### 14.1 What the engine must match, and what it must not change

The proposal is explicit that its reference implementation is *not* a drop-in replacement:

> This is a Reference Implementation, not a direct substitute for your current Quantizers. The
> scaling details, tensor dimensions, and activation quantization must be matched against
> `layers.py` before merging.

Concretely, the engine MUST preserve every v1 property that is not deliberately being changed:

| v1 property | Must survive into v2? |
|---|---|
| Ternary: abs-**mean** scale, per tensor, `alpha = max(mean(\|W\|), eps)` | **Yes, unchanged** (§8.1) |
| Uniform weights: **per-output-channel** scales | **Yes** — the new `int2/int4/int8` paths inherit it |
| Activations: per-token symmetric INT8 `[-128, 127]`, recomputed every forward pass | **Yes, unchanged** (§8.3) |
| Same activation quantizer for every expert group | **Yes** — it MUST NOT vary with the learned weight precision |
| STE as `W + stop_gradient(Q(W) - W)` | **Yes, unchanged** (§7) |
| Scale floor `max(computed, eps)` | **Yes, unchanged** (invariant A4) |
| Rounding mode identical across variants | **Yes** |

The last row of §8.5's coverage checklist — "both expert groups use identical topology, `d_ff`,
activation quantizer, and bias settings" — generalizes in v2 to: **all four precision paths use
identical topology, `d_ff`, activation quantizer, and bias settings.** Only the weight
representation differs. If the activation quantizer were allowed to vary with the learned precision,
the experiment would no longer isolate the weight-precision effect.

### 14.2 Symmetric uniform quantization for 2 / 4 / 8-bit

The proposal's general form, with the corrected asymmetric range:

```
RANGE       q_min = -2^(b-1)                q_max = 2^(b-1) - 1

SCALE       s_j   = max( max_i |W[j,i]| , eps ) / q_max        (per output channel j)

QUANTIZE    q[j,i]     = clip( round( W[j,i] / s_j ), q_min, q_max )
DEQUANTIZE  W_hat[j,i] = q[j,i] * s_j
```

Resulting level sets:

| `b` | `q_min` | `q_max` | Levels | Count | Matches a v1 operator? |
|---|---|---|---|---|---|
| 2 | −2 | +1 | `{−2, −1, 0, +1}` | 4 | n/a — v1 has no 2-bit weight quantizer |
| 4 | −8 | +7 | `−8 … +7` | 16 | n/a — v1 INT4 is the variant-B baseline only |
| 8 | −128 | +127 | `−128 … +127` | 256 | **No.** v1 INT8 weights use `[-127, +127]` = **255** levels (§8.2) |

That last row is decision **D4** from [Document 01 §13.6](01-architecture-overview.md): v2's 8-bit
**MUST** reuse v1's `[-127, +127]` weight range, not `[-128, +127]`. If it does not, the
Baseline-vs-E1 comparison (router change only) is confounded by a simultaneous change to the INT8
weight operator, and the experiment cannot attribute the result to the router. The one extra
negative level is not worth the confound.

### 14.3 The 2-bit correction

The proposal flags this itself, and it is worth stating the arithmetic in full because the naive
formula silently produces a **ternary** quantizer.

The drafted formula uses only `q_max`:

```
q_max = 2^(b-1) - 1
```

At `b = 2`:

```
q_max = 2^(2-1) - 1 = 2^1 - 1 = 1
clip( round(W/s), -q_max, +q_max ) = clip( ..., -1, +1 )
-> reachable levels: { -1, 0, +1 }  =  3 levels, NOT 4
```

So the drafted formula, applied at 2 bits, yields **exactly a ternary symbol set** with an abs-max
scale. That is a real bug: the `int2` choice would collapse into `ternary` with a different scale
convention, and the precision learner would be choosing between three distinct options, not four.

The correction uses both bounds:

```
q_min = -2^(b-1) = -2        q_max = 2^(b-1) - 1 = +1
-> levels { -2, -1, 0, +1 } = 4 levels
```

**But the corrected range is not symmetric about zero**, and a symmetric scale `s` must therefore
sacrifice something. Three conventions are possible; exactly one is recommended:

| Convention | Scale | Consequence | Verdict |
|---|---|---|---|
| **A** | `s = max\|W\| / q_max = max\|W\| / 1` | `round(W/s) ∈ [-1, +1]` after clipping, so the `−2` level is **never produced**. 4 nominal levels, 3 reachable. | **Rejected** — reproduces the original bug |
| **B** | `s = max\|W\| / 2` | `W/s ∈ [-2, +2]`; the `+2` case is clipped to `+1`. All 4 levels reachable, but the **positive tail saturates** while the negative tail does not. | **Recommended** |
| **C** | Asymmetric zero point (`z = -1`) | All 4 levels used evenly in the representable range; but breaks invariant **A5** ("the channel uses the full range" symmetrically) and complicates per-channel scale arithmetic | **Ablation only** |

Convention B's asymmetry is real and MUST be disclosed: under B, a weight tensor is clipped at
`+max|W|/2` on the positive side and at `−max|W|` on the negative side. If the weight distribution is
symmetric, roughly the top ~25% of positive magnitudes saturate. This is a genuine accuracy cost of
2-bit symmetric quantization and is the reason the proposal's own level table lists `2-bit` as a
*4-level* target rather than claiming parity with ternary's error profile.

Two further consequences the proposal does not state:

1. **`int2` and `ternary` are not the same operator, even at the same nominal bit width.**
   Ternary uses an **abs-mean** scale with 3 symbols; `int2` uses an **abs-max-derived** scale with
   4 symbols. Neither dominates the other in error for a given tensor — the right choice depends on
   the weight distribution. A run in which the learner picks `int2` for every expert and a run in
   which it picks `ternary` for every expert are *not* interchangeable, and neither is a "2-bit
   model" in the same sense.
2. **The theoretical cost vector cannot distinguish them, and neither can the physical one.** See
   [§14.7](#147-bit-accounting-for-four-precision-choices).

### 14.4 Ternary is unchanged

`ternary` MUST be the v1 operator from §8.1, byte for byte: abs-mean scale, per tensor, threshold
`0.7 * alpha`, symbols exactly in `{−1, 0, +1}`, invariant A1 asserted after every update. The
proposal says so explicitly ("for Ternary we keep the existing Abs-Mean Scaling"). Any drift here
would break comparability with the v1 Baseline, whose ternary experts are 8 of 10.

### 14.5 LearnablePrecision: the soft mixture

The controller holds four learnable logits per expert and nothing else — no network:

```
alpha_e ∈ R^4      for each expert e
P(b|e) = softmax( alpha_e / tau )        over b in {ternary, int2, int4, int8}
```

During Stages 1–3 the effective weight is the **probability-weighted mixture of the four quantized
branches**:

```
W_eff,e = sum_b P(b|e) * Q_b(W_e)
```

Properties that MUST be understood before implementing:

- **All four branches are computed.** The mixture is a convex combination of four separately
  quantized tensors, so quantization work per expert is ~4x during Stages 1–3. This dominates Stage-3
  cost and MUST appear in the training-time budget.
- **A mixture of quantized weights is not a quantized weight.** `W_eff,e` is a dense FP tensor whose
  values are *not* in any level set. It cannot be packed, and no kernel can execute it. The proposal
  says this directly: mixing quantized weights "is not an actual execution of 2-bit or 4-bit."
- **Gradient reaches `alpha_e` only through `P(b|e)`.** `∂L/∂alpha_e` is proportional to the
  difference between the branch losses, scaled by `1/tau`. With `tau = 2.0` the controller's
  gradients are halved relative to `tau = 1.0` at the same logits.
- **The controller has no gradient path to the expert's master weights except through the mixture
  weights.** It cannot, for example, push a weight toward a value that quantizes well.

### 14.6 Hard precision selection (Stage 4)

At Stage 4 the mixture is removed and each expert is pinned to a single representation:

```
b*(e)  = argmax_b P(b|e)
W_eff,e = Q_{b*(e)}(W_e)
```

Three requirements:

1. `argmax` ties MUST be broken deterministically and identically across runs (record the tie-break
   rule in the run config).
2. The model MUST be **re-evaluated** after hard selection with the actual quantization path. The
   proposal is unambiguous: "we do not consider the experiment successful until we re-evaluate the
   model after Hard Selection using actual quantization."
3. The **soft-to-hard gap** MUST be measured, not assumed. Define:

```
gap      = L_val(hard)  - L_val(soft)
recovery = L_val(hard)  - L_val(hard + fine-tune)
```

   A large `gap` with a small `recovery` means the soft phase was measuring something the deployed
   model does not have. This is risk 4 of the proposal's five, and it is the one most likely to
   invalidate a positive result. See [Document 08 §16.8](08-evaluation.md).

### 14.7 Bit accounting for four precision choices

§9's three conventions are unchanged. v2 extends them by defining **two** cost vectors, one per
convention, because the two conventions genuinely disagree about `ternary`:

```
PRECISION_COSTS_THEORETICAL = [ 1.585,  2,  4,  8 ]     # log2(3), 2, 4, 8
PRECISION_COSTS_PHYSICAL    = [ 2,      2,  4,  8 ]     # INT2 container, 2, 4, 8
                                ternary int2 int4 int8
```

Per-layer pool budgets at `E = 10` (bit-units per weight element position, same normalization as
§9.3):

| Allocation | Theoretical | Physical |
|---|---|---|
| all `ternary` | `10 * 1.585 = 15.85` | `10 * 2 = 20` |
| all `int2` | `10 * 2 = 20.00` | `10 * 2 = 20` |
| all `int4` | `10 * 4 = 40.00` | `10 * 4 = 40` |
| all `int8` | `10 * 8 = 80.00` | `10 * 8 = 80` |
| 8 `ternary` + 2 `int8` | `12.68 + 16 = 28.68` | `16 + 16 = 32` |
| 8 `int2` + 2 `int8` | `16.00 + 16 = 32.00` | `16 + 16 = 32` |

The fifth row is **exactly the v1 Baseline** (`28.68` / `32`), which is the useful anchor: it means
v2 can be initialized to reproduce v1's budget and then deviate from it under the budget loss.

The sixth row is the trap. `8 int2 + 2 int8` is **physically identical** to v1 (`32` units) but
**theoretically 11.6% larger**:

```
(32.00 - 28.68) / 28.68 = 3.32 / 28.68 = 11.58%
```

So a report that states only the physical budget cannot distinguish "the learner found a
budget-neutral allocation" from "the learner spent 11.6% more theoretical budget." Per §9.1 and
[README §7](README.md), **both conventions MUST be reported for every v2 memory number**, exactly as
for v1. The v1 convention — physical INT2 primary, theoretical secondary — is unchanged; v2 simply
has four rows instead of two.

**The storage-identity problem (decision D2).** Under the physical convention, `ternary` and `int2`
cost the same 2 bits. Under the theoretical convention they differ by `2 - 1.585 = 0.415` bits per
weight. Therefore:

- A v2 run whose learned allocation is "all ternary" and one whose allocation is "all int2" produce
  **identical serialized bytes** and **different theoretical budgets**.
- A reader cannot tell from a physical-only report which one was learned.
- The precision distribution MUST therefore be reported **by name**, per expert, in addition to the
  byte totals. See [Document 08 §16.2](08-evaluation.md).

### 14.8 Per-expert scale overhead

Each expert has `393,216` weights (§10.1 of [Document 01](01-architecture-overview.md)). Scale
metadata differs sharply across the four choices:

| Choice | Packed values | Scales | Scale bytes (FP32) | Overhead vs values |
|---|---|---|---|---|
| `ternary` | `393,216 * 2 / 8 = 98,304 B` | 3 (per tensor) | `12 B` | `0.012%` |
| `int2` | `393,216 * 2 / 8 = 98,304 B` | 1,280 (per output channel) | `5,120 B` | `5.21%` |
| `int4` | `393,216 * 4 / 8 = 196,608 B` | 1,280 | `5,120 B` | `2.60%` |
| `int8` | `393,216 * 8 / 8 = 393,216 B` | 1,280 | `5,120 B` | `1.30%` |

The `int2` row is the important one: **at 2 bits, per-channel scale metadata is 5.2% of the payload**,
versus 0.012% for ternary. A v2 model with many `int2` experts therefore carries proportionally more
metadata than a v1 model, and the metadata MUST be counted in the serialized-byte report
(§9.4's rule, unchanged). Per-tensor scaling would cut this to `12 B` but would degrade accuracy;
that is a legitimate ablation, not a silent default.

### 14.9 New invariants to assert (v2)

Extends §8.5's A1–A6. B1–B7 apply to the proposed engine only:

```
B1  for every expert e and every choice b: unique( round(W_hat / s) ) subset of [q_min(b), q_max(b)]
B2  ternary path: A1 still holds exactly (no regression from the v1 operator)
B3  the 2-bit path produces at least one -2 and at least one +1 on a non-degenerate tensor
    -> test: a tensor with max|W| > 0 must exercise all 4 levels under convention B
B4  every scale is finite and > 0 (A4 extended to all four paths)
B5  P(b|e) sums to 1 over b for every e, and all entries are in (0, 1) at finite tau
B6  alpha_e is exactly [E, 4]; no other learnable parameter exists in the controller
B7  at Stage 4, W_eff,e equals Q_{b*(e)}(W_e) exactly, with no residual mixture term
```

B3 is the direct regression test for the [§14.3](#143-the-2-bit-correction) bug: if the 2-bit path
never emits `-2`, convention A has been implemented by accident and `int2` is silently ternary.

### 14.10 Accumulation range for the new widths

§12.2 establishes that INT8 matmul needs INT32 accumulation. The new widths need the same check.
Worst case over `d = 256` terms, with weights at their largest reachable magnitude and activations
in `[-128, 127]`:

```
int2 : 256 * 2   * 128 =      65,536    FP16 max = 65,504  -> OVERFLOWS by 32
int4 : 256 * 8   * 128 =     262,144                        -> OVERFLOWS by 4.0x
int8 : 256 * 127 * 128 =   4,161,536                        -> OVERFLOWS by 63.5x
```

The `int2` line deserves attention precisely because it is marginal: `65,536` exceeds FP16's
`65,504` by **32**, which is `0.05%`. An FP16-accumulating 2-bit kernel will therefore overflow only
on inputs that saturate both the weight and the activation range simultaneously — an intermittent,
magnitude-dependent wrong answer rather than an obvious failure. It will pass casual testing and fail
in production. **All four widths MUST accumulate in INT32**, and the `int2` case MUST have a
dedicated saturation test, not just a "typical input" test.

(§12.2's `4,129,024` uses `127` for both operands; the true worst case with the v1 activation range
`[-128, 127]` is `4,161,536`. Both overflow FP16 by roughly 63x, so the conclusion is unchanged.)

---

## 15. Checklist

Items marked **[v2]** apply to the proposed MoMQGE-LP engine only. The v1 Baseline MUST satisfy the
unmarked items and MUST NOT be modified to satisfy the **[v2]** ones.

**Formats and mixed precision**

- [ ] FP16 autocast for router, aggregation, LM head, attention scores, softmax, residual stream.
- [ ] FP32 for all norm reductions and the cross-entropy reduction over `V`.
- [ ] FP32 latent master weights and FP32 AdamW states.
- [ ] Dynamic loss scaling implemented (required because the spec chooses FP16, not BF16).
- [ ] Skipped-step count logged; loss-scale value logged.
- [ ] Loss scale applied **only** to the loss scalar, never to activations feeding quantizers.
- [ ] Verified that quantizer scale statistics are invariant to the loss scale.

**Quantizers**

- [ ] Ternary: `alpha = max(mean(|W|), eps)` — **abs-mean, per tensor**. Not abs-max.
- [ ] Ternary: `q = clip(round(W/alpha), -1, +1)`; values exactly in `{-1, 0, +1}`.
- [ ] Ternary invariant A1 asserted **after every quantizer update**, as the spec requires.
- [ ] Ternary symbol distribution checked at step 0 (~69% non-zero for Gaussian init).
- [ ] INT8 weights: symmetric, **per-output-channel**, range `[-127, 127]`.
- [ ] INT8 activations: symmetric, **per-token**, range `[-128, 127]`, recomputed every forward pass.
- [ ] The **same** activation quantizer used for INT8 and ternary expert layers.
- [ ] Embedding: per-row INT8, quantized **at lookup** (gather before quantize).
- [ ] Every scale floored: `max(computed, eps)`; no zero or non-finite scales.
- [ ] Rounding mode recorded and identical across variants.

**STE**

- [ ] Implemented as `W + stop_gradient(Q(W) - W)`.
- [ ] Test T1: every latent weight receives a non-zero gradient.
- [ ] Test T2: gradient w.r.t. latent equals gradient w.r.t. dequantized within the clip region.
- [ ] Test T3: fake-quant layer output equals an offline quantize-dequantize reference.
- [ ] Latent weight norms logged to detect unbounded drift.

**Coverage**

- [ ] Router, aggregation, and LM head are **not** quantized.
- [ ] Attention scores and softmax are **not** quantized.
- [ ] Q/K/V/O weights and their input activations **are** INT8 fake-quantized.
- [ ] Both expert groups use identical topology, `d_ff`, activation quantizer, and bias settings.

**Accounting**

- [ ] Theoretical bit budget computed and reported (28.68 units).
- [ ] Physical packed budget computed and reported (32 units at INT2).
- [ ] The accounting convention stated next to **every** memory number.
- [ ] Full serialized-byte breakdown including embedding, head, attention, scales, padding, metadata.
- [ ] Baseline expert counts chosen under a single stated convention; residual budget differences
      reported rather than described as identical.
- [ ] Peak runtime resident bytes reported separately from serialized bytes.
- [ ] It is stated plainly that fake quantization yields **no** memory or speed benefit.

**v2 engine [v2]**

- [ ] **[v2]** All four precision paths share identical topology, `d_ff`, bias settings, and the
      **same** per-token INT8 activation quantizer.
- [ ] **[v2]** `ternary` path is byte-identical to the v1 §8.1 operator; A1 still asserted every step.
- [ ] **[v2]** Uniform paths use **per-output-channel** scales, matching v1 §8.2.
- [ ] **[v2]** The 8-bit weight range is `[-127, +127]` (255 levels), **not** `[-128, +127]`
      (decision D4). Asserted, not assumed.
- [ ] **[v2]** The 2-bit scale convention (A / B / C from §14.3) is chosen, recorded in the run
      config, and identical across every run in the matrix.
- [ ] **[v2]** Invariant **B3** passes: the 2-bit path emits all four levels `{−2, −1, 0, +1}` on a
      non-degenerate tensor. A 2-bit path that never emits `−2` is silently ternary.
- [ ] **[v2]** Invariants B1–B7 asserted in the training loop, not once at construction.
- [ ] **[v2]** Stage-4 `argmax` tie-break rule recorded and deterministic.
- [ ] **[v2]** All four widths accumulate in **INT32**; the `int2` saturation case
      (`256 * 2 * 128 = 65,536 > 65,504`) has a dedicated test.
- [ ] **[v2]** Per-expert scale metadata counted in the serialized-byte report, including the 5.21%
      `int2` overhead.
- [ ] **[v2]** Both cost vectors reported for every memory number:
      theoretical `[1.585, 2, 4, 8]` and physical `[2, 2, 4, 8]`.
- [ ] **[v2]** The learned precision allocation is reported **by name per expert**, because
      `ternary` and `int2` are physically indistinguishable in bytes.
- [ ] **[v2]** The soft-mixture 4x quantization cost is included in the training-time budget.
- [ ] **[v2]** It is stated plainly that the soft mixture is **not** an executable quantized
      representation and yields no memory or speed benefit, exactly as for v1 fake quantization.
- [ ] **[v2]** Soft-to-hard `gap` and `recovery` measured and reported, not assumed small.
