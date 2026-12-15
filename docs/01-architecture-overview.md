# 01 — Architecture Overview

How a decoder-only Transformer language model is built, component by component, ending with the exact
block structure that **MoMQGE** — *Mixture of Mixed-Quantized Gated Experts* — specifies.

**Prerequisites:** none. This is the entry point.
**Related:** [02 Tokenization & Embeddings](02-tokenization-and-embeddings.md) for what feeds the
block; [05 Mixture of Experts](05-mixture-of-experts.md) for the feed-forward half;
[04 Mixed Precision & Quantization](04-mixed-precision-and-quantization.md) for the dtype contract.

---

## Table of contents

1. [What a language model actually computes](#1-what-a-language-model-actually-computes)
2. [The residual stream: one mental model for the whole network](#2-the-residual-stream-one-mental-model-for-the-whole-network)
3. [Normalization: LayerNorm, RMSNorm, and pre- vs post-norm](#3-normalization-layernorm-rmsnorm-and-pre--vs-post-norm)
4. [Self-attention from first principles](#4-self-attention-from-first-principles)
5. [Multi-head attention](#5-multi-head-attention)
6. [Causal masking](#6-causal-masking)
7. [Positional encoding](#7-positional-encoding)
8. [Feed-forward networks and SwiGLU](#8-feed-forward-networks-and-swiglu)
9. [The complete MoMQGE block](#9-the-complete-momqge-block)
10. [Parameter counting for the starter configuration](#10-parameter-counting-for-the-starter-configuration)
11. [Numerical stability notes](#11-numerical-stability-notes)
12. [Failure modes and design tensions](#12-failure-modes-and-design-tensions)
13. [v2: MoMQGE-LP learnable-precision heterogeneous MoE (proposed)](#13-v2-momqge-lp-learnable-precision-heterogeneous-moe-proposed)
14. [Checklist](#14-checklist)

---

## 1. What a language model actually computes

### 1.1 Beginner framing

A decoder-only language model is a **next-token probability machine**. You give it a sequence of
token identifiers; it gives you, for every position in that sequence, a probability distribution over
the whole vocabulary for what should come next.

```
input:   [ "the", "cat", "sat" ]
output:  P(next | "the")            -> distribution over V words
         P(next | "the cat")        -> distribution over V words
         P(next | "the cat sat")    -> distribution over V words
```

Two properties define the design:

- **Autoregressive.** The model never looks forward. Position `t` may only attend to positions
  `≤ t`. This is what makes generation possible: append the predicted token, re-run, repeat.
- **Parallel over positions during training.** Because every position predicts its own successor
  simultaneously, one forward pass over a length-`T` sequence yields `T` independent training
  signals. Training does not loop over tokens; only generation does.

### 1.2 The pipeline in one diagram

```
   raw text
      |  tokenizer            (Document 02)
      v
   token ids  [B, T]          integers in [0, V)
      |  embedding lookup
      v
   hidden states [B, T, d]    d = d_model = 256
      |
      |  +-------------------+
      |  | Transformer block |  x L (L = 4)
      |  +-------------------+
      |
      v
   hidden states [B, T, d]
      |  final norm
      |  LM head  (linear d -> V)
      v
   logits [B, T, V]
      |  softmax + cross-entropy        (Document 03)
      v
   loss (scalar)      or      next-token distribution (inference)
```

Every arrow above is a tensor reshape or a matrix multiply. There is no recurrence and no
convolution in the mainstream decoder-only design; the entire temporal mixing happens inside
attention.

### 1.3 What MoMQGE changes and what it does not

MoMQGE is **not** a new backbone. It keeps the standard decoder-only Transformer and modifies two
things:

| Aspect | Standard dense Transformer | MoMQGE |
|---|---|---|
| Feed-forward sublayer | One FFN, all tokens use it | 10 experts (2 INT8 + 8 ternary); a router picks 2 per token |
| Weight precision | Uniform (FP16/BF16/FP32) | Per-component: INT8 embedding+attention, FP16 router/aggregation/head, mixed INT8+ternary experts |

Everything else in this document — attention, norms, residuals, positional encoding — is standard
and is described so that the *differences* can be understood precisely.

> **v2 note (proposed).** The table above describes the v1 baseline, which is what the reference
> implementation currently does. **MoMQGE-LP (v2)** replaces the fixed `2 INT8 + 8 ternary` split with
> a *learned* per-expert precision in `{ternary, int2, int4, int8}`, and replaces the single linear
> router with an MLP classifier. See
> [§13](#13-v2-momqge-lp-learnable-precision-heterogeneous-moe-proposed) below. The v1 description is
> retained in full because it is the **Baseline** against which v2 is measured.

---

## 2. The residual stream: one mental model for the whole network

### 2.1 The idea

Treat the hidden state at position `t` as a **shared read/write memory bus** of width `d`. Every
sublayer *reads* from the bus, computes something, and *writes its result back by addition*.

```
bus  ────────────────┬──────────────────┬──────────────────┬─────►
                     │                  │                  │
              +──────┴──────┐    +──────┴──────┐    +──────┴──────┐
              │  attention  │    │     MoE     │    │  next block │
              └──────┬──────┘    └──────┬──────┘    └──────┬──────┘
                     │  add             │  add             │  add
                     ▼                  ▼                  ▼
```

Formally, for hidden state `x`:

```
attention sublayer:   h1 = x + Attn(Norm(x))
MoE sublayer:         h2 = h1 + MoE(Norm(h1))
```

This is exactly the ordering the manuscript specifies in §4.1.

### 2.2 Why residuals matter

Three reasons, all of them practical:

1. **Gradient highway.** During backpropagation, the additive branch contributes a term with
   gradient exactly `1`. Even if the sublayer's own Jacobian is small or noisy, gradient signal
   flows back through the identity path. This is what makes 4-layer, 40-layer, and 400-layer stacks
   trainable with the same recipe.
2. **Iterative refinement semantics.** Each layer contributes a *correction* to a running
   representation rather than replacing it. Layers can specialize (early layers ≈ local syntax,
   later layers ≈ longer-range composition) without destroying earlier work.
3. **Safe no-ops.** If a sublayer's output is near zero — which happens at initialization for
   well-scaled models — the block is approximately the identity. Training starts from a stable
   point.

### 2.3 Precision of the residual stream in MoMQGE

The manuscript fixes the **aggregation** precision at FP16: gate weights are renormalized in FP16
and the weighted expert sum is accumulated in "the residual-stream dtype."

Consequences worth stating explicitly:

- The residual stream is FP16. Its dynamic range is ±65504 with ~10 bits of mantissa (see
  [Document 04 §2](04-mixed-precision-and-quantization.md)).
- Adding many small corrections to a large accumulator loses precision. With only `L = 4` layers
  this is a minor risk; at 32+ layers it is a real one, and BF16 (wider exponent, narrower mantissa)
  is often preferred for the residual stream.
- The manuscript reserves **FP32 accumulation as a numerical ablation**, explicitly *not* the
  baseline contract. If results move between FP16 and FP32 accumulation, that is a numerical
  finding to report, not a bug to hide.

---

## 3. Normalization: LayerNorm, RMSNorm, and pre- vs post-norm

### 3.1 Why normalize at all

Deep networks trained by gradient descent suffer when the scale of activations drifts. A
normalization layer re-centers and/or re-scales a hidden vector so that the following linear layer
always sees inputs in a predictable range. This keeps effective learning rates stable across depth
and across training steps.

### 3.2 LayerNorm

For a vector `x ∈ R^d` (normalization is applied **per token**, over the feature dimension):

```
mu    = (1/d) * sum_i x_i
var   = (1/d) * sum_i (x_i - mu)^2
y_i   = gamma_i * (x_i - mu) / sqrt(var + eps) + beta_i
```

- `gamma, beta ∈ R^d` are learned per-feature scale and shift.
- `eps` (typically `1e-5`) prevents division by zero.
- **No statistics are shared across tokens or across the batch.** LayerNorm is elementwise along
  `d` only, which is why it behaves identically in training and inference — unlike BatchNorm.

### 3.3 RMSNorm

RMSNorm drops the mean-subtraction and the bias:

```
rms   = sqrt( (1/d) * sum_i x_i^2 + eps )
y_i   = gamma_i * x_i / rms
```

It is cheaper (one reduction instead of two, no `beta`) and empirically works as well or better for
Transformer LMs. **MoMQGE uses RMSNorm**, per manuscript §4.1 and §5.2.

An important interaction with quantization: RMSNorm produces outputs whose per-token RMS is
approximately 1 (scaled by `gamma`). That makes the *per-token max absolute value* — the quantity
INT8 activation quantization depends on — well-behaved and comparable across tokens and across
training steps. This is precisely why the spec places RMSNorm **before** quantized projections: it
stabilizes the activation ranges that the quantizer scales are computed from.

### 3.4 Pre-norm vs post-norm

```
post-norm (original Transformer):        pre-norm (modern LLM default):
   x -> Sublayer -> Add -> Norm             x -> Norm -> Sublayer -> Add
```

| Property | Post-norm | Pre-norm |
|---|---|---|
| Trainability at depth | Needs careful warmup / LR tuning; can diverge | Robust; usually trains with a generic recipe |
| Output scale | Normalized at every block exit | Residual stream grows with depth; only a final norm cleans it |
| Expressiveness | Slightly higher in some regimes at equal depth | Slightly lower; deeper stacks compensate |
| MoMQGE choice | — | **Yes** — §4.1 writes `h1 = h + Attention(RMSNorm(h))` |

Because pre-norm lets the residual stream grow in magnitude with depth, a **final RMSNorm before the
LM head is mandatory**. MoMQGE specifies exactly that ("Final RMSNorm followed by an untied FP16 LM
head"). Omitting it would feed unnormalized, growing-magnitude vectors into the output projection
and distort the logit scale.

### 3.5 Norm precision

Norms involve a mean of squares followed by a reciprocal square root. In FP16 this can overflow for
large `d` or large activations, and the `rsqrt` loses precision. Standard practice — and what the
spec's "RMSNorm before quantized projections" implies — is to **compute the reduction in FP32 and
cast the result back** to the working dtype. This is a cheap, high-value stability measure.

---

## 4. Self-attention from first principles

### 4.1 The intuition

Attention answers: *"for this token, which other tokens should I look at, and how much?"*

It does this with three roles per token:

- **Query (Q)** — what I am looking for.
- **Key (K)** — what I advertise myself as.
- **Value (V)** — what I actually contribute if selected.

Compatibility between a query and a key becomes a weight; values are combined with those weights.

### 4.2 The math

Let `X ∈ R^{T x d}` be the (normalized) hidden states for one sequence. Three learned projections
produce queries, keys, and values:

```
Q = X W_Q      W_Q ∈ R^{d x d_q}
K = X W_K      W_K ∈ R^{d x d_k}
V = X W_V      W_V ∈ R^{d x d_v}
```

Scaled dot-product attention:

```
S      = Q K^T / sqrt(d_h)              # [T, T] raw compatibility scores
S_mask = S + M                          # M = causal mask, -inf above the diagonal
A      = softmax(S_mask, dim=-1)        # [T, T] rows sum to 1
O      = A V                            # [T, d_v]
```

Then a final output projection:

```
Y = O W_O                               # W_O ∈ R^{d_v x d}
```

**Why the `1/sqrt(d_h)` factor?** If `Q` and `K` entries are approximately independent with unit
variance, then each dot product `q·k` over `d_h` dimensions has variance `d_h`. Its standard
deviation grows as `sqrt(d_h)`. Large-magnitude inputs to softmax saturate it: one entry approaches
probability 1 and the rest approach 0, so gradients vanish. Dividing by `sqrt(d_h)` restores unit
variance and keeps softmax in its informative regime. With `d_h = 64` the divisor is `8`.

### 4.3 Cost profile

| Quantity | Value | Notes |
|---|---|---|
| Compute | `O(T^2 * d)` | Quadratic in sequence length |
| Weight memory | `4 * d * d` params for Q,K,V,O | Independent of `T` |
| Activation memory (no flash) | `O(T^2)` for the score matrix | The dominant cost at long context |
| Activation memory (flash-style) | `O(T)` | Scores never materialized; recomputed in backward |

At MoMQGE's starter `T = 256` the `T^2` term is trivial (65,536 scores per head). It becomes the
bottleneck only when context length grows; see
[Document 07 §7](07-scaling-and-parallelism.md) for context parallelism.

### 4.4 MoMQGE's attention precision contract

The manuscript is unusually specific here, and the specifics matter:

| Element | Precision | Rationale |
|---|---|---|
| `W_Q, W_K, W_V, W_O` | INT8 fake-quant, symmetric per-output-channel | These are large `[d, d]` matrices; they carry the bulk of attention memory |
| Activations into projections | INT8 fake-quant, symmetric per-token | Stabilized by the preceding RMSNorm |
| `Q K^T` scores | **FP16/FP32** | Products of quantized values accumulate; small score errors flip argmax and change which tokens are attended |
| `softmax` | **FP16/FP32** | Exponentials and normalization need range and precision; FP16 `exp` of a large negative score is fine, but the sum of many small terms is not |
| Attention output before `W_O` | FP16 | Residual-stream dtype |

This is the pattern that recurs throughout MoMQGE: **quantize the big weight matrices, keep the
nonlinear and reduction operations in higher precision.** The same reasoning forbids quantizing the
router softmax and the gate renormalization.

Note that quantizing Q and K *does* perturb scores. Per-token symmetric INT8 gives roughly 7 bits
of effective resolution on each of `Q` and `K`, so a dot product over 64 terms has a relative error
on the order of `2^-7 / sqrt(64)` — small, but not zero. Whether it is small *enough* is an empirical
question, and the manuscript's ablation plan tests exactly this ("Attention precision: INT8 vs
ternary").

---

## 5. Multi-head attention

### 5.1 Why multiple heads

A single attention distribution per token can express only one "look-at" pattern. Language needs
several simultaneously: a syntactic head looking at the governing verb, a positional head looking at
the previous token, a coreference head looking at an earlier mention. Multi-head attention runs `h`
independent attention computations in parallel, each on a `d_h`-dimensional slice, then concatenates.

### 5.2 Shapes and mechanics

For `d = 256`, `h = 4`, so `d_h = d/h = 64`:

```
X                [B, T, 256]
   |
   +-- W_Q ->    [B, T, 256]  --reshape-->  [B, T, 4, 64]  --transpose-->  [B, 4, T, 64]
   +-- W_K ->    [B, T, 256]  --reshape-->  [B, T, 4, 64]  --transpose-->  [B, 4, T, 64]
   +-- W_V ->    [B, T, 256]  --reshape-->  [B, T, 4, 64]  --transpose-->  [B, 4, T, 64]
                                                                      |
                                              per-head attention:     v
                                    S = Q K^T / 8            [B, 4, T, T]
                                    A = softmax(S + mask)    [B, 4, T, T]
                                    O = A V                  [B, 4, T, 64]
                                                                      |
   transpose back + concat heads:                                     v
                                    O_cat                  [B, T, 256]
                                                                      |
                                            W_O:                      v
                                    Y                      [B, T, 256]
```

Key points:

- The "reshape + transpose" is free (a view / stride change) in most frameworks; only the four
  projections and the two batched matmuls cost anything.
- Total parameter count is **the same as a single-head attention of width `d`**: `4 * d * d`. The
  multi-head structure is a *repartitioning* of the same budget into `h` narrower subspaces, not an
  addition to it.
- Heads are independent: no information flows between heads except through the concatenation and
  `W_O`. This is what makes head-dimension tensor parallelism possible
  ([Document 07 §4](07-scaling-and-parallelism.md)).

### 5.3 Common variants worth knowing

| Variant | Change | Effect |
|---|---|---|
| **Grouped-Query Attention (GQA)** | Fewer K/V heads than Q heads; groups of Q heads share a K/V head | Cuts KV-cache memory by the sharing factor — the single biggest win for inference |
| **Multi-Query Attention (MQA)** | Extreme GQA: one K/V head shared by all Q heads | Maximum KV-cache saving, some quality cost |
| **Sliding-window / local attention** | Each token attends only to the last `w` tokens | Linear instead of quadratic cost; needs interleaved global layers |
| **Flash attention** | Not an architecture change — an IO-aware kernel that tiles the computation so the `[T,T]` score matrix never touches HBM | Same math, large memory and speed win |

MoMQGE's starter configuration specifies plain multi-head attention with `h = 4`. **GQA is a natural
later optimization** because MoMQGE's whole premise is memory reduction: with `h = 4`, moving to 2
KV heads halves attention KV-cache memory at no parameter cost. It is *not* in the baseline and
should be treated as an ablation, because changing it changes the memory comparison against
baselines A and B.

---

## 6. Causal masking

### 6.1 What it enforces

Position `t` must not see position `t' > t`. If it could, the model would trivially solve next-token
prediction by copying, and would learn nothing.

### 6.2 Implementation

Build a mask `M ∈ R^{T x T}`:

```
M[i, j] = 0        if j <= i        (allowed)
M[i, j] = -inf     if j >  i        (forbidden)
```

Add it to the scores *before* softmax:

```
      j=0   j=1   j=2   j=3                S + M:
i=0 [  0  -inf  -inf  -inf ]        row 0 sees only token 0
i=1 [  0     0  -inf  -inf ]        row 1 sees tokens 0-1
i=2 [  0     0     0  -inf ]        row 2 sees tokens 0-2
i=3 [  0     0     0     0 ]        row 3 sees all
```

`-inf` becomes `exp(-inf) = 0`, so forbidden positions receive exactly zero attention weight, and
each row still sums to 1.

### 6.3 Numerical care

- Use the dtype's most-negative finite value or true `-inf` depending on framework behaviour. With
  FP16, a literal `-inf` propagates correctly through `exp`, but if an *entire row* were masked the
  softmax would produce `0/0 = NaN`. In causal LM the diagonal is always unmasked, so this cannot
  happen — but padding masks combined with causal masks can create fully-masked rows if implemented
  carelessly. **Never fully mask a row.**
- Apply the mask **after** the `1/sqrt(d_h)` scaling, not before, so the scale of allowed entries is
  not perturbed.
- With flash-attention-style kernels the mask is usually expressed as a flag (`causal=True`) rather
  than a materialized `T x T` tensor, saving both memory and bandwidth.

### 6.4 Padding vs causal masking

Two distinct concerns that are easy to conflate:

| Mask type | Purpose | Shape |
|---|---|---|
| Causal | Prevent looking forward | `[T, T]`, shared across batch |
| Padding | Prevent attending to filler tokens in shorter sequences | `[B, 1, 1, T]`, broadcast |

If sequences are packed to a fixed length with no padding (the recommended approach for LM
pretraining — see [Document 03 §3](03-training-pipeline.md)), only the causal mask exists.

---

## 7. Positional encoding

### 7.1 Why it is needed

Attention is **permutation-equivariant**. Given a set of tokens with no position information,
shuffling them shuffles the output identically. "dog bites man" and "man bites dog" would be
indistinguishable. Something must inject order.

### 7.2 Learned absolute positions

Add a learned embedding table `P ∈ R^{T_max x d}` indexed by absolute position:

```
x_t = Embed[token_t] + P[t]
```

- **Pros:** trivially simple, expressive, the model can learn any positional pattern.
- **Cons:** hard ceiling at `T_max` (cannot extrapolate to longer sequences), adds `T_max * d`
  parameters, and the additive injection competes with token content in the same subspace.

At `T_max = 256` and `d = 256` this costs 65,536 parameters — negligible. It is a legitimate
choice for the starter prototype.

### 7.3 Sinusoidal (original Transformer)

Fixed functions of position at geometrically spaced frequencies:

```
PE[t, 2i]   = sin( t / 10000^(2i/d) )
PE[t, 2i+1] = cos( t / 10000^(2i/d) )
```

No parameters, and relative offsets are linear functions of the encoding, which gives some
extrapolation ability. Largely superseded by RoPE in modern LLMs.

### 7.4 Rotary Position Embedding (RoPE)

The dominant modern choice. Instead of *adding* position information, RoPE **rotates** the query and
key vectors in 2D subspaces by an angle proportional to position.

For each pair of dimensions `(2i, 2i+1)` in a head, with frequency `theta_i = base^(-2i/d_h)`:

```
[ q'_{2i}   ]   [ cos(t*theta_i)  -sin(t*theta_i) ] [ q_{2i}   ]
[ q'_{2i+1} ] = [ sin(t*theta_i)   cos(t*theta_i) ] [ q_{2i+1} ]
```

and identically for `k`. Applied **only to Q and K**, never to V.

The magic property: for the rotated vectors,

```
q'_t · k'_s  =  f(q, k, t - s)
```

The dot product depends only on the **relative** distance `t - s`, while the implementation uses only
absolute positions. Consequences:

- Relative-position awareness with no extra parameters and no extra attention cost.
- Better length generalization than learned absolute embeddings, especially with base tuning or
  interpolation schemes (NTK-aware scaling, YaRN) for extending context beyond training length.
- Compatible with KV caching: cached `K` vectors are already rotated, so decode-time queries just
  need rotation by the current position.

### 7.5 MoMQGE status — an open decision

**The manuscript does not specify a positional encoding.** This is one of the open decisions listed
in [README §6](README.md#6-open-decisions-that-must-be-fixed-before-the-first-controlled-run).

Considerations for choosing:

| Criterion | Favors RoPE | Favors learned absolute |
|---|---|---|
| Pretrained-teacher up-cycling later | RoPE (most modern checkpoints use it) | Only if the teacher uses it |
| Quantization interaction | Rotation happens *after* the INT8 Q/K projections, in FP16 — no new quantized tensors | Adds a parameter table that would need its own precision decision |
| Simplicity of a first prototype | Slightly more code | Trivial |
| Context extension beyond 256 | Yes | No |

A defensible recommendation: **RoPE applied in FP16/FP32 after the INT8-quantized Q and K
projections**, with the rotation itself never quantized. This keeps the quantized surface identical
to the spec (only Q/K/V/O weights and their input activations) and preserves length extrapolation.
Whichever choice is made, it MUST be fixed and identical across variants A, B, and C, since a
positional-encoding difference would confound the memory-matched comparison.

---

## 8. Feed-forward networks and SwiGLU

### 8.1 The standard position-wise FFN

Applied independently at every position (no cross-token mixing — that is attention's job):

```
FFN(x) = W_2 * GELU(W_1 x + b_1) + b_2
```

with `W_1 ∈ R^{d x d_ff}`, `W_2 ∈ R^{d_ff x d}`. Typically `d_ff = 4d`. It accounts for roughly
two-thirds of a dense Transformer's parameters, which is exactly why MoE replaces *this* sublayer
and leaves attention shared.

### 8.2 Gated linear units and SwiGLU

Gated variants split the up-projection into two paths — one carrying content, one carrying a
multiplicative gate:

```
GLU(x)  = (x W_up)   ⊗ sigmoid(x W_gate)
SwiGLU  = (x W_up)   ⊗ SiLU(x W_gate)          where SiLU(z) = z * sigmoid(z)
GeGLU   = (x W_up)   ⊗ GELU(x W_gate)
```

and then project down: `FFN_SwiGLU(x) = (SiLU(x W_gate) ⊗ (x W_up)) W_down`.

Three projections instead of two. To keep the parameter count comparable to a two-projection FFN,
`d_ff` is conventionally reduced (a factor of `2/3` of the `4d` value is common). SwiGLU is the
near-universal choice in current LLMs.

**MoMQGE uses SwiGLU with three projections** and specifies the exact form in §4.2:

```
Expert(x) = W_down ( SiLU(W_gate x)  ⊗  (W_up x) )
```

Shapes for `d = 256`, `d_ff = 512`:

```
x            [N, 256]
W_gate x     [N, 512]     W_gate ∈ R^{256 x 512}
W_up   x     [N, 512]     W_up   ∈ R^{256 x 512}
SiLU(gate) ⊗ up  ->  [N, 512]
W_down (...) [N, 256]     W_down ∈ R^{512 x 256}
```

Parameters per expert: `3 * 256 * 512 = 393,216`. **Biases are disabled** in the reference
implementation — this removes `512 + 512 + 256` parameters per expert and, more importantly,
removes a per-expert bias tensor whose quantization would need its own precision rule. Disabling
biases is standard for modern LLMs and simplifies the quantization contract considerably.

### 8.3 The critical MoMQGE constraint: identical topology

The manuscript states the precise and ternary groups use "**the same topology and nominal hidden
width so that their precision is the principal controlled difference.**"

This is the linchpin of the whole experimental design and it has sharp implications:

1. Both groups MUST have `d_ff = 512` and three projections. Changing `d_ff` for the ternary group
   would change parameter counts per expert, breaking the bit-budget arithmetic in
   [Document 04 §9](04-mixed-precision-and-quantization.md) and making the matched-memory
   comparison meaningless.
2. Both groups MUST see the same activation quantizer (per-token symmetric INT8). If the ternary
   experts used FP16 activations, precision would no longer be the only difference.
3. Activation functions, bias settings, and initialization schemes MUST match. Only the **weight
   representation** differs.

### 8.4 SwiGLU numerics under quantization

- `SiLU(z) = z * sigmoid(z)` is smooth and bounded below by ≈ −0.278, so the gate path does not
  produce extreme values. Good for FP16.
- The elementwise product of two `[N, 512]` tensors can have a wide dynamic range: a large gate
  value times a large up value. In FP16 this is normally fine, but it is the reason the intermediate
  is kept in higher precision rather than quantized.
- **MoMQGE does not quantize the SwiGLU intermediate.** The spec quantizes weights and the *input
  activations* to linear layers. The elementwise product feeds `W_down`, and its quantization
  behaviour follows from the per-token INT8 activation rule applied at `W_down`'s input.

---

## 9. The complete MoMQGE block

Putting it all together, with shapes for `B` sequences of length `T = 256`, `d = 256`, `h = 4`,
`d_ff = 512`, `E = 10`, `k = 2`. Let `N = B * T`.

```
INPUT   x  [B, T, 256]   (FP16 residual stream)
  |
  |=== ATTENTION SUBLAYER =========================================
  |
  +-- RMSNorm (FP32 reduction, FP16 out) ----------------> xn [B, T, 256]
  |
  +-- Q proj:  fake-quant INT8 activation (per-token)
  |            fake-quant INT8 weight    (per-output-channel)
  |            matmul in FP16 ---------------------------> Q [B, T, 256] -> [B,4,T,64]
  +-- K proj:  same ------------------------------------> K [B, T, 256] -> [B,4,T,64]
  +-- V proj:  same ------------------------------------> V [B, T, 256] -> [B,4,T,64]
  |
  +-- (positional encoding applied to Q, K here if RoPE; FP16)
  |
  +-- S = Q K^T / sqrt(64)          FP16/FP32 ----------> [B,4,T,T]
  +-- A = softmax(S + causal_mask)  FP16/FP32 ----------> [B,4,T,T]
  +-- O = A V                       FP16 ---------------> [B,4,T,64] -> [B,T,256]
  +-- O proj: INT8 fake-quant weight, FP16 matmul ------> attn_out [B,T,256]
  |
  +-- h1 = x + attn_out             FP16 residual add
  |
  |=== MoE SUBLAYER =================================================
  |
  +-- RMSNorm -----------------------------------------> h1n [B, T, 256]
  |
  +-- ROUTER (FP16, never quantized)
  |      logits = h1n W_r            W_r ∈ R^{256 x 10} -> [N, 10]
  |      p      = softmax(logits)                       -> [N, 10]
  |      S_t    = top2 indices                          -> [N, 2]
  |      g      = p[S_t] / sum(p[S_t])   renormalized   -> [N, 2]  (FP16)
  |
  +-- DISPATCH  (see Document 05 §8)
  |      gather tokens per selected expert
  |
  +-- EXPERTS  (SwiGLU, d_ff = 512, no bias)
  |      experts 0,1        : INT8 weights, per-output-channel symmetric
  |      experts 2..9       : ternary weights {-1,0,+1} * abs-mean scale
  |      BOTH               : per-token symmetric INT8 input activations
  |      expert_out[e]      : [n_e, 256] for the n_e tokens routed to e
  |
  +-- SCATTER + AGGREGATE (FP16)
  |      y_t = g_t,1 * F_{e1}(h1n_t) + g_t,2 * F_{e2}(h1n_t)
  |
  +-- h2 = h1 + y                   FP16 residual add
  |
OUTPUT  h2  [B, T, 256]
```

After `L = 4` such blocks:

```
h_final [B,T,256] -> RMSNorm -> LM head (FP16, [256, V], UNTIED) -> logits [B,T,V]
```

> **v2 note (proposed).** The block above is the v1 block. The **MoMQGE-LP (v2)** block differs only
> inside the MoE sublayer — attention, norms, residuals, and the head are unchanged. The revised
> block-flow diagram is in [§13.3](#133-revised-block-flow-diagram).

### 9.1 Why the LM head is untied

Weight tying shares the embedding matrix between input lookup and output projection. It saves
`V * d` parameters — substantial when `V = 16000` and `d = 256` (4.096M parameters, a large fraction
of a ~20M model).

MoMQGE deliberately **does not tie**, because the two roles have **different precision requirements**:

- The embedding is INT8 fake-quantized per row (each vocabulary entry gets its own scale).
- The LM head is FP16.

A single matrix cannot be both. Tying would force one of:
(a) quantize the head to INT8, risking logit-scale distortion over a 16k-way softmax; or
(b) keep the embedding in FP16, forfeiting the embedding memory saving.

The design accepts the parameter cost to preserve both precision assignments. This trade-off should
be **reported explicitly in the parameter and memory accounting** — an untied head means MoMQGE's
non-expert memory is higher than a tied equivalent, which affects the fair-comparison story with
baselines A and B. All three variants must use the same tying decision.

---

## 10. Parameter counting for the starter configuration

The manuscript gives "approximately 20M parameters" as a *starting estimate* and says to confirm
with an implementation-level count. Here is the derivation so it can be checked.

### 10.1 Per-expert

```
SwiGLU, d = 256, d_ff = 512, no bias
   W_gate : 256 * 512 = 131,072
   W_up   : 256 * 512 = 131,072
   W_down : 512 * 256 = 131,072
   ---------------------------------
   total per expert    = 393,216  parameters  (logical count, precision-independent)
```

### 10.2 Per-layer MoE

```
precise experts : 2 * 393,216 =   786,432
ternary experts : 8 * 393,216 = 3,145,728
router          : 256 * 10    =     2,560
-------------------------------------------
MoE per layer                 = 3,934,720
x 4 layers                    = 15,738,880
```

Plus per-expert scale metadata (not weights, but they occupy serialized bytes):

```
ternary  : 1 abs-mean scale per weight tensor -> 3 scales/expert * 8 experts = 24 scalars/layer
INT8     : per-output-channel scales
             W_gate : 512 scales     W_up : 512 scales     W_down : 256 scales
             = 1,280 scalars per precise expert -> 2,560 per layer
```

These are **FP32 scalars**, so 2,584 per layer ≈ 10.3 KB per layer ≈ 41 KB total. Tiny in count,
but they MUST appear in the serialized-byte report
([Document 08 §7](08-evaluation.md)).

### 10.3 Per-layer attention

```
W_Q, W_K, W_V, W_O : 4 * 256 * 256 = 262,144
RMSNorm gains (2 per layer: attn + moe) : 2 * 256 = 512
-------------------------------------------------
per layer           = 262,656
x 4 layers          = 1,050,624
```

### 10.4 Non-layer parameters

```
token embedding : V * d = 16,000 * 256 = 4,096,000   (INT8 fake-quant, per-row scale: +16,000)
final RMSNorm   :                       =       256
LM head (untied): V * d = 16,000 * 256 = 4,096,000   (FP16)
------------------------------------------------------
                                  total = 8,192,256
```

### 10.5 Grand total

```
MoE experts + routers : 15,738,880
attention + norms     :  1,050,624
embedding + head      :  8,192,256
-----------------------------------------
logical parameter count ≈ 24,981,760  ≈ 25.0M
```

**This is meaningfully larger than the manuscript's ~20M estimate**, and the difference is almost
entirely the untied LM head plus the 16k vocabulary. Two honest conclusions:

1. The "~20M" figure in §4.3 MUST be replaced with a measured count once the implementation exists.
   The estimate is low because it likely assumed tying or a smaller vocabulary.
2. **Vocabulary size dominates the non-expert budget.** At `V = 8,000`, embedding+head drops to
   4.1M and the total to ≈ 20.9M — close to the manuscript's estimate. At `V = 32,000`, embedding+
   head rises to 16.4M and the total to ≈ 33.2M.

```
total params vs vocab size (untied head, d = 256, L = 4):

  V =  8,000  ->  ~20.9M   |####################
  V = 16,000  ->  ~25.0M   |########################
  V = 32,000  ->  ~33.2M   |################################
```

This makes the tokenizer/vocabulary decision (open item in [README §6](README.md)) a **first-order
architectural decision**, not a detail. It also matters for the experimental design: the expert
pool is only ~63% of parameters at `V = 16k` and ~48% at `V = 32k`, so the "expert memory budget"
that variants A/B/C are matched on shrinks as a *fraction* of the model as vocabulary grows. Report
both absolute and fractional expert memory.

### 10.6 Active (per-token) parameters

Sparse activation is the point of MoE. Per token, per layer:

```
attention (shared, always active) : 262,144
router                            :     2,560
active experts (2 of 10)          : 2 * 393,216 = 786,432
------------------------------------------------
active per layer                  = 1,051,136
x 4 layers                        = 4,204,544
+ embedding lookup (gather, ~d active per token) and head (V*d, fully active at output)
```

So roughly **4.2M expert+attention parameters are active per token per forward pass through the
layers**, while **15.7M of expert parameters must be resident in memory**. That gap — a factor of
~3.7x on the expert pool — is exactly the problem the manuscript's §1 identifies:

> "an expert that is not selected for the current token still has to be stored or fetched."

The full output head is also active for every token (`V * d = 4.1M`), which at this scale is
comparable to the entire active layer stack. **At 20–25M total parameters, MoMQGE is not
compute-sparse in any useful sense** — the memory story dominates and the compute savings are
nominal. This is a legitimate limitation to state plainly: the starter scale validates *mechanics*,
not efficiency.

---

## 11. Numerical stability notes

Concrete, checkable items. Each one is a real failure mode at prototype scale.

### 11.1 Softmax

Always compute softmax as `exp(z - max(z))` with the max subtracted per row. Without it, FP16
overflows for scores above ≈ 11 (`exp(11) ≈ 59874`, near the 65504 limit). Attention scores after
`1/sqrt(d_h)` scaling rarely exceed this, but router logits are unbounded and *can*.

### 11.2 Cross-entropy

Never compute `softmax` then `log` separately — use the fused log-softmax / cross-entropy path, or
the `logsumexp` formulation:

```
CE(z, y) = logsumexp(z) - z_y      where logsumexp(z) = max(z) + log(sum(exp(z - max(z))))
```

The reduction over `V = 16,000` logits should accumulate in FP32 even when logits are FP16.

### 11.3 RMSNorm epsilon

`eps` is added **inside** the square root: `sqrt(mean(x^2) + eps)`. Adding it outside changes the
gradient near zero and can produce large outputs for near-zero input vectors.

### 11.4 FP16 range limits

| Value | FP16 status |
|---|---|
| 65504 | Largest finite |
| > 65504 | `inf` |
| 6.1e-5 | Smallest normal |
| 5.96e-8 | Smallest subnormal |
| < 5.96e-8 | Flushes to 0 |

Small gradients flushing to zero is the failure that **loss scaling** addresses — see
[Document 04 §4](04-mixed-precision-and-quantization.md).

### 11.5 Quantized-matmul accumulation

A dot product of `d = 256` INT8 pairs can reach `256 * 127 * 127 ≈ 4.1M`, which fits comfortably in
INT32 but **overflows FP16**. In the fake-quantization reference path the dequantized values are
FP16 and products are small (scaled back to the original weight magnitude), so this is not an issue.
In a *real* INT8 kernel it is critical: accumulation MUST be INT32, then rescaled. This is one of the
concrete gaps between fake-quant quality measurement and packed-kernel deployment that the
manuscript warns about in §5 and §11.

---

## 12. Failure modes and design tensions

| Failure mode | Mechanism | Mitigation | Where covered |
|---|---|---|---|
| Router collapse | One expert takes nearly all traffic; others get no gradient and die | Load-balancing aux loss; monitor per-expert assignment share | [05 §6](05-mixture-of-experts.md) |
| Precise-group starvation | Global router never selects the 2 INT8 experts, so H1 cannot be tested | Explicit monitoring of combined INT8-group share; group-balance term as ablation only | [05 §7](05-mixture-of-experts.md) |
| Precise-group overload | Router sends everything to INT8 experts; capacity benefit erased | Same monitoring, upper direction | [05 §7](05-mixture-of-experts.md) |
| Norm-driven quantizer drift | RMSNorm `gamma` grows, changing activation ranges, invalidating per-token INT8 scales computed earlier | Per-token scales are recomputed every forward pass, so this self-corrects; log scale statistics anyway | [04 §6](04-mixed-precision-and-quantization.md) |
| Residual stream growth | Pre-norm accumulates magnitude with depth; FP16 precision degrades | Only 4 layers at starter scale; final RMSNorm; FP32 accumulation ablation | §2.3 above |
| Attention quantization error flipping argmax | INT8 Q/K perturb scores enough to change which token is attended | Ablation: INT8 vs ternary vs FP16 attention | [08 §9](08-evaluation.md) |
| Untied-head memory surprise | Non-expert memory larger than assumed, distorting the matched-budget story | Report the full memory breakdown, not just expert bytes | §9.1, [08 §7](08-evaluation.md) |
| Depth insufficiency | `L = 4` may be too shallow for any routing specialization to emerge | Scale-up path; report as a scope limitation | [07 §10](07-scaling-and-parallelism.md) |

### The central tension worth naming

MoMQGE's design pulls in two directions at once:

- **Capacity** wants many cheap experts → push everything to ternary, maximize `E`.
- **Fidelity** wants a few precise experts → reserve INT8 for hard computations.

The mixed design bets that a *small* fidelity reserve (20% of experts, 28% of the expert bit budget)
buys disproportionate exact-task capability. That bet is H1. It is plausible, it is not obvious, and
the whole experimental protocol exists to test it. Nothing in the architecture *guarantees* it — in
particular, **nothing forces the router to use the INT8 experts for hard tokens**. The router is
global and unconstrained; specialization, if it happens, must emerge from the training signal. The
manuscript is explicit that a hard-coded token classifier "would constitute a different architecture
and is excluded."

---

## 13. v2: MoMQGE-LP learnable-precision heterogeneous MoE (proposed)

**Status: PROPOSED.** Nothing in this section is implemented. The v1 architecture described in §1–§12
remains the reference implementation and the **Baseline** for every v2 experiment. Source:
[`010-update_arch.md`](010-update_arch.md). Nothing here MAY be reported as a result.

The research question v2 is built to answer, verbatim from the proposal:

> Can heterogeneous experts learn their own optimal quantization precision while maintaining language
> modeling quality under a constrained precision budget?

### 13.1 What changes, and what does not

| Component | v1 (implemented) | v2 MoMQGE-LP (proposed) |
|---|---|---|
| Expert topology | SwiGLU, `d_ff = 512`, no bias | **unchanged** |
| Expert weight representation | Fixed: experts 0–1 INT8, experts 2–9 ternary | Learned per expert from `{ternary, int2, int4, int8}` |
| Router | Single FP16 linear `d_model -> E` | Independent MLP classifier `d -> 256 -> 128 -> E` |
| Router output | Logits, then softmax | **unchanged** (logits, then softmax) |
| Routing | Global top-2 over 10 experts | Global top-K, `K = 2` initially |
| Precision granularity | Per group, fixed by index | Per expert, learned |
| Precision selection | Hard-coded (`index < precise_experts`) | Softmax relaxation, then hard selection at Stage 4 |
| Quantization | QAT + STE | **unchanged** |
| Master weights | FP32 | **unchanged** |
| Load balancing | Switch-style auxiliary loss | **unchanged** in form; a z-loss term is added |
| Attention, norms, residuals, head | — | **unchanged** |

The single most important structural fact: **v2 changes the MoE sublayer only.** Every other section
of this document (§2–§8, §10.1, §10.3, §10.4, §11) applies to v2 verbatim. This is what makes the
Baseline-vs-v2 comparison attributable rather than confounded — *provided* the changes are confined
to the MoE sublayer and the run matrix in [Document 08 §16](08-evaluation.md) holds everything else
fixed.

### 13.2 Two independent decisions

v2 replaces one decision with two, and they MUST remain independent:

1. **Which experts process this token?** — decided by the **router**, per token, from hidden states.
2. **At what precision does each expert store its weights?** — decided by the **precision
   controller**, per expert, from learnable parameters.

The second decision is a property of the **expert at model level, not of the token**. The proposal is
explicit: an expert does not change precision per token. Confusing these two granularities would
produce a different architecture and is out of scope.

```
            hidden states  [B, T, 256]
                    |
        +-----------+-----------+
        |                       |
   DECISION 1              DECISION 2
   (per token)              (per expert, model-level)
        |                       |
   MLP router             precision controller
   logits [N, E]          alpha_e [4]  for each e
        |                       |
   softmax + top-2        P(b|e) = softmax(alpha_e / tau)
        |                       |
   gate weights g [N,2]   b*(e) = argmax_b P(b|e)   (Stage 4 only)
        |                       |
        +-----------+-----------+
                    |
        heterogeneous expert pool
        expert 0 @ b*(0), expert 1 @ b*(1), ... expert 9 @ b*(9)
```

Because the two decisions are independent, the router MAY send a token to a ternary expert or to an
INT8 expert with no structural preference either way. Whether a *correspondence* emerges (hard
tokens → high-precision experts) is an empirical question, not an architectural guarantee — the same
caveat §12 raises for the v1 precise group applies here with more force.

### 13.3 Revised block flow diagram

Differences from the v1 diagram in §9 are marked `<< v2`.

```
INPUT   x  [B, T, 256]   (FP16 residual stream)
  |
  |=== ATTENTION SUBLAYER =========================================
  |        (identical to v1; see §9)
  +-- h1 = x + attn_out             FP16 residual add
  |
  |=== MoE SUBLAYER =================================================
  |
  +-- RMSNorm -----------------------------------------> h1n [B, T, 256]
  |
  +-- MLP ROUTER (FP16, never quantized)                 << v2
  |      z1 = GELU(h1n W1 + b1)        W1 [256, 256] -> [N, 256]
  |      z2 = GELU(z1  W2 + b2)        W2 [256, 128] -> [N, 128]
  |      logits = z2 W3 + b3           W3 [128,  10] -> [N,  10]
  |      p      = softmax(logits)                       -> [N, 10]
  |      S_t    = top2 indices                          -> [N, 2]
  |      g      = p[S_t] / sum(p[S_t])   renormalized   -> [N, 2]  (FP16)
  |
  +-- PRECISION CONTROLLER (FP32 parameters)             << v2
  |      alpha_e [4]  per expert, 4 learnable logits
  |      P(b|e) = softmax(alpha_e / tau)                 -> [E, 4]
  |      Stages 1-3 (soft):  W_eff,e = sum_b P(b|e) * Q_b(W_e)
  |      Stage 4    (hard):  W_eff,e = Q_b*(e)(W_e),  b*(e) = argmax_b P(b|e)
  |
  +-- DISPATCH  (see Document 05 §8)
  |      gather tokens per selected expert
  |
  +-- EXPERTS  (SwiGLU, d_ff = 512, no bias)            << v2
  |      master weights W_e : FP32, always
  |      effective weights  : per the controller above, one of
  |                           ternary / int2 / int4 / int8 per expert
  |      BOTH               : per-token symmetric INT8 input activations
  |      expert_out[e]      : [n_e, 256] for the n_e tokens routed to e
  |
  +-- SCATTER + AGGREGATE (FP16)
  |      y_t = g_t,1 * F_{e1}(h1n_t) + g_t,2 * F_{e2}(h1n_t)
  |
  +-- h2 = h1 + y                   FP16 residual add
  |
OUTPUT  h2  [B, T, 256]
```

### 13.4 Parameter count deltas (derivable)

Per [README §7](README.md), every number here is derived rather than asserted.

**MLP router, per layer**, at `d = 256`, `router_hidden = 256`, `hidden2 = 128`, `E = 10`:

```
W1 [256, 256] = 65,536      b1 = 256
W2 [256, 128] = 32,768      b2 = 128
W3 [128,  10] =  1,280      b3 =  10
--------------------------------------------------
weights         = 99,584
biases          =    394
per layer       = 99,978 parameters
x 4 layers      = 399,912 parameters
```

Against the v1 router (`256 * 10 = 2,560` per layer, `10,240` total):

```
399,912 / 10,240 = 39.05      ->  the router grows ~39x in parameter count
```

**Serialized bytes (FP16, 2 B per parameter):**

```
v1 router : 10,240 * 2 B  =  20,480 B = 0.020 MB
v2 router : 399,912 * 2 B = 799,824 B = 0.800 MB
delta                       = 779,344 B = 0.779 MB
```

Read against the v1 serialized total of ~19.9 MB and the v1 cheapest decode-step traffic of
~10.0 MB ([Document 06 §4.5](06-inference-and-decoding.md)):

```
779,344 / 19,900,000  = 3.92%   of serialized model size
779,344 / 10,047,000  = 7.76%   of cheapest per-step weight traffic
```

**Precision controller.** The proposal's sketch instantiates `LearnablePrecision(num_experts)` once
at the model level, giving `E * 4 = 10 * 4 = 40` parameters, FP32, `160 B`. Instantiating it per
layer instead would give `40 * 4 = 160` parameters, `640 B`. The byte cost is negligible either
way; the **semantics** are not (see §13.6, decision D1).

**Grand total:**

```
v1 total           : 24,981,760
router delta       :   +389,672   (399,912 - 10,240)
controller         :        +40   (per-model reading)
-----------------------------------------------------
v2 total           : 25,371,472  ≈ 25.4M     (+1.56% vs v1)
```

The honest reading: **the router change, not the precision controller, is the parameter event.**
0.78 MB of extra router is ~39x the v1 router and is paid on every decode step, because the router
is dense and always active. The precision controller is 40 scalars and costs nothing measurable.

### 13.5 Gradient starvation analysis

Three distinct starvation channels exist in v2, and they MUST be distinguished in telemetry:

| Channel | Mechanism | Observable |
|---|---|---|
| **Routing starvation** | Top-2 of 10 means each expert is selected for ~20% of tokens; an expert that falls out of the top-2 gets no forward pass and therefore no gradient | Per-expert assignment share `f_e`; per-expert gradient norm |
| **Precision starvation** | In hard mode only the argmax branch is evaluated, so the three unselected precision paths receive no gradient at all; `alpha_e` for unselected `b` is frozen in practice | Precision entropy `H_e`; `alpha_e` drift |
| **Temperature damping** | `P(b|e) = softmax(alpha_e / tau)`; `tau = 2.0` divides the gradient reaching `alpha_e` by `tau` | Gradient norm of `alpha_e` vs. gradient norm of expert weights |

The v1 mitigation (warmup + load-balancing loss) addresses the first channel only. Channels two and
three are new in v2 and have no v1 precedent; the four-stage schedule in
[Document 03 §14](03-training-pipeline.md) exists to manage them, and the Stage-4 fine-tune exists
specifically because channel two is not closed by the soft phase.

### 13.6 Open decisions that MUST be resolved before implementation

These are **blocking**. The proposal does not settle them, and each one changes the numbers or the
comparison.

| ID | Decision | Why it blocks |
|---|---|---|
| **D1** | Is the precision controller per-model (40 params, one assignment shared by expert index across all 4 layers) or per-layer (160 params, each layer learns its own)? | The proposal's sketch is per-model, but the v1 design assigns precision per layer-indexed expert pool. Per-model ties the 4 layers' expert `e` together; per-layer does not. Different architectures, different results. |
| **D2** | Do `ternary` and `int2` stay distinct choices? | Physically they are **storage-identical**: both pack into 2 bits per weight, so the physical cost vector `[2, 2, 4, 8]` cannot separate them, while the theoretical vector `[1.585, 2, 4, 8]` can. A single-convention report cannot tell whether the learner chose ternary or int2. See [Document 04 §14.3](04-mixed-precision-and-quantization.md). |
| **D3** | Which scale convention realises the corrected 2-bit range `{-2, -1, 0, +1}`? | The drafted formula `q_max = 2^(b-1) - 1` yields `q_max = 1`, i.e. **3 levels, not 4**. The correction is asymmetric about zero, so a symmetric scale must either waste the `-2` level or clip the positive tail. See [Document 04 §14.3](04-mixed-precision-and-quantization.md). |
| **D4** | Does v2's 8-bit reuse v1's `[-127, 127]` range? | It MUST. If v2's 8-bit is `[ -128, +127 ]` or otherwise differs from the v1 INT8 operator, the Baseline-vs-E1 comparison is confounded by an operator change rather than by the router. |
| **D5** | What is `u_e` in `L_budget = (sum_e u_e B_e - B_target)^2`? | The per-slot and pool-inventory readings differ by ~60x in loss magnitude at initialization. See [Document 03 §14.5](03-training-pipeline.md). |
| **D6** | Does the soft mixture evaluate all four quantized branches, or sample one? | All four is exact but costs ~4x quantization work per expert in Stages 1–3; sampling is cheaper but biased. This dominates Stage-3 training cost. |

---

## 14. Checklist

Architecture-level invariants to verify in the reference implementation. Items marked **[v2]** apply
to the proposed MoMQGE-LP variant only; the v1 Baseline MUST satisfy the unmarked items and MUST NOT
be modified to satisfy the **[v2]** ones.

- [ ] Block ordering is pre-norm: `h1 = h + Attn(RMSNorm(h))`, `h2 = h1 + MoE(RMSNorm(h1))`.
- [ ] `head_dim = d_model / n_heads = 64`, exactly divisible, no padding.
- [ ] Attention scores scaled by `1/sqrt(head_dim) = 1/8`.
- [ ] Causal mask applied after scaling, before softmax; no fully-masked rows.
- [ ] Positional encoding choice recorded in the run config and identical across variants A/B/C.
- [ ] If RoPE: applied to Q and K only, in FP16/FP32, after the INT8-quantized projections.
- [ ] `Q`, `K`, `V`, `O` weights INT8 fake-quantized per output channel; their input activations
      INT8 fake-quantized per token.
- [ ] Attention scores and softmax NOT quantized.
- [ ] RMSNorm reductions computed in FP32; `eps` inside the sqrt.
- [ ] Every expert has identical topology: 3 projections, `d_ff = 512`, no biases, SwiGLU/SiLU.
- [ ] Only the weight *representation* differs between the precise and ternary groups.
- [ ] Router is a single FP16 linear `d_model -> 10`, scoring all experts jointly.
- [ ] Top-2 selection is global over all 10 experts (not 1 per group).
- [ ] Selected gate weights renormalized to sum to 1 before aggregation.
- [ ] Aggregation and residual accumulation in FP16 (residual-stream dtype).
- [ ] Final RMSNorm present before the LM head.
- [ ] LM head FP16 and **untied** from the embedding; tying decision identical across variants.
- [ ] Measured parameter count recorded, replacing the "~20M" estimate; reported alongside
      vocabulary size.
- [ ] Active-per-token parameter count reported separately from resident parameter count.
- [ ] Scale/metadata parameter counts included in the memory report.
- [ ] **[v2]** Router is an MLP `d -> 256 -> 128 -> E` with GELU activations, returning **logits**
      (not probabilities); softmax is applied downstream.
- [ ] **[v2]** Router parameter count is `99,978` per layer / `399,912` total, and the `0.779 MB`
      serialized delta against v1 appears in the memory report
      ([Document 08 §7](08-evaluation.md)).
- [ ] **[v2]** Precision controller holds exactly `4` learnable logits per expert and nothing else;
      it contains no network.
- [ ] **[v2]** Precision is a **model-level property of the expert**, never a function of the token.
      A per-token precision path is a different architecture and MUST NOT be introduced.
- [ ] **[v2]** Router and precision controller are structurally independent: neither reads the
      other's output.
- [ ] **[v2]** Expert master weights remain FP32 in all four stages.
- [ ] **[v2]** Attention sublayer, norms, residuals, and the untied FP16 head are byte-identical to
      the v1 Baseline, verified by diff.
- [ ] **[v2]** All six decisions D1–D6 in §13.6 are resolved, recorded in the run config, and
      identical across every run in the matrix.
